//! The silicon transport: `/dev/tenstorrent/N` via tt-kmd.
//!
//! The counterpart to `tt-ttsim`. `tt-device` is written entirely against the
//! [`Transport`] trait, so everything above it — the TLB window allocator, the
//! 96-bit configuration encoder, the shadow table, `load_and_start` — is the same
//! code on silicon as on the simulator, with no `#[cfg]` anywhere. This crate
//! supplies four methods and changes nothing else.
//!
//! # What is different about silicon, and where it is handled
//!
//! * **Time runs on its own.** [`Transport::tick`] is a no-op here, which the
//!   trait already anticipates. The consequence is not free: a poll loop with a
//!   budget denominated in simulated cycles spins for a few hundred microseconds
//!   of wall clock and then declares a timeout. Callers need a wall-clock budget.
//! * **Nothing is isolated.** The simulator hands out a fresh chip per test. Here
//!   the chip keeps whatever the last run left in it — `Dst` in particular has no
//!   power-on reset value (`Dst.md`) — so a harness must scrub deliberately.
//! * **Other processes exist.** TLB window ownership is arbitrated by the driver
//!   ([`Kmd::allocate_tlb`]), and the soft-reset register's read-modify-write has
//!   no cross-process protection at all ([`Kmd::lock`]).
//! * **A crash leaves the chip running.** [`Kmd::set_cleanup_write`] registers a
//!   NoC write the *driver* performs when this file descriptor closes, however it
//!   closes.

pub mod abi;
pub mod host;
pub mod ioctl;
pub mod mapping;

use std::fs::File;
use std::os::fd::{AsFd, BorrowedFd};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use mapping::Mapping;
use tt_device::{Bar, ConfigOffset, Transport, TransportError};
use tt_isa::noc::ChipId;

/// `TENSTORRENT_DRIVER_VERSION` at the pinned tag, mirrored from `PINS.toml`.
///
/// Checked against the loaded module at [`Kmd::open`]. A matching header is no
/// evidence about the module that is actually running.
pub const PINNED_API_VERSION: u32 = 2;

/// Where the device nodes live.
pub const DEV_DIR: &str = "/dev/tenstorrent";

/// The driver lock a compute session holds on its card: the last of the 64
/// (`TENSTORRENT_RESOURCE_LOCK_COUNT`), clear of the Ethernet cores' 0-15.
pub const SESSION_LOCK: u8 = 63;

/// Where the loaded module publishes `auto_reset_timeout`.
pub const AUTO_RESET_TIMEOUT_PARAM: &str = "/sys/module/tenstorrent/parameters/auto_reset_timeout";

/// The ARC watchdog timeout the loaded driver was given, in seconds; 0 disarms it.
///
/// The one driver setting that decides whether a bring-up mistake costs a test
/// run or the machine. Armed, a hung NoC escalates to a chip reset
/// (`blackhole.c:704`) that drops the PCIe link, and with the card passed through
/// to a VM that takes the host down -- which it has, three times. Disarmed
/// (`wormhole.c:489` treats 0 that way), the card is left wedged and the host
/// survives. It is a module parameter, read-only at runtime, so changing it means
/// reloading the driver.
pub fn auto_reset_timeout() -> std::io::Result<u32> {
    std::fs::read_to_string(AUTO_RESET_TIMEOUT_PARAM)?
        .trim()
        .parse()
        .map_err(std::io::Error::other)
}

/// One Blackhole, reached through one `/dev/tenstorrent/N`.
pub struct Kmd {
    fd: File,
    /// `/sys/bus/pci/devices/<bdf>/config`, the only readable path to PCI
    /// configuration space: tt-kmd exposes no config-space ioctl, and
    /// `/sys/.../resourceN` is root-only. The first 64 bytes are world-readable,
    /// which is exactly the range [`ConfigOffset`] is closed over.
    config: File,
    bdf: String,
    chip: ChipId,
    bar0: Mapping,
    bar2: Mapping,
    bar4: Mapping,
    /// Write-combining views of the two BARs that carry TLB windows, used only
    /// by the bulk path ([`Transport::bar_write_bulk`]), which `tt-device`
    /// reserves for device memory. `None` if the driver offers no WC mapping.
    bar0_wc: Option<Mapping>,
    bar4_wc: Option<Mapping>,
}

/// A TLB window index reserved from the driver.
///
/// Held so the driver will not hand the same index to another process. The
/// *configuration* of the window is still written by `tt_device::tlb`, through
/// BAR0, so the encoder that the simulator gates cover is the one silicon runs.
pub struct TlbReservation {
    pub index: u32,
    pub mmap_offset_uc: u64,
    pub mmap_offset_wc: u64,
}

/// Open a device node read-write and refuse a driver whose ioctl ABI is not the
/// one `abi` describes.
fn open_checked(path: &Path) -> Result<File, TransportError> {
    #[cfg(feature = "dev-lock")]
    held_card_only(path, std::env::var("TT_LOCK_CARD").ok().as_deref())?;
    let fd = File::options().read(true).write(true).open(path)?;
    let info = ioctl::get_driver_info(fd.as_fd())?;
    if info.driver_version != PINNED_API_VERSION {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "{} speaks tt-kmd ioctl API version {}, but tt-kmd is built against {}. \
             The structs in `tt_kmd::abi` describe a different ABI than the loaded \
             module; re-pin [tt-kmd] in PINS.toml against `modinfo tenstorrent`.",
            path.display(),
            info.driver_version,
            PINNED_API_VERSION,
        ))));
    }
    Ok(fd)
}

/// Dev-only (`dev-lock`, which tt-tests enables and no shipped crate does): refuse a device node
/// other than the one card a single-card lock holds: the shared hosts' card
/// lock (`tt-lock.sh 0|1|all`) exports `TT_LOCK_CARD`, and a job holding one card while another job
/// holds the other must never open it (a two-card bench, a mesh test that ignores `--device`). Unset
/// or `all`, every node opens as before.
#[cfg(any(feature = "dev-lock", test))]
fn held_card_only(path: &Path, lock: Option<&str>) -> Result<(), TransportError> {
    let Some(card) = lock.filter(|l| *l != "all") else {
        return Ok(());
    };
    let node = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if node == card {
        return Ok(());
    }
    Err(TransportError::Io(std::io::Error::other(format!(
        "{} refused: this job holds card {card} only (TT_LOCK_CARD={card}); a job that opens \
         another card runs under the lock of every card (tt-lock.sh all)",
        path.display()
    ))))
}

/// A driver file descriptor held only for its crash-cleanup write.
///
/// The driver keeps one cleanup write per descriptor (`chardev.c:539`
/// overwrites it), so keeping several tiles safe takes several descriptors.
/// This one maps no BAR, which is what makes [`Kmd::open`] cost about a
/// quarter of a second on silicon (`MEASURED`, `silicon_perf::session_open_breakdown`)
/// -- a session over a whole chip opened 120 of them. Opened without
/// `O_APPEND`, as [`Kmd::open`] is, so it asks for no power state the main
/// descriptor does not.
pub struct CleanupWrite {
    _fd: File,
}

impl CleanupWrite {
    /// Open `/dev/tenstorrent/<index>` and register `data -> (x, y, addr)` on
    /// `noc` to be written when this handle is dropped or the process dies.
    pub fn register(
        index: u16,
        x: u8,
        y: u8,
        noc: u8,
        addr: u64,
        data: u32,
    ) -> Result<Self, TransportError> {
        let fd = open_checked(&Path::new(DEV_DIR).join(index.to_string()))?;
        ioctl::set_noc_cleanup(fd.as_fd(), true, x, y, noc, addr, data)?;
        Ok(CleanupWrite { _fd: fd })
    }
}

impl Kmd {
    /// Open `/dev/tenstorrent/<index>`.
    pub fn open(index: u16) -> Result<Self, TransportError> {
        Self::open_path(Path::new(DEV_DIR).join(index.to_string()), ChipId(index))
    }

    /// Every Blackhole this host can see, in device-node order.
    pub fn enumerate() -> Result<Vec<u16>, TransportError> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(DEV_DIR)? {
            let entry = entry?;
            if let Some(n) = entry.file_name().to_str().and_then(|s| s.parse().ok()) {
                out.push(n);
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    fn open_path(path: PathBuf, chip: ChipId) -> Result<Self, TransportError> {
        // Deliberately *without* O_APPEND. tt-kmd reads the open flags as a power
        // policy (`ioctl.h:363-380`): without O_APPEND the driver requests high
        // power immediately, with it the state starts at zero and every power
        // feature -- including TT_POWER_FLAG_TENSIX_ENABLE, whose zero means the
        // Tensix array is clock gated -- must be asked for explicitly. Opening
        // with O_APPEND and forgetting that produces a chip on which nothing runs
        // and nothing says why.
        let fd = open_checked(&path)?;

        let dev = ioctl::get_device_info(fd.as_fd())?;
        let bdf = format!(
            "{:04x}:{:02x}:{:02x}.{}",
            dev.pci_domain,
            dev.bus_dev_fn >> 8,
            (dev.bus_dev_fn >> 3) & 0x1F,
            dev.bus_dev_fn & 0x7,
        );
        let config = File::open(format!("/sys/bus/pci/devices/{bdf}/config"))?;

        let mappings = ioctl::query_mappings(fd.as_fd(), 6)?;
        let find = |id: u32, bar: Bar| -> Result<Mapping, TransportError> {
            let m = mappings
                .iter()
                .find(|m| m.mapping_id == id)
                .ok_or_else(|| {
                    std::io::Error::other(format!("{} reports no mapping {id}", path.display()))
                })?;
            // The driver reports the BAR's true length. If it disagrees with the
            // size this workspace has compiled in, every offset computed above
            // this trait is measured against the wrong aperture -- so refuse
            // rather than truncate.
            if m.mapping_size != bar.size() {
                return Err(TransportError::Io(std::io::Error::other(format!(
                    "{} reports {bar:?} as {} bytes; tt-device is built for {}",
                    path.display(),
                    m.mapping_size,
                    bar.size(),
                ))));
            }
            Ok(Mapping::new(
                fd.as_fd(),
                m.mapping_base,
                m.mapping_size as usize,
            )?)
        };

        // Uncached, not write-combining. The TLB configuration array and the NIU
        // registers both live in BAR0 and are documented as dword-only registers;
        // write-combining is free to merge and reorder stores, which for a
        // write-only configuration register is silent corruption. A WC aperture
        // for bulk L1 staging is a Phase 9 question, not a bring-up one.
        let bar0 = find(abi::mapping_id::RESOURCE0_UC, Bar::Bar0)?;
        let bar2 = find(abi::mapping_id::RESOURCE1_UC, Bar::Bar2)?;
        let bar4 = find(abi::mapping_id::RESOURCE2_UC, Bar::Bar4)?;
        // And a second, write-combining view of the window BARs, for bulk data
        // into L1 and GDDR only. Registers never go through it: `tt-device`
        // decides what is memory, and only its memory accessors reach
        // `bar_write_bulk`. Optional, since a driver may not offer one.
        let wc = |id, bar| {
            mappings
                .iter()
                .any(|m| m.mapping_id == id)
                .then(|| find(id, bar))
                .transpose()
        };
        let bar0_wc = wc(abi::mapping_id::RESOURCE0_WC, Bar::Bar0)?;
        let bar4_wc = wc(abi::mapping_id::RESOURCE2_WC, Bar::Bar4)?;

        Ok(Kmd {
            fd,
            config,
            bdf,
            chip,
            bar0,
            bar2,
            bar4,
            bar0_wc,
            bar4_wc,
        })
    }

    /// `len` bytes of host memory pinned for the card's NoC ([`host::HostBuffer`]).
    pub fn pin_host(&self, len: usize) -> Result<host::HostBuffer, TransportError> {
        let fd = self.fd.try_clone()?;
        Ok(host::HostBuffer::pin(fd, len)?)
    }

    /// The PCI address of this card, as sysfs spells it.
    pub fn bdf(&self) -> &str {
        &self.bdf
    }

    fn fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    /// The mapping bulk memory copies use: WC where there is one.
    fn bulk_bar(&self, bar: Bar) -> &Mapping {
        let wc = match bar {
            Bar::Bar0 => self.bar0_wc.as_ref(),
            Bar::Bar4 => self.bar4_wc.as_ref(),
            Bar::Bar2 => None,
        };
        wc.unwrap_or_else(|| self.bar(bar))
    }

    /// Is there a write-combining view of `bar`? For reporting.
    pub fn has_wc(&self, bar: Bar) -> bool {
        !std::ptr::eq(self.bulk_bar(bar), self.bar(bar))
    }

    fn bar(&self, bar: Bar) -> &Mapping {
        match bar {
            Bar::Bar0 => &self.bar0,
            Bar::Bar2 => &self.bar2,
            Bar::Bar4 => &self.bar4,
        }
    }

    /// Reserve a TLB window index from the driver.
    pub fn allocate_tlb(&self, size: u64) -> Result<TlbReservation, TransportError> {
        let a = ioctl::allocate_tlb(self.fd(), size)?;
        Ok(TlbReservation {
            index: a.out_id,
            mmap_offset_uc: a.out_mmap_offset_uc,
            mmap_offset_wc: a.out_mmap_offset_wc,
        })
    }

    pub fn free_tlb(&self, index: u32) -> Result<(), TransportError> {
        Ok(ioctl::free_tlb(self.fd(), index)?)
    }

    /// Program a window through the driver rather than through
    /// `tt_device::tlb::write_config`.
    ///
    /// Present as an oracle, not as the runtime path: configuring the same window
    /// both ways and comparing is how the hand-written 96-bit encoder earns
    /// silicon evidence.
    pub fn configure_tlb_via_driver(
        &self,
        index: u32,
        addr: u64,
        x_end: u16,
        y_end: u16,
        noc: u8,
        ordering: u8,
    ) -> Result<(), TransportError> {
        Ok(ioctl::configure_tlb(
            self.fd(),
            index,
            addr,
            x_end,
            y_end,
            noc,
            ordering,
        )?)
    }

    /// Ask the driver to perform `data -> (x, y, addr)` when this fd closes.
    ///
    /// Intended to hold every baby RISC-V in reset, so that a test which segfaults
    /// or is killed cannot leave a core running against the next one.
    pub fn set_cleanup_write(
        &self,
        x: u8,
        y: u8,
        noc: u8,
        addr: u64,
        data: u32,
    ) -> Result<(), TransportError> {
        Ok(ioctl::set_noc_cleanup(
            self.fd(),
            true,
            x,
            y,
            noc,
            addr,
            data,
        )?)
    }

    /// Take one of the driver's arbitrated locks; `false` if another process holds it.
    ///
    /// `Device::set_core_reset` is a read-modify-write on a register with no
    /// atomic bit operations, and its own documentation says `&mut self` "is not
    /// enough ... if anything else on the host can touch the same tile". On
    /// silicon something else can.
    pub fn lock(&self, index: u8) -> Result<bool, TransportError> {
        Ok(ioctl::lock_ctl(self.fd(), index, abi::lock::ACQUIRE)?)
    }

    pub fn unlock(&self, index: u8) -> Result<bool, TransportError> {
        Ok(ioctl::lock_ctl(self.fd(), index, abi::lock::RELEASE)?)
    }

    /// Claim the card for this descriptor: `false` if another descriptor -- in
    /// this process or another -- holds it.
    ///
    /// The driver ties a lock to the open file description and releases it only
    /// when that closes (the process exiting included), so the claim lasts as
    /// long as this `Kmd` does, and survives a chip reset. Index
    /// [`SESSION_LOCK`] is the one a compute session takes
    /// (`tt_kernels::session::Session::open_card`); indices 0-15 are by
    /// convention the Ethernet cores' (`ioctl.h:217`).
    pub fn lock_card(&self) -> Result<bool, TransportError> {
        self.lock(SESSION_LOCK)
    }

    /// Read one of the driver's sysfs telemetry attributes, e.g. `tt_heartbeat`.
    ///
    /// The cheap health check: no ioctl, no NoC traffic, world-readable.
    pub fn telemetry(&self, name: &str) -> Result<String, TransportError> {
        let p = format!("/sys/bus/pci/devices/{}/tenstorrent", self.bdf);
        let dir = std::fs::read_dir(&p)?
            .next()
            .ok_or_else(|| std::io::Error::other(format!("{p} is empty")))??;
        Ok(std::fs::read_to_string(dir.path().join(name))?
            .trim()
            .to_string())
    }
}

fn check_bounds(bar: Bar, offset: u64, len: usize) -> tt_device::Result<()> {
    let oob = TransportError::OutOfBounds {
        bar,
        offset,
        len: len as u64,
    };
    match offset.checked_add(len as u64) {
        Some(end) if end <= bar.size() => Ok(()),
        _ => Err(oob),
    }
}

// Each access relies on the trait's contract, which its callers keep: the bytes are the host's only
// while nothing queued on the card reads or writes them.
impl tt_device::HostMemory for host::HostBuffer {
    fn noc_address(&self) -> u64 {
        host::HostBuffer::noc_address(self)
    }
    fn len(&self) -> usize {
        host::HostBuffer::len(self)
    }
    fn read(&self, offset: usize, dst: &mut [u8]) {
        // SAFETY: the trait's contract: no DMA of the card's is under way in the buffer.
        let bytes = unsafe { self.as_slice() };
        dst.copy_from_slice(&bytes[offset..offset + dst.len()]);
    }
    fn write(&mut self, offset: usize, src: &[u8]) {
        // SAFETY: as `read`.
        let bytes = unsafe { self.as_mut_slice() };
        bytes[offset..offset + src.len()].copy_from_slice(src);
    }
    fn with_bytes(&mut self, f: &mut dyn FnMut(&mut [u8])) {
        // SAFETY: as `read`, for as long as `f` runs.
        f(unsafe { self.as_mut_slice() })
    }
}

impl Transport for Kmd {
    /// The driver hands out windows: `tt-smi` and every other process on this card claim theirs
    /// from it, so a window this process did not claim can be another's.
    fn arbitrates_windows(&self) -> bool {
        true
    }

    /// One window from the driver ([`Kmd::allocate_tlb`]), kept until this fd closes: its id is the
    /// window's index into the configuration array.
    fn claim_window(&mut self, kind: tt_device::tlb::WindowKind) -> tt_device::Result<u16> {
        let r = self.allocate_tlb(kind.size())?;
        u16::try_from(r.index).map_err(|_| tt_device::TransportError::OutOfBounds {
            bar: kind.bar(),
            offset: r.index as u64,
            len: kind.size(),
        })
    }

    fn host_memory(&mut self, len: usize) -> tt_device::Result<Box<dyn tt_device::HostMemory>> {
        Ok(Box::new(self.pin_host(len)?))
    }

    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or(TransportError::OutOfBounds {
                bar,
                offset,
                len: dst.len() as u64,
            })?;
        if end > bar.size() {
            return Err(TransportError::OutOfBounds {
                bar,
                offset,
                len: dst.len() as u64,
            });
        }
        self.bar(bar).read(offset as usize, dst);
        Ok(())
    }

    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        let end = offset
            .checked_add(src.len() as u64)
            .ok_or(TransportError::OutOfBounds {
                bar,
                offset,
                len: src.len() as u64,
            })?;
        if end > bar.size() {
            return Err(TransportError::OutOfBounds {
                bar,
                offset,
                len: src.len() as u64,
            });
        }
        self.bar(bar).write(offset as usize, src);
        Ok(())
    }

    fn bar_write_bulk(&mut self, bar: Bar, offset: u64, src: &[u8]) -> tt_device::Result<()> {
        check_bounds(bar, offset, src.len())?;
        self.bulk_bar(bar).write_bulk(offset as usize, src);
        Ok(())
    }

    fn bar_read_bulk(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> tt_device::Result<()> {
        check_bounds(bar, offset, dst.len())?;
        self.bulk_bar(bar).read_bulk(offset as usize, dst);
        Ok(())
    }

    fn config_read32(&mut self, offset: ConfigOffset) -> tt_device::Result<u32> {
        let mut buf = [0u8; 4];
        self.config.read_exact_at(&mut buf, offset as u64)?;
        Ok(u32::from_le_bytes(buf))
    }

    /// Nothing to do: silicon advances time by itself.
    fn tick(&mut self, _n: u32) {}

    fn is_simulated(&self) -> bool {
        false
    }

    fn chip(&self) -> ChipId {
        self.chip
    }
}

#[cfg(test)]
mod lock_tests {
    use super::*;

    /// A single-card lock opens its own card's node only; `all` and no lock open any.
    #[test]
    fn a_single_card_lock_opens_only_its_card() {
        let n = |i: u16| Path::new(DEV_DIR).join(i.to_string());
        assert!(held_card_only(&n(0), Some("0")).is_ok());
        assert!(held_card_only(&n(1), Some("1")).is_ok());
        let e = held_card_only(&n(1), Some("0")).unwrap_err().to_string();
        assert!(
            e.contains("/dev/tenstorrent/1 refused") && e.contains("card 0 only"),
            "{e}"
        );
        assert!(held_card_only(&n(0), Some("1")).is_err());
        assert!(held_card_only(&n(1), Some("all")).is_ok());
        assert!(held_card_only(&n(1), None).is_ok());
    }
}
