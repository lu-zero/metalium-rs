//! Windowing, the aperture refusals and the power policy, against a transport that decodes TLB
//! configuration as the chip does.

use super::*;
use crate::tlb::{WindowKind, NUM_2MIB_WINDOWS};
use crate::{Bar, ConfigOffset};
use tt_isa::noc::Noc0;

/// A transport that models just enough of the chip to test windowing: it
/// decodes TLB configuration writes and routes data accesses to a per-tile
/// sparse memory, exactly as the hardware's address translation would.
///
/// Without the decode step two windows onto the same tile address would appear
/// to be different memory, and a round-trip through two windows -- the whole
/// point of the step 2 gate -- could not be expressed here at all. The
/// authoritative version of that gate runs against ttsim; this one keeps the
/// chunking and shadowing logic testable without a simulator.
#[derive(Default)]
pub(super) struct FakeTransport {
    writes: Vec<(Bar, u64, usize)>,
    reads: Vec<(Bar, u64, usize)>,
    /// Every data (non-config) access in order: `(is_write, tile address,
    /// len)`. The order is what a fence is about.
    pub(super) log: Vec<(bool, u64, usize)>,
    /// Fail every data (non-config) write, for "no read-back after a failure".
    pub(super) fail_data_writes: bool,
    /// Raw configuration words, indexed by window.
    tlb_cfg: BTreeMap<u16, [u32; 3]>,
    /// Tile memory, keyed by (packed coordinate, device address).
    pub(super) mem: BTreeMap<(u16, u64), u8>,
    /// A driver arbitrating windows ([`Transport::arbitrates_windows`]): the indices it has
    /// handed out, to this process or another. `None`: nothing arbitrates.
    pub(super) arbiter: Option<std::collections::BTreeSet<u16>>,
    /// Windows this process claimed, in order.
    pub(super) claims: Vec<u16>,
}

impl FakeTransport {
    /// Reverse of `TlbConfig::encode` for a 2 MiB window: recover the tile and
    /// device address a BAR0 offset resolves to.
    fn translate(&self, offset: u64) -> Option<(u16, u64)> {
        let index = (offset / WindowKind::TwoMib.size()) as u16;
        let offset_in_window = offset % WindowKind::TwoMib.size();
        let w = self.tlb_cfg.get(&index)?;
        let local_offset = (w[0] as u64) | (((w[1] & 0x7FF) as u64) << 32);
        let x = ((w[1] >> 11) & 0x3F) as u16;
        let y = ((w[1] >> 17) & 0x3F) as u16;
        Some((x | (y << 6), (local_offset << 21) | offset_in_window))
    }

    fn is_config(bar: Bar, offset: u64) -> bool {
        bar == Bar::Bar0 && offset >= tlb::CONFIG_BASE
    }
}

impl Transport for FakeTransport {
    fn arbitrates_windows(&self) -> bool {
        self.arbiter.is_some()
    }

    fn claim_window(&mut self, kind: WindowKind) -> Result<u16> {
        let taken = self.arbiter.as_mut().expect("claimed without an arbiter");
        let index = (0..NUM_WINDOWS)
            .find(|&i| {
                tlb::window_kind(i) == Some(kind)
                    && i != KERNEL_RESERVED_WINDOW
                    && !taken.contains(&i)
            })
            .ok_or(TransportError::OutOfBounds {
                bar: kind.bar(),
                offset: 0,
                len: 0,
            })?;
        taken.insert(index);
        self.claims.push(index);
        Ok(index)
    }

    fn bar_read(&mut self, bar: Bar, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.reads.push((bar, offset, dst.len()));
        assert!(
            !Self::is_config(bar, offset),
            "TLB config registers are write-only"
        );
        let (tile, addr) = self.translate(offset).expect("window is configured");
        self.log.push((false, addr, dst.len()));
        for (i, b) in dst.iter_mut().enumerate() {
            *b = self.mem.get(&(tile, addr + i as u64)).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn bar_write(&mut self, bar: Bar, offset: u64, src: &[u8]) -> Result<()> {
        self.writes.push((bar, offset, src.len()));
        if Self::is_config(bar, offset) {
            let reg = (offset - tlb::CONFIG_BASE) / 4;
            let (index, word) = ((reg / 3) as u16, (reg % 3) as usize);
            assert_eq!(src.len(), 4, "config registers take dwords");
            self.tlb_cfg.entry(index).or_default()[word] =
                u32::from_le_bytes(src.try_into().unwrap());
            return Ok(());
        }
        if self.fail_data_writes {
            return Err(TransportError::Io(std::io::Error::other("injected")));
        }
        let (tile, addr) = self.translate(offset).expect("window is configured");
        self.log.push((true, addr, src.len()));
        for (i, b) in src.iter().enumerate() {
            self.mem.insert((tile, addr + i as u64), *b);
        }
        Ok(())
    }

    fn config_read32(&mut self, offset: ConfigOffset) -> Result<u32> {
        Ok(match offset {
            ConfigOffset::VendorDevice => 0xB140_1E52,
            _ => 0,
        })
    }

    fn tick(&mut self, _n: u32) {}

    fn is_simulated(&self) -> bool {
        true
    }
}

pub(super) fn device() -> Device<FakeTransport> {
    Device::open(FakeTransport::default()).unwrap()
}

pub(super) fn c(x: u8, y: u8) -> NocCoord<Noc0> {
    NocCoord::new(x, y).unwrap()
}

/// Data writes only; the three dwords of TLB configuration are filtered out.
fn data_writes(d: &Device<FakeTransport>) -> Vec<(Bar, u64, usize)> {
    d.transport
        .writes
        .iter()
        .copied()
        .filter(|(bar, off, _)| !(*bar == Bar::Bar0 && *off >= tlb::CONFIG_BASE))
        .collect()
}

fn config_write_count(d: &Device<FakeTransport>) -> usize {
    d.transport
        .writes
        .iter()
        .filter(|(bar, off, _)| *bar == Bar::Bar0 && *off >= tlb::CONFIG_BASE)
        .count()
}

#[test]
fn the_bulk_path_refuses_anything_but_tensix_l1() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let before = d.traffic();
    // The ARC tile, a DRAM column, a Tensix register, and L1's last byte + 1.
    assert!(d.l1_write(&w, c(8, 0), 0x1000, &[0; 4]).is_err());
    assert!(d.l1_write(&w, c(0, 5), 0x1000, &[0; 4]).is_err());
    assert!(d.l1_write(&w, c(3, 4), 0xFFB1_21B0, &[0; 4]).is_err());
    assert!(d
        .l1_read(&w, c(3, 4), tensix::L1_SIZE - 2, &mut [0; 4])
        .is_err());
    assert_eq!(d.traffic(), before, "nothing may be sent");
    d.l1_write(&w, c(3, 4), tensix::L1_SIZE - 4, &[1, 2, 3, 4])
        .unwrap();
    let mut back = [0u8; 4];
    d.l1_read(&w, c(3, 4), tensix::L1_SIZE - 4, &mut back)
        .unwrap();
    assert_eq!(back, [1, 2, 3, 4]);
}

#[test]
fn traffic_counts_every_bar_access() {
    let mut d = device();
    assert_eq!(d.traffic(), Traffic::default());
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();

    // Across a window boundary: two data writes, two retargets.
    let size = WindowKind::TwoMib.size();
    d.write(&w, c(1, 2), size - 8, &[0xAA; 16]).unwrap();
    let t = d.traffic();
    assert_eq!(t.retargets, 2);
    assert_eq!(t.bytes_written, 16 + 2 * 12);
    assert_eq!(t.write_calls as usize, d.transport.writes.len());
    assert_eq!(
        t.bytes_written,
        d.transport.writes.iter().map(|w| w.2 as u64).sum::<u64>()
    );

    // A read in the window it is already pointed at: no retarget.
    let mut out = [0u8; 8];
    d.read(&w, c(1, 2), size, &mut out).unwrap();
    let delta = d.traffic() - t;
    assert_eq!(
        delta,
        Traffic {
            bytes_read: 8,
            read_calls: 1,
            ..Traffic::default()
        }
    );
}

#[test]
fn kernel_window_is_never_allocated() {
    let mut d = device();
    // Drain every 2 MiB window, holding them: a dropped window goes back.
    let held: Vec<Window> = (0..USABLE_2MIB_WINDOWS)
        .map(|_| d.alloc_window(WindowKind::TwoMib).unwrap())
        .collect();
    let seen: Vec<u16> = held.iter().map(Window::index).collect();
    assert!(!seen.contains(&KERNEL_RESERVED_WINDOW));
    assert_eq!(seen.len(), 201);
    // And the pool is now empty for that geometry, but not for the other.
    assert!(d.alloc_window(WindowKind::TwoMib).is_err());
    assert!(d.alloc_window(WindowKind::FourGib).is_ok());
}

#[test]
fn under_a_driver_only_claimed_windows_are_used_and_each_is_claimed_once() {
    // Another process (`tt-smi`) already holds windows 0 and 1 from the driver.
    let mut d = Device::open(FakeTransport {
        arbiter: Some([0, 1].into()),
        ..Default::default()
    })
    .unwrap();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    assert_eq!(
        w.index(),
        2,
        "a window the driver gave another process is never used"
    );
    let second = d.alloc_window(WindowKind::TwoMib).unwrap();
    assert_eq!(second.index(), 3);
    let big = d.alloc_window(WindowKind::FourGib).unwrap();
    assert!(big.index() >= NUM_2MIB_WINDOWS);
    // A freed window stays this process's: the next allocation reuses it without a claim.
    let index = w.index();
    d.free_window(w);
    let again = d.alloc_window(WindowKind::TwoMib).unwrap();
    assert_eq!(again.index(), index);
    assert_eq!(d.transport().claims, vec![2, 3, big.index()]);
}

#[test]
fn without_a_driver_windows_come_from_the_whole_array() {
    // The negative control: nothing arbitrates, so the lowest index is taken whoever else
    // might hold it -- the collision silicon had before windows were claimed.
    let mut d = device();
    assert_eq!(d.alloc_window(WindowKind::TwoMib).unwrap().index(), 0);
    assert!(d.transport().claims.is_empty());
}

#[test]
fn freed_windows_are_reused_and_lose_their_shadow() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    d.write(&w, c(1, 2), 0, &[0xAA; 4]).unwrap();
    let before = config_write_count(&d);
    assert!(before > 0);

    let index = w.index();
    d.free_window(w);
    let w2 = d.alloc_window(WindowKind::TwoMib).unwrap();
    assert_eq!(
        w2.index(),
        index,
        "lowest free window should come back first"
    );

    // The new holder must not inherit the old shadow, or it would skip the
    // reconfiguration it needs.
    d.write(&w2, c(1, 2), 0, &[0xAA; 4]).unwrap();
    assert!(
        config_write_count(&d) > before,
        "reconfiguration must be repeated"
    );
}

#[test]
fn a_dropped_window_returns_to_the_pool() {
    let mut d = device();
    // Several passes over the whole pool, dropping each window rather than
    // freeing it. Before `Window` had a `Drop`, the second pass failed.
    for _ in 0..3 {
        let held: Vec<Window> = (0..USABLE_2MIB_WINDOWS)
            .map(|_| d.alloc_window(WindowKind::TwoMib).unwrap())
            .collect();
        assert!(d.alloc_window(WindowKind::TwoMib).is_err());
        drop(held);
    }
    // And a dropped window loses its shadow, as a freed one does.
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    d.write(&w, c(1, 2), 0, &[1; 4]).unwrap();
    let before = config_write_count(&d);
    drop(w);
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    d.write(&w, c(1, 2), 0, &[1; 4]).unwrap();
    assert!(
        config_write_count(&d) > before,
        "reconfiguration must repeat"
    );
}

#[test]
fn a_window_from_another_device_is_refused() {
    let mut a = device();
    let mut b = device();
    let wa = a.alloc_window(WindowKind::TwoMib).unwrap();
    let wb = b.alloc_window(WindowKind::TwoMib).unwrap();
    // Same index, different chips' pools.
    assert_eq!(wa.index(), wb.index());
    assert_ne!(wa, wb);
    let before = b.transport.writes.len();
    let e = b.write32(&wa, c(1, 2), 0x100, 1).unwrap_err();
    assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
    let e = b.read32(&wa, c(1, 2), 0x100).unwrap_err();
    assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
    assert_eq!(b.transport.writes.len(), before, "nothing may be sent");
    b.write32(&wb, c(1, 2), 0x100, 1).unwrap();
}

#[test]
fn transfers_split_at_window_boundaries() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let size = WindowKind::TwoMib.size();

    // Start four bytes before a window boundary, run eight bytes past it.
    d.write(&w, c(1, 2), size - 4, &[0x5A; 8]).unwrap();
    let writes = data_writes(&d);
    assert_eq!(
        writes.len(),
        2,
        "should have split into two accesses: {writes:?}"
    );
    assert_eq!(writes[0].2, 4, "first piece runs to the window boundary");
    assert_eq!(writes[1].2, 4, "second piece starts the next window");
    // The second piece lands at the start of the window aperture, because the
    // window was retargeted rather than the offset being advanced.
    assert_eq!(writes[1].1, tlb::window_bar_offset(w.index()).unwrap());
}

#[test]
fn a_transfer_spanning_many_windows_is_fully_chunked() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let size = WindowKind::TwoMib.size() as usize;
    let data = vec![7u8; size * 2 + 16];
    d.write(&w, c(3, 4), (size - 8) as u64, &data).unwrap();

    let writes = data_writes(&d);
    assert_eq!(writes.iter().map(|w| w.2).sum::<usize>(), data.len());
    assert_eq!(writes.len(), 4, "8 + 2MiB + 2MiB + 8 = four accesses");
    assert!(writes.iter().all(|(_, _, len)| *len <= size));
}

#[test]
fn aligned_transfers_are_not_split() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    d.write(&w, c(1, 1), 0x1000, &[0u8; 4096]).unwrap();
    assert_eq!(data_writes(&d).len(), 1);
}

#[test]
fn repeated_access_to_one_window_reconfigures_once() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    d.write32(&w, c(1, 2), 0x100, 1).unwrap();
    let after_first = config_write_count(&d);
    assert_eq!(after_first, 3, "three dwords of configuration");

    // Same tile, same window -- no reconfiguration.
    d.write32(&w, c(1, 2), 0x200, 2).unwrap();
    assert_eq!(config_write_count(&d), after_first);

    // Different tile -- reconfiguration.
    d.write32(&w, c(5, 6), 0x200, 3).unwrap();
    assert_eq!(config_write_count(&d), after_first + 3);
}

#[test]
fn round_trip_through_two_different_windows() {
    let mut d = device();
    let a = d.alloc_window(WindowKind::TwoMib).unwrap();
    let b = d.alloc_window(WindowKind::TwoMib).unwrap();
    assert_ne!(a.index(), b.index());

    let payload: Vec<u8> = (0..255u8).collect();
    d.write(&a, c(2, 3), 0x4000, &payload).unwrap();
    let mut back = vec![0u8; payload.len()];
    d.read(&b, c(2, 3), 0x4000, &mut back).unwrap();
    assert_eq!(
        back, payload,
        "a second window must see the first window's writes"
    );
}

#[test]
fn probe_reports_absent_tiles_as_none() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    // The fake serves zeroes, which stands in for "nothing there".
    assert_eq!(d.probe_tile(&w, c(9, 9)).unwrap(), None);
}

// -- The local-data-RAM aperture ------------------------------------------

fn gate_tile() -> NocCoord<Noc0> {
    NocCoord::new(3, 4).unwrap()
}

#[test]
fn plain_accesses_to_the_local_ram_aperture_are_refused() {
    let mut dev = device();
    let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
    let t = gate_tile();
    for core in Core::ALL {
        let at = core.local_data_ram_noc_address();
        let e = dev.write32(&w, t, at, 1).unwrap_err();
        assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
        let e = dev.read32(&w, t, at).unwrap_err();
        assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
    }
    // A transfer that merely overlaps the aperture's first byte is caught too.
    let e = dev
        .write(&w, t, tensix::LOCAL_DATA_RAM_NOC_BASE - 2, &[0; 4])
        .unwrap_err();
    assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
    // And its neighbours are not: the debug registers and the NoC 0 NIU.
    dev.write32(&w, t, tensix::LOCAL_DATA_RAM_NOC_BASE - 4, 0)
        .unwrap();
    dev.read32(&w, t, tensix::LOCAL_DATA_RAM_NOC_END).unwrap();
    assert!(dev.transport.writes.iter().all(|&(_, off, _)| {
        // Nothing that reached the transport landed in the aperture.
        dev.transport
            .translate(off)
            .is_none_or(|(_, a)| !touches_local_ram_aperture(a, 1))
    }));
}

#[test]
fn local_ram_is_refused_while_its_core_is_held_in_reset() {
    let mut dev = device();
    let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
    let t = gate_tile();
    dev.set_core_reset(&w, t, Core::T1, true).unwrap();
    let before = dev.transport.writes.len();
    let e = dev
        .local_ram_write(&w, t, Core::T1, 0, &[1, 2, 3, 4])
        .unwrap_err();
    assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
    assert_eq!(dev.transport.writes.len(), before, "nothing may be sent");
    let mut buf = [0u8; 4];
    let e = dev
        .local_ram_read(&w, t, Core::T1, 0, &mut buf)
        .unwrap_err();
    assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
}

#[test]
fn local_ram_round_trips_once_its_core_is_running() {
    let mut dev = device();
    let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
    let t = gate_tile();
    dev.set_core_reset(&w, t, Core::T1, true).unwrap();
    dev.park_core(&w, t, Core::T1, 0x4_0000).unwrap();
    assert!(!dev.is_core_in_reset(&w, t, Core::T1).unwrap());
    dev.local_ram_write(&w, t, Core::T1, 16, &[9, 8, 7, 6])
        .unwrap();
    let mut back = [0u8; 4];
    dev.local_ram_read(&w, t, Core::T1, 16, &mut back).unwrap();
    assert_eq!(back, [9, 8, 7, 6]);
    // Where it landed: T1's slow-path window.
    let at = Core::T1.local_data_ram_noc_address() + 16;
    assert_eq!(dev.transport.mem.get(&(t.packed(), at)), Some(&9));
}

#[test]
fn local_ram_refuses_the_upper_half_of_a_t_core_window() {
    let mut dev = device();
    let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
    let t = gate_tile();
    let size = u64::from(Core::T0.local_data_ram_size());
    let e = dev
        .local_ram_write(&w, t, Core::T0, size - 4, &[0; 8])
        .unwrap_err();
    assert!(matches!(e, TransportError::Hazard { .. }), "{e}");
    // B's RAM is 8 KiB, so the same offset is fine there.
    dev.local_ram_write(&w, t, Core::B, size - 4, &[0; 8])
        .unwrap();
}

// -- Power policy ----------------------------------------------------------

/// A simulated transport never sends power messages, under either policy;
/// and the policy is what `open` defaults to.
#[test]
fn power_policy_is_busy_by_default_and_inert_on_the_simulator() {
    assert_eq!(PowerPolicy::default(), PowerPolicy::Busy);
    let dev = device();
    assert!(!dev.busy, "no ARC to message on a simulated transport");
    let manual = Device::open_with_power(FakeTransport::default(), PowerPolicy::Manual).unwrap();
    assert!(!manual.busy);
}
