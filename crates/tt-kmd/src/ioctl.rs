//! Typed wrappers over the tt-kmd ioctls.
//!
//! Each returns `io::Error` rather than a bespoke type: every failure here is a
//! syscall failure, and `TransportError::Io` already exists to carry one.

use std::os::fd::{AsRawFd, BorrowedFd};

use crate::abi;

/// `ioctl`'s request argument, as the libc declares it: `c_ulong` in glibc,
/// `c_int` in musl (which the static `tt-mnist` build uses). Every request
/// here is `_IO(0xFA, n)`, which fits either.
#[cfg(target_env = "musl")]
type Request = libc::c_int;
#[cfg(not(target_env = "musl"))]
type Request = libc::c_ulong;

/// Issue an ioctl whose argument is a single `#[repr(C)]` struct.
fn call<T>(fd: BorrowedFd<'_>, request: u64, arg: &mut T) -> std::io::Result<()> {
    // SAFETY: `arg` is a live, correctly-sized, correctly-aligned instance of the
    // struct this request number expects — which is what
    // `crates/tt-kmd/tests/abi_layout.rs` checks against the real header.
    let rc = unsafe { libc::ioctl(fd.as_raw_fd(), request as Request, arg as *mut T) };
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

pub fn get_device_info(fd: BorrowedFd<'_>) -> std::io::Result<abi::GetDeviceInfo> {
    let mut arg = abi::GetDeviceInfo {
        in_output_size_bytes: (std::mem::size_of::<abi::GetDeviceInfo>()
            - std::mem::size_of::<u32>()) as u32,
        ..Default::default()
    };
    call(fd, abi::GET_DEVICE_INFO, &mut arg)?;
    Ok(arg)
}

pub fn get_driver_info(fd: BorrowedFd<'_>) -> std::io::Result<abi::GetDriverInfo> {
    let mut arg = abi::GetDriverInfo {
        in_output_size_bytes: (std::mem::size_of::<abi::GetDriverInfo>()
            - std::mem::size_of::<u32>()) as u32,
        ..Default::default()
    };
    call(fd, abi::GET_DRIVER_INFO, &mut arg)?;
    Ok(arg)
}

/// `PIN_PAGES` — pin `size` bytes at `va` (page-aligned) for the card,
/// with `flags` (`abi::pin`). Returns the IOVA and, with `NOC_DMA`, the NoC
/// address the card reaches them at.
pub fn pin_pages(
    fd: BorrowedFd<'_>,
    va: u64,
    size: u64,
    flags: u32,
) -> std::io::Result<(u64, u64)> {
    let mut arg = abi::PinPages {
        in_output_size_bytes: 16,
        in_flags: flags,
        in_virtual_address: va,
        in_size: size,
        ..Default::default()
    };
    call(fd, abi::PIN_PAGES, &mut arg)?;
    Ok((arg.out_physical_address, arg.out_noc_address))
}

/// `UNPIN_PAGES` — the whole of an earlier pin, by its original address.
pub fn unpin_pages(fd: BorrowedFd<'_>, va: u64, size: u64) -> std::io::Result<()> {
    let mut arg = abi::UnpinPages {
        in_virtual_address: va,
        in_size: size,
        ..Default::default()
    };
    call(fd, abi::UNPIN_PAGES, &mut arg)
}

/// Words of 8 bytes in `QUERY_MAPPINGS`' argument: its count, then each entry.
const QUERY_HEAD: usize = std::mem::size_of::<abi::QueryMappingsIn>() / 8;
const QUERY_ENTRY: usize = std::mem::size_of::<abi::Mapping>() / 8;
const _: () = {
    // What makes a `[u64]` hold them: whole words, no stricter alignment.
    assert!(std::mem::size_of::<abi::QueryMappingsIn>() == QUERY_HEAD * 8);
    assert!(std::mem::size_of::<abi::Mapping>() == QUERY_ENTRY * 8);
    assert!(std::mem::align_of::<abi::QueryMappingsIn>() <= std::mem::align_of::<u64>());
    assert!(std::mem::align_of::<abi::Mapping>() <= std::mem::align_of::<u64>());
};

/// `QUERY_MAPPINGS` — the BAR apertures and the mmap keys that reach them.
///
/// The argument is a flexible-array struct: a count, then that many entries
/// written back by the driver (`memory.c:376-379`). Built as one buffer of
/// `u64`s, which has the structs' alignment, because Rust has no flexible array
/// member.
pub fn query_mappings(fd: BorrowedFd<'_>, count: u32) -> std::io::Result<Vec<abi::Mapping>> {
    let mut buf = vec![0u64; QUERY_HEAD + QUERY_ENTRY * count as usize];
    let head = abi::QueryMappingsIn {
        output_mapping_count: count,
        ..Default::default()
    };
    // SAFETY: the buffer starts with `QUERY_HEAD` words, as large and as aligned as `head`
    // (asserted above).
    unsafe { buf.as_mut_ptr().cast::<abi::QueryMappingsIn>().write(head) };

    // SAFETY: the driver writes `count` entries after the head, which is what the buffer holds.
    // The layout of the region it writes is checked in `tests/abi_layout.rs`.
    let rc = unsafe {
        libc::ioctl(
            fd.as_raw_fd(),
            abi::QUERY_MAPPINGS as Request,
            buf.as_mut_ptr(),
        )
    };
    if rc < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(reported(&buf))
}

/// The entries of a `QUERY_MAPPINGS` argument the driver has filled in; it
/// clears those it does not use.
fn reported(buf: &[u64]) -> Vec<abi::Mapping> {
    buf[QUERY_HEAD..]
        .chunks_exact(QUERY_ENTRY)
        // SAFETY: a chunk is as large and as aligned as an entry (asserted above), and an entry is
        // integers alone, for which any bytes are a value.
        .map(|entry| unsafe { entry.as_ptr().cast::<abi::Mapping>().read() })
        .filter(|m| m.mapping_id != 0)
        .collect()
}

/// Reserve a TLB window of `size` bytes, returning its index and mmap keys.
///
/// The index is the same number that indexes the 96-bit configuration array in
/// BAR0, which is what lets `tt_device::tlb` keep configuring windows itself
/// while the driver still arbitrates who owns which one.
pub fn allocate_tlb(fd: BorrowedFd<'_>, size: u64) -> std::io::Result<abi::AllocateTlb> {
    let mut arg = abi::AllocateTlb {
        in_size: size,
        ..Default::default()
    };
    call(fd, abi::ALLOCATE_TLB, &mut arg)?;
    Ok(arg)
}

pub fn free_tlb(fd: BorrowedFd<'_>, id: u32) -> std::io::Result<()> {
    let mut arg = abi::FreeTlb { in_id: id };
    call(fd, abi::FREE_TLB, &mut arg)
}

/// Program a window through the driver.
///
/// Not the path the runtime takes — `tt_device::tlb::write_config` writes the
/// configuration words directly, so that the encoder the simulator gates cover is
/// also the encoder silicon runs. This exists so the two can be compared, which
/// is the only way that encoder gets silicon evidence.
#[allow(clippy::too_many_arguments)]
pub fn configure_tlb(
    fd: BorrowedFd<'_>,
    id: u32,
    addr: u64,
    x_end: u16,
    y_end: u16,
    noc: u8,
    ordering: u8,
) -> std::io::Result<()> {
    let mut arg = abi::ConfigureTlb {
        in_id: id,
        in_config: abi::NocTlbConfig {
            addr,
            x_end,
            y_end,
            noc,
            ordering,
            ..Default::default()
        },
        ..Default::default()
    };
    call(fd, abi::CONFIGURE_TLB, &mut arg)
}

/// Register a NoC write for the driver to perform when this fd is closed.
///
/// The only cleanup that survives a segfault or the OOM killer, because it does
/// not depend on this process running any more code.
pub fn set_noc_cleanup(
    fd: BorrowedFd<'_>,
    enabled: bool,
    x: u8,
    y: u8,
    noc: u8,
    addr: u64,
    data: u32,
) -> std::io::Result<()> {
    let mut arg = abi::SetNocCleanup {
        argsz: std::mem::size_of::<abi::SetNocCleanup>() as u32,
        enabled: enabled as u8,
        x,
        y,
        noc,
        addr,
        data: data as u64,
        ..Default::default()
    };
    call(fd, abi::SET_NOC_CLEANUP, &mut arg)
}

/// Take or release one of the driver's 64 arbitrated locks.
///
/// Returns whether the operation succeeded — `ACQUIRE` reports 0 when another
/// process holds it rather than failing.
pub fn lock_ctl(fd: BorrowedFd<'_>, index: u8, flags: u32) -> std::io::Result<bool> {
    // `output_size_bytes` is the size of the `out` half alone: the driver clears
    // that many bytes from `out` on (`clear_user(&arg->out, ..)`), so the whole
    // struct's size would write past the argument, onto the caller's stack.
    let mut arg = abi::LockCtl {
        in_output_size_bytes: (std::mem::size_of::<abi::LockCtl>()
            - std::mem::offset_of!(abi::LockCtl, out_value)) as u32,
        in_flags: flags,
        in_index: index,
        ..Default::default()
    };
    call(fd, abi::LOCK_CTL, &mut arg)?;
    Ok(arg.out_value == 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries are found where the C layout puts them, and cleared ones dropped.
    #[test]
    fn mappings_are_read_from_where_the_driver_writes_them() {
        let words = |id: u32, base: u64, size: u64| [u64::from(id), base, size];
        let mut buf = vec![3u64];
        buf.extend(words(1, 0x10_0000_0000, 1 << 29));
        buf.extend(words(0, 0, 0));
        buf.extend(words(6, 0x60_0000_0000, 1 << 35));
        let got = reported(&buf);
        let got: Vec<_> = got
            .iter()
            .map(|m| (m.mapping_id, m.mapping_base, m.mapping_size))
            .collect();
        assert_eq!(
            got,
            [(1, 0x10_0000_0000, 1 << 29), (6, 0x60_0000_0000, 1 << 35)]
        );
        assert!(reported(&[0]).is_empty(), "a query of no entries");
    }

    #[test]
    fn a_file_that_is_not_the_driver_refuses_the_query() {
        let null = std::fs::File::open("/dev/null").unwrap();
        assert!(query_mappings(std::os::fd::AsFd::as_fd(&null), 6).is_err());
    }
}
