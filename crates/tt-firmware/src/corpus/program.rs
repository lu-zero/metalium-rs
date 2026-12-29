//! A staged program's headers and arguments, parsed.

use crate::l1_read32;
use tt_isa::mailbox;
use tt_isa::mailbox::role::Mailbox;

pub(super) fn read_args(mb: Mailbox) -> [u32; 4] {
    // SAFETY: fixed aligned mailbox words (`mailbox::ARG`).
    unsafe {
        [
            l1_read32(mb.arg(0)),
            l1_read32(mb.arg(1)),
            l1_read32(mb.arg(2)),
            l1_read32(mb.arg(3)),
        ]
    }
}

/// Parse optional `PARAMED` and `LOOPED` headers ahead of a role program's code, applying
/// `LoopCount` overrides into `loops` and collecting read-only word patches into `patches`.
/// Returns `(code_addr, code_len, n_loops, n_patches)`.
pub(super) fn parse_program(
    program: u32,
    program_len: u32,
    paramed: bool,
    looped: bool,
    args: &[u32; 4],
    loops: &mut [(u32, u32, u32); mailbox::loops::MAX],
    patches: &mut [(u32, u32); mailbox::params::MAX],
) -> Result<(u64, u32, usize, usize), ()> {
    let (mut at, mut rem) = (program, program_len);
    let (p_at, p_count) = if paramed {
        if rem == 0 {
            return Err(());
        }
        // SAFETY: first word of checked program.
        let count = unsafe { l1_read32(at as u64) };
        if count == 0 || count as usize > mailbox::params::MAX || count + 1 > rem {
            return Err(());
        }
        let header_at = at + 4;
        at += 4 * (1 + count);
        rem -= 1 + count;
        (header_at, count as usize)
    } else {
        (0, 0)
    };
    let (code, code_len, n) = if looped {
        if rem == 0 {
            return Err(());
        }
        // SAFETY: first word of checked loops header.
        let n = unsafe { l1_read32(at as u64) };
        if n as usize > mailbox::loops::MAX || n + 1 > rem {
            return Err(());
        }
        (at + 4 * (1 + n), rem - 1 - n, n as usize)
    } else {
        (at, rem, 0)
    };
    for (k, l) in loops.iter_mut().enumerate().take(n) {
        // SAFETY: inside the loops header checked above.
        *l = mailbox::loops::decode(unsafe { l1_read32((at + 4 * (1 + k as u32)) as u64) });
        if l.0 + l.1 > code_len {
            return Err(());
        }
    }
    let active_loops = &loops[..n];
    for (a, &x) in active_loops.iter().enumerate() {
        let mut depth = 0u32;
        let xe = x.0 + x.1;
        for (b, &y) in active_loops.iter().enumerate() {
            if a == b {
                continue;
            }
            let ye = y.0 + y.1;
            let disjoint = xe <= y.0 || ye <= x.0;
            let inside = y.0 <= x.0 && xe <= ye && (x.0, x.1) != (y.0, y.1);
            let around = x.0 <= y.0 && ye <= xe && (x.0, x.1) != (y.0, y.1);
            if !(disjoint || inside || around) {
                return Err(());
            }
            if inside {
                depth += 1;
            }
        }
        if depth > 1 {
            return Err(());
        }
    }
    let mut np = 0usize;
    for k in 0..p_count {
        // SAFETY: inside the params header checked above.
        let raw = unsafe { l1_read32((p_at + 4 * k as u32) as u64) };
        let (kind, arg_idx, shift16, target) = mailbox::params::decode(raw).ok_or(())?;
        let val = args[arg_idx as usize];
        match kind {
            mailbox::params::Kind::LoopCount => {
                if !looped
                    || target as usize >= n
                    || val == 0
                    || val > mailbox::params::LOOP_COUNT_MAX
                {
                    return Err(());
                }
                loops[target as usize].2 = val;
            }
            mailbox::params::Kind::ReplaceWord => {
                if target >= code_len {
                    return Err(());
                }
                patches[np] = (target, val);
                np += 1;
            }
            mailbox::params::Kind::ReplaceLo16 => {
                if target >= code_len {
                    return Err(());
                }
                // SAFETY: `target < code_len`.
                let old = unsafe { l1_read32((code + 4 * target) as u64) };
                let half = if shift16 { val >> 16 } else { val & 0xffff };
                patches[np] = (target, (old & !0xffff) | half);
                np += 1;
            }
        }
    }
    Ok((code as u64, code_len, n, np))
}
