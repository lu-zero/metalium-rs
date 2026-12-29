//! A list entry decoded and checked, on the host and on the mover alike.

use super::*;

/// A decoded list entry: a move ([`Descriptor`], possibly a transposed tile
/// read), or element-wise compute on tiles in L1.
/// What the mover does to a tile it reads before anything else sees it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Transform {
    /// Nothing: the bytes land where the descriptor says.
    None,
    /// [`op::READ_TRANSPOSED`].
    Transpose,
    /// [`op::READ_BROADCAST_COL`].
    BroadcastCol0,
}

/// [`op::INDEX_PICK`]'s last word: a datum of `bytes` (2 or 4), `columns` index columns and
/// `tiles` source tiles (each 1..=32).
pub const fn index_pick_flags(bytes: u32, columns: u32, tiles: u32) -> u32 {
    bytes | columns << 8 | tiles << 16
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Entry {
    /// [`op::SKIP_IF`]: the word at `at` read against `bound`.
    SkipIf { at: u32, bound: u32 },
    IndexPick {
        indices: u32,
        source: u32,
        output: u32,
        bound: u32,
        first: u32,
        rows: u32,
        bytes: u32,
        /// Index columns, each picking into the output's same column (1..=32).
        columns: u32,
        /// The source's consecutive tiles (1..=32).
        tiles: u32,
    },
    CopyWords {
        src: u32,
        dst: u32,
        count: u32,
        src_stride: u32,
        dst_stride: u32,
        /// Times the `count` copies run (1 for a plain copy), each from `src_rep` and
        /// `dst_rep` bytes past the one before.
        reps: u32,
        src_rep: u32,
        dst_rep: u32,
        halfwords: bool,
    },
    Released {
        target: u16,
        which: crate::dataflow::Release,
    },
    Buffer {
        stream: crate::dataflow::Stream,
        action: crate::dataflow::Action,
        capacity: u16,
    },
    PairCall {
        reader: [u32; 3],
        writer: [u32; 3],
        capacity: u16,
    },
    Move {
        descriptor: Descriptor,
        transform: Transform,
    },
    /// [`op::WRITE_L1_MCAST`]: [`Entry::L1Write`] to every tile of `start..=end`.
    L1Multicast {
        start: (u8, u8),
        end: (u8, u8),
        to: u32,
        from: u32,
        len: u32,
        /// Its acknowledgements left to the next entry ([`MCAST_RUN_ACKS`]).
        run: bool,
    },
    /// [`op::WRITE_L1`]: `len` bytes of this tile's L1 at `from` to `to` in the L1 of `(x, y)`.
    L1Write {
        x: u8,
        y: u8,
        to: u32,
        from: u32,
        len: u32,
    },
    /// [`op::CREDIT`]: add `value` to the word at `addr` in the L1 of `(x, y)`.
    Credit { x: u8, y: u8, addr: u32, value: u32 },
    /// [`op::WAIT_CREDIT`]: wait until the word at `addr` in this tile's L1 reaches `target`.
    WaitCredit { addr: u32, target: u32 },
    /// [`op::READ_L1`]: `len` bytes at `from` in the L1 of `(x, y)` to `to` in this tile's.
    L1Read {
        x: u8,
        y: u8,
        from: u32,
        to: u32,
        len: u32,
    },
    /// [`op::FILL`].
    Fill {
        value: u32,
        /// The valid region ([`fill::param`]).
        param: u32,
        dst: u32,
        halfwords: bool,
    },
    /// [`op::KERNEL`]: point each role at its program, if named, post
    /// `generation`, and wait for it.
    Kernel {
        generation: u32,
        /// Per role, `(address, words)` of a resident program, or `(0, 0)`.
        programs: [(u32, u32); 3],
    },
    /// [`op::WAIT`]; `prefetch`, whether it also drains [`TXN_PREFETCH`].
    Wait { prefetch: bool },
    /// [`op::BARRIER`]: `arrive` false is its wait-only form; `release`, word 6.
    Barrier {
        target: u32,
        x: u8,
        y: u8,
        arrive: bool,
        release: bool,
    },
    /// [`op::CALL`]: run `count` entries from GDDR.
    Call {
        channel: u32,
        offset: u32,
        count: u32,
        generation_base: u32,
        barrier_base: u32,
    },
    /// [`op::POKE`]: one role-mailbox word.
    Poke { address: u32, value: u32 },
    /// Device-generated domain flags, checked by the writer before scatter.
    CheckFlags { slot: u32, rows: u32, cols: u32 },
    /// [`op::COMPACT`].
    Compact(crate::compact::Compact),
    /// [`op::LAUNCH`]: [`Entry::Kernel`] without the wait.
    Launch {
        generation: u32,
        programs: [(u32, u32); 3],
    },
    /// [`op::KERNEL_WAIT`]: the wait.
    KernelWait { generation: u32 },
    /// [`op::HOST_READ`] and [`op::HOST_WRITE`]. The address in two words, not
    /// a `u64`: a `u64` would raise every `Entry`'s alignment to 8.
    Host {
        write: bool,
        host_lo: u32,
        host_hi: u32,
        l1: u32,
        len: u32,
    },
    /// [`op::TILIZE`] (`tilize`) and [`op::UNTILIZE`]: `block` is the
    /// row-major side, `slot` the tile's datums.
    Tilize {
        tilize: bool,
        block: u32,
        stride: u32,
        slot: u32,
        valid: u32,
    },
}

impl Entry {
    /// [`Entry::decode`] of an [`op::READ_L1`] or [`op::WRITE_L1`] (`w[0]` is one of them): what the
    /// mover's own `READ_L1` path runs before its request, so the two refuse alike.
    #[inline(always)]
    pub fn decode_l1(w: [u32; 8]) -> Result<Self, u32> {
        // The same five words: the remote address third, the local fourth.
        let (x, y, to, from, len) = (w[1], w[2], w[3], w[4], w[5]);
        if len == 0 || len > crate::noc::niu::MAX_REQUEST_BYTES || w[6] != 0 || w[7] != 0 {
            return Err(error::LENGTH);
        }
        if w[0] == op::WRITE_L1
            && x <= 0x3f
            && y <= 0x3f
            && crate::noc::grid::is_ethernet_translated(x as u8, y as u8)
        {
            // Into an Ethernet tile's ring TX slots only
            // (`crate::eth::tensix_may_write`); only NC on NoC #1 sends it.
            if from % 16 != to % 16
                || !crate::l1::LISTED.contains(from as u64, len as u64)
                || !crate::eth::tensix_may_write(to as u64, len as u64)
            {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::L1Write {
                x: x as u8,
                y: y as u8,
                to,
                from,
                len,
            });
        }
        if x > 0x3f || y > 0x3f || !crate::noc::grid::is_tensix_geometry(x as u8, y as u8) {
            return Err(error::RANGE);
        }
        if from % 16 != to % 16
            || !crate::l1::LISTED.contains(from as u64, len as u64)
            || !crate::l1::LISTED.contains(to as u64, len as u64)
        {
            return Err(error::ALIGNMENT);
        }
        Ok(if w[0] == op::READ_L1 {
            Entry::L1Read {
                x: x as u8,
                y: y as u8,
                from: to,
                to: from,
                len,
            }
        } else {
            Entry::L1Write {
                x: x as u8,
                y: y as u8,
                to,
                from,
                len,
            }
        })
    }

    /// Decode entry words against the `usable` mask. A transposed read must be
    /// exactly one slot into a 16-aligned L1 slot inside L1.
    /// Decode entry words against the `usable` mask. A transposed read must be
    /// exactly one slot into a 16-aligned L1 slot inside L1.
    #[inline(always)]
    pub fn decode(usable: u32, w: [u32; 8]) -> Result<Self, u32> {
        if w[0] == op::CHECK_FLAGS {
            let (slot, rows, cols) = (w[1], w[2], w[3]);
            if !(1..=32).contains(&rows)
                || !(1..=32).contains(&cols)
                || w[4..].iter().any(|&v| v != 0)
            {
                return Err(error::OP);
            }
            if slot % 16 != 0
                || (slot as u64) < crate::l1::LISTED.base
                || slot as u64 + TILE_SLOT > crate::l1::LISTED.end
            {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::CheckFlags { slot, rows, cols });
        }
        if w[0] == op::COMPACT {
            return crate::compact::Compact::decode(w).map(Entry::Compact);
        }
        // The hot path first: a plain read or write is most of every list
        // (`silicon_perf::mover_read_shapes` times it per entry).
        if w[0] == op::READ || w[0] == op::WRITE {
            return Descriptor::decode(usable, w[0], w[1], w[2], w[3], w[4], w[5]).map(
                |descriptor| Entry::Move {
                    descriptor,
                    transform: Transform::None,
                },
            );
        }
        if matches!(w[0], op::COPY_WORDS | op::COPY_HALFWORDS) {
            let reps = match w[6] {
                0 if w[7] == 0 => 1,
                0 => return Err(error::OP),
                2..=op::COPY_REPS_MAX => w[6],
                _ => return Err(error::LENGTH),
            };
            if w[3] == 0 || w[3] > 1024 {
                return Err(error::LENGTH);
            }
            let (src_rep, dst_rep) = (w[7] & 0xffff, w[7] >> 16);
            let width = if w[0] == op::COPY_HALFWORDS { 2 } else { 4 };
            for (at, stride, step) in [(w[1], w[4], src_rep), (w[2], w[5], dst_rep)] {
                let end = (at as u64)
                    .checked_add(((reps - 1) as u64) * (step as u64))
                    .and_then(|v| v.checked_add(((w[3] - 1) as u64) * (stride as u64)))
                    .and_then(|v| v.checked_add(width as u64));
                let Some(end) = end else {
                    return Err(error::ALIGNMENT);
                };
                if (at | stride | step) % width != 0
                    || (at as u64) < crate::l1::LISTED.base
                    || end > crate::l1::LISTED.end
                {
                    return Err(error::ALIGNMENT);
                }
            }
            return Ok(Self::CopyWords {
                src: w[1],
                dst: w[2],
                count: w[3],
                src_stride: w[4],
                dst_stride: w[5],
                reps,
                src_rep,
                dst_rep,
                halfwords: width == 2,
            });
        }
        if w[0] == op::WRITE_L1_MCAST {
            let (to, from, len) = (w[3], w[4], w[5]);
            let [x0, y0, x1, y1] = w[1].to_le_bytes();
            if len == 0
                || len > MCAST_LEN_MAX
                || w[2] != 0
                || w[6] & !MCAST_RUN_ACKS != 0
                || w[7] != 0
            {
                return Err(error::LENGTH);
            }
            if x0 > x1 || y0 > y1 {
                return Err(error::RANGE);
            }
            let mut x = x0;
            while x <= x1 {
                // Rows are a range, so the two corner rows bound every tile's.
                if !crate::noc::grid::is_tensix_geometry(x, y0)
                    || !crate::noc::grid::is_tensix_geometry(x, y1)
                {
                    return Err(error::RANGE);
                }
                x += 1;
            }
            // Or one op-level credit word's 16 bytes to another's ([`CREDITS`]): a sender's count
            // set in its readers' ready words (`tt_kernels::tile_op::multicast`).
            let credit = |a: u32| {
                a as u64 >= CREDITS
                    && a as u64 + 16 <= CREDITS_END
                    && (a as u64 - CREDITS) % 16 == 0
            };
            let listed = crate::l1::LISTED.contains(from as u64, len as u64)
                && crate::l1::LISTED.contains(to as u64, len as u64);
            if from % 16 != to % 16 || !(listed || (len == 16 && credit(from) && credit(to))) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::L1Multicast {
                start: (x0, y0),
                end: (x1, y1),
                to,
                from,
                len,
                run: w[6] == MCAST_RUN_ACKS,
            });
        }
        if w[0] == op::CREDIT {
            let (x, y, addr, value) = (w[1], w[2], w[3], w[4]);
            if w[5..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            if value == 0 {
                return Err(error::LENGTH);
            }
            if x <= 0x3f && y <= 0x3f && crate::noc::grid::is_ethernet_translated(x as u8, y as u8)
            {
                // An Ethernet tile's ring doorbell, its one creditable word
                // (`crate::eth::tensix_may_credit`); only NC on NoC #1 sends it.
                if !crate::eth::tensix_may_credit(addr as u64) {
                    return Err(error::ALIGNMENT);
                }
                return Ok(Entry::Credit {
                    x: x as u8,
                    y: y as u8,
                    addr,
                    value,
                });
            }
            if x > 0x3f || y > 0x3f || !crate::noc::grid::is_tensix_geometry(x as u8, y as u8) {
                return Err(error::RANGE);
            }
            if !credit_addr(addr) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Credit {
                x: x as u8,
                y: y as u8,
                addr,
                value,
            });
        }
        if w[0] == op::WAIT_CREDIT {
            let (addr, target) = (w[1], w[2]);
            if w[3..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            if !credit_addr(addr) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::WaitCredit { addr, target });
        }
        if w[0] == op::WRITE_L1 || w[0] == op::READ_L1 {
            return Self::decode_l1(w);
        }
        if w[0] == op::INDEX_PICK {
            let (bytes, columns, tiles) = (
                w[7] & 0xff,
                ((w[7] >> 8) & 0xff).max(1),
                ((w[7] >> 16) & 0xff).max(1),
            );
            if w[4] == 0
                || w[4] > i32::MAX as u32
                || w[5] >= w[4]
                || w[5] % 32 != 0
                || w[6] == 0
                || w[6] > 32
                || !matches!(bytes, 2 | 4)
                || columns > 32
                || tiles > 32
                || w[7] >> 24 != 0
            {
                return Err(error::LENGTH);
            }
            let slot = if bytes == 2 {
                BF16_TILE_SLOT
            } else {
                TILE_SLOT
            };
            for (at, len) in [(w[1], TILE_SLOT), (w[2], slot * tiles as u64), (w[3], slot)] {
                if at % 64 != 0
                    || (at as u64) < crate::l1::LISTED.base
                    || at as u64 + len > crate::l1::LISTED.end
                {
                    return Err(error::ALIGNMENT);
                }
            }
            return Ok(Self::IndexPick {
                indices: w[1],
                source: w[2],
                output: w[3],
                bound: w[4],
                first: w[5],
                rows: w[6],
                bytes,
                columns,
                tiles,
            });
        }
        if w[0] == op::RELEASED {
            let which = crate::dataflow::Release::decode(w[2]).ok_or(error::OP)?;
            if w[1] > u16::MAX as u32 || w[3..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Released {
                target: w[1] as u16,
                which,
            });
        }
        if w[0] == op::CB {
            let action = crate::dataflow::Action::decode(w[2]).ok_or(error::OP)?;
            let stream = crate::dataflow::Stream::decode(w[1]).ok_or(error::OP)?;
            if w[3] == 0 || w[3] >= 0x8000 || w[4..].iter().any(|&word| word != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Buffer {
                stream,
                action,
                capacity: w[3] as u16,
            });
        }
        if w[0] == op::PAIR_CALL {
            if w[7] == 0 || w[7] >= 0x8000 {
                return Err(error::OP);
            }
            for stream in [&w[1..4], &w[4..7]] {
                let stream_end = stream[1] as u64 + stream[2] as u64 * ENTRY_BYTES;
                if stream[0] >= crate::dram::CHANNELS as u32
                    || usable & (1 << stream[0]) == 0
                    || stream[1] % ENTRY_BYTES as u32 != 0
                    || stream[2] == 0
                    || stream_end > crate::dram::CHANNEL_BYTES
                {
                    return Err(error::RANGE);
                }
            }
            return Ok(Entry::PairCall {
                reader: [w[1], w[2], w[3]],
                writer: [w[4], w[5], w[6]],
                capacity: w[7] as u16,
            });
        }
        let transform = match w[0] {
            op::READ_TRANSPOSED => Transform::Transpose,
            op::READ_BROADCAST_COL => Transform::BroadcastCol0,
            _ => Transform::None,
        };
        if transform != Transform::None {
            if w[5] as u64 != TILE_SLOT || w[4] % 16 != 0 {
                return Err(error::LENGTH);
            }
            // The NoC half lands in the scratch slot, 64-aligned; check it so.
            let d = Descriptor::decode(usable, op::READ, w[1], w[2], w[3], SCRATCH as u32, w[5])?;
            if w[4] as u64 + TILE_SLOT > crate::tensix::L1_SIZE {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Move {
                descriptor: Descriptor { l1: w[4], ..d },
                transform,
            });
        }
        if w[0] == op::LIST {
            return Err(error::OP);
        }
        if w[0] == op::KERNEL_WAIT {
            if w[1] == 0 || w[2..].iter().any(|&v| v != 0) {
                return Err(if w[1] == 0 {
                    error::GENERATION
                } else {
                    error::OP
                });
            }
            return Ok(Entry::KernelWait { generation: w[1] });
        }
        if w[0] == op::KERNEL || w[0] == op::LAUNCH {
            // Zero is what a resident runner reads as "not resident".
            if w[1] == 0 {
                return Err(error::GENERATION);
            }
            let cache = crate::l1::PROGRAM_CACHE;
            let mut programs = [(0, 0); 3];
            for (t, p) in programs.iter_mut().enumerate() {
                let (at, len) = (w[2 + 2 * t], w[3 + 2 * t]);
                if at == 0 && len == 0 {
                    continue;
                }
                // The length word may carry `mailbox::loops::LOOPED` (a loop
                // header leads the program), which the runner reads; the
                // bounds are the words'.
                let words = len & crate::dataflow::LENGTH_MASK;
                let bytes = words as u64 * 4;
                if at % 16 != 0
                    || words > crate::mailbox::PROGRAM_MAX
                    || !cache.contains(at as u64, bytes)
                {
                    return Err(error::PROGRAM);
                }
                *p = (at, len);
            }
            return Ok(if w[0] == op::LAUNCH {
                Entry::Launch {
                    generation: w[1],
                    programs,
                }
            } else {
                Entry::Kernel {
                    generation: w[1],
                    programs,
                }
            });
        }
        if w[0] == op::WAIT {
            return match w[1] {
                0 => Ok(Entry::Wait { prefetch: false }),
                WAIT_PREFETCH => Ok(Entry::Wait { prefetch: true }),
                _ => Err(error::RANGE),
            };
        }
        if w[0] == op::BARRIER {
            // Word 5, a wait's barriers ([`BARRIER_STANDS_FOR`]): zero on an arrival.
            if w[2] > 0x3f
                || w[3] > 0x3f
                || w[4] > 1
                || (w[4] == 0 && w[5] != 0)
                || w[5] > 0xffff
                || w[6] > 1
                || w[7] != 0
            {
                return Err(error::OP);
            }
            return Ok(Entry::Barrier {
                target: w[1],
                x: w[2] as u8,
                y: w[3] as u8,
                arrive: w[4] == 0,
                release: w[6] == 1,
            });
        }
        if w[0] == op::CALL {
            // Entries are 32 bytes, read 32-byte aligned; a channel's offset
            // fits the word (`crate::dram`).
            if w[3] == 0 || w[2] % ENTRY_BYTES as u32 != 0 || w[6] != 0 || w[7] != 0 {
                return Err(error::OP);
            }
            if w[1] >= crate::dram::CHANNELS as u32 || usable & (1 << w[1]) == 0 {
                return Err(error::RANGE);
            }
            return Ok(Entry::Call {
                channel: w[1],
                offset: w[2],
                count: w[3],
                generation_base: w[4],
                barrier_base: w[5],
            });
        }
        if w[0] == op::POKE {
            if !is_role_mailbox_word(w[1]) || w[3..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Poke {
                address: w[1],
                value: w[2],
            });
        }
        if w[0] == op::SKIP_IF {
            if w[3..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            if w[1] % 4 != 0 || !crate::l1::LISTED.contains(w[1] as u64, 4) {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::SkipIf {
                at: w[1],
                bound: w[2],
            });
        }
        if w[0] == op::HOST_READ || w[0] == op::HOST_WRITE {
            let host = (w[2] as u64) << 32 | w[1] as u64;
            let (l1, len) = (w[4], w[5]);
            if w[3] != 0 || w[6] != 0 || w[7] != 0 || !host_window(host) {
                return Err(error::OP);
            }
            if len == 0 {
                return Err(error::LENGTH);
            }
            let in_l1 = (l1 as u64 + len as u64) <= crate::tensix::L1_SIZE;
            let one_word = (w[1] as u64) + len as u64 <= 1 << 32;
            if host % crate::dram::ALIGN != l1 as u64 % crate::dram::ALIGN || !in_l1 || !one_word {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Host {
                write: w[0] == op::HOST_WRITE,
                host_lo: w[1],
                host_hi: w[2],
                l1,
                len,
            });
        }
        if w[0] == op::TILIZE || w[0] == op::UNTILIZE {
            let (block, stride, slot, valid) = (w[1], w[2], w[3], w[4]);
            if valid & !0x1f1f != 0 || w[5..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            let l1 = crate::tensix::L1_SIZE;
            // What it touches of the block: its valid rows' valid columns.
            let (rows, cols) = (
                fill::extent(valid & 0xff) as u64,
                fill::extent(valid >> 8) as u64,
            );
            let block_end = block as u64 + (rows - 1) * stride as u64 + 4 * cols;
            if block % 4 != 0
                || stride % 4 != 0
                || (stride as u64) < 4 * cols
                || slot % 16 != 0
                || block_end > l1
                || slot as u64 + 4096 > l1
            {
                return Err(error::ALIGNMENT);
            }
            return Ok(Entry::Tilize {
                tilize: w[0] == op::TILIZE,
                block,
                stride,
                slot,
                valid,
            });
        }
        if matches!(w[0], op::FILL | op::FILL_HALFWORDS) {
            if w[0] == op::FILL_HALFWORDS && w[1] > u16::MAX as u32 {
                return Err(error::OP);
            }
            let bytes = if w[0] == op::FILL_HALFWORDS {
                BF16_TILE_SLOT
            } else {
                TILE_SLOT
            };
            let slot = |at: u32| at % 16 == 0 && at as u64 + bytes <= crate::tensix::L1_SIZE;
            if !slot(w[3]) {
                return Err(error::ALIGNMENT);
            }
            // Only the region's bits, and nothing past them: a valid-row
            // count past 32 would walk past the tile.
            if w[2] & !0x1f1f != 0 || w[4..].iter().any(|&v| v != 0) {
                return Err(error::OP);
            }
            return Ok(Entry::Fill {
                value: w[1],
                param: w[2],
                dst: w[3],
                halfwords: w[0] == op::FILL_HALFWORDS,
            });
        }
        Descriptor::decode(usable, w[0], w[1], w[2], w[3], w[4], w[5]).map(|descriptor| {
            Entry::Move {
                descriptor,
                transform,
            }
        })
    }
}
