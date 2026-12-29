// What RISCV B does to a tile in L1 with its own loads and stores: transposes, broadcasts, fills,
// copies, and changes of layout.

/// Transpose the tile in the scratch slot into the slot at `dst`: header
/// copied, datum `(r, c)` from `(c, r)`, both in face order -- face `(fr, fc)`
/// of the result is face `(fc, fr)` of the source, transposed.
#[inline(never)]
fn transpose_from_scratch(dst: u64) {
    for w in 0..(dm::TILE_DATA / 4) {
        wr(dst + w * 4, rd(M.scratch + w * 4));
    }
    let src = (M.scratch + dm::TILE_DATA) as *const u32;
    let out = (dst + dm::TILE_DATA) as *mut u32;
    for fr in 0..2usize {
        for fc in 0..2usize {
            let (from, to) = ((fc * 2 + fr) * 256, (fr * 2 + fc) * 256);
            for i in 0..16usize {
                for j in 0..16usize {
                    // SAFETY: both slots are inside L1 (`Entry::decode`), and
                    // indices stay inside their 1024 datums. Plain accesses: the
                    // NoC's writes to the scratch were fenced before this, and
                    // the caller fences these stores before anything reads them.
                    unsafe { *out.add(to + i * 16 + j) = *src.add(from + j * 16 + i) };
                }
            }
        }
    }
}

/// The tile in the scratch slot into the slot at `dst`, its column 0 copied
/// into every column (`dm::op::READ_BROADCAST_COL`): header copied, datum
/// `(r, c)` from `(r, 0)`.
#[inline(never)]
fn broadcast_col0_from_scratch(dst: u64) {
    for w in 0..(dm::TILE_DATA / 4) {
        wr(dst + w * 4, rd(M.scratch + w * 4));
    }
    let (src, out) = (M.scratch + dm::TILE_DATA, dst + dm::TILE_DATA);
    for r in 0..32usize {
        let v = rd(src + dm::face_index(r, 0) as u64 * 4);
        for c in 0..32usize {
            wr(out + dm::face_index(r, c) as u64 * 4, v);
        }
    }
}

/// `dm::op::FILL`: `v` at every datum of the tile slot `dst` outside its
/// first `param & 0xff` rows and `param >> 8` columns (`0` meaning 32).
/// Stores only: the mover moves data and does no arithmetic.
#[inline(never)]
fn fill(v: u32, param: u32, dst: u64, halfwords: bool) {
    let dst = dst + dm::TILE_DATA;
    let rows = dm::fill::extent(param & 0xff) as usize;
    let cols = dm::fill::extent(param >> 8) as usize;
    for r in 0..32usize {
        for c in 0..32usize {
            if r >= rows || c >= cols {
                if halfwords {
                    // SAFETY: Entry::decode checks the whole slot in L1.
                    unsafe { core::ptr::write_volatile((dst + dm::face_index(r, c) as u64 * 2) as *mut u16, v as u16); }
                } else {
                    wr(dst + dm::face_index(r, c) as u64 * 4, v);
                }
            }
        }
    }
    // The stores must reach L1 before the mover's next NoC write reads it.
    publish();
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_words(
    mut src: u32,
    mut dst: u32,
    count: u32,
    src_stride: u32,
    dst_stride: u32,
    reps: u32,
    src_rep: u32,
    dst_rep: u32,
    halfwords: bool,
) {
    // SAFETY: decode checks every datum of every repetition lies inside the listed arena.
    unsafe {
        if halfwords {
            for _ in 0..reps {
                let (mut s, mut d) = (src, dst);
                for _ in 0..count {
                    let v = core::ptr::read_volatile(s as *const u16);
                    core::ptr::write_volatile(d as *mut u16, v);
                    s = s.wrapping_add(src_stride);
                    d = d.wrapping_add(dst_stride);
                }
                src = src.wrapping_add(src_rep);
                dst = dst.wrapping_add(dst_rep);
            }
        } else if src_stride == 4 && dst_stride == 4 && (dst <= src || dst - src >= 16) {
            for _ in 0..reps {
                let (mut s, mut d) = (src, dst);
                let mut n = 0u32;
                while n + 4 <= count {
                    let v0 = core::ptr::read_volatile(s as *const u32);
                    let v1 = core::ptr::read_volatile(s.wrapping_add(4) as *const u32);
                    let v2 = core::ptr::read_volatile(s.wrapping_add(8) as *const u32);
                    let v3 = core::ptr::read_volatile(s.wrapping_add(12) as *const u32);
                    core::ptr::write_volatile(d as *mut u32, v0);
                    core::ptr::write_volatile(d.wrapping_add(4) as *mut u32, v1);
                    core::ptr::write_volatile(d.wrapping_add(8) as *mut u32, v2);
                    core::ptr::write_volatile(d.wrapping_add(12) as *mut u32, v3);
                    s = s.wrapping_add(16);
                    d = d.wrapping_add(16);
                    n += 4;
                }
                while n < count {
                    let v = core::ptr::read_volatile(s as *const u32);
                    core::ptr::write_volatile(d as *mut u32, v);
                    s = s.wrapping_add(4);
                    d = d.wrapping_add(4);
                    n += 1;
                }
                src = src.wrapping_add(src_rep);
                dst = dst.wrapping_add(dst_rep);
            }
        } else {
            for _ in 0..reps {
                let (mut s, mut d) = (src, dst);
                for _ in 0..count {
                    let v = core::ptr::read_volatile(s as *const u32);
                    core::ptr::write_volatile(d as *mut u32, v);
                    s = s.wrapping_add(src_stride);
                    d = d.wrapping_add(dst_stride);
                }
                src = src.wrapping_add(src_rep);
                dst = dst.wrapping_add(dst_rep);
            }
        }
    }
}

/// 16 words from `src` to `dst`: all the loads, then all the stores, so the
/// loads overlap (a call to `memcpy` cost more than the copy).
#[inline(always)]
unsafe fn copy16(src: *const u32, dst: *mut u32) {
    let w: [u32; 16] = [
        core::ptr::read_volatile(src),
        core::ptr::read_volatile(src.add(1)),
        core::ptr::read_volatile(src.add(2)),
        core::ptr::read_volatile(src.add(3)),
        core::ptr::read_volatile(src.add(4)),
        core::ptr::read_volatile(src.add(5)),
        core::ptr::read_volatile(src.add(6)),
        core::ptr::read_volatile(src.add(7)),
        core::ptr::read_volatile(src.add(8)),
        core::ptr::read_volatile(src.add(9)),
        core::ptr::read_volatile(src.add(10)),
        core::ptr::read_volatile(src.add(11)),
        core::ptr::read_volatile(src.add(12)),
        core::ptr::read_volatile(src.add(13)),
        core::ptr::read_volatile(src.add(14)),
        core::ptr::read_volatile(src.add(15)),
    ];
    for (i, v) in w.into_iter().enumerate() {
        core::ptr::write_volatile(dst.add(i), v);
    }
}

/// `dm::op::TILIZE` (`tilize`) or `UNTILIZE`: datum `(r, c)` of the
/// row-major block at `block` (rows `stride` bytes apart) and its place in the
/// tile's faces at `slot`, for the valid rows and columns; a tilize zeroes
/// the rest of the tile, an untilize leaves the rest of the block alone.
#[cold]
#[inline(never)]
fn tile_layout(tilize: bool, block: u64, stride: usize, slot: u64, valid: u32) {
    let rows = dm::fill::extent(valid & 0xff) as usize;
    let cols = dm::fill::extent(valid >> 8) as usize;
    let tile = slot as *mut u32;
    for face in 0..4usize {
        let (fr, fc) = (face / 2, face % 2);
        let n = cols.saturating_sub(16 * fc).min(16);
        for r in 0..16usize {
            let row = 16 * fr + r;
            let rm = (block as usize + row * stride + 64 * fc) as *mut u32;
            let at = face * 256 + r * 16;
            // SAFETY: the block and the slot are inside L1 (`Entry::decode`),
            // and every index stays inside one block row's 32 datums or the
            // tile's 1024. Plain accesses: the moves that filled the source
            // were fenced before this, and the caller fences these stores.
            unsafe {
                let live = if row < rows { n } else { 0 };
                let t = tile.add(at);
                match (tilize, live) {
                    // A whole face row, the common case: 16 words, unrolled.
                    (true, 16) => copy16(rm, t),
                    (false, 16) => copy16(t, rm),
                    (true, _) => {
                        for c in 0..live {
                            *t.add(c) = *rm.add(c);
                        }
                        for c in live..16 {
                            *t.add(c) = 0;
                        }
                    }
                    (false, _) => {
                        for c in 0..live {
                            *rm.add(c) = *t.add(c);
                        }
                    }
                }
            }
        }
    }
}
