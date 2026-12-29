//! The allocator and tensors laid by column.

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::TILE_SLOT;
use tt_isa::dram::Dram;

use super::DramAlloc;
use crate::lease::Placement;
use crate::tensor::error::TensorError;
use crate::tensor::layout::Layout;

/// What is given back is known to be, a tensor still held is not.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "what is gone is kept in a debug build only"
)]
fn a_tensor_given_back_is_known_to_be_gone() {
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let (kept, dropped) = (alloc.alloc(4).unwrap(), alloc.alloc(4).unwrap());
    let serials = [kept.serial(), dropped.serial()];
    let view = dropped.clone();
    drop(dropped);
    alloc.reclaim();
    assert_eq!(alloc.first_gone(serials.into_iter()), None);
    drop(view);
    alloc.reclaim();
    assert_eq!(alloc.first_gone(serials.into_iter()), Some(serials[1]));
}

/// A placement allocated after a snapshot was free then, though its slots were in use at the
/// snapshot: what held them was freed and reused since. Before that rule, a slot in use at a
/// trace's end was the trace's for good, and an eager op's buffer landing on it could not be
/// freed while the trace lived.
#[test]
fn a_placement_allocated_after_a_snapshot_was_free_then() {
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let a = alloc.alloc(64).unwrap();
    let snapshot = alloc.snapshot();
    assert!(!snapshot.was_free(&a), "in use then");
    alloc.free(&a);
    let b = alloc.alloc(64).unwrap();
    assert_eq!(b.base, a.base, "on the same slots");
    assert!(snapshot.was_free(&b));
    assert!(!snapshot.was_free(&a), "what was in use then still was");
}

/// The by-column placement (`docs/guide/storage-formats.md`): a grid laid by column puts
/// tile `(r, c)` on channel `c % n` at slot `(c / n) * rows + r` of the region there (the
/// layout's definition, the oracle here), every tile in a slot of its own inside the regions,
/// which are each `cols.div_ceil(n) * rows` slots: the bytes of the interleaved grid but for
/// at most one column a channel. A row view names the same slots; its reference carries the
/// layout; a grid laid by column is refused a reference under another width.
/// A weight is laid by column only where that takes no more slots a channel than
/// interleaved, or a part in 256 more: the 1.7B's and Qwen3.5-4B's weights (columns a multiple of 8), not the 135M's
/// 18 columns, nor any column count on a 7-channel chip that leaves a channel's region short.
#[test]
fn a_weight_is_laid_by_column_only_where_it_takes_hardly_more_gddr() {
    let (by, flat) = (Layout::ByColumn, Layout::Interleaved);
    for (grid, n, want) in [
        ([64, 192], 8, by),     // the 1.7B's `qkv`
        ([256, 64], 8, by),     // its `down`
        ([80, 288], 8, by),     // Qwen3.5-4B's
        ([18, 18], 8, flat),    // the 135M's `q`: 3 columns a channel, 2 on six of them
        ([18, 48], 8, by),      // its `gate`
        ([64, 64], 7, flat),    // 10 columns a channel against 586 slots
        ([64, 70], 7, by),      // whole columns on every channel
        ([1, 5], 8, by),        // one row: as many slots as interleaved
        ([144, 2], 8, by),      // Inkling's message gates' `D`: a channel a column
        ([72, 4], 8, by),       // its router
        ([96, 5], 8, by),       // fewer columns than channels
        ([96, 9], 8, flat),     // more: 2 columns a channel on one, 1 on seven
        ([208, 3157], 8, by),   // half a head of 202,048 columns: 395 a channel for 394.6
        ([208, 1020], 8, flat), // 128 for 127.5: over a part in 256
        ([64, 6], 7, by),       // a 7-channel chip's narrow weight
        ([0, 8], 8, flat),      // nothing to hold (`alloc_laid` refuses it by column)
        ([0, 2], 8, flat),      // nothing to hold, narrow
        ([4, 8], 0, flat),      // no channels
        ([usize::MAX, 9], 8, flat),
    ] {
        assert_eq!(Layout::for_weight(by, grid, n), want, "{grid:?} over {n}");
        assert_eq!(
            Layout::for_weight(flat, grid, n),
            flat,
            "{grid:?} over {n}, not asked"
        );
        if want == by && n > 0 {
            // Each channel's region: whole columns, `cols.div_ceil(n)` of them, or a narrow
            // weight's one on each of `cols` channels: a part in 256 more slots than
            // interleaved's at most.
            let [rows, cols] = grid;
            let (k, per) = match cols < n {
                true => (cols, rows),
                false => (n, cols.div_ceil(n) * rows),
            };
            let flat = (rows * cols).div_ceil(n) * n;
            assert!(k * per <= flat + flat / 256, "{grid:?} over {n}");
        }
    }
}

#[test]
fn a_grid_laid_by_column_holds_each_tile_once_where_the_layout_puts_it() {
    for mask in [0xFFu8, 0b1011_0110] {
        let dram = Dram::from_usable_mask(mask);
        let mut a = DramAlloc::new(&dram);
        let n = a.channel_count();
        for (rows, cols, slot) in [
            (64usize, 64usize, 2112u64),
            (7, 13, TILE_SLOT),
            (3, 1, 1088),
        ] {
            let what = format!("mask {mask:#x}, [{rows}, {cols}] tiles, slot {slot}");
            let p = a.alloc_laid([rows, cols], slot, Layout::ByColumn).unwrap();
            let flat = a
                .alloc_laid([rows, cols], slot, Layout::Interleaved)
                .unwrap();
            assert_eq!(p.layout(), Layout::ByColumn);
            assert_eq!(p.tiles(), rows * cols, "{what}");
            assert_eq!(p.slots, (cols.div_ceil(n) * rows) as u64, "{what}");
            assert!(
                p.slots - flat.slots <= rows as u64,
                "{what}: at most a column a channel more than interleaved"
            );
            let mut seen = std::collections::HashSet::new();
            let n = p.channels.len();
            for r in 0..rows {
                for c in 0..cols {
                    let s = p.slot(r * cols + c);
                    let k = c % n;
                    let want = p.base[k] + ((c / n) * rows + r) as u64 * slot;
                    assert_eq!(s.channel(), p.channels[k], "{what}: ({r}, {c}) channel");
                    assert_eq!(s.offset(), want, "{what}: ({r}, {c}) offset");
                    assert!(want + slot <= p.base[k] + p.slots * slot, "{what}: inside");
                    assert!(seen.insert((k, want)), "{what}: ({r}, {c}) shares a slot");
                }
            }
            let x = p.tensor_ref(cols);
            assert_eq!(x.col_tiles, rows as u32, "{what}");
            assert_eq!(x.n as usize, p.channels.len(), "{what}");
            assert_eq!(TensorRef::decode(x.encode()), Ok(x), "{what}");
            // A view of rows from the second on: the same slots, its reference offset.
            if rows > 1 {
                let v = p.borrowed_tiles(cols, (rows - 1) * cols);
                for t in 0..(rows - 1) * cols {
                    assert_eq!(v.slot(t), p.slot(t + cols), "{what}: view tile {t}");
                }
                assert_eq!(v.tensor_ref(cols).first, cols as u32);
            }
            let wrong = std::panic::catch_unwind(|| p.tensor_ref(cols + 1));
            assert!(wrong.is_err(), "{what}: another width misnames it");
            a.free(&p);
            a.free(&flat);
        }
    }
}

/// Slots a placement holds over all its channels.
fn held(p: &Placement) -> u64 {
    p.slots * p.channels.len() as u64
}

/// A grid of fewer columns than channels, by column: a channel a column, `rows` slots on each,
/// its bytes once (`rows * cols` slots, as interleaved rounds to); each tile in its column's
/// channel at its row's slot; its reference names those channels alone and decodes back.
#[test]
fn a_narrow_grid_by_column_takes_a_channel_a_column_and_its_bytes_once() {
    for mask in [0xFFu8, 0b1011_0110] {
        let dram = Dram::from_usable_mask(mask);
        let mut a = DramAlloc::new(&dram);
        let n = a.channel_count();
        for (rows, cols, slot) in [
            (144usize, 2usize, 1088u64),
            (72, 4, 2112),
            (5, 1, TILE_SLOT),
        ] {
            let cols = cols.min(n - 1);
            let what = format!("mask {mask:#x}, [{rows}, {cols}] tiles, slot {slot}");
            let p = a.alloc_laid([rows, cols], slot, Layout::ByColumn).unwrap();
            assert_eq!(p.layout(), Layout::ByColumn, "{what}");
            assert_eq!(p.channels.len(), cols, "{what}: a channel a column");
            assert_eq!(p.slots, rows as u64, "{what}");
            assert_eq!(held(&p), (rows * cols) as u64, "{what}: its bytes once");
            let distinct: std::collections::HashSet<_> = p.channels.iter().collect();
            assert_eq!(distinct.len(), cols, "{what}: no channel twice");
            for r in 0..rows {
                for c in 0..cols {
                    let s = p.slot(r * cols + c);
                    assert_eq!(s.channel(), p.channels[c], "{what}: ({r}, {c})");
                    assert_eq!(
                        s.offset(),
                        p.base[c] + r as u64 * slot,
                        "{what}: ({r}, {c})"
                    );
                }
            }
            let x = p.tensor_ref(cols);
            assert_eq!(x.n as usize, cols, "{what}");
            assert_eq!(x.col_tiles, rows as u32, "{what}");
            assert_eq!(TensorRef::decode(x.encode()), Ok(x), "{what}");
            for (i, ch) in p.channels.iter().enumerate() {
                assert_eq!(x.channels[i], ch.index(), "{what}: channel {i}");
                assert_eq!(x.base[i] as u64, p.base[i], "{what}: base {i}");
            }
            a.free(&p);
        }
    }
}

/// The negative control: the same narrow grid on every channel (the layout before narrow
/// weights were laid by column) holds `n / cols` times its bytes, so the "bytes once" check
/// above refuses it.
#[test]
fn a_narrow_grid_on_every_channel_would_hold_its_bytes_many_times() {
    let mut a = DramAlloc::new(&Dram::from_usable_mask(0xFF));
    let n = a.channel_count();
    let [rows, cols] = [144usize, 2usize];
    let wide = a.alloc_slots(cols.div_ceil(n) * n * rows, 1088).unwrap();
    assert_eq!(held(&wide), (n * rows) as u64);
    assert_ne!(
        held(&wide),
        (rows * cols) as u64,
        "4x the slots of its tiles"
    );
    a.free(&wide);
}

/// Successive narrow grids start where the last ended, so they spread over every channel;
/// freeing one gives each of its regions back to its own channel; a grid that does not fit
/// gives back what it took.
#[test]
fn narrow_grids_rotate_over_the_channels_and_come_back_whole() {
    let mut a = DramAlloc::new(&Dram::from_usable_mask(0xFF));
    let n = a.channel_count();
    let before: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
    let mut taken = Vec::new();
    let mut used = vec![0usize; n];
    for cols in [2usize, 2, 3, 4, 1, 5] {
        let p = a.alloc_laid([10, cols], 1088, Layout::ByColumn).unwrap();
        for ch in &p.channels {
            let i = a.channels.iter().position(|k| k == ch).unwrap();
            used[i] += 1;
        }
        taken.push(p);
    }
    // 17 columns over 8 channels in turn: every channel two or three.
    assert!(used.iter().all(|&u| (2..=3).contains(&u)), "{used:?}");
    assert_eq!(taken[0].channels[0], a.channels[0]);
    assert_eq!(
        taken[1].channels[0], a.channels[2],
        "the next starts after the last"
    );
    for p in &taken {
        a.free(p);
    }
    let after: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
    assert_eq!(after, before, "every region back on its own channel");
    // Fill one channel: a narrow grid that would take it is refused and keeps nothing.
    let at = a.narrow_next;
    let last = (at + 1) % n;
    let room = a.free[last].values().sum::<u64>();
    let filler = a.alloc_on(last, room).unwrap();
    let before: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
    let refused = a.alloc_laid([10, 2], 1088, Layout::ByColumn);
    assert!(
        matches!(refused, Err(TensorError::OutOfMemory { .. })),
        "{refused:?}"
    );
    let after: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
    assert_eq!(after, before, "the refused grid gave back its first column");
    assert_eq!(a.narrow_next, at, "a refused grid moves no start");
    a.free(&filler);
}

/// A trace stream refused its one contiguous block names the channel's free total and its
/// largest block, so a refusal says whether the channel is full or only cut up (Inkling's
/// 1,024-row chunk, 2026-12-19: "no 153699520 contiguous bytes left on channel 0" said neither).
#[test]
fn a_refused_stream_block_names_what_the_channel_has_free() {
    let mut a = DramAlloc::new(&Dram::FULL);
    let total = a.free[0].values().sum::<u64>();
    let first = a.alloc_on(0, 4 * TILE_SLOT).unwrap();
    let _middle = a.alloc_on(0, 4 * TILE_SLOT).unwrap();
    a.free(&first);
    // Free: the first 4 slots, then everything after the middle block. Ask for more than the
    // larger run but less than both together: cut up, not full.
    let largest = total - 8 * TILE_SLOT;
    let free = total - 4 * TILE_SLOT;
    let ask = largest + TILE_SLOT;
    let e = a.alloc_on(0, ask).unwrap_err().to_string();
    assert!(
        e.contains(&format!("{free} free, largest block {largest}")),
        "{e}"
    );
    // Its free map: the 4 slots before the middle block are under 1 MiB, the tail after it a
    // run of its own; and every channel's free bytes and largest run.
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let tail = format!("{:.1}+{:.1}", mib(8 * TILE_SLOT), mib(largest));
    assert!(e.contains(&format!("[{tail}], and 1 smaller")), "{e}");
    let channels = (0..a.free.len())
        .filter(|i| e.contains(&format!("{i}: ")))
        .count();
    assert_eq!(channels, a.free.len(), "every channel named: {e}");
    assert_eq!(
        a.free[0].values().sum::<u64>(),
        free,
        "a refusal takes nothing"
    );
}
