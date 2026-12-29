use super::dense::{
    dense_blocks, dense_roles, dense_rows_jobs, dense_rows_jobs_shifted, dense_rows_l1,
    dense_width, DenseBlock, DenseBuild, DENSE_WIDTH_MAX,
};
use super::scatter::{scatter_row_segments_jobs, scatter_rows_jobs, Repeats};
use super::select::{select_width, SELECT_TILES};
use super::*;
use crate::tensor::{BlockOperand, DramAlloc};
use std::collections::HashMap;
use tt_isa::dm::face_index;
use tt_isa::dm::record;

/// GDDR and one unit's L1 as bytes, and the movers' entries a segment scatter's jobs make, run
/// over them: B's reads and word copies, then NC's records as `record::expand_writes` expands
/// them, each index read from the L1 B left.
#[derive(Default)]
struct Card {
    gddr: HashMap<(u32, u64), u8>,
    l1: HashMap<u32, u8>,
}

impl Card {
    fn word(&self, at: u32) -> u32 {
        u32::from_le_bytes(std::array::from_fn(|i| {
            *self.l1.get(&(at + i as u32)).unwrap_or(&0xA5)
        }))
    }

    fn run(&mut self, jobs: &[Job]) -> std::result::Result<(), u32> {
        for job in jobs {
            let [Step::Transfer { batches, .. }] = &job[..] else {
                panic!("one transfer a job: {job:?}");
            };
            for b in batches {
                // A fresh unit's L1 for every batch: nothing carried but what B moves.
                self.l1.clear();
                for e in &b.read {
                    match e[0] {
                        op::READ => {
                            // A tile's header and padding hold nothing the cases set.
                            for i in 0..e[5] {
                                let at = (e[1], e[3] as u64 + i as u64);
                                let v = *self.gddr.get(&at).unwrap_or(&0x5a);
                                self.l1.insert(e[4] + i, v);
                            }
                        }
                        op::COPY_WORDS => {
                            for i in 0..e[3] {
                                let w = self.word(e[1] + i * e[4]);
                                for (k, byte) in w.to_le_bytes().into_iter().enumerate() {
                                    self.l1.insert(e[2] + i * e[5] + k as u32, byte);
                                }
                            }
                        }
                        other => panic!("a read entry {other:#x}"),
                    }
                }
                let mut at = 0;
                while at < b.write.len() {
                    let n = record::len(b.write[at][0]);
                    let rec = &b.write[at..at + n];
                    let mut writes = Vec::new();
                    record::expand_writes(
                        rec,
                        |a| self.word(a),
                        |e| {
                            writes.push(e);
                            Ok(())
                        },
                    )?;
                    for e in writes {
                        assert_eq!(e[0], op::WRITE);
                        for i in 0..e[5] {
                            let v = self.l1[&(e[4] + i)];
                            self.gddr.insert((e[1], e[3] as u64 + i as u64), v);
                        }
                    }
                    at += n;
                }
            }
        }
        Ok(())
    }

    fn bytes(t: &DramTensor) -> usize {
        if t.elem == Elem::BF16 {
            2
        } else {
            4
        }
    }

    /// Where element `(r, c)` of `t` lies, as its tile lays it out (`face_index`).
    fn at(t: &DramTensor, [r, c]: [usize; 2]) -> (u32, u64) {
        let range = t.tile(r / 32, c / 32);
        (
            range.channel().index() as u32,
            range.offset() + TILE_DATA + (face_index(r % 32, c % 32) * Self::bytes(t)) as u64,
        )
    }

    fn put(&mut self, t: &DramTensor, rc: [usize; 2], v: u32) {
        let (ch, off) = Self::at(t, rc);
        for (k, byte) in v.to_le_bytes().into_iter().take(Self::bytes(t)).enumerate() {
            self.gddr.insert((ch, off + k as u64), byte);
        }
    }

    fn get(&self, t: &DramTensor, rc: [usize; 2]) -> u32 {
        let (ch, off) = Self::at(t, rc);
        (0..Self::bytes(t)).fold(0, |v, k| {
            v | u32::from(self.gddr[&(ch, off + k as u64)]) << (8 * k)
        })
    }
}

fn datum(seed: usize, elem: Elem) -> u32 {
    let x = (seed as u32).wrapping_mul(2_654_435_761) ^ 0x5bd1_e995;
    if elem == Elem::BF16 {
        x >> 16
    } else {
        x
    }
}

/// `dst` after a row scatter's `jobs(units)` over 32-row batches of `index`, run in the order
/// `order` leaves them, and the host's write of the rows in index order.
fn rows_written(
    index: &[u32],
    [rows, cols]: [usize; 2],
    repeats: Repeats,
    units: usize,
    order: impl Fn(&mut Vec<Job>),
) -> (usize, [Vec<u32>; 2]) {
    let n = index.len();
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let mut tensor = |r, c| DramTensor::alloc_elem(&mut alloc, r, c, Elem::I32).unwrap();
    let (dst, values, idx) = (tensor(rows, cols), tensor(n, cols), tensor(1, n));
    let mut card = Card::default();
    for r in 0..rows {
        for c in 0..cols {
            card.put(&dst, [r, c], datum(r * 7919 + c, Elem::I32));
        }
    }
    for (i, &to) in index.iter().enumerate() {
        card.put(&idx, [0, i], to);
        for c in 0..cols {
            card.put(&values, [i, c], datum(1_000_003 + i * 4099 + c, Elem::I32));
        }
    }
    let all = |card: &Card| -> Vec<u32> {
        (0..rows * cols)
            .map(|i| card.get(&dst, [i / cols, i % cols]))
            .collect()
    };
    let mut want = all(&card);
    for (i, &to) in index.iter().enumerate() {
        for c in 0..cols {
            want[to as usize * cols + c] = card.get(&values, [i, c]);
        }
    }
    let block = BlockOperand::whole(&values);
    let mut jobs = scatter_rows_jobs(&dst, &idx, block, false, repeats, units).unwrap();
    let count = jobs.len();
    order(&mut jobs);
    card.run(&jobs).unwrap();
    (count, [all(&card), want])
}

/// More than 32 indices under [`Repeats::Unordered`]: runs of batches over the units, at most
/// one unit a batch, and rows named once land whatever order the units run in, neighbouring
/// rows on different units among them. [`Repeats::LastWins`] keeps one job a column group.
/// Control: where a row is named by two units, the order shows.
#[test]
fn a_selects_batches_share_its_tiles_evenly() {
    // A decode step's row, and more rows than units: as wide as before.
    assert_eq!(select_width(64, 1, 120), 1);
    assert_eq!(select_width(16, 1200, 120), 16);
    assert_eq!(select_width(96, 1200, 120), SELECT_TILES);
    // The same five batches a row, of 20 each and not four of 24 and one of 4.
    assert_eq!(select_width(100, 1200, 120), 20);
    // Rows that leave units idle, and one row more than the units.
    for (tiles, rows, units) in [(16, 65, 120), (16, 65, 110), (16, 121, 120), (24, 70, 120)] {
        let w = select_width(tiles, rows, units);
        let most = (rows * tiles.div_ceil(w)).div_ceil(units) * w;
        let mean = (rows * tiles).div_ceil(units);
        assert!(
            4 * most <= 5 * mean,
            "{tiles} {rows} {units}: {w}, {most} of {mean}"
        );
    }
}

#[test]
fn an_unordered_row_scatter_deals_its_batches_and_no_order_shows() {
    // Rows `r` and `r + 1` are in different batches: a transposed `[32, 8]`.
    let index: Vec<u32> = (0..256).map(|i| (i % 32) * 8 + i / 32).collect();
    for (units, cols, jobs) in [(1, 2, 1), (3, 2, 3), (8, 2, 8), (120, 2, 8), (24, 70, 24)] {
        for reversed in [false, true] {
            let order = |j: &mut Vec<Job>| {
                if reversed {
                    j.reverse();
                }
            };
            let (got, [bits, want]) =
                rows_written(&index, [256, cols], Repeats::Unordered, units, order);
            assert_eq!(got, jobs, "{units} units, {cols} columns");
            assert_eq!(bits, want, "{units} units, {cols} columns, {reversed}");
        }
    }
    let (kept, [bits, want]) = rows_written(&index, [256, 2], Repeats::LastWins, 120, |_| {});
    assert_eq!(kept, 1, "ordered: one unit holds a column's batches");
    assert_eq!(bits, want);
    // One row named by the first and the last batch.
    let mut twice = index;
    twice[255] = twice[0];
    let (_, [bits, want]) = rows_written(&twice, [256, 2], Repeats::Unordered, 8, |j| j.reverse());
    let row = twice[0] as usize * 2;
    assert_ne!(bits[row..row + 2], want[row..row + 2], "the order shows");
}

/// A segment scatter's case: `[rows, g S]` of `elem` written at `position` from a `[g, S]`
/// block at `at` of a `[vr, vc]` tensor, on `units`.
struct Case {
    elem: Elem,
    shape: [usize; 3],
    values: [usize; 2],
    at: [usize; 2],
    position: u32,
    units: usize,
}

/// Every element of `dst` after `c`'s jobs ran (as `forge` leaves them), and what the host's
/// write of the row leaves.
fn written(c: &Case, forge: impl Fn(&mut Vec<Job>)) -> std::result::Result<[Vec<u32>; 2], u32> {
    let [rows, g, width] = c.shape;
    let [vr, vc] = c.values;
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let dst = DramTensor::alloc_elem(&mut alloc, rows, g * width, c.elem).unwrap();
    let values = DramTensor::alloc_elem(&mut alloc, vr, vc, c.elem).unwrap();
    let index = DramTensor::alloc_elem(&mut alloc, 1, 1, Elem::I32).unwrap();
    let mut card = Card::default();
    for r in 0..rows.div_ceil(32) * 32 {
        for col in 0..g * width {
            card.put(&dst, [r, col], datum(r * 7919 + col, c.elem));
        }
    }
    for r in 0..vr.div_ceil(32) * 32 {
        for col in 0..vc.div_ceil(32) * 32 {
            card.put(&values, [r, col], datum(1_000_003 + r * 4099 + col, c.elem));
        }
    }
    // The index, and past it in its face-row indices no row has: only B's copies make the
    // records' indices the step's.
    for col in 0..16 {
        let v = if col == 0 { c.position } else { u32::MAX };
        card.put(&index, [0, col], v);
    }
    let block = BlockOperand {
        tensor: &values,
        at: c.at,
        dims: [g, width],
    };
    let mut jobs = scatter_row_segments_jobs(&dst, &index, block, c.units).unwrap();
    forge(&mut jobs);
    let all = |card: &Card| -> Vec<u32> {
        (0..rows * g * width)
            .map(|i| card.get(&dst, [i / (g * width), i % (g * width)]))
            .collect()
    };
    let mut want = all(&card);
    for k in 0..g {
        for col in 0..width {
            want[c.position as usize * g * width + k * width + col] =
                card.get(&values, [c.at[0] + k, c.at[1] + col]);
        }
    }
    card.run(&jobs)?;
    Ok([all(&card), want])
}

fn case(
    elem: Elem,
    shape: [usize; 3],
    values: [usize; 2],
    at: [usize; 2],
    position: u32,
    units: usize,
) -> Case {
    Case {
        elem,
        shape,
        values,
        at,
        position,
        units,
    }
}

/// The segment scatter writes the row its segments make, every other datum as it was: BF16
/// and F32, a cache's heads (`[8, 128]`, `[4, 64]`) at positions of both face-row parities and
/// both face rows, on any units, a card's heads from inside a tile row, 32 segments.
#[test]
fn a_segment_scatter_writes_the_row_its_segments_make() {
    let cases = [
        case(Elem::BF16, [96, 8, 128], [8, 128], [0, 0], 37, 4),
        case(Elem::BF16, [64, 8, 128], [8, 128], [0, 0], 16, 1),
        case(Elem::BF16, [64, 4, 64], [4, 96], [0, 32], 63, 8),
        case(Elem::F32, [64, 4, 64], [4, 64], [0, 0], 0, 2),
        case(Elem::F32, [40, 3, 32], [40, 64], [36, 32], 33, 3),
        case(Elem::BF16, [32, 32, 32], [32, 32], [0, 0], 5, 1),
        case(Elem::BF16, [32, 2, 32], [32, 32], [16, 0], 31, 1),
    ];
    for c in &cases {
        let [got, want] = written(c, |_| {}).unwrap();
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(
            differing, 0,
            "{:?} {:?} at {} on {} units",
            c.elem, c.shape, c.position, c.units
        );
    }
}

/// The negative controls: the same jobs with every record counting all the block's indices
/// (the record's last-index rule then writes the last segment alone), and with B's index
/// copies taken away (the records' indices past the first are out of range: `DOMAIN`).
#[test]
fn a_segment_scatter_needs_its_counts_and_its_index_copies() {
    let c = case(Elem::BF16, [64, 8, 128], [8, 128], [0, 0], 37, 4);
    let all_counts = |jobs: &mut Vec<Job>| {
        for job in jobs.iter_mut() {
            let Step::Transfer { batches, .. } = &mut job[0] else {
                unreachable!()
            };
            for e in batches[0].write.iter_mut() {
                if e[0] == record::SCATTER_ROWS {
                    e[2] = 8;
                    e[7] &= record::SCATTER_ROWS_BF16;
                }
            }
        }
    };
    let [got, want] = written(&c, all_counts).unwrap();
    let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 7 * 128, "only the last segment written");
    let no_copies = |jobs: &mut Vec<Job>| {
        for job in jobs.iter_mut() {
            let Step::Transfer { batches, .. } = &mut job[0] else {
                unreachable!()
            };
            batches[0].read.retain(|e| e[0] != op::COPY_WORDS);
        }
    };
    assert_eq!(
        written(&c, no_copies).err(),
        Some(tt_isa::dm::error::DOMAIN)
    );
}

/// What it does not take is refused by name: more than one index, a segment not whole tiles,
/// segments that do not fill the row, rows across a tile row, a block off a tile column,
/// mixed elements.
#[test]
fn a_segment_scatter_refuses_what_it_does_not_take() {
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let dst = DramTensor::alloc_elem(&mut alloc, 64, 256, Elem::BF16).unwrap();
    let one = DramTensor::alloc_elem(&mut alloc, 1, 1, Elem::I32).unwrap();
    let two = DramTensor::alloc_elem(&mut alloc, 2, 1, Elem::I32).unwrap();
    let v = DramTensor::alloc_elem(&mut alloc, 64, 160, Elem::BF16).unwrap();
    let f = DramTensor::alloc_elem(&mut alloc, 8, 32, Elem::F32).unwrap();
    let cases = [
        (&two, &v, [0, 0], [2, 128]),
        (&one, &v, [0, 0], [16, 16]),
        (&one, &v, [0, 0], [4, 32]),
        (&one, &v, [31, 0], [2, 128]),
        (&one, &v, [0, 16], [2, 128]),
        (&one, &f, [0, 0], [8, 32]),
    ];
    for (index, tensor, at, dims) in cases {
        let values = BlockOperand { tensor, at, dims };
        assert!(
            scatter_row_segments_jobs(&dst, index, values, 4).is_err(),
            "{dims:?} at {at:?}"
        );
    }
}

/// [`dense_blocks`] deals every tile once, a unit's run at most one tile longer than
/// another's, each block inside one tile row and one slot and at most `wmax` wide.
#[test]
fn dense_blocks_deal_every_tile_once_evenly() {
    for (grid, units, wmax) in [
        ([32, 64], 120, 32),
        ([32, 72], 120, 32),
        ([33, 1], 120, 32),
        ([1, 64], 120, 11),
        ([2, 35], 7, 5),
        ([3, 2], 1, 32),
    ] {
        let [rt, ct] = grid;
        let mut seen = vec![0u8; rt * ct];
        let mut sizes = Vec::new();
        for unit in dense_blocks(grid, units, wmax) {
            let mut n = 0;
            for DenseBlock { tr, j0, w } in unit {
                assert!(
                    (1..=wmax).contains(&w) && j0 + w <= ct && tr < rt,
                    "{grid:?}"
                );
                assert_eq!(j0 / 32, (j0 + w - 1) / 32, "{grid:?}: a block across slots");
                for j in j0..j0 + w {
                    seen[tr * ct + j] += 1;
                }
                n += w;
            }
            sizes.push(n);
        }
        assert!(seen.iter().all(|&s| s == 1), "{grid:?} {units} {wmax}");
        let (lo, hi) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
        assert!(hi - lo <= 1, "{grid:?}: runs of {lo} to {hi}");
    }
}

/// A table's datum `(r, c)`, as the host emulation below names it: never zero, never a
/// header's.
fn datum_id(r: usize, c: usize) -> u32 {
    1 + (r * 65_536 + c) as u32
}

/// GDDR words written by NC, as `(channel, offset)` to what they hold, from
/// [`DenseBuild::Mover`] jobs run on the host over a table whose tile words hold
/// [`datum_id`]s: B's `READ`s and `UNTILIZE`s (`op::UNTILIZE`'s documented mapping, the
/// mover's own in `step58_tile_layout`) into one L1, then NC's `WRITE`s. Panics on any other
/// entry, or a GDDR word written twice.
fn run_dense_mover(table: &DramTensor, jobs: &[Job]) -> HashMap<(u32, u64), u32> {
    let mut gddr: HashMap<(u32, u64), u32> = HashMap::new();
    let [rt, ct] = table.grid();
    for tr in 0..rt {
        for j in 0..ct {
            let t = table.tile(tr, j);
            let ch = t.channel().index() as u32;
            // The header: not a datum.
            for k in 0..TILE_DATA / 4 {
                gddr.insert((ch, t.offset() + 4 * k), 0);
            }
            for i in 0..32 {
                for c in 0..32 {
                    let at = t.offset() + TILE_DATA + 4 * face_index(i, c) as u64;
                    gddr.insert((ch, at), datum_id(32 * tr + i, 32 * j + c));
                }
            }
        }
    }
    let mut l1: HashMap<u32, u32> = HashMap::new();
    let mut out: HashMap<(u32, u64), u32> = HashMap::new();
    for job in jobs {
        let [Step::Transfer { batches, depth, .. }] = &job[..] else {
            panic!("the mover form is one transfer a job");
        };
        assert_eq!(*depth, 2);
        for b in batches {
            for e in &b.read {
                match e[0] {
                    op::READ => {
                        assert_eq!(e[5] % 4, 0);
                        for k in 0..e[5] / 4 {
                            // A slot's bytes past its datums hold nothing the copy keeps.
                            let at = (e[1], e[3] as u64 + 4 * k as u64);
                            let v = gddr.get(&at).copied().unwrap_or(0);
                            l1.insert(e[4] + 4 * k, v);
                        }
                    }
                    op::UNTILIZE => {
                        assert_eq!(e[4], 0, "every row and column valid");
                        for i in 0..32u32 {
                            for c in 0..32u32 {
                                let from = e[3] + 4 * face_index(i as usize, c as usize) as u32;
                                let v = *l1.get(&from).expect("an untilize of what B read");
                                l1.insert(e[1] + i * e[2] + 4 * c, v);
                            }
                        }
                    }
                    other => panic!("a read entry {other:#x}"),
                }
            }
            for e in &b.write {
                assert_eq!(e[0], op::WRITE, "NC only writes");
                assert_eq!(e[3] % 64, e[4] % 64, "a write's two ends congruent mod 64");
                for k in 0..e[5] / 4 {
                    let v = *l1.get(&(e[4] + 4 * k)).expect("a write of what B laid out");
                    let at = (e[1], e[3] as u64 + 4 * k as u64);
                    assert!(out.insert(at, v).is_none(), "{at:?} written twice");
                }
            }
        }
    }
    out
}

/// Today's place of every datum of `table`'s whole tile columns, `(channel, offset)`: row `r`'s
/// tile column `j` at slot `(r, j / 32)`, datums `32 (j % 32)..` (the layout the face-row copy
/// wrote and every consumer reads).
fn todays_places(table: &DramTensor, dense: &DramTensor) -> HashMap<(u32, u64), u32> {
    let ct = table.grid()[1];
    let mut want = HashMap::new();
    for r in 0..table.rows {
        for c in 0..32 * ct {
            let to = dense.tile(r, c / 1024);
            let at = to.offset() + TILE_DATA + 4 * (c % 1024) as u64;
            want.insert((to.channel().index() as u32, at), datum_id(r, c));
        }
    }
    want
}

/// The new copy's lists put every datum of the table's whole tile columns exactly once, in
/// today's place, and write nothing else: ragged rows and columns, a 1-column table of a
/// ragged 33 tile rows (a pick weights' select), a table of 35 tile columns (two slots, the
/// last ragged), Inkling's chunk (`[128, 2304]`: 72 tile columns, three slots, the last of 8)
/// and Qwen4's (`[1024, 2048]`), on 1, 7 and 120 units. The packer form's B and NC lists are
/// the mover form's, entry for entry, with the mover's `UNTILIZE`s replaced by one copy kernel
/// a block in alternating halves. The negative control: a block's tiles shifted a column put
/// datums elsewhere wherever a block is wider than one tile.
#[test]
fn dense_rows_lists_put_every_datum_once_in_today_s_place() {
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    for (rows, cols, units) in [
        (4usize, 70usize, 1usize),
        (4, 70, 7),
        (33, 64, 7),
        (3, 1100, 7),
        (1025, 1, 120),
        (128, 2304, 120),
        (1024, 2048, 120),
    ] {
        let what = format!("[{rows}, {cols}] on {units} units");
        let table = DramTensor::alloc(&mut alloc, rows, cols).unwrap();
        let ct = table.grid()[1];
        let dense =
            DramTensor::alloc_elem(&mut alloc, rows * 32, ct.div_ceil(32) * 32, Elem::F32).unwrap();
        let mover = dense_rows_jobs(&table, &dense, units, DenseBuild::Mover).unwrap();
        let got = run_dense_mover(&table, &mover);
        let want = todays_places(&table, &dense);
        assert_eq!(got.len(), want.len(), "{what}: words written");
        for (at, v) in &want {
            assert_eq!(got.get(at), Some(v), "{what}: {at:?}");
        }
        // The packer form: the same reads and writes, a kernel where the untilizes were.
        let packer = dense_rows_jobs(&table, &dense, units, DenseBuild::Packer).unwrap();
        assert_eq!(packer.len(), mover.len(), "{what}");
        for (p, m) in packer.iter().zip(&mover) {
            let [Step::Transfer { batches, .. }] = &m[..] else {
                unreachable!()
            };
            assert_eq!(p.len(), 3 * batches.len(), "{what}");
            for (b, (block, batch)) in p.chunks(3).zip(batches).enumerate() {
                let [Step::List { entries: g, .. }, Step::Kernel { half, init, .. }, Step::List { entries: s, .. }] =
                    block
                else {
                    panic!("{what}: a block is a gather, a kernel and a scatter");
                };
                let reads: Vec<_> = batch
                    .read
                    .iter()
                    .filter(|e| e[0] != op::UNTILIZE)
                    .copied()
                    .collect();
                assert_eq!(g, &reads, "{what}");
                assert_eq!(s, &batch.write, "{what}");
                assert_eq!(*half, Some((b % 2) as u8), "{what}");
                assert_eq!(init.len(), 2, "{what}");
            }
        }
        // The control: blocks wider than a tile put their datums elsewhere.
        let shifted = dense_rows_jobs_shifted(&table, &dense, units, DenseBuild::Mover, 1).unwrap();
        let moved = run_dense_mover(&table, &shifted);
        let wrong = want
            .iter()
            .filter(|(at, v)| moved.get(at) != Some(v))
            .count();
        let [rt, _] = table.grid();
        let wide = dense_blocks([rt, ct], units, DENSE_WIDTH_MAX)
            .iter()
            .flatten()
            .any(|b| b.w > 1);
        if wide {
            assert!(wrong > 0, "{what}: the shifted control matched");
        } else {
            assert_eq!(wrong, 0, "{what}: one-tile blocks have nowhere to shift");
        }
    }
}

/// The copy's role programs fit a program slot at every width, and their semaphores balance:
/// T0 takes `free` and posts `unpacked` once a tile, T2 the reverse.
#[test]
fn dense_rows_kernels_fit_and_balance() {
    let (wmax, plan) = dense_width().unwrap();
    assert_eq!(
        wmax, DENSE_WIDTH_MAX,
        "the widest block fits the full arena"
    );
    // No more of a unit's arena than the face-row copy's 64 staged slots.
    assert!(plan.bytes <= 64 * TILE_SLOT, "{} bytes", plan.bytes);
    for w in 1..=wmax {
        for half in &plan.halves {
            let roles = dense_roles(w, half, &plan.sems, 0).unwrap();
            for r in &roles {
                assert!(r.len() <= tt_isa::mailbox::PROGRAM_MAX as usize);
                assert!(
                    crate::program_cache::admitted(r.len()),
                    "w {w}: {}",
                    r.len()
                );
            }
        }
    }
}

/// Entry counts of the dense-rows copy before (face rows: 64 writes and 32 reads of a face
/// and a row a source tile) and after (each tile read once, a row's piece of a slot a write),
/// at Qwen4's 1,024-row chunk (`[1024, 2048]`) and Inkling's 128 (`[128, 2304]`), on 120
/// units: the busiest unit's B and NC entries and the totals, and the L1 a unit takes. Prints;
/// `cargo test -p tt-kernels --lib dense_rows_census -- --ignored --nocapture`.
#[test]
#[ignore = "a census: prints entry counts, checks nothing"]
fn dense_rows_census() {
    let units = 120;
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    // Per unit: B entries, NC entries, kernels, bytes read, bytes written.
    let census = |jobs: &[Job]| -> Vec<[usize; 5]> {
        let mut per = vec![[0usize; 5]; units.min(jobs.len())];
        for (j, job) in jobs.iter().enumerate() {
            let c = &mut per[j % units];
            let side = |entries: &[[u32; 8]], c: &mut [usize; 5]| {
                for e in entries {
                    match e[0] {
                        op::READ => {
                            c[0] += 1;
                            c[3] += e[5] as usize;
                        }
                        op::WRITE => {
                            c[1] += 1;
                            c[4] += e[5] as usize;
                        }
                        _ => c[0] += 1,
                    }
                }
            };
            for step in job {
                match step {
                    Step::List { entries, .. } => side(entries, c),
                    Step::Kernel { .. } => c[2] += 1,
                    Step::Transfer { batches, .. } => {
                        for b in batches {
                            side(&b.read, c);
                            side(&b.write, c);
                        }
                    }
                }
            }
        }
        per
    };
    let show = |what: &str, per: &[[usize; 5]]| {
        let b = per.iter().max_by_key(|c| c[0]).unwrap();
        let nc = per.iter().max_by_key(|c| c[1]).unwrap();
        let sum = |k: usize| per.iter().map(|c| c[k]).sum::<usize>();
        println!(
            "{what}: {} units; busiest B {} entries ({} B read), busiest NC {} writes ({} B); \
             kernels a unit up to {}; total B {}, NC {}, read {} B, written {} B",
            per.len(),
            b[0],
            b[3],
            nc[1],
            nc[4],
            per.iter().map(|c| c[2]).max().unwrap(),
            sum(0),
            sum(1),
            sum(3),
            sum(4)
        );
    };
    for (rows, cols) in [(1024usize, 2048usize), (128, 2304)] {
        let table = DramTensor::alloc(&mut alloc, rows, cols).unwrap();
        let ct = table.grid()[1];
        let dense =
            DramTensor::alloc_elem(&mut alloc, rows * 32, ct.div_ceil(32) * 32, Elem::F32).unwrap();
        // Before: today's copy as it was built (`face_row_jobs`, units over its items).
        let before = crate::tensor::face_row_jobs(
            &table,
            rows * ct,
            |item| (item / ct, item % ct),
            |item, half| {
                let (r, j) = (item / ct, item % ct);
                let at = TILE_DATA + (j % 32) as u64 * 128 + half * 64;
                Some((dense.tile(r, j / 32), at))
            },
            None,
            units,
            "rows laid dense",
        )
        .unwrap();
        show(
            &format!("[{rows}, {cols}] before (face rows)"),
            &census(&before),
        );
        for how in [DenseBuild::Mover, DenseBuild::Packer] {
            let jobs = dense_rows_jobs(&table, &dense, units, how).unwrap();
            show(&format!("[{rows}, {cols}] after ({how:?})"), &census(&jobs));
        }
    }
    let (w, bytes) = dense_rows_l1().unwrap();
    let arena = crate::l1::arena();
    println!(
        "L1: blocks of up to {w} tile columns, {bytes} bytes a unit (two halves) of the \
         arena's {}",
        arena.end - arena.base
    );
}
