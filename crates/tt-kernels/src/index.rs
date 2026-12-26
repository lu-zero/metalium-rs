//! B copies selected raw datums using checked resident indices; no arithmetic.
use crate::tensor::{
    runs, DramTensor, Elem, Job, Pad, Placement, Result, Step, TensorError, TransferBatch,
};
use tt_isa::dm::{fill, op, record, TILE_DATA, TILE_SLOT};

pub(crate) fn jobs(
    input: &Placement,
    indices: &DramTensor,
    output: &Placement,
    [rows, cols]: [usize; 2],
    bytes: u32,
) -> Result<Vec<Job>> {
    indices.expect("resident gather indices", Elem::I32)?;
    if rows == 0
        || rows > 32
        || cols == 0
        || cols > i32::MAX as usize
        || [indices.rows, indices.cols] != [rows, 1]
    {
        return Err(TensorError::Shape(
            "resident gather needs a bounded row batch and one index per row".into(),
        ));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("resident indices", TILE_SLOT, 64, 0..1);
    let src = req.scratch("indexed source tile", TILE_SLOT, 64, 0..1);
    let dst = req.scratch("indexed output tile", TILE_SLOT, 64, 0..1);
    let zero = req.scratch("indexed output initialization", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, src, dst, zero) = (
        layout.addr(idx),
        layout.addr(src),
        layout.addr(dst),
        layout.addr(zero),
    );
    let transfer = |range: tt_isa::dram::DramRange, at, read| {
        [
            if read { op::READ } else { op::WRITE },
            range.channel().index() as u32,
            0,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    let mut batches = Vec::new();
    for tile in 0..cols.div_ceil(32) {
        let mut read = vec![transfer(indices.tile(0, 0), idx, true)];
        if tile == 0 {
            let half = bytes == 2;
            read.push([
                if half { op::FILL_HALFWORDS } else { op::FILL },
                0,
                1 | (1 << 8),
                zero as u32,
                0,
                0,
                0,
                0,
            ]);
            read.push([
                if half {
                    op::COPY_HALFWORDS
                } else {
                    op::COPY_WORDS
                },
                (zero + TILE_DATA + u64::from(bytes)) as u32,
                (dst + TILE_DATA) as u32,
                1024,
                0,
                bytes,
                0,
                0,
            ]);
        } else {
            read.push(transfer(output.slot(0), dst, true));
        }
        read.push(transfer(input.slot(tile), src, true));
        read.push([
            op::INDEX_PICK,
            idx as u32,
            src as u32,
            dst as u32,
            cols as u32,
            (tile * 32) as u32,
            rows as u32,
            bytes,
        ]);
        batches.push(TransferBatch {
            read,
            write: vec![transfer(output.slot(0), dst, false)],
        });
    }
    Ok(vec![vec![Step::Transfer {
        what: "resident indexed copies",
        depth: 1,
        batches,
    }]])
}

/// Most indices a row [`pick_many_jobs`] takes (its L1 holds two tiles an index column).
pub const PICK_MANY_MAX: usize = 16;

/// The list entries one [`pick_many_jobs`] batch takes for a block of `rows` rows (at most 32),
/// `cols` columns and `k` indices a row: the indices' read and the output's zeroing, each index
/// column copied in and out (a copy a face's rows), and each source tile's read and `k` picks.
fn pick_many_entries(rows: usize, cols: usize, k: usize) -> usize {
    let halves = rows.min(32).div_ceil(16);
    3 + 2 * k * halves + cols.div_ceil(32) * (1 + k)
}

/// Whether [`crate::session::Session::pick_columns`] takes `k` indices a row of a `[rows, cols]`
/// input in one op: `k` 1 (any row), or 2 to [`PICK_MANY_MAX`] where a block's picks fit one
/// transfer batch (`tt_isa::dm::LIST_MAX`; at `k` 8, rows of up to 26 tiles).
pub fn picks_fit(rows: usize, cols: usize, k: usize) -> bool {
    k == 1
        || ((2..=PICK_MANY_MAX).contains(&k)
            && rows > 0
            && pick_many_entries(rows, cols, k) + 2 < tt_isa::dm::LIST_MAX as usize / 2)
}

/// `input[r, indices[r, j]]` into `output[r, j]` for a block of at most 32 rows and `k` (2 to
/// [`PICK_MANY_MAX`]) indices a row, one batch, raw 32-bit datums. The mover's `INDEX_PICK`
/// picks column 0 of its index tile into column 0 of its output, so each index column `j` is
/// copied to column 0 of a tile of its own first (`COPY_WORDS`, a face's rows a copy), picked
/// from every source tile into column 0 of another, then copied into column `j` of the output,
/// which starts zero. An index outside `0..cols` stops the mover (`DOMAIN`) at its first pick,
/// before the output is written, as [`jobs`]' do.
pub(crate) fn pick_many_jobs(
    input: &Placement,
    indices: &DramTensor,
    output: &Placement,
    [rows, cols]: [usize; 2],
) -> Result<Vec<Job>> {
    indices.expect("resident gather indices", Elem::I32)?;
    let k = indices.cols;
    let tiles = cols.div_ceil(32);
    if rows == 0
        || rows > 32
        || cols == 0
        || cols > i32::MAX as usize
        || k < 2
        || !picks_fit(rows, cols, k)
        || indices.rows != rows
    {
        return Err(TensorError::Shape(format!(
            "a pick of {k} columns a row from [{rows}, {cols}]: up to 32 rows, 2 to \
             {PICK_MANY_MAX} indices a row, one transfer batch's picks"
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("resident indices", TILE_SLOT, 64, 0..1);
    let src = req.scratch("indexed source tile", TILE_SLOT, 64, 0..1);
    let out = req.scratch("indexed output tile", TILE_SLOT, 64, 0..1);
    let zero = req.scratch("indexed output initialization", TILE_SLOT, 64, 0..1);
    let column_idx: Vec<_> = (0..k)
        .map(|_| req.scratch("an index column", TILE_SLOT, 64, 0..1))
        .collect();
    let column_out: Vec<_> = (0..k)
        .map(|_| req.scratch("a picked column", TILE_SLOT, 64, 0..1))
        .collect();
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, src, out, zero) = (
        layout.addr(idx),
        layout.addr(src),
        layout.addr(out),
        layout.addr(zero),
    );
    let column_idx: Vec<u64> = column_idx.into_iter().map(|s| layout.addr(s)).collect();
    let column_out: Vec<u64> = column_out.into_iter().map(|s| layout.addr(s)).collect();
    let transfer = |range: tt_isa::dram::DramRange, at: u64, read| {
        [
            if read { op::READ } else { op::WRITE },
            range.channel().index() as u32,
            0,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    // Column `from` of tile `a`'s rows to column `to` of tile `b`, a face's rows a copy.
    let column = |a: u64, from: usize, b: u64, to: usize| {
        (0..rows.div_ceil(16)).map(move |half| {
            let at = |t: u64, c: usize| {
                (t + TILE_DATA + 4 * tt_isa::dm::face_index(16 * half, c) as u64) as u32
            };
            [
                op::COPY_WORDS,
                at(a, from),
                at(b, to),
                (rows - 16 * half).min(16) as u32,
                64,
                64,
                0,
                0,
            ]
        })
    };
    let mut read = vec![
        transfer(indices.tile(0, 0), idx, true),
        [op::FILL, 0, 1 | (1 << 8), zero as u32, 0, 0, 0, 0],
        [
            op::COPY_WORDS,
            (zero + TILE_DATA + 4) as u32,
            (out + TILE_DATA) as u32,
            1024,
            0,
            4,
            0,
            0,
        ],
    ];
    for (j, &c) in column_idx.iter().enumerate() {
        read.extend(column(idx, j, c, 0));
    }
    for tile in 0..tiles {
        read.push(transfer(input.slot(tile), src, true));
        for (&c, &o) in column_idx.iter().zip(&column_out) {
            read.push([
                op::INDEX_PICK,
                c as u32,
                src as u32,
                o as u32,
                cols as u32,
                (tile * 32) as u32,
                rows as u32,
                4,
            ]);
        }
    }
    for (j, &o) in column_out.iter().enumerate() {
        read.extend(column(o, 0, out, j));
    }
    Ok(vec![vec![Step::Transfer {
        what: "resident indexed copies",
        depth: 1,
        batches: vec![TransferBatch {
            read,
            write: vec![transfer(output.slot(0), out, false)],
        }],
    }]])
}

/// Output tile columns a [`select_rows_jobs`] batch stages: each half of the
/// staging holds this many tiles (about 100 KB), and the two halves alternate
/// so NC writes one out while B reads the next.
const SELECT_TILES: usize = 24;

/// The tiles of one [`select_taps_jobs`] batch, for an output of `rows` tile rows of `tiles`: a
/// batch is part of one row. As narrow as gives every unit a batch where the rows alone do not (a
/// decode step's one row of 64 tiles is 64 batches, not 3: a ragged batch fills its staged tiles'
/// other rows a word at a time, ~10 us a tile). Narrower where the unit with the most tiles then has
/// a tenth fewer: 65 rows of 16 on 120 units are 65 batches of 16, one a unit and 55 units idle, or
/// 1,040 of 1, 9 a unit. A tenth, since each batch reads its indices again and lengthens a trace.
fn select_width(tiles: usize, rows: usize, units: usize) -> usize {
    let (rows, units) = (rows.max(1), units.max(1));
    // The most a unit does, in quarter tiles: a batch's own reads are taken as one.
    let most = |w: usize| (rows * tiles.div_ceil(w)).div_ceil(units) * (4 * w + 1);
    let whole = tiles.div_ceil((units / rows).max(1)).clamp(1, SELECT_TILES);
    let best = (1..=whole).rev().min_by_key(|&w| most(w)).unwrap_or(whole);
    if 10 * most(best) <= 9 * most(whole) {
        best
    } else {
        whole
    }
}

/// Batches a job of [`select_rows_jobs`] may hold before the work is split
/// over more tiles than there are.
const SELECT_BATCHES: usize = 64;

/// A new `[n, table.cols]` tensor whose row `i` is row `indices[i]` of
/// `table`, bit for bit, `indices` an `[1, n]` I32 tensor on the card -- an
/// embedding's lookup, with no address built on the host: each batch reads
/// one tile of 32 indices and B's [`record::SELECT_ROWS`] turns them into
/// the table's face-row reads, so a lookup is `2 x` tile columns reads a
/// row, however many rows the table has. The job list depends on the shapes
/// alone (the index is read where it runs), so a trace replays it with the
/// indices it finds. An index outside `0..table.rows` stops the mover with
/// `DOMAIN` before it reads a datum.
///
/// `output`'s rows past `n` in its last tile row are zero (the batch's
/// `FILL`), its columns past `cols` are the table's.
///
/// With `block` (2, 4, 8 or 16; 1: as above) an index names that many rows, from a multiple of it
/// on: `output`, `[n block, table.cols]`, holds block `indices[i]` at rows `i block` on, each block
/// one read a face of a tile column (`record::select_rows_block`), and an index outside the
/// table's `table.rows / block` whole blocks is `DOMAIN`.
pub(crate) fn select_rows_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    block: usize,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    if indices.rows != 1 || !block.is_power_of_two() || block > 16 || table.rows < block {
        return Err(TensorError::Shape(format!(
            "blocks of {block} rows of [{}, {}] at [{}, {}] indices: 1, 2, 4, 8 or 16 rows, one \
             row of indices",
            table.rows, table.cols, indices.rows, indices.cols
        )));
    }
    select_taps_jobs(table, indices, table.rows / block, block, output, units)
}

/// Tile columns a [`select_dense_jobs`] batch gathers: each pick's are one 2 KB read.
const DENSE_TILES: usize = 16;

/// Whether a row select of `n` picks from a table of `rows` is faster through a dense copy of the
/// table ([`dense_rows_jobs`], [`select_dense_jobs`]) than by face rows: where a row is picked four
/// times or more on average. A tile column of one row costs B about 0.96 us to copy; of one pick,
/// about 0.36 us as two face rows (0.18 us each) and 0.1 us as a share of a tilize and a read
/// (card 0, `1797794375`, `1797795006`, `step58_tile_layout`).
pub fn dense_pays(n: usize, rows: usize) -> bool {
    n >= 4 * rows
}

/// A `[rows, cols]` table's rows laid dense ([`dense_rows_jobs`]' layout): its slots, `[rows,
/// ceil(ceil(cols / 32) / 32)]` tiles of 1,024 datums, row `r`'s 32-bit datums in order in the
/// slots of tile row `r`. Not a tensor of rows and columns: only [`select_dense_jobs`] reads it
/// (`Session::select_dense`). Made by a copy of a table (`Session::dense_rows`) or by a product
/// that writes its result so (`Session::matmul_grouped_dense`).
#[derive(Debug)]
pub struct DenseRows {
    slots: DramTensor,
    /// The table's rows and columns.
    pub rows: usize,
    pub cols: usize,
    /// What a row's datums past `cols`, to its last tile column's end, hold: the padding
    /// columns of a select from it.
    pub pad: Pad,
}

impl DenseRows {
    /// `slots` as the dense rows of a `[rows, cols]` table, F32, checked for shape.
    pub(crate) fn new(slots: DramTensor, rows: usize, cols: usize, pad: Pad) -> Result<DenseRows> {
        let ct = cols.div_ceil(32);
        if rows == 0
            || cols == 0
            || slots.grid() != [rows, ct.div_ceil(32)]
            || slots.elem != Elem::F32
        {
            return Err(TensorError::Shape(format!(
                "the dense rows of a [{rows}, {cols}] table: F32 slots [{rows}, {}] tiles, not \
                 {:?} [{}, {}]",
                ct.div_ceil(32),
                slots.elem,
                slots.grid()[0],
                slots.grid()[1]
            )));
        }
        Ok(DenseRows {
            slots,
            rows,
            cols,
            pad,
        })
    }

    /// Its slots: storage, not a matrix.
    pub fn slots(&self) -> &DramTensor {
        &self.slots
    }

    /// Its slots, to keep as a tensor (a backend's buffer) or free; [`DenseRows::from_slots`]
    /// takes them back.
    pub fn into_slots(self) -> DramTensor {
        self.slots
    }

    /// Slots that [`DenseRows::into_slots`] gave, taken back as the dense rows of the `[rows,
    /// cols]` table they were, whose padding columns hold what `pad` says. The shape is checked;
    /// that they are a table's dense rows is the caller's word.
    pub fn from_slots(slots: DramTensor, rows: usize, cols: usize, pad: Pad) -> Result<DenseRows> {
        DenseRows::new(slots, rows, cols, pad)
    }
}

/// How [`dense_rows_jobs`] lays a block's source tiles out as rows in L1 (`Session::dense_rows`
/// chooses by transport). Either way B reads each source tile once and NC writes each row's
/// piece of a slot in one write; only who untilizes differs, so the bytes are the same.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DenseBuild {
    /// B untilizes each tile into the block (`op::UNTILIZE`, ~2.6 us a tile on the card,
    /// `step58_tile_layout`): no kernel. What ttsim runs, since it refuses the packer untilize
    /// (divergence rows 111, 112); on the card, the packer form's cross-check.
    Mover,
    /// A copy kernel untilizes: T0 unpacks each tile into `Dst` (`datapath::unpack_tile_to_dst`),
    /// T2 packs it as 32 row-major rows at its column of the block
    /// (`datapath::pack_rows_untilized`, `step369_pack_rows` on card 0); no math. Silicon only.
    Packer,
}

/// A [`dense_rows_jobs`] control ([`probe_dense_rows`]): a negative control for its gates.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseRowsProbe {
    /// The copy as built.
    Off = 0,
    /// Each block's tile `c` lands at column `c + 1` of the block, its last at column 0
    /// (**results wrong** wherever a block is wider than one tile).
    ColumnShifted = 1,
}

static PROBE_DENSE_ROWS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Turn a [`dense_rows_jobs`] control on, or off with [`DenseRowsProbe::Off`]. Process-wide; a
/// gate's negative control only.
#[doc(hidden)]
pub fn probe_dense_rows(p: DenseRowsProbe) {
    PROBE_DENSE_ROWS.store(p as u8, std::sync::atomic::Ordering::SeqCst);
}

fn probing_dense_rows() -> DenseRowsProbe {
    match PROBE_DENSE_ROWS.load(std::sync::atomic::Ordering::SeqCst) {
        1 => DenseRowsProbe::ColumnShifted,
        _ => DenseRowsProbe::Off,
    }
}

/// The `Dst` rows of [`DenseBuild::Packer`]'s two tiles in flight, so T0 unpacks the next tile
/// into one while T2 packs the last from the other: rows 0 and 64, where the card has unpacked FP32
/// tiles and packed them untilized (`step369_pack_rows`, its tile from row 64) and where the dense
/// combine keeps its two (`tensor::combine_dense_jobs`).
const DENSE_DST_ROWS: [u32; 2] = [0, crate::datapath::TILE_DST_ROWS];

/// One half of [`dense_rows_jobs`]' double-buffered staging: the block's source tiles (`tiles`,
/// a slot each) and its rows (`rows`: row 0's first datum, `TILE_DATA` mod 64 as a slot's
/// datums are in GDDR, so that each row's write has its two ends congruent mod 64; rows `128 w`
/// bytes apart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DenseHalf {
    tiles: u64,
    rows: u64,
}

/// [`dense_rows_jobs`]' L1 for blocks of up to `w` tile columns: two halves, and the copy
/// kernel's two semaphores (`unpacked`: T0 -> T2, a tile in `Dst`; `free`: T2 -> T0, a `Dst`
/// place packed, starting at the places).
#[derive(Clone, Debug)]
struct DensePlan {
    halves: [DenseHalf; 2],
    sems: [tt_isa::sync::Semaphore; 2],
    init: Vec<crate::runtime::SemaphoreInit>,
    /// Bytes of the arena it takes: from the arena's base to its highest buffer's end.
    bytes: u64,
}

/// [`DensePlan`] for blocks of `w` tile columns placed in the arena; `None` where it does not
/// fit. Both forms take the same plan, so their B and NC lists are the same entry for entry.
fn dense_plan(w: usize) -> Option<DensePlan> {
    const NAMES: [[&str; 2]; 2] = [
        ["dense rows tiles 0", "dense rows block 0"],
        ["dense rows tiles 1", "dense rows block 1"],
    ];
    let mut req = crate::l1::Requirements::new(1);
    let block = 32 * 128 * w as u64;
    let bufs = NAMES.map(|[tiles, rows]| {
        [
            req.scratch(tiles, w as u64 * TILE_SLOT, 64, 0..1),
            req.scratch(rows, block + 64, 64, 0..1),
        ]
    });
    let sems = [
        req.semaphore("dense rows unpacked", 0, 0..1),
        req.semaphore("dense rows Dst free", DENSE_DST_ROWS.len() as u8, 0..1),
    ];
    let arena = crate::l1::arena();
    let plan = req.plan(arena).ok()?;
    let top = bufs
        .iter()
        .flat_map(|[tiles, rows]| {
            [
                plan.addr(*tiles) + w as u64 * TILE_SLOT,
                plan.addr(*rows) + block + 64,
            ]
        })
        .max()?;
    let halves = bufs.map(|[tiles, rows]| DenseHalf {
        tiles: plan.addr(tiles),
        rows: plan.addr(rows) + TILE_DATA,
    });
    // The mover does not check a list's slots against the data arena: this does.
    let inside = halves.iter().all(|h| {
        tt_isa::l1::DATA.contains(h.tiles, w as u64 * TILE_SLOT)
            && tt_isa::l1::DATA.contains(h.rows, block)
    });
    inside.then(|| DensePlan {
        halves,
        sems: sems.map(|s| plan.semaphore(s)),
        init: plan.semaphore_init(),
        bytes: top - arena.base,
    })
}

/// The widest block [`dense_rows_jobs`] takes: 16 tile columns, rows of 2 KB. Its two halves
/// take 264,320 B of the arena, under the 266,240 B of the 64 staged slots the face-row copy it
/// replaced took, so the copy needs no more of a unit's arena than before (a residency plan's
/// region is sized by the highest need of the ops it spans, `crate::trace::OpRecord::l1_need`).
/// At Qwen4's chunk a unit's run is ~17 tiles, so wider blocks would save a block a unit at most.
pub const DENSE_WIDTH_MAX: usize = 16;

/// The widest block of [`dense_rows_jobs`] (at most [`DENSE_WIDTH_MAX`] tile columns) whose two
/// halves fit the arena, and its plan; `None` where not even one column fits. Only the plan it
/// returns is noted as planned: wider ones were refused.
fn dense_width() -> Option<(usize, DensePlan)> {
    (1..=DENSE_WIDTH_MAX)
        .rev()
        .find_map(|w| dense_plan(w).map(|p| (w, p)))
}

/// What [`dense_rows_jobs`] needs of L1 a unit, bytes, and its widest block: the planner's own
/// answer for this thread's arena.
pub fn dense_rows_l1() -> Option<(usize, u64)> {
    dense_width().map(|(w, p)| (w, p.bytes))
}

/// One block of [`dense_rows_jobs`]: the table's tile row `tr`, tile columns `j0..j0 + w`, within
/// one slot (32 tile columns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DenseBlock {
    tr: usize,
    j0: usize,
    w: usize,
}

/// [`dense_rows_jobs`]' blocks, unit by unit: the `[tile rows, tile columns]` table's tiles in
/// row-major order dealt as evenly as integer division allows (a unit's run at most one tile
/// longer than another's: `runs`), each unit's run cut where a tile row or a slot ends, and each
/// piece into as few blocks of at most `wmax` columns as it takes, as even as integer division
/// allows.
fn dense_blocks([rt, ct]: [usize; 2], units: usize, wmax: usize) -> Vec<Vec<DenseBlock>> {
    runs(rt * ct, units, rt * ct)
        .into_iter()
        .map(|run| {
            let mut blocks = Vec::new();
            let mut at = run.start;
            while at < run.end {
                let (tr, j) = (at / ct, at % ct);
                let end = run.end.min(tr * ct + ct).min(tr * ct + (j / 32 + 1) * 32);
                let len = end - at;
                let pieces = len.div_ceil(wmax);
                let mut j0 = j;
                for p in 0..pieces {
                    let w = len / pieces + usize::from(p < len % pieces);
                    blocks.push(DenseBlock { tr, j0, w });
                    j0 += w;
                }
                at = end;
            }
            blocks
        })
        .collect()
}

/// The role programs of one [`DenseBuild::Packer`] block of `w` tiles staged in `half`: T0
/// unpacks tile `c` into `Dst` ([`DENSE_DST_ROWS`] in turn), T2 packs it untilized as the 32
/// rows of the block's column `c` (`at` = row 0's first datum + `128 c`, rows `128 w` apart),
/// T1 nothing. `free` (a `Dst` place is packed: T2 -> T0) and `unpacked` (a tile is in `Dst`:
/// T0 -> T2); a run leaves each where it found it. `shift` the probe's column shift.
fn dense_roles(
    w: usize,
    half: &DenseHalf,
    sems: &[tt_isa::sync::Semaphore; 2],
    shift: usize,
) -> Result<[Vec<tt_isa::isa::Instruction>; 3]> {
    use crate::datapath as dp;
    use tt_isa::backend::{self, Before, ConfigWords};
    use tt_isa::sync::{self, Unit};
    let [unpacked, free] = *sems;
    let pitch = (w * 128) as u32;
    let dst = |c: usize| DENSE_DST_ROWS[c % DENSE_DST_ROWS.len()];

    let mut unpack = dp::thread_config();
    unpack.extend(dp::clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    dp::tile_unpack_config(&mut words, half.tiles);
    // `Dst` FP32 before the first unpack into it, not only from T2's pack configuration (which
    // writes the same word, the same value): a unit's last op may have left it 16-bit (a BF16
    // pack), and T0 runs ahead of T2.
    words
        .set(tt_isa::cfg::generated::alu::ALU_ACC_CTRL_Fp32_enabled, 1)
        .unwrap();
    unpack.extend(dp::config_program(&words));
    for c in 0..w {
        unpack.extend(sync::take(free, Before::UNPACKER));
        unpack.extend(dp::unpack_tile_to_dst(
            half.tiles + c as u64 * TILE_SLOT,
            dst(c),
        ));
        unpack.extend(sync::post_after(Unit::Unpacker0, unpacked));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let math = vec![dp::state_id()];

    let mut pack = vec![dp::state_id()];
    for c in 0..w {
        pack.extend(sync::take(unpacked, Before::PACKER));
        let at = half.rows + ((c + shift) % w * 128) as u64;
        let mut words = ConfigWords::new();
        if c == 0 {
            dp::pack_rows_untilized_config(&mut words, at, pitch, dst(c), 1)
                .map_err(|e| TensorError::Shape(format!("a dense rows copy's untilize: {e:?}")))?;
        } else {
            // The configuration stands; only the output and the `Dst` place move
            // (`pack_with_config` drains the last tile's `PACR`s first).
            words
                .set(
                    tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr,
                    dp::pack_dest_units(at),
                )
                .unwrap()
                .set(
                    tt_isa::cfg::generated::global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset,
                    dst(c),
                )
                .unwrap();
        }
        pack.extend(dp::pack_with_config(
            &words,
            &dp::pack_rows_untilized_body(1),
        ));
        pack.extend(sync::post_after(Unit::Packer, free));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    let code = [unpack, math, pack];
    for (t, c) in code.iter().enumerate() {
        if c.len() > tt_isa::mailbox::PROGRAM_MAX as usize {
            return Err(TensorError::Shape(format!(
                "a dense rows copy's role {t} program: {} words",
                c.len()
            )));
        }
    }
    Ok(code)
}

/// `table`'s rows laid dense: `[table.rows, s]` slots, `s = ceil(tile columns / 32)`, row `r`'s
/// 32-bit datums in order in the slots of tile row `r`, 1,024 each (row `r`'s tile column `j` at
/// slot `j / 32`, datums `32 (j % 32)..`). Its whole tile columns, so the padding past
/// `table.cols` goes along; a slot's datums past the table's last tile column are not written.
/// Not a tensor of rows and columns: only [`select_dense_jobs`] and the dense combine read it.
///
/// A block is a tile row of the table by up to `w` tile columns within one slot
/// ([`dense_blocks`]: each unit's run of the table's tiles, cut at tile rows and slots), the
/// blocks alternating two halves of L1 ([`dense_plan`]). Per block B reads its `w` source tiles
/// once each, they are laid out as 32 row-major rows of `128 w` bytes as `how` says
/// ([`DenseBuild`]), and NC writes each of the block's rows that the table has (rows past
/// `table.rows` are its padding) in one write, to its place in its slot. Data movement only, so
/// bit for bit either way.
pub(crate) fn dense_rows_jobs(
    table: &DramTensor,
    dense: &DramTensor,
    units: usize,
    how: DenseBuild,
) -> Result<Vec<Job>> {
    let shift = usize::from(probing_dense_rows() == DenseRowsProbe::ColumnShifted);
    dense_rows_jobs_shifted(table, dense, units, how, shift)
}

/// [`dense_rows_jobs`] with each block's tile `c` at column `(c + shift) % w`: `shift` 0 as
/// built, 1 its negative control ([`DenseRowsProbe::ColumnShifted`]).
fn dense_rows_jobs_shifted(
    table: &DramTensor,
    dense: &DramTensor,
    units: usize,
    how: DenseBuild,
    shift: usize,
) -> Result<Vec<Job>> {
    let (rows, [rt, ct]) = (table.rows, table.grid());
    if dense.grid() != [rows, ct.div_ceil(32)]
        || dense.elem != table.elem
        || table.format().slot_bytes() != TILE_SLOT
    {
        return Err(TensorError::Shape(
            "a dense copy of a 32-bit table has a slot a row for every 32 tile columns".into(),
        ));
    }
    let (wmax, plan) = dense_width().ok_or_else(|| {
        TensorError::Shape("a dense rows copy: one tile column's two halves do not fit".into())
    })?;
    let ports = tt_isa::dram::PORTS as u32;
    // The packer form's programs, a half and a width each, built once.
    type Roles = std::sync::Arc<[Vec<tt_isa::isa::Instruction>; 3]>;
    let mut programs: std::collections::BTreeMap<(usize, usize), Roles> = Default::default();
    let no_loops: std::sync::Arc<[Vec<crate::code::Loop>; 3]> = Default::default();
    let mut jobs = Vec::new();
    for unit in dense_blocks([rt, ct], units, wmax) {
        let mut job = Vec::new();
        let mut batches = Vec::new();
        for (b, DenseBlock { tr, j0, w }) in unit.into_iter().enumerate() {
            let h = b % 2;
            let half = plan.halves[h];
            let mut read: Vec<[u32; 8]> = (0..w)
                .map(|c| {
                    let src = table.tile(tr, j0 + c);
                    [
                        op::READ,
                        src.channel().index() as u32,
                        ((j0 + c) % tt_isa::dram::PORTS as usize) as u32,
                        src.offset() as u32,
                        (half.tiles + c as u64 * TILE_SLOT) as u32,
                        src.len() as u32,
                        0,
                        0,
                    ]
                })
                .collect();
            let pitch = w as u64 * 128;
            let column = |c: usize| half.rows + ((c + shift) % w) as u64 * 128;
            let valid = 32.min(rows - 32 * tr);
            let write: Vec<[u32; 8]> = (0..valid)
                .map(|i| {
                    let to = dense.tile(32 * tr + i, j0 / 32);
                    [
                        op::WRITE,
                        to.channel().index() as u32,
                        i as u32 % ports,
                        (to.offset() + TILE_DATA + (j0 % 32) as u64 * 128) as u32,
                        (half.rows + i as u64 * pitch) as u32,
                        pitch as u32,
                        0,
                        0,
                    ]
                })
                .collect();
            match how {
                DenseBuild::Mover => {
                    // Each waits for every move before it: the tiles are in.
                    read.extend((0..w).map(|c| {
                        [
                            op::UNTILIZE,
                            column(c) as u32,
                            pitch as u32,
                            (half.tiles + c as u64 * TILE_SLOT + TILE_DATA) as u32,
                            0,
                            0,
                            0,
                            0,
                        ]
                    }));
                    batches.push(TransferBatch { read, write });
                }
                DenseBuild::Packer => {
                    let roles = match programs.get(&(h, w)) {
                        Some(r) => r.clone(),
                        None => {
                            let r = std::sync::Arc::new(dense_roles(w, &half, &plan.sems, shift)?);
                            programs.insert((h, w), r.clone());
                            r
                        }
                    };
                    job.extend([
                        Step::List {
                            what: "rows laid dense",
                            entries: read,
                        },
                        Step::Kernel {
                            roles,
                            init: plan.init.clone(),
                            mop: Box::new([None; 3]),
                            loops: no_loops.clone(),
                            half: Some(h as u8),
                        },
                        Step::List {
                            what: "rows laid dense",
                            entries: write,
                        },
                    ]);
                }
            }
        }
        if !batches.is_empty() {
            job.push(Step::Transfer {
                what: "rows laid dense",
                depth: 2,
                batches,
            });
        }
        jobs.push(job);
    }
    Ok(jobs)
}

/// [`select_rows_jobs`] from `table`'s dense copy ([`dense_rows_jobs`]), bit for bit the same
/// output: each batch reads a tile of 32 indices and, for up to [`DENSE_TILES`] tile columns, each
/// pick's datums in one read ([`record::SELECT_ROWS_DENSE`]) into a row-major block, which B lays
/// out as tiles ([`op::TILIZE`]) and NC writes. `rows` the table's, which an index may not reach.
pub(crate) fn select_dense_jobs(
    dense: &DramTensor,
    rows: usize,
    indices: &DramTensor,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    indices.expect("resident row select indices", Elem::I32)?;
    let n = indices.cols;
    let [ort, ct] = output.grid();
    if indices.rows != 1
        || n == 0
        || output.rows != n
        || rows == 0
        || rows > i32::MAX as usize
        || dense.grid() != [rows, ct.div_ceil(32)]
        || output.elem != dense.elem
    {
        return Err(TensorError::Shape(
            "a row select from a dense copy needs [1, n] indices and an [n, cols] output of the \
             table's"
                .into(),
        ));
    }
    let block = DENSE_TILES as u64 * 32 * 128;
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row select index tile", TILE_SLOT, 64, 0..1);
    let rows_at = req.scratch("row select dense rows", block + 64, 64, 0..1);
    let slots = req.scratch(
        "row select staged tiles",
        2 * DENSE_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // A GDDR read's two ends are congruent mod 64, and a slot's datums start at `TILE_DATA`.
    let rows_at = layout.addr(rows_at) + TILE_DATA;
    // The mover does not check the record's slots against the data arena: this does.
    if !tt_isa::l1::DATA.contains(idx, TILE_SLOT)
        || !tt_isa::l1::DATA.contains(rows_at, block)
        || !tt_isa::l1::DATA.contains(stage, 2 * DENSE_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the row select's slots are outside the data arena".into(),
        ));
    }
    // As wide as leaves every unit a batch, a power of two so that none is in two slots.
    let width = ct
        .div_ceil((units.max(1) / ort.max(1)).max(1))
        .clamp(1, DENSE_TILES);
    let width = 1 << width.ilog2();
    let groups = ct.div_ceil(width);
    let dense_ref = dense.tensor_ref().encode();
    let batch = |b: usize, item: usize| {
        let (oi, j0) = (item / groups, item % groups * width);
        let cols = width.min(ct - j0);
        let count = 32.min(n - oi * 32) as u32;
        let first = stage + (b % 2 * DENSE_TILES) as u64 * TILE_SLOT;
        let range = indices.tile(0, oi);
        let mut read = vec![
            [
                op::READ,
                range.channel().index() as u32,
                0,
                range.offset() as u32,
                idx as u32,
                range.len() as u32,
                0,
                0,
            ],
            [
                record::SELECT_ROWS,
                idx as u32,
                count,
                rows as u32,
                (j0 / 32) as u32,
                cols as u32,
                rows_at as u32,
                record::SELECT_ROWS_DENSE | ((j0 % 32) as u32) << record::SELECT_ROWS_ASIDE_SHIFT,
            ],
        ];
        read.extend(dense_ref);
        let slot = |k: usize| first + k as u64 * TILE_SLOT + TILE_DATA;
        // Each waits for the reads before it; rows past `count` are zero.
        read.extend((0..cols).map(|k| {
            [
                op::TILIZE,
                (rows_at + k as u64 * 128) as u32,
                cols as u32 * 128,
                slot(k) as u32,
                fill::param(count, 32),
                0,
                0,
                0,
            ]
        }));
        let write = (0..cols)
            .map(|k| {
                let to = output.tile(oi, j0 + k);
                [
                    op::WRITE,
                    to.channel().index() as u32,
                    k as u32 % tt_isa::dram::PORTS as u32,
                    (to.offset() + TILE_DATA) as u32,
                    slot(k) as u32,
                    4096,
                    0,
                    0,
                ]
            })
            .collect();
        TransferBatch { read, write }
    };
    Ok(runs(ort * groups, units, SELECT_BATCHES)
        .into_iter()
        .map(|run| {
            vec![Step::Transfer {
                what: "row select from dense rows",
                depth: 2,
                batches: run.enumerate().map(|(b, item)| batch(b, item)).collect(),
            }]
        })
        .collect())
}

/// The columns of a [`select_taps_jobs`] output for `taps` taps of `table`:
/// every tap but the last a whole number of tile columns, so each tap's
/// first column is a tile's.
pub fn select_taps_cols(table_cols: usize, taps: usize) -> usize {
    (taps - 1) * table_cols.div_ceil(32) * 32 + table_cols
}

/// [`select_rows_jobs`] for several index rows at once: `indices` is a
/// `[taps, n]` I32 tensor and `output`, `[n, select_taps_cols(table.cols,
/// taps)]`, holds at row `i` the rows `indices[t][i]` of `table` side by side,
/// tap `t` from tile column `t * ct` (`ct` the table's tile columns) -- an
/// im2col's patch matrix when the table is an NHWC activation and the
/// indices its windows. A tap's columns past `table.cols` are the table's
/// padding, as the last tap's are.
///
/// `bound` is the number of rows an index may name: `table.rows`, or one more
/// when the table's first padding row is in its last tile row (`table.rows %
/// 32 != 0`) and the caller has made it zero, so a padding tap reads zeros.
///
/// Tap `t`'s index is row `t % 32` of its index tile: the record reads its 32
/// indices from row 0 of the slot at `idx_at`, so `idx_at` is moved by that
/// row's place in the face layout. A batch is one output tile row and up to
/// [`SELECT_TILES`] of its tiles; it reads the (at most two) index tiles its
/// taps are in, then one record a tap.
///
/// `block` is how many rows an index names (one tap: [`select_blocks_jobs`]), `bound` in blocks. An
/// output tile row's `32 / block` indices are then part of their tile's row, which `idx_at` is moved
/// to in the same way.
pub(crate) fn select_taps_jobs(
    table: &DramTensor,
    indices: &DramTensor,
    bound: usize,
    block: usize,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    indices.expect("resident row select indices", Elem::I32)?;
    let (taps, n) = (indices.rows, indices.cols);
    let [trt, ct] = table.grid();
    if n == 0
        || taps == 0
        || table.rows == 0
        || table.cols == 0
        || (block > 1 && taps > 1)
        || bound < table.rows / block
        || bound * block > trt * 32
        || bound * block > i32::MAX as usize
        || [output.rows, output.cols] != [n * block, select_taps_cols(table.cols, taps)]
        || output.elem != table.elem
    {
        return Err(TensorError::Shape(
            "a resident row select needs [taps, n] indices, a bound within the table's tile \
             rows and an [n, taps x cols] output of the table's"
                .into(),
        ));
    }
    // A BF16 table (roadmap W1, the BF16 lookup): its tiles staged at the FP32 slots' stride,
    // its rows of the other face-row parity read into an aside region first
    // (`record::SELECT_ROWS_BF16`), one for every record in turn: B finishes a record's copies
    // before it reads for the next.
    let half = match table.elem {
        Elem::BF16 => true,
        Elem::F32 | Elem::I32 | Elem::Bool => false,
        other => {
            return Err(TensorError::Elem {
                op: "a resident row select's table".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    let aside_bytes = if half && block == 1 {
        SELECT_TILES as u64 * 32 * 128
    } else {
        0
    };
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row select index tiles", 2 * TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "row select staged tiles",
        2 * SELECT_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let aside =
        (aside_bytes > 0).then(|| req.scratch("row select BF16 aside rows", aside_bytes, 64, 0..1));
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    let aside = aside.map_or(0, |a| layout.addr(a));
    // The mover does not check that `SELECT_ROWS`'s slots are in the data
    // arena (`record::SELECT_ROWS`); they come from its plan, and this is the
    // check that says so.
    if !tt_isa::l1::DATA.contains(idx, 2 * TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, 2 * SELECT_TILES as u64 * TILE_SLOT)
        || (aside_bytes > 0 && !tt_isa::l1::DATA.contains(aside, aside_bytes))
    {
        return Err(TensorError::Shape(
            "the row select's slots are outside the data arena".into(),
        ));
    }
    let ort = output.grid()[0];
    // One batch a tile row of the output and a group of its tap-major tiles: groups narrow
    // enough that the units share the tiles evenly ([`select_width`]).
    let tiles = taps * ct;
    let width = select_width(tiles, ort, units);
    let groups = tiles.div_ceil(width);
    let table_ref = table.tensor_ref().encode();
    let mut jobs = Vec::new();
    for run in runs(ort * groups, units, SELECT_BATCHES) {
        let batches = run
            .enumerate()
            .map(|(b, item)| {
                let (oi, g) = (item / groups, item % groups);
                let (k0, k1) = (g * width, ((g + 1) * width).min(tiles));
                let count = 32.min(n * block - oi * 32);
                let first = stage + (b % 2 * SELECT_TILES) as u64 * TILE_SLOT;
                // The first of this tile row's indices, in the index tile's row.
                let index_at = tt_isa::dm::face_index(0, oi % block * (32 / block)) as u64 * 4;
                // The index tile rows this group's taps are in: at most two,
                // as a group holds at most `SELECT_TILES` < 32 taps.
                let tile_rows = [k0 / ct / 32, (k1 - 1) / ct / 32];
                let mut read = Vec::new();
                for (s, &tr) in tile_rows.iter().enumerate() {
                    if s == 1 && tr == tile_rows[0] {
                        break;
                    }
                    let range = indices.tile(tr, oi / block);
                    read.push([
                        op::READ,
                        range.channel().index() as u32,
                        0,
                        range.offset() as u32,
                        (idx + s as u64 * TILE_SLOT) as u32,
                        range.len() as u32,
                        0,
                        0,
                    ]);
                }
                if count < 32 {
                    for k in 0..k1 - k0 {
                        let at = first + k as u64 * TILE_SLOT;
                        read.push([
                            if half { op::FILL_HALFWORDS } else { op::FILL },
                            0,
                            fill::param(count as u32, 32),
                            at as u32,
                            0,
                            0,
                            0,
                            0,
                        ]);
                    }
                }
                // One record a tap: its tile columns in this group.
                let mut k = k0;
                while k < k1 {
                    let (t, j0) = (k / ct, k % ct);
                    let j1 = ct.min(j0 + (k1 - k));
                    let slot = idx + if t / 32 == tile_rows[0] { 0 } else { TILE_SLOT };
                    let q = (t % 32) as u64;
                    let row = (q / 16 * 512 + q % 16 * 16) * 4;
                    read.push([
                        record::SELECT_ROWS,
                        (slot + row + index_at) as u32,
                        (count / block) as u32,
                        bound as u32,
                        j0 as u32,
                        (j1 - j0) as u32,
                        (first + (k - k0) as u64 * TILE_SLOT) as u32,
                        record::select_rows_block(block as u32)
                            | if half {
                                record::SELECT_ROWS_BF16
                                    | ((aside / 64) as u32) << record::SELECT_ROWS_ASIDE_SHIFT
                            } else {
                                0
                            },
                    ]);
                    read.extend(table_ref);
                    k += j1 - j0;
                }
                let write = (k0..k1)
                    .map(|k| {
                        let to = output.tile(oi, k);
                        let slot = first + (k - k0) as u64 * TILE_SLOT;
                        [
                            op::WRITE,
                            to.channel().index() as u32,
                            (k - k0) as u32 % tt_isa::dram::PORTS as u32,
                            (to.offset() + TILE_DATA) as u32,
                            (slot + TILE_DATA) as u32,
                            if half { 2048 } else { 4096 },
                            0,
                            0,
                        ]
                    })
                    .collect();
                TransferBatch { read, write }
            })
            .collect();
        jobs.push(vec![Step::Transfer {
            what: "resident row select",
            depth: 2,
            batches,
        }]);
    }
    Ok(jobs)
}

/// Tile columns a [`scatter_rows_jobs`] batch stages, as [`SELECT_TILES`].
const SCATTER_TILES: usize = 24;

/// The fewest indices a [`scatter_rows_jobs`] job writes when it splits one batch's indices
/// between jobs.
pub(crate) const SCATTER_SPLIT_ROWS: usize = 4;

/// What a row scatter promises where an index repeats ([`scatter_rows_jobs`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Repeats {
    /// The last one's row is written: past 32 indices, one unit holds every batch of a tile column.
    LastWins,
    /// No promise for that row, whose datums may come from any of its indices; every row named
    /// once is written exactly. The batches are then dealt over the units. For a caller whose
    /// repeats all name one spare row it writes itself afterwards (`Session::route_pages`).
    Unordered,
}

/// The most indices whose batches a session writes as one op after another ([`scatter_batches`]).
const SCATTER_BATCHED_ROWS: usize = 256;

/// Whether a scatter of `n` indices over `ct` tile columns, the last of equal ones winning, is
/// better as an op a batch of 32, one after another, than as one op whose every batch waits on a
/// unit a tile column: few batches, and units enough that a batch's own index ranges
/// ([`SCATTER_SPLIT_ROWS`]) take at least four times the columns'. Measured on narrow rows (a
/// draft's 128 head rows of 128 BF16 columns): 101 us a write as one op on four units, 9 us an op
/// of 32 rows on 32.
pub(crate) fn scatter_batches(n: usize, ct: usize, units: usize) -> bool {
    n > 32 && n <= SCATTER_BATCHED_ROWS && units.min(ct * 32 / SCATTER_SPLIT_ROWS) >= 4 * ct
}

/// The work [`scatter_rows_jobs`] can share between units, for a session to choose them by:
/// each job's tile columns, and for one batch of indices (32 or fewer) its index ranges too.
pub(crate) fn scatter_rows_work(dst: &DramTensor, n: usize, values_tiles: usize) -> usize {
    if n <= 32 {
        dst.grid()[1] * n.div_ceil(SCATTER_SPLIT_ROWS)
    } else {
        values_tiles
    }
}

/// `values`' rows written over rows of `dst` in place, `dst` row `indices[i]`
/// becoming `values` row `i` -- Burn's `scatter_nd` with `Assign` over whole
/// rows, a cache write at a position the card holds -- with no host address:
/// each batch reads one tile of 32 indices and the values' tile row, and NC's
/// [`record::SCATTER_ROWS`] turns them into the destination's face-row
/// writes. `indices` is a resident I32 tensor, `[1, n]` or (`column`) `[n,
/// 1]`, and `values` is `[n, dst.cols]` of `dst`'s element.
///
/// The job list depends on the shapes alone (the indices are read where they
/// run), so a trace replays it with the indices it finds. An index outside
/// `0..dst.rows` stops the mover with `DOMAIN` before that batch writes a
/// datum. When indices repeat, the last one's row is written, at any spread:
/// each job owns a group of tile columns for every index (no two units write
/// one address), its batches in index order, a batch's writes acknowledged
/// before the next batch's are issued (the writer's credit pop), and within a
/// batch the record writes a repeated row once, from its last index. With one
/// batch of indices (32 or fewer: a decode step's row a head), units left
/// over after the column groups split the indices into ranges, at least
/// [`SCATTER_SPLIT_ROWS`] each: every job reads every index, and a
/// repeated row is written only by the job whose range holds its last index
/// (`record::scatter_rows_range`), so still once.
///
/// That order keeps more than 32 indices of one tile column on one unit. Under
/// [`Repeats::Unordered`] the units past the column groups take runs of the batches instead, up
/// to one unit a batch. Units then write different rows of one tile, and neighbouring face rows
/// share a 64-byte GDDR word (a tile's data starts 16 bytes into one): writes of 64 bytes at
/// 16-byte congruence, as one unit's own through several ports.
pub(crate) fn scatter_rows_jobs(
    dst: &DramTensor,
    indices: &DramTensor,
    values: crate::tensor::BlockOperand<'_>,
    column: bool,
    repeats: Repeats,
    units: usize,
) -> Result<Vec<Job>> {
    // The values' block: whole tiles of its tensor, each tile read where it lies.
    if !crate::tensor::block_fits(values.tensor, values.at, values.dims) {
        return Err(TensorError::Shape(format!(
            "a row scatter's values: a [{}, {}] block at {:?} of a [{}, {}] tensor is not whole \
             tiles",
            values.dims[0], values.dims[1], values.at, values.tensor.rows, values.tensor.cols
        )));
    }
    let (v0, vt) = ([values.at[0] / 32, values.at[1] / 32], values.tensor);
    indices.expect("resident row scatter indices", Elem::I32)?;
    let n = if column { indices.rows } else { indices.cols };
    let one = if column { indices.cols } else { indices.rows };
    if !dst.placement.owned() {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    if n == 0
        || one != 1
        || dst.rows == 0
        || dst.cols == 0
        || dst.rows > i32::MAX as usize
        || values.dims != [n, dst.cols]
        || vt.elem != dst.elem
    {
        return Err(TensorError::Shape(format!(
            "a resident row scatter needs [1, n] or [n, 1] indices and [n, {}] values of {:?}: \
             got {:?} indices of [{}, {}] and [{}, {}] {:?} values",
            dst.cols,
            dst.elem,
            [indices.rows, indices.cols],
            indices.rows,
            indices.cols,
            values.dims[0],
            values.dims[1],
            vt.elem,
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("row scatter index tiles", 2 * TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "row scatter staged tiles",
        2 * SCATTER_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // The mover does not check that `SCATTER_ROWS`'s slots are in the data
    // arena (`record::SCATTER_ROWS`); they come from this plan, and this is
    // the check that says so.
    if !tt_isa::l1::DATA.contains(idx, 2 * TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, 2 * SCATTER_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the row scatter's slots are outside the data arena".into(),
        ));
    }
    let ct = dst.grid()[1];
    // Column groups, as many as there are units to share them (each a job):
    // a job holds every index batch of its columns, in order.
    let width = ct.div_ceil(units.max(1)).clamp(1, SCATTER_TILES);
    let groups = ct.div_ceil(width);
    // One batch: the units past the groups split its indices.
    let parts = if n <= 32 {
        (units.max(1) / groups).clamp(1, n.div_ceil(SCATTER_SPLIT_ROWS))
    } else {
        1
    };
    let ranges: Vec<std::ops::Range<usize>> = (0..parts)
        .map(|p| p * n / parts..(p + 1) * n / parts)
        .collect();
    // More batches: one job a group holds them all, in order, or runs of them dealt over the units.
    let total = n.div_ceil(32);
    let shares = match repeats {
        Repeats::Unordered => (units.max(1) / groups).clamp(1, total),
        Repeats::LastWins => 1,
    };
    let shares: Vec<std::ops::Range<usize>> = (0..shares)
        .map(|q| q * total / shares..(q + 1) * total / shares)
        .collect();
    let dst_ref = dst.tensor_ref().encode();
    // A BF16 tensor's rows are 32-byte face-rows (a BF16 KV cache); no other packed one is taken.
    let half = match dst.elem {
        Elem::BF16 => record::SCATTER_ROWS_BF16,
        Elem::Packed(_) => {
            return Err(TensorError::Elem {
                op: "a resident row scatter".into(),
                got: dst.elem,
                wants: Elem::F32,
            })
        }
        _ => 0,
    };
    let flags = half
        | if column {
            record::SCATTER_ROWS_COLUMN
        } else {
            0
        };
    let read = |range: tt_isa::dram::DramRange, at: u64, port: usize| {
        [
            op::READ,
            range.channel().index() as u32,
            (port % tt_isa::dram::PORTS as usize) as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    let jobs = (0..groups)
        .flat_map(|g| shares.iter().map(move |q| (g, q.clone())))
        .flat_map(|(g, q)| ranges.iter().map(move |r| (g, q.clone(), r.clone())))
        .map(|(g, share, rows)| {
            let (j0, j1) = (g * width, ((g + 1) * width).min(ct));
            let flags = if parts > 1 {
                flags | record::scatter_rows_range(rows.start as u32..rows.end as u32)
            } else {
                flags
            };
            let batches = share
                .enumerate()
                .map(|(i, b)| {
                    let at = idx + (i % 2) as u64 * TILE_SLOT;
                    let first = stage + (i % 2 * SCATTER_TILES) as u64 * TILE_SLOT;
                    let index_tile = if column {
                        indices.tile(b, 0)
                    } else {
                        indices.tile(0, b)
                    };
                    // Sixteen indices or fewer sit in face 0, which the record reads alone:
                    // its row 0 (`[1, n]`), or its first rows' column 0 (`[n, 1]`), from
                    // `TILE_DATA` on. A decode step's one position is 64 bytes, not the tile.
                    let count = 32.min(n - b * 32) as u64;
                    let read_index = if count <= 16 {
                        let len = if column { count * 64 } else { 64 };
                        let mut r = read(index_tile, at, 0);
                        r[3] = (index_tile.offset() + TILE_DATA) as u32;
                        r[4] = (at + TILE_DATA) as u32;
                        r[5] = len as u32;
                        r
                    } else {
                        read(index_tile, at, 0)
                    };
                    let mut read_side = vec![read_index];
                    for j in j0..j1 {
                        let slot = first + (j - j0) as u64 * TILE_SLOT;
                        read_side.push(read(vt.tile(v0[0] + b, v0[1] + j), slot, j - j0 + 1));
                    }
                    let mut write = vec![[
                        record::SCATTER_ROWS,
                        at as u32,
                        32.min(n - b * 32) as u32,
                        dst.rows as u32,
                        j0 as u32,
                        (j1 - j0) as u32,
                        first as u32,
                        flags,
                    ]];
                    write.extend(dst_ref);
                    TransferBatch {
                        read: read_side,
                        write,
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "resident row scatter",
                depth: 2,
                batches,
            }]
        })
        .collect();
    Ok(jobs)
}

/// The tile columns of a segment a [`scatter_row_segments_jobs`] job takes, to deal its jobs by.
pub(crate) fn scatter_row_segments_work(values: crate::tensor::BlockOperand<'_>) -> usize {
    values.dims[1].div_ceil(32)
}

/// One row of `dst` written in place from values that lie as `g` stored rows, side by side:
/// `values` is a `[g, S]` block, and its row `k` (a *segment*) becomes `dst`'s columns
/// `k S..(k + 1) S` of row `indices[0]` -- [`scatter_rows_jobs`]'s write of the `[1, g S]` row
/// those segments make, with no repack of them into that row first. A decode step's keys or
/// values as a per-head norm or RoPE leaves them (`[kv_heads, head_dim]`, a head a stored row),
/// written into a position-major cache's row (`[max_len, kv_heads head_dim]`): any model, any
/// head count up to 32 and any head width that is whole tiles.
///
/// `indices` is one resident I32 index (`[1, 1]`), read where it lies, so a trace replays the job
/// list with the index it finds; one outside `0..dst.rows` stops the mover with `DOMAIN` before a
/// datum is written. `S` is a multiple of 32 and `g S` is `dst`'s width; the block starts on a tile
/// column, and its `g` rows lie in one tile row (from any row of it: a card's heads of a cache
/// placed by heads). `values` and `dst` share an element: 32-bit, or BF16 (32-byte face-rows).
/// Anything else is refused by name.
///
/// Each job takes a group of the block's tile columns, in order over the units (as many as the
/// block's tile columns, at most), and reads them whole, with the index. B then copies the index into the index slot's first `r + 1` words (`r` the block's
/// last row in its tile row; `op::COPY_WORDS`, which waits for the reads), and NC writes each
/// segment by its own [`record::SCATTER_ROWS`]: staged row `r_k` (segment `k`'s) at the index in
/// word `r_k`, the record's indices `0..=r_k` (each the step's index) and its range `r_k` alone.
/// No later index of a record names its row, so the record writes it, once (the record's
/// last-index rule), and no two records or jobs write one address.
pub(crate) fn scatter_row_segments_jobs(
    dst: &DramTensor,
    indices: &DramTensor,
    values: crate::tensor::BlockOperand<'_>,
    units: usize,
) -> Result<Vec<Job>> {
    let vt = values.tensor;
    let [g, width] = values.dims;
    let [a0, a1] = values.at;
    indices.expect("resident segment scatter index", Elem::I32)?;
    if !dst.placement.owned() {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    let r0 = a0 % 32;
    if [indices.rows, indices.cols] != [1, 1]
        || g == 0
        || width == 0
        || width % 32 != 0
        || a1 % 32 != 0
        || r0 + g > 32
        || a0 + g > vt.rows
        || a1 + width > vt.cols
        || g.checked_mul(width) != Some(dst.cols)
        || dst.rows == 0
        || dst.rows > i32::MAX as usize
        || vt.elem != dst.elem
    {
        return Err(TensorError::Shape(format!(
            "a resident segment scatter needs one index ([1, 1]) and a [g, S] block of {:?} \
             values, S whole tiles and g S = {} (the row's width), its rows in one tile row from \
             a tile column: got [{}, {}] indices and a [{g}, {width}] {:?} block at {:?} of a \
             [{}, {}] tensor",
            dst.elem, dst.cols, indices.rows, indices.cols, vt.elem, values.at, vt.rows, vt.cols,
        )));
    }
    let half = match dst.elem {
        Elem::BF16 => record::SCATTER_ROWS_BF16,
        Elem::Packed(_) => {
            return Err(TensorError::Elem {
                op: "a resident segment scatter".into(),
                got: dst.elem,
                wants: Elem::F32,
            })
        }
        _ => 0,
    };
    let mut req = crate::l1::Requirements::new(1);
    let idx = req.scratch("segment scatter index tile", TILE_SLOT, 64, 0..1);
    let slots = req.scratch(
        "segment scatter staged tiles",
        SCATTER_TILES as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, stage) = (layout.addr(idx), layout.addr(slots));
    // As `scatter_rows_jobs`: the mover does not check `SCATTER_ROWS`'s slots are in the data
    // arena; this plan placed them, and this is the check that says so.
    if !tt_isa::l1::DATA.contains(idx, TILE_SLOT)
        || !tt_isa::l1::DATA.contains(stage, SCATTER_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the segment scatter's slots are outside the data arena".into(),
        ));
    }
    let ct = width / 32;
    let (tr, c0) = (a0 / 32, a1 / 32);
    let per_job = ct.div_ceil(units.max(1)).clamp(1, SCATTER_TILES);
    let dst_ref = dst.tensor_ref().encode();
    let read = |range: tt_isa::dram::DramRange, at: u64, port: usize| {
        [
            op::READ,
            range.channel().index() as u32,
            (port % tt_isa::dram::PORTS as usize) as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    // The index: its first face-row (64 bytes, the step's one index in word 0), then copied into
    // words `1..=r` of the slot as `SCATTER_ROWS` reads them (`(0, r)`: words `0..16`, then
    // `16..32` a face on).
    let index_tile = indices.tile(0, 0);
    let mut index_read = read(index_tile, idx, 0);
    index_read[3] = (index_tile.offset() + TILE_DATA) as u32;
    index_read[4] = (idx + TILE_DATA) as u32;
    index_read[5] = 64;
    let words = (r0 + g) as u32;
    let word0 = (idx + TILE_DATA) as u32;
    let mut index_side = vec![index_read];
    if words > 1 {
        index_side.push([
            op::COPY_WORDS,
            word0,
            word0 + 4,
            words.min(16) - 1,
            0,
            4,
            0,
            0,
        ]);
    }
    if words > 16 {
        index_side.push([op::COPY_WORDS, word0, word0 + 1024, words - 16, 0, 4, 0, 0]);
    }
    let jobs = (0..ct)
        .step_by(per_job)
        .map(|j0| {
            let j1 = (j0 + per_job).min(ct);
            let mut read_side = index_side.clone();
            for j in j0..j1 {
                let slot = stage + (j - j0) as u64 * TILE_SLOT;
                read_side.push(read(vt.tile(tr, c0 + j), slot, j - j0 + 1));
            }
            let mut write = Vec::new();
            for k in 0..g {
                let r = (r0 + k) as u32;
                write.push([
                    record::SCATTER_ROWS,
                    idx as u32,
                    r + 1,
                    dst.rows as u32,
                    (k * ct + j0) as u32,
                    (j1 - j0) as u32,
                    stage as u32,
                    half | record::scatter_rows_range(r..r + 1),
                ]);
                write.extend(dst_ref);
            }
            vec![Step::Transfer {
                what: "resident row scatter (segments)",
                depth: 1,
                batches: vec![TransferBatch {
                    read: read_side,
                    write,
                }],
            }]
        })
        .collect();
    Ok(jobs)
}

/// Tile row `tile_row` of `out` all zeros, padding too: one staged tile made
/// zero on the card (a `FILL` leaves datum `(0, 0)` and zeroes the rest; a
/// `COPY_WORDS` spreads datum `(0, 1)` over all of them) and written to each
/// tile of the row. For [`crate::session::Session::select_taps`]'s zero row,
/// where a table with whole tile rows is copied into one a row longer.
pub(crate) fn zero_tile_row_jobs(out: &DramTensor, tile_row: usize) -> Result<Vec<Job>> {
    let [rt, ct] = out.grid();
    if tile_row >= rt {
        return Err(TensorError::Shape(format!(
            "tile row {tile_row} of a tensor of {rt}"
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let zero = req.scratch("zero tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let zero = layout.addr(zero);
    let batches = (0..ct)
        .collect::<Vec<_>>()
        .chunks(128)
        .map(|js| TransferBatch {
            read: vec![
                [op::FILL, 0, fill::param(1, 1), zero as u32, 0, 0, 0, 0],
                [
                    op::COPY_WORDS,
                    (zero + TILE_DATA + 4) as u32,
                    (zero + TILE_DATA) as u32,
                    1024,
                    0,
                    4,
                    0,
                    0,
                ],
            ],
            write: js
                .iter()
                .enumerate()
                .map(|(k, &j)| {
                    let to = out.tile(tile_row, j);
                    [
                        op::WRITE,
                        to.channel().index() as u32,
                        k as u32 % tt_isa::dram::PORTS as u32,
                        (to.offset() + TILE_DATA) as u32,
                        (zero + TILE_DATA) as u32,
                        4096,
                        0,
                        0,
                    ]
                })
                .collect(),
        })
        .collect();
    Ok(vec![vec![Step::Transfer {
        what: "zero tile row",
        depth: 1,
        batches,
    }]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{BlockOperand, DramAlloc};
    use std::collections::HashMap;
    use tt_isa::dm::face_index;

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
        let (_, [bits, want]) =
            rows_written(&twice, [256, 2], Repeats::Unordered, 8, |j| j.reverse());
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
                DramTensor::alloc_elem(&mut alloc, rows * 32, ct.div_ceil(32) * 32, Elem::F32)
                    .unwrap();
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
            let shifted =
                dense_rows_jobs_shifted(&table, &dense, units, DenseBuild::Mover, 1).unwrap();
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
                DramTensor::alloc_elem(&mut alloc, rows * 32, ct.div_ceil(32) * 32, Elem::F32)
                    .unwrap();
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
}
