//! A table's rows laid dense, and the selects that read them so.

use tt_isa::dm::{fill, op, record, TILE_DATA, TILE_SLOT};

use super::select::SELECT_BATCHES;
use crate::tensor::{runs, DramTensor, Elem, Job, Pad, Result, Step, TensorError, TransferBatch};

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
pub(super) struct DenseHalf {
    tiles: u64,
    rows: u64,
}

/// [`dense_rows_jobs`]' L1 for blocks of up to `w` tile columns: two halves, and the copy
/// kernel's two semaphores (`unpacked`: T0 -> T2, a tile in `Dst`; `free`: T2 -> T0, a `Dst`
/// place packed, starting at the places).
#[derive(Clone, Debug)]
pub(super) struct DensePlan {
    pub(super) halves: [DenseHalf; 2],
    pub(super) sems: [tt_isa::sync::Semaphore; 2],
    init: Vec<crate::runtime::SemaphoreInit>,
    /// Bytes of the arena it takes: from the arena's base to its highest buffer's end.
    pub(super) bytes: u64,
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
pub(super) fn dense_width() -> Option<(usize, DensePlan)> {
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
pub(super) struct DenseBlock {
    pub(super) tr: usize,
    pub(super) j0: usize,
    pub(super) w: usize,
}

/// [`dense_rows_jobs`]' blocks, unit by unit: the `[tile rows, tile columns]` table's tiles in
/// row-major order dealt as evenly as integer division allows (a unit's run at most one tile
/// longer than another's: `runs`), each unit's run cut where a tile row or a slot ends, and each
/// piece into as few blocks of at most `wmax` columns as it takes, as even as integer division
/// allows.
pub(super) fn dense_blocks(
    [rt, ct]: [usize; 2],
    units: usize,
    wmax: usize,
) -> Vec<Vec<DenseBlock>> {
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
pub(super) fn dense_roles(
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
pub(super) fn dense_rows_jobs_shifted(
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
///
/// [`select_rows_jobs`]: super::select_rows_jobs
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
