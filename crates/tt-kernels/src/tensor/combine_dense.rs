//! Each row's picked dense rows summed into one tiled result.

use std::collections::BTreeMap;
use std::sync::Arc;

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
use tt_isa::isa::Instruction;

use super::error::{Result, TensorError};
use super::work::{runs, Job, Step};
use super::{DramTensor, Elem};

#[cfg(test)]
mod tests;

/// The most picks a row of [`combine_dense_jobs`]' picks may have: one row of an index tile.
pub const COMBINE_PICKS_MAX: usize = 32;

/// Where [`combine_dense_jobs`]' kernel holds a tile's running sum in `Dst`, and the pick it adds.
const COMBINE_SUM_ROW: u32 = crate::sfpu::kernel::A_ROW;
const COMBINE_PICK_ROW: u32 = crate::sfpu::kernel::B_ROW;

/// A [`combine_dense_jobs`] control ([`probe_combine_dense`]): negative controls for its gate.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombineProbe {
    /// The op as built.
    Off = 0,
    /// The unpacker reads each pick's block with `Tileize_mode` off: 1,024 contiguous datums
    /// from its first, not 32 rows at the pitch.
    TileizeOff = 1,
    /// The packer packs the row-major sum as it lies (a plain pack), not in face order.
    FaceOrderOff = 2,
}

static PROBE_COMBINE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Turn a [`combine_dense_jobs`] control on, or off with [`CombineProbe::Off`]. Process-wide;
/// a gate's negative control only (**results wrong**).
#[doc(hidden)]
pub fn probe_combine_dense(p: CombineProbe) {
    PROBE_COMBINE.store(p as u8, std::sync::atomic::Ordering::SeqCst);
}

fn probing_combine() -> CombineProbe {
    match PROBE_COMBINE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => CombineProbe::TileizeOff,
        2 => CombineProbe::FaceOrderOff,
        _ => CombineProbe::Off,
    }
}

/// One half of [`combine_dense_jobs`]' double-buffered staging: the picks' index tile, its
/// columns laid as rows, the picks' rows (`rows`: the first datum of pick 0's block, `TILE_DATA`
/// mod 64 as a dense slot's datums are) and the sums' output slots.
#[derive(Clone, Copy, Debug)]
struct CombineHalf {
    idx: u64,
    by_pick: u64,
    rows: u64,
    out: u64,
}

/// [`combine_dense_jobs`]' L1: two halves for blocks of up to `w` tile columns of `k` picks, and
/// the kernel's four semaphores (`unpacked`, `free`, `computed`, `pick free`).
#[derive(Clone, Debug)]
pub(super) struct CombinePlan {
    halves: [CombineHalf; 2],
    sems: [tt_isa::sync::Semaphore; 4],
    init: Vec<crate::runtime::SemaphoreInit>,
}

/// What [`combine_dense_jobs`] needs in L1 for blocks of `w` tile columns of `k` picks: per
/// half, the picks' index tile and its transpose (a slot each), the picks' rows (`k` blocks of
/// 32 rows of `w 128` bytes, one alignment unit more so the first datum is `TILE_DATA` mod 64)
/// and `w` output slots; then the semaphores, declared in the SFPU kernel's order (the first
/// three start as its do).
fn combine_requirements(
    k: usize,
    w: usize,
) -> (
    crate::l1::Requirements,
    [[crate::l1::Buf; 4]; 2],
    [crate::l1::Sem; 4],
) {
    const NAMES: [[&str; 4]; 2] = [
        [
            "combine picks 0",
            "combine picks by pick 0",
            "combine rows 0",
            "combine sums 0",
        ],
        [
            "combine picks 1",
            "combine picks by pick 1",
            "combine rows 1",
            "combine sums 1",
        ],
    ];
    let mut req = crate::l1::Requirements::new(1);
    let rows = (k * w) as u64 * 32 * 128 + 64;
    let bufs = NAMES.map(|[idx, by_pick, staged, sums]| {
        [
            req.scratch(idx, TILE_SLOT, 64, 0..1),
            req.scratch(by_pick, TILE_SLOT, 64, 0..1),
            req.scratch(staged, rows, 64, 0..1),
            req.scratch(sums, w as u64 * TILE_SLOT, 64, 0..1),
        ]
    });
    let sems = [
        req.semaphore("combine unpacked", 0, 0..1),
        req.semaphore("combine Dst free", 1, 0..1),
        req.semaphore("combine computed", 0, 0..1),
        req.semaphore("combine pick free", 0, 0..1),
    ];
    (req, bufs, sems)
}

/// [`combine_requirements`] placed in the arena, `None` where they do not fit.
fn combine_plan(k: usize, w: usize) -> Option<CombinePlan> {
    let (req, bufs, sems) = combine_requirements(k, w);
    let plan = req.plan(crate::l1::arena()).ok()?;
    let halves = bufs.map(|[idx, by_pick, rows, out]| CombineHalf {
        idx: plan.addr(idx),
        by_pick: plan.addr(by_pick),
        rows: plan.addr(rows) + TILE_DATA,
        out: plan.addr(out),
    });
    // The mover does not check the records' slots against the data arena: this does.
    let block = (k * w) as u64 * 32 * 128;
    let inside = halves.iter().all(|h| {
        tt_isa::l1::DATA.contains(h.idx, TILE_SLOT)
            && tt_isa::l1::DATA.contains(h.by_pick, TILE_SLOT)
            && tt_isa::l1::DATA.contains(h.rows, block)
            && tt_isa::l1::DATA.contains(h.out, w as u64 * TILE_SLOT)
    });
    inside.then(|| CombinePlan {
        halves,
        sems: sems.map(|s| plan.semaphore(s)),
        init: plan.semaphore_init(),
    })
}

/// The widest block of [`combine_dense_jobs`] for `k` picks whose two halves fit the arena (at
/// most 32 tile columns, a dense slot's), and its plan; `None` where not even one column fits.
pub(super) fn combine_width(k: usize) -> Option<(usize, CombinePlan)> {
    (1..=32)
        .rev()
        .find_map(|w| combine_plan(k, w).map(|p| (w, p)))
}

/// The role programs of one [`combine_dense_jobs`] block of `w` tile columns of `k` picks staged
/// in `half`: per tile column, T0 tileizes each pick's 32 rows into `Dst`
/// (`datapath::unpack_tileize_block_to_dst`, the row pitch `w 128` bytes) -- pick 0 into the sum's
/// rows, a copy, so `-0.0` and every NaN stay as they are, each later pick into the pick's --
/// T1 adds each later pick to the sum in pick order (`sfpu::ops::add_code_at`: `kind::ADD`'s
/// program, the sum its first operand, as `float_add(sum, pick)`), and T2 packs the row-major sum
/// in face order (`datapath::pack_face_order_body`) to the column's output slot. The semaphores:
/// `free` (the sum's and the pick's rows are free: T2 -> T0), `unpacked` (picks 0 and 1, then
/// each later one, are in `Dst`: T0 -> T1), `pick free` (T1 has added the pick: T1 -> T0) and
/// `computed` (the sum is whole: T1 -> T2). A run leaves each where it found it.
fn combine_roles(
    k: usize,
    w: usize,
    half: &CombineHalf,
    sems: &[tt_isa::sync::Semaphore; 4],
    probe: CombineProbe,
) -> Result<crate::code::LoopedRoles> {
    use crate::datapath as dp;
    use tt_isa::backend::{self, Before, ConfigWords};
    use tt_isa::sync::{self, Unit};
    let [unpacked, free, computed, pick_free] = *sems;
    let pitch = (w * 128) as u32;
    let first = |j: usize, c: usize| half.rows + (j * 32 * w * 128 + c * 128) as u64;
    let refused =
        |e: dp::TileizeError| TensorError::Shape(format!("a dense combine's tileize: {e:?}"));
    let tileize = |j: usize, c: usize, row: u32| dp::unpack_tileize_block_to_dst(first(j, c), row);

    let mut unpack = dp::thread_config();
    unpack.extend(dp::clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    dp::unpack_tileize_block_config(
        &mut words,
        tt_isa::tile::L1Format::Fp32,
        dp::TileizeInto::Dst,
        first(0, 0),
        pitch,
    )
    .map_err(refused)?;
    if probe == CombineProbe::TileizeOff {
        use tt_isa::cfg::generated::thcon;
        for field in [
            thcon::THCON_SEC0_REG2_Tileize_mode,
            thcon::THCON_SEC0_REG2_Shift_amount_cntx0,
            thcon::THCON_SEC0_REG2_Shift_amount_cntx1,
            thcon::THCON_SEC0_REG2_Shift_amount_cntx2,
        ] {
            words.set(field, 0).expect("a field of unpacker 0's word");
        }
    }
    unpack.extend(dp::config_program(&words));
    for c in 0..w {
        unpack.extend(sync::take(free, Before::UNPACKER));
        unpack.extend(tileize(0, c, COMBINE_SUM_ROW).map_err(refused)?);
        if k > 1 {
            unpack.extend(tileize(1, c, COMBINE_PICK_ROW).map_err(refused)?);
        }
        unpack.extend(sync::post_after(Unit::Unpacker0, unpacked));
        for j in 2..k {
            unpack.extend(sync::take(pick_free, Before::UNPACKER));
            unpack.extend(tileize(j, c, COMBINE_PICK_ROW).map_err(refused)?);
            unpack.extend(sync::post_after(Unit::Unpacker0, unpacked));
        }
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    // Unpacker 0 left as a plain tile unpack configures it: no later program inherits the
    // tileize (every unpack configuration writes the word whole as well).
    let mut plain = ConfigWords::new();
    dp::tile_unpack_config(&mut plain, half.idx);
    unpack.extend(dp::config_program(&plain));

    // One tile column's adds, repeated a column.
    let add = crate::sfpu::ops::add_code_at(COMBINE_SUM_ROW, COMBINE_PICK_ROW, COMBINE_SUM_ROW);
    let mut math = crate::code::Code::plain(vec![dp::state_id()]);
    let block = math.ins.len() as u32;
    math = math.then(crate::code::Code::plain(
        sync::take(unpacked, Before::SFPU).to_vec(),
    ));
    for j in 1..k {
        if j > 1 {
            math = math.then(crate::code::Code::plain(
                sync::take(unpacked, Before::SFPU).to_vec(),
            ));
        }
        math = math.then(add.clone());
        let next = if j + 1 < k { pick_free } else { computed };
        math = math.then(crate::code::Code::plain(
            sync::post_after(Unit::Sfpu, next).to_vec(),
        ));
    }
    if k == 1 {
        math = math.then(crate::code::Code::plain(
            sync::post_after(Unit::Sfpu, computed).to_vec(),
        ));
    }
    if w > 1 {
        math.loops.push(crate::code::Loop {
            start: block,
            len: math.ins.len() as u32 - block,
            count: w as u32,
        });
    }

    let mut pack = vec![dp::state_id()];
    for c in 0..w {
        pack.extend(sync::take(computed, Before::PACKER));
        let to = half.out + c as u64 * TILE_SLOT + TILE_DATA;
        if probe == CombineProbe::FaceOrderOff {
            pack.extend(dp::pack_tile_from_dst(to, COMBINE_SUM_ROW));
        } else {
            let mut words = ConfigWords::new();
            if c == 0 {
                dp::pack_face_order_config(&mut words, to, COMBINE_SUM_ROW, 1, dp::TILE_BYTES)
                    .map_err(|e| {
                        TensorError::Shape(format!("a dense combine's face-order pack: {e:?}"))
                    })?;
            } else {
                // The configuration stands; only the output moves (`pack_with_config` drains
                // the last column's `PACR`s first).
                words
                    .set(
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr,
                        dp::pack_dest_units(to),
                    )
                    .unwrap();
            }
            pack.extend(dp::pack_with_config(&words, &dp::pack_face_order_body(1)));
        }
        pack.extend(sync::post_after(Unit::Packer, free));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    let loops = [Vec::new(), math.loops, Vec::new()];
    let code = [unpack, math.ins, pack];
    for (t, (c, l)) in code.iter().zip(&loops).enumerate() {
        crate::code::check(l, c.len() as u32)
            .map_err(|e| TensorError::Shape(format!("a dense combine's role {t} program: {e}")))?;
    }
    Ok((code, loops))
}

/// One block of [`combine_dense_jobs`]: token tile row `ti`, tile columns `j0..j0 + w` (within
/// one dense slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CombineBlock {
    ti: usize,
    j0: usize,
    w: usize,
}

/// [`combine_dense_jobs`]' blocks, unit by unit: the `[tile rows, tile columns]` output's tiles
/// in row-major order dealt as evenly as integer division allows (a unit's run of tiles at most
/// one more than another's: `runs`), each unit's run cut where a tile row or a dense slot (32
/// tile columns) ends, and each piece into as few blocks of at most `wmax` columns as it takes,
/// as even as integer division allows.
fn combine_blocks([ort, ct]: [usize; 2], units: usize, wmax: usize) -> Vec<Vec<CombineBlock>> {
    runs(ort * ct, units, ort * ct)
        .into_iter()
        .map(|run| {
            let mut blocks = Vec::new();
            let mut at = run.start;
            while at < run.end {
                let (ti, j) = (at / ct, at % ct);
                let end = run.end.min(ti * ct + ct).min(ti * ct + (j / 32 + 1) * 32);
                let len = end - at;
                let pieces = len.div_ceil(wmax);
                let mut j0 = j;
                for p in 0..pieces {
                    let w = len / pieces + usize::from(p < len % pieces);
                    blocks.push(CombineBlock { ti, j0, w });
                    j0 += w;
                }
                at = end;
            }
            blocks
        })
        .collect()
}

/// The fused MoE combine (`docs/guide/mixture-of-experts.md`): `output[i]` the sum, in
/// pick order from the first, of the rows `picks[i][0..k]` of a table laid dense (`dense`, its
/// slots, [`crate::index::dense_rows_jobs`]' layout; `rows` the table's, which no pick may
/// reach). Bit for bit the composed combine -- each pick's rows selected
/// ([`crate::index::select_dense_jobs`]) and added in order (`kind::ADD`, `float_add(sum,
/// pick)`) -- in one op: no pick is written out, and no row is laid out as tiles by B.
///
/// A block is 32 tokens (one tile row of `output`) by up to `w` tile columns within one dense
/// slot, its jobs a unit's run of output tiles ([`combine_blocks`]); blocks alternate between two
/// halves of L1, double-buffered. Per block:
/// - **B** reads the tokens' index tile (`picks`, `[t, k]` I32: a token's picks along a row),
///   lays each pick's column out as a row (two `COPY_WORDS` of 16 indices; the record reads its
///   indices along a row), then each pick's 32 rows of the block in one read a row
///   ([`record::SELECT_ROWS_DENSE`]) into its row-major block (pitch `w 128` bytes). Rows past
///   `t` (a ragged last tile row) are read from `zero` (a zeroed tile) instead, so the sum's
///   padding rows are `+0.0`, as a select's are.
/// - **T0/T1/T2** ([`combine_roles`]): each tile column's picks tileized into `Dst`, added in
///   pick order on the SFPU, the sum packed in face order.
/// - **NC** writes the block's `w` output tiles.
///
/// An index outside `0..rows` is the mover's `DOMAIN`, before any read.
pub(crate) fn combine_dense_jobs(
    dense: &DramTensor,
    rows: usize,
    picks: &DramTensor,
    zero: Option<&DramTensor>,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::op;
    picks.expect("a dense combine's picks", Elem::I32)?;
    let (t, k) = (picks.rows, picks.cols);
    let [ort, ct] = output.grid();
    if t == 0
        || k == 0
        || k > COMBINE_PICKS_MAX
        || output.rows != t
        || output.elem != Elem::F32
        || dense.elem != Elem::F32
        || rows == 0
        || rows > i32::MAX as usize
        || dense.grid() != [rows, ct.div_ceil(32)]
    {
        return Err(TensorError::Shape(format!(
            "a dense combine: [t, k] I32 picks (k 1 to {COMBINE_PICKS_MAX}) of the [{rows}, n] \
             table's rows laid dense into an F32 [t, n] output, not [{t}, {k}] picks, {:?} \
             [{}, {}] slots and a {:?} [{}, {}] output",
            dense.elem,
            dense.grid()[0],
            dense.grid()[1],
            output.elem,
            output.rows,
            output.cols
        )));
    }
    let zero = match (t % 32, zero) {
        (0, _) => None,
        (_, Some(z)) if z.elem == Elem::F32 => Some(z.tile(0, 0)),
        _ => {
            return Err(TensorError::Shape(format!(
                "a dense combine of {t} tokens: a ragged tile row reads its padding rows from \
                 a zeroed F32 tile"
            )))
        }
    };
    let (wmax, plan) = combine_width(k).ok_or_else(|| {
        TensorError::Shape(format!(
            "a dense combine of {k} picks: one tile column's two halves do not fit the arena"
        ))
    })?;
    let probe = probing_combine();
    // Each half's programs, a block width each, built once.
    type Programs = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);
    let mut programs: BTreeMap<(usize, usize), Programs> = BTreeMap::new();
    let ports = tt_isa::dram::PORTS as u32;
    let dense_ref = dense.tensor_ref().encode();
    let mut jobs = Vec::new();
    for unit in combine_blocks([ort, ct], units, wmax) {
        let mut job = Vec::new();
        for (b, CombineBlock { ti, j0, w }) in unit.into_iter().enumerate() {
            let h = b % 2;
            let half = &plan.halves[h];
            let count = 32.min(t - 32 * ti);
            let range = picks.tile(ti, 0);
            let mut gather = vec![[
                op::READ,
                range.channel().index() as u32,
                0,
                range.offset() as u32,
                half.idx as u32,
                range.len() as u32,
                0,
                0,
            ]];
            // Pick `j`'s column of 32 tokens (two faces' column `j % 16`, 16 rows each, 64 bytes
            // apart) laid as row `j` (its two faces' row `j % 16`).
            for j in 0..k {
                for h16 in 0..2 {
                    let from =
                        half.idx + TILE_DATA + 4 * tt_isa::dm::face_index(16 * h16, j) as u64;
                    let to =
                        half.by_pick + TILE_DATA + 4 * tt_isa::dm::face_index(j, 16 * h16) as u64;
                    gather.push([op::COPY_WORDS, from as u32, to as u32, 16, 64, 4, 0, 0]);
                }
            }
            let block = (32 * w * 128) as u64;
            for j in 0..k {
                // Row `j` of the slot, read as row 0 of one moved by its place in the face layout.
                let q = j as u64;
                let row = (q / 16 * 512 + q % 16 * 16) * 4;
                gather.push([
                    record::SELECT_ROWS,
                    (half.by_pick + row) as u32,
                    count as u32,
                    rows as u32,
                    (j0 / 32) as u32,
                    w as u32,
                    (half.rows + j as u64 * block) as u32,
                    record::SELECT_ROWS_DENSE
                        | ((j0 % 32) as u32) << record::SELECT_ROWS_ASIDE_SHIFT,
                ]);
                gather.extend(dense_ref);
            }
            if let Some(z) = zero.filter(|_| count < 32) {
                let mut n = 0u32;
                for j in 0..k as u64 {
                    let end = half.rows + (j + 1) * block;
                    let mut at = half.rows + j * block + (count * w * 128) as u64;
                    while at < end {
                        let len = (end - at).min(4096);
                        gather.push([
                            op::READ,
                            z.channel().index() as u32,
                            n % ports,
                            (z.offset() + TILE_DATA) as u32,
                            at as u32,
                            len as u32,
                            0,
                            0,
                        ]);
                        n += 1;
                        at += len;
                    }
                }
            }
            let scatter = (0..w)
                .map(|c| {
                    let to = output.tile(ti, j0 + c);
                    [
                        op::WRITE,
                        to.channel().index() as u32,
                        c as u32 % ports,
                        (to.offset() + TILE_DATA) as u32,
                        (half.out + c as u64 * TILE_SLOT + TILE_DATA) as u32,
                        4096,
                        0,
                        0,
                    ]
                })
                .collect();
            let (roles, loops) = match programs.get(&(h, w)) {
                Some(p) => p.clone(),
                None => {
                    let (code, loops) = combine_roles(k, w, half, &plan.sems, probe)?;
                    let p = (Arc::new(code), Arc::new(loops));
                    programs.insert((h, w), p.clone());
                    p
                }
            };
            job.extend([
                Step::List {
                    what: "dense combine gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles,
                    init: plan.init.clone(),
                    mop: Box::new([None; 3]),
                    loops,
                    half: Some(h as u8),
                },
                Step::List {
                    what: "dense combine scatter",
                    entries: scatter,
                },
            ]);
        }
        jobs.push(job);
    }
    Ok(jobs)
}
