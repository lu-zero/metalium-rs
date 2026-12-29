//! Device sort along an axis, stable and deterministic (`isa-coverage.md` R1).
//!
//! # Contract
//!
//! The order is a total order on `(key, original index)` pairs. For `F32` the
//! key order is `f32::total_cmp` (`-NaN < -inf < .. < -0 < +0 < .. < +inf <
//! +NaN`, payloads ordered by bits); for `I32` it is two's-complement order. A
//! descending sort reverses the key order and keeps **ties in ascending
//! original index**: it is a stable sort on the reversed key, which is also
//! what Burn's `total_cmp`-reversed comparator asks for, minus the instability
//! Burn's `sort_unstable_by` allows itself.
//!
//! # Why the hardware order needs no key transform
//!
//! `SFPGT`/`SFPLE`/`SFPSWAP` compare 32-bit words as sign-magnitude integers
//! (`SignMagIsSmaller`: for a negative word the low 31 bits are inverted and
//! the result compared as a signed integer). That is *exactly* the orderable
//! key `k = x ^ ((x >> 31) as u32 >> 1)` compared as a signed integer, so an
//! `F32` word is compared by `total_cmp` as it is. An `I32` word `x` is
//! converted once to `s = x ^ ((x >> 31) as u32 >> 1)` (the same map: an
//! involution) so that the hardware's order on `s` is the integer order on `x`,
//! and converted back by the last kernel that touches it.
//!
//! # Layout: planes
//!
//! The axis is laid along *vector slots*, never along lanes, so no
//! compare-exchange ever crosses a lane. An `SFPLOAD` at `Dst` address
//! `tile + 2 * s` moves slot `s` (`face = s / 8`, row group `(s / 2) % 4`, odd
//! columns `s % 2`): 32 lanes, lane `8 j + c` being row `4 g + j` of the face
//! and column `2 c + (s % 2)`. [`plane_coord`] places element `(q, e)` -- problem
//! `q` (one lane of one tile column block), axis position `e` -- at the
//! matrix coordinate whose tile row is `e / 32` and tile column block
//! `q / 32`. A tile therefore holds 32 problems by 32 positions, the same
//! density as a `[rows, 32]` matrix, and every problem of a tile is sorted at
//! once by one program.
//!
//! # Network and padding
//!
//! A bitonic network of `N = 32 * T` wires, `T` a power of two of tiles, every
//! wire a pair of vectors (key and index). Wires `e >= n` carry sentinels that
//! sort last (`+NaN` with all payload bits for ascending, `-NaN` for
//! descending; I32 the same patterns after the conversion) *and* an index
//! `e >= n`, so even a real element equal to the sentinel sorts before it:
//! sentinels are never returned. The exchange compares `(key, index)`
//! lexicographically, so no two wires tie and the network's result is the
//! unique stable order.
//!
//! # Passes
//!
//! A kernel holds at most four tiles in `Dst`, and a program slot is 8192
//! words, so the network runs as [`Pass`]es over GDDR tiles, in [`schedule`]'s
//! order, each pass one gather/kernel/scatter triple of one job (one tile
//! column block's problems; blocks run in parallel on separate units):
//!
//! - `Local`: sort a tile's 32 positions (the network's merges up to size 32),
//!   generating its indices;
//! - then for every merge size `32 kt` (`kt = 2, 4, ..`): `Cross` -- the
//!   stages whose partner is another tile (`p ^ j`, `j >= 32`: the same slot of
//!   tile `t ^ j/32`) -- and `Merge` -- the in-tile stages `j = 16..1`. The
//!   direction of a stage is bit `log2(k)` of the wire index, which for `k >=
//!   64` is a bit of the *tile* index: uniform over a tile, so a pass is one
//!   program with one direction.
//!
//! Axis lengths up to [`MAX_AXIS`] are sorted; beyond it is refused.

mod network;

use std::sync::{Arc, Mutex, OnceLock};
use tt_device::Transport;
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

use crate::datapath::{
    clear_unpacker0_adcs, config_program, pack_tile_from_dst, state_id, thread_config,
    tile_unpack_config, unpack_tile_to_dst,
};
use crate::l1::{Planned, Requirements};
use crate::session::Session;
use crate::tensor::{DramTensor, Elem, Pad, Step, TensorError};

pub use network::{network, program, schedule, stages, tiles_io, Kernel, Pass};

/// Slots (vectors) in one tile: the axis positions a tile holds.
pub const SLOTS: usize = 32;

/// `Dst` rows of one tile.
const TILE_ROWS: u32 = 64;

/// The longest axis the device sorts: 32 tiles of positions, an explicit
/// bound on the schedule's length (each merge level adds passes) rather than
/// on memory.
pub const MAX_AXIS: usize = 1024;

/// The longest axis the device sorts (the same with or without indices).
pub const fn max_axis(_indices: bool) -> usize {
    MAX_AXIS
}

/// One sort's shape. Everything here is in the programs, so it is the memo key.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Spec {
    /// `F32` (`total_cmp`) or `I32`.
    pub elem: Elem,
    /// Axis length, `1..=MAX_AXIS`.
    pub n: usize,
    /// Largest first; ties still ascending in original index.
    pub descending: bool,
    /// Also produce the original indices (and break ties by them).
    pub indices: bool,
}

/// Why a sort cannot run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SortError {
    Elem(Elem),
    Empty,
    TooLong {
        n: usize,
        max: usize,
    },
    /// A kernel's program does not fit its slot: a bug in a bound.
    Program {
        kernel: Kernel,
        words: usize,
    },
}

impl std::fmt::Display for SortError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SortError::Elem(e) => write!(f, "sort of {e:?} elements (F32 and I32 only)"),
            SortError::Empty => write!(f, "sort of an empty axis"),
            SortError::TooLong { n, max } => {
                write!(
                    f,
                    "axis length {n} exceeds the device sort's limit of {max}"
                )
            }
            SortError::Program { kernel, words } => {
                write!(
                    f,
                    "the {kernel:?} sort program is {words} words, past its slot"
                )
            }
        }
    }
}

impl std::error::Error for SortError {}

impl From<SortError> for TensorError {
    fn from(e: SortError) -> Self {
        TensorError::Shape(e.to_string())
    }
}

impl Spec {
    /// Tiles of axis positions: `n` padded to a power of two of tiles.
    pub fn tiles(&self) -> usize {
        self.n.div_ceil(SLOTS).next_power_of_two()
    }

    /// Wires of the network.
    pub fn wires(&self) -> usize {
        self.tiles() * SLOTS
    }

    pub fn check(&self) -> Result<(), SortError> {
        if !matches!(self.elem, Elem::F32 | Elem::I32) {
            return Err(SortError::Elem(self.elem));
        }
        if self.n == 0 {
            return Err(SortError::Empty);
        }
        if self.n > MAX_AXIS {
            return Err(SortError::TooLong {
                n: self.n,
                max: MAX_AXIS,
            });
        }
        Ok(())
    }

    /// The pattern that sorts after everything (in the hardware order, after
    /// the key conversion of an I32).
    pub fn sentinel(&self) -> u32 {
        if self.descending {
            0xffff_ffff
        } else {
            0x7fff_ffff
        }
    }
}

/// The matrix coordinate `[row, col]` of problem `q`'s axis position `e` in
/// the planes layout (module documentation).
pub fn plane_coord(q: usize, e: usize) -> [usize; 2] {
    let (tr, s) = (e / SLOTS, e % SLOTS);
    let (cb, lane) = (q / 32, q % 32);
    let (face, group, odd) = (s / 8, (s / 2) % 4, s % 2);
    let (j, c) = (lane / 8, lane % 8);
    [
        32 * tr + 16 * (face / 2) + 4 * group + j,
        32 * cb + 16 * (face % 2) + 2 * c + odd,
    ]
}

/// The `(q, e)` that [`plane_coord`] puts at `[row, col]`.
pub fn plane_element([row, col]: [usize; 2]) -> (usize, usize) {
    let (tr, r) = (row / 32, row % 32);
    let (cb, c) = (col / 32, col % 32);
    let face = 2 * (r / 16) + c / 16;
    let (group, j) = ((r % 16) / 4, r % 4);
    let (cc, odd) = ((c % 16) / 2, c % 2);
    (
        32 * cb + 8 * j + cc,
        SLOTS * tr + 8 * face + 2 * group + odd,
    )
}

/// Planes matrix `[rows, cols]` holding `problems` problems of `n` positions.
pub fn plane_dims(problems: usize, n: usize) -> [usize; 2] {
    [
        32 * n.div_ceil(SLOTS).next_power_of_two(),
        32 * problems.div_ceil(32),
    ]
}

/// Where a sort kernel's slots are in L1, and its semaphores.
#[derive(Clone, Debug)]
pub struct Layout {
    pub in_at: u64,
    pub out_at: u64,
    pub sems: super::kernel::SfpuSemaphores,
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

/// Slots for `inputs` tiles in and `outputs` tiles out, and the three
/// semaphores in the order every SFPU kernel declares them.
pub fn plan_layout(inputs: usize, outputs: usize) -> Result<Layout, crate::l1::PlanError> {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    let a = req.scratch("sort input slots", inputs as u64 * TILE_SLOT, align, 0..1);
    let out = req.scratch("sort output slots", outputs as u64 * TILE_SLOT, align, 0..1);
    let unpacked = req.semaphore("sfpu unpacked", 0, 0..1);
    let free = req.semaphore("sfpu Dst free", 1, 0..1);
    let computed = req.semaphore("sfpu computed", 0, 0..1);
    let plan = req.plan(crate::l1::arena())?;
    Ok(Layout {
        in_at: plan.addr(a),
        out_at: plan.addr(out),
        sems: super::kernel::SfpuSemaphores {
            unpacked: plan.semaphore(unpacked),
            computed: plan.semaphore(computed),
            free: plan.semaphore(free),
        },
        init: plan.semaphore_init(),
    })
}

/// The three role programs: T0 unpacks `inputs` tiles to `Dst` tiles `0..`,
/// T1 runs `math`, T2 packs `Dst` tiles `0..outputs` to the output slots.
pub fn roles(
    layout: &Layout,
    inputs: usize,
    outputs: usize,
    math: &[Instruction],
) -> [Vec<Instruction>; 3] {
    let s = layout.sems;
    let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.in_at);
    unpack.extend(config_program(&words));
    let mut m = vec![state_id()];
    let mut pack = vec![state_id()];
    unpack.extend(sync::take(s.free, Before::UNPACKER));
    for t in 0..inputs {
        unpack.extend(unpack_tile_to_dst(
            slot(layout.in_at, t),
            TILE_ROWS * t as u32,
        ));
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    m.extend(sync::take(s.unpacked, Before::SFPU));
    m.extend_from_slice(math);
    m.extend(sync::post_after(Unit::Sfpu, s.computed));
    pack.extend(sync::take(s.computed, Before::PACKER));
    for t in 0..outputs {
        pack.extend(pack_tile_from_dst(
            slot(layout.out_at, t) + tt_isa::dm::TILE_DATA,
            TILE_ROWS * t as u32,
        ));
    }
    pack.extend(sync::post_after(Unit::Packer, s.free));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    [unpack, m, pack]
}

type Programs = (Layout, Arc<[Vec<Instruction>; 3]>);

/// A kernel's layout and role programs, memoised.
fn programs(spec: Spec, kernel: Kernel) -> Result<Programs, TensorError> {
    // By the arena's end too (`crate::l1::arena`), where the layout is planned. What the layout
    // reached and needed is noted again on every hit (`crate::l1::note_planned`): a captured
    // sort that noted nothing did not plan its L1 layout as far as the capture can tell, and a
    // planned capture refuses it (`TraceError::IntoRegion`; Qwen4's `Step(4096)` with its QSA
    // top-k, found 2026-12-16).
    type Memo = Mutex<std::collections::HashMap<(Spec, Kernel, u64), (Programs, Planned)>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    let memo = MEMO.get_or_init(Default::default);
    let end = crate::l1::arena().end;
    if let Some((p, planned)) = memo
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&(spec, kernel, end))
    {
        crate::l1::note_planned(*planned);
        return Ok(p.clone());
    }
    let math = program(spec, kernel)?;
    let (inputs, outputs) = tiles_io(&spec, kernel);
    let before = crate::l1::take_planned();
    let layout = plan_layout(inputs, outputs);
    let planned = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(planned);
    let layout = layout.map_err(|e| TensorError::Shape(e.to_string()))?;
    let roles = Arc::new(roles(&layout, inputs, outputs, &math));
    let p = (layout, roles);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert((spec, kernel, end), (p.clone(), planned));
    Ok(p)
}

/// What a sort produced.
pub struct Sorted {
    /// The sorted keys, the planes' shape and element type.
    pub keys: DramTensor,
    /// The original indices as `I32`, if asked.
    pub indices: Option<DramTensor>,
}

impl<T: Transport> Session<T> {
    /// Sort every problem of `planes` (`plane_dims`, built by the caller with
    /// [`plane_coord`]) along its axis positions on the SFPU.
    ///
    /// Only `spec.n` positions of each problem are meaningful; the padding
    /// positions and lanes are read and ignored. The outputs hold garbage there.
    pub fn sort_planes(&mut self, planes: &DramTensor, spec: Spec) -> Result<Sorted, TensorError> {
        spec.check()?;
        planes.expect("a sort", spec.elem)?;
        let tiles = spec.tiles();
        if planes.rows != 32 * tiles || planes.cols % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "sort planes [{}, {}] for {} axis positions (want [{}, a multiple of 32])",
                planes.rows,
                planes.cols,
                spec.n,
                32 * tiles
            )));
        }
        let stages = stages(&spec);
        let mut kernels = std::collections::HashMap::new();
        for pass in stages.iter().flatten() {
            let k = pass.kernel();
            if let std::collections::hash_map::Entry::Vacant(v) = kernels.entry(k) {
                v.insert(programs(spec, k)?);
            }
        }
        let [_, ct] = planes.grid();
        let alloc = self.dram_alloc()?;
        let keys = DramTensor::alloc_elem(alloc, planes.rows, planes.cols, spec.elem)?;
        let indices = if spec.indices {
            let t = DramTensor::alloc_elem(alloc, planes.rows, planes.cols, Elem::I32)?;
            Some(t)
        } else {
            None
        };
        let run = |tensor: &DramTensor, tile: usize, at: u64, write: bool| {
            let r = tensor.tensor_ref().encode();
            [
                [
                    if write {
                        record::WRITE_RUN
                    } else {
                        record::READ_RUN
                    },
                    tile as u32,
                    1,
                    at as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                r[0],
                r[1],
            ]
        };
        keys.set_pad(Pad::Undefined);
        if let Some(i) = &indices {
            i.set_pad(Pad::Undefined);
        }
        let results: Vec<&DramTensor> = std::iter::once(&keys).chain(&indices).collect();
        for (n, stage) in stages.iter().enumerate() {
            // Each stage is its own op: what its kernels planned in L1 is noted for it again
            // (`programs`' memo hit), or a planned capture refuses it as unplanned.
            for pass in stage {
                programs(spec, pass.kernel())?;
            }
            // A job a pass and column block: a stage's passes are independent.
            let mut jobs = Vec::new();
            for cb in 0..ct {
                let tile_of = |t: usize| t * ct + cb;
                for pass in stage {
                    let (layout, roles) = &kernels[&pass.kernel()];
                    let slot_in = |i: usize| layout.in_at + i as u64 * TILE_SLOT;
                    let slot_out = |i: usize| layout.out_at + i as u64 * TILE_SLOT;
                    let mut gather = Vec::new();
                    let mut scatter = Vec::new();
                    // The tiles a pass reads and writes: keys, then indices; the
                    // first stage reads the planes, every later one the results.
                    match *pass {
                        Pass::Local { tile, .. } => {
                            gather.extend(run(planes, tile_of(tile), slot_in(0), false));
                            scatter.extend(run(&keys, tile_of(tile), slot_out(0), true));
                            if let Some(i) = &indices {
                                scatter.extend(run(i, tile_of(tile), slot_out(1), true));
                            }
                        }
                        Pass::Merge { tile, .. } => {
                            gather.extend(run(&keys, tile_of(tile), slot_in(0), false));
                            scatter.extend(run(&keys, tile_of(tile), slot_out(0), true));
                            if let Some(i) = &indices {
                                gather.extend(run(i, tile_of(tile), slot_in(1), false));
                                scatter.extend(run(i, tile_of(tile), slot_out(1), true));
                            }
                        }
                        Pass::Cross { lo, hi, .. } => {
                            for (i, t) in [lo, hi].into_iter().enumerate() {
                                gather.extend(run(&keys, tile_of(t), slot_in(i), false));
                                scatter.extend(run(&keys, tile_of(t), slot_out(i), true));
                            }
                            if let Some(x) = &indices {
                                for (i, t) in [lo, hi].into_iter().enumerate() {
                                    gather.extend(run(x, tile_of(t), slot_in(2 + i), false));
                                    scatter.extend(run(x, tile_of(t), slot_out(2 + i), true));
                                }
                            }
                        }
                    }
                    if n > 0 {
                        // A later stage reads what an earlier one wrote to GDDR:
                        // its own unit's writes drained too, should it be the writer.
                        gather.insert(0, [tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                    }
                    jobs.push(vec![
                        Step::List {
                            what: "sort gather",
                            entries: gather,
                        },
                        Step::Kernel {
                            roles: roles.clone(),
                            init: layout.init.clone(),
                            mop: Box::new([None; 3]),
                            loops: Default::default(),
                            half: None,
                        },
                        Step::List {
                            what: "sort scatter",
                            entries: scatter,
                        },
                    ]);
                }
            }
            let desc = if n == 0 {
                crate::graph::OpDesc::new("sort", [planes], results.iter().copied())
            } else {
                crate::graph::OpDesc::new("sort", results.iter().copied(), results.iter().copied())
            };
            self.submit_jobs(jobs, desc, crate::session::RESET_BUDGET)?;
        }
        Ok(Sorted { keys, indices })
    }
}

/// The independent host oracle for one problem: the stable order of
/// `(key, original index)`. `bits` are the elements as stored; returns the
/// sorted element bits and the original indices.
pub fn reference(elem: Elem, bits: &[u32], descending: bool) -> (Vec<u32>, Vec<u32>) {
    let key = |x: u32| -> i64 {
        match elem {
            Elem::I32 => x as i32 as i64,
            // The orderable integer of `total_cmp`.
            _ => (x ^ (((x as i32) >> 31) as u32 >> 1)) as i32 as i64,
        }
    };
    let mut order: Vec<usize> = (0..bits.len()).collect();
    order.sort_by(|&a, &b| {
        let by_key = key(bits[a]).cmp(&key(bits[b]));
        let by_key = if descending { by_key.reverse() } else { by_key };
        by_key.then(a.cmp(&b))
    });
    (
        order.iter().map(|&i| bits[i]).collect(),
        order.iter().map(|&i| i as u32).collect(),
    )
}

#[cfg(test)]
mod tests;
