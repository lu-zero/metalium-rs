//! The sorting network: its schedule of passes, and each kernel's program.

use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;

use crate::tensor::Elem;

use super::super::{Cond, Format, LReg, Program};
use super::{SortError, Spec, SLOTS, TILE_ROWS};

const KA: LReg = LReg::L0;
const KB: LReg = LReg::L1;
const IA: LReg = LReg::L2;
const IB: LReg = LReg::L3;
const MASK: LReg = LReg::L4;

/// One step of the schedule, on tiles of one tile column block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Sort tile `tile`'s positions (ascending if its index is even, so the
    /// next merge finds a bitonic pair), creating its indices.
    Local { tile: usize, last: bool },
    /// Exchange slot for slot between tile `lo` and tile `hi`, `lo` taking
    /// the first in sorted order if `ascending`, the last otherwise.
    Cross {
        lo: usize,
        hi: usize,
        ascending: bool,
    },
    /// The in-tile merge stages of tile `tile`.
    Merge {
        tile: usize,
        ascending: bool,
        last: bool,
    },
}

/// The kernel a pass runs. Direction and indices are in the program;
/// positions are not, except a `Local` tile's (its indices and padding).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Kernel {
    Local { tile: usize, last: bool },
    Cross { ascending: bool },
    Merge { ascending: bool, last: bool },
}

impl Pass {
    pub fn kernel(self) -> Kernel {
        match self {
            Pass::Local { tile, last } => Kernel::Local { tile, last },
            Pass::Cross { ascending, .. } => Kernel::Cross { ascending },
            Pass::Merge {
                ascending, last, ..
            } => Kernel::Merge { ascending, last },
        }
    }
}

/// The passes, in an order every dependence respects.
pub fn schedule(spec: &Spec) -> Vec<Pass> {
    stages(spec).concat()
}

/// [`schedule`]'s passes in stages: the local sorts, then for each merge size each `Cross` stage
/// and its `Merge` stage. A stage's passes touch disjoint tiles, so they run on as many units as
/// there are passes, one op a stage (an op's barrier orders the stages: a stage reads what the
/// one before wrote). One unit running a whole schedule in turn spent ~2.15 ms on a 1,024-wide
/// top-k (Qwen4's QSA, `crates/tt-dummy/README.md`).
pub fn stages(spec: &Spec) -> Vec<Vec<Pass>> {
    let tiles = spec.tiles();
    let mut stages: Vec<Vec<Pass>> = vec![(0..tiles)
        .map(|tile| Pass::Local {
            tile,
            last: tiles == 1,
        })
        .collect()];
    let mut kt = 2;
    while kt <= tiles {
        let mut jt = kt / 2;
        while jt >= 1 {
            stages.push(
                (0..tiles)
                    .filter_map(|lo| {
                        let hi = lo ^ jt;
                        (hi > lo).then_some(Pass::Cross {
                            lo,
                            hi,
                            ascending: lo & kt == 0,
                        })
                    })
                    .collect(),
            );
            jt /= 2;
        }
        stages.push(
            (0..tiles)
                .map(|tile| Pass::Merge {
                    tile,
                    ascending: tile & kt == 0,
                    last: kt == tiles,
                })
                .collect(),
        );
        kt *= 2;
    }
    stages
}

/// `(tiles in, tiles out)` of a kernel.
pub fn tiles_io(spec: &Spec, kernel: Kernel) -> (usize, usize) {
    let (keys, out_keys) = match kernel {
        Kernel::Local { .. } | Kernel::Merge { .. } => (1, 1),
        Kernel::Cross { .. } => (2, 2),
    };
    let indices = if spec.indices { keys } else { 0 };
    // A local sort reads keys only: its indices are made, not read.
    let read = match kernel {
        Kernel::Local { .. } => keys,
        _ => keys + indices,
    };
    (read, out_keys + indices)
}

/// `Dst` row of slot `s` of the tile at `tile` rows (in tiles) from row 0.
pub(super) fn row(tile: usize, s: usize) -> u32 {
    TILE_ROWS * tile as u32 + 2 * s as u32
}

/// Unconditionally exchange two registers' lanes (`SFPSWAP_MOD1_SWAP`).
fn swap(p: &mut Program, a: LReg, b: LReg) {
    p.raw(encode::sfpswap(b.index(), a.index(), 0).unwrap());
}

/// Where a compare-exchange's four vectors are in `Dst`.
struct Wires {
    ka: u32,
    kb: u32,
    ia: u32,
    ib: u32,
}

/// Compare-exchange wires `a` and `b`: afterwards `a` holds the one that
/// comes first if `ascending`, last otherwise, in the order of `(key, index)`.
fn exchange(p: &mut Program, spec: &Spec, w: &Wires, ascending: bool, tie_break: bool) {
    p.load(KA, Format::Int32, w.ka);
    p.load(KB, Format::Int32, w.kb);
    if spec.indices {
        p.load(IA, Format::Int32, w.ia);
        p.load(IB, Format::Int32, w.ib);
    }
    // Swap exactly when `first` comes before `second` in the sorted order.
    let ((fk, fi), (sk, si)) = if ascending {
        ((KB, IB), (KA, IA))
    } else {
        ((KA, IA), (KB, IB))
    };
    let before = |x: LReg, y: LReg| {
        if spec.descending {
            Cond::Less(y, x)
        } else {
            Cond::Less(x, y)
        }
    };
    if spec.indices && tie_break {
        // Equal keys: order by index, indices only.
        p.if_(Cond::LessEq(KA, KB), |p| {
            p.if_(Cond::LessEq(KB, KA), |p| {
                p.if_(Cond::Less(fi, si), |p| swap(p, IA, IB));
            });
        });
    }
    p.if_(before(fk, sk), |p| {
        swap(p, KA, KB);
        if spec.indices {
            swap(p, IA, IB);
        }
    });
    p.store(KA, Format::Int32, w.ka);
    p.store(KB, Format::Int32, w.kb);
    if spec.indices {
        p.store(IA, Format::Int32, w.ia);
        p.store(IB, Format::Int32, w.ib);
    }
}

/// The wire pairs of the bitonic network over `wires` wires in program order:
/// `(a, b, ascending)` -- the whole network.
pub fn network(wires: usize) -> Vec<(usize, usize, bool)> {
    assert!(wires.is_power_of_two());
    let mut out = Vec::new();
    let mut k = 2;
    while k <= wires {
        let mut j = k / 2;
        while j >= 1 {
            for a in 0..wires {
                let b = a ^ j;
                if b > a {
                    out.push((a, b, a & k == 0));
                }
            }
            j /= 2;
        }
        k *= 2;
    }
    out
}

/// A deliberate defect for a gate's negative control: the sort must be
/// caught being wrong, so the oracle's sensitivity is itself tested.
#[cfg(test)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Mutation {
    /// The kernel's network without its `n`th wire pair.
    DropExchange(usize),
    /// Equal keys are not ordered by original index.
    NoTieBreak,
}

/// A kernel's program. The tile layout in `Dst`: key tiles first, then index
/// tiles; `Local` and `Merge` have one of each, `Cross` two (lower tile's
/// first).
pub fn program(spec: Spec, kernel: Kernel) -> Result<Vec<Instruction>, SortError> {
    build(
        spec,
        kernel,
        #[cfg(test)]
        None,
    )
}

pub(super) fn build(
    spec: Spec,
    kernel: Kernel,
    #[cfg(test)] mutation: Option<Mutation>,
) -> Result<Vec<Instruction>, SortError> {
    spec.check()?;
    let mut p = Program::new();
    let convert = spec.elem == Elem::I32;
    let (keys, indexed) = match kernel {
        Kernel::Cross { .. } => (2, spec.indices),
        _ => (1, spec.indices),
    };
    // Index tiles follow the key tiles.
    let key = |tile: usize, s: usize| row(tile, s);
    let index = |tile: usize, s: usize| row(keys + tile, s);
    let to_hardware_order = |p: &mut Program, rows: &mut dyn Iterator<Item = u32>| {
        for r in rows {
            p.load(KA, Format::Int32, r);
            p.if_(Cond::Lt0(KA), |p| p.xor(MASK, KA));
            p.store(KA, Format::Int32, r);
        }
    };
    #[allow(unused_mut)]
    let mut tie_break = true;
    #[cfg(test)]
    if mutation == Some(Mutation::NoTieBreak) {
        tie_break = false;
    }
    let mut pairs: Vec<(usize, usize, bool)> = Vec::new();
    match kernel {
        Kernel::Local { tile, last } => {
            let base = tile * SLOTS;
            let valid = spec.n.saturating_sub(base).min(SLOTS);
            if convert {
                p.loadi_bits(MASK, 0x7fff_ffff);
                to_hardware_order(&mut p, &mut (0..valid).map(|s| key(0, s)));
            }
            if valid < SLOTS {
                p.loadi_bits(KA, spec.sentinel());
                for s in valid..SLOTS {
                    p.store(KA, Format::Int32, key(0, s));
                }
            }
            if indexed {
                for s in 0..SLOTS {
                    p.loadi_bits(IA, (base + s) as u32);
                    p.store(IA, Format::Int32, index(0, s));
                }
            }
            // The merges up to size 32; in a longer network the last of them
            // runs backwards on odd tiles, so the next level finds a bitonic
            // sequence.
            let flip = spec.tiles() > 1 && tile % 2 == 1;
            let mut k = 2;
            while k <= SLOTS {
                let mut j = k / 2;
                while j >= 1 {
                    for a in 0..SLOTS {
                        let b = a ^ j;
                        if b > a {
                            pairs.push((a, b, (a & k == 0) != (flip && k == SLOTS)));
                        }
                    }
                    j /= 2;
                }
                k *= 2;
            }
            #[cfg(test)]
            if let Some(Mutation::DropExchange(i)) = mutation {
                if i < pairs.len() {
                    pairs.remove(i);
                }
            }
            for &(a, b, ascending) in &pairs {
                let w = Wires {
                    ka: key(0, a),
                    kb: key(0, b),
                    ia: index(0, a),
                    ib: index(0, b),
                };
                exchange(&mut p, &spec, &w, ascending, tie_break);
            }
            if convert && last {
                p.loadi_bits(MASK, 0x7fff_ffff);
                to_hardware_order(&mut p, &mut (0..SLOTS).map(|s| key(0, s)));
            }
        }
        Kernel::Cross { ascending } => {
            #[allow(unused_mut)]
            let mut all: Vec<usize> = (0..SLOTS).collect();
            #[cfg(test)]
            if let Some(Mutation::DropExchange(i)) = mutation {
                if i < all.len() {
                    all.remove(i);
                }
            }
            for s in all {
                let w = Wires {
                    ka: key(0, s),
                    kb: key(1, s),
                    ia: index(0, s),
                    ib: index(1, s),
                };
                exchange(&mut p, &spec, &w, ascending, tie_break);
            }
        }
        Kernel::Merge { ascending, last } => {
            let mut j = SLOTS / 2;
            while j >= 1 {
                for a in 0..SLOTS {
                    let b = a ^ j;
                    if b > a {
                        pairs.push((a, b, ascending));
                    }
                }
                j /= 2;
            }
            #[cfg(test)]
            if let Some(Mutation::DropExchange(i)) = mutation {
                if i < pairs.len() {
                    pairs.remove(i);
                }
            }
            for &(a, b, asc) in &pairs {
                let w = Wires {
                    ka: key(0, a),
                    kb: key(0, b),
                    ia: index(0, a),
                    ib: index(0, b),
                };
                exchange(&mut p, &spec, &w, asc, tie_break);
            }
            if convert && last {
                p.loadi_bits(MASK, 0x7fff_ffff);
                to_hardware_order(&mut p, &mut (0..SLOTS).map(|s| key(0, s)));
            }
        }
    }
    let ins = p.finish();
    // The role program wraps this in a handful of synchronisation words.
    let max = tt_isa::mailbox::PROGRAM_MAX as usize - 64;
    if ins.len() > max {
        return Err(SortError::Program {
            kernel,
            words: ins.len(),
        });
    }
    Ok(ins)
}
