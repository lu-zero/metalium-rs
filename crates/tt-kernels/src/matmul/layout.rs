//! Where a run's operands and outputs go in L1: the staging, the declared buffers and the slots.

use super::staging::{MATMUL_OUT, MATMUL_STAGE};
use super::{MatmulSemaphores, OutputTile};
use tt_isa::format::TileFormat;
use tt_isa::tile::L1Format;

/// Bytes of one `tt_metal_32x32` tile image in `format`, header included.
pub fn tile_image_bytes(format: L1Format) -> u64 {
    tt_layout::Layout::tt_metal_32x32(format, tt_layout::HostDtype::F32, [1, 32, 32])
        .expect("one 32x32 tile is a valid layout")
        .image()
        .total_bytes() as u64
}

/// Where a matmul run's operands and outputs go in L1, and which semaphores
/// it hands `Dst` over with.
#[derive(Clone, Debug)]
pub struct Layout {
    /// `A`'s first byte.
    pub a_at: u64,
    /// `B`'s first byte.
    pub b_at: u64,
    /// One per output tile, row-major.
    pub outputs: Vec<OutputTile>,
    pub sems: MatmulSemaphores,
    /// What a concurrent run of it initialises: every semaphore of its plan.
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

impl Layout {
    /// The same run with its operands and outputs `by` bytes further on and
    /// its semaphores where they were: the other half of a double-buffered
    /// pair ([`Staging::SlotsHalf`], [`half`]). Two runs that share
    /// semaphores never overlap -- the second starts once the first has
    /// finished, and each leaves its semaphores as it found them.
    pub fn shifted(&self, by: u64) -> Layout {
        Layout {
            a_at: self.a_at + by,
            b_at: self.b_at + by,
            outputs: self
                .outputs
                .iter()
                .map(|o| OutputTile {
                    pairs: o.pairs.iter().map(|&(a, b)| (a + by, b + by)).collect(),
                    out: o.out + by,
                })
                .collect(),
            sems: self.sems,
            init: self.init.clone(),
        }
    }
}

/// Where a `[mt, kt] @ [kt, nt]`-tile matmul's operands and outputs go in L1,
/// without the data: `B`'s first byte, one [`OutputTile`] per output tile, and
/// its semaphores.
///
/// Refuses a shape whose operands would overrun [`MATMUL_OUT`] or whose output
/// would overrun the mailbox, as [`RunError::DoesNotFit`](crate::runtime::RunError).
pub fn plan_layout(
    tiles: [usize; 3],
    in_fmt: L1Format,
) -> Result<Layout, crate::runtime::RunError> {
    plan_layout_in(tiles, in_fmt, Staging::Host)
}

/// How a run's tiles sit in L1.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Staging {
    /// Tile images back to back, as the host tilizes them, and packed output
    /// tiles back to back: [`plan_layout`].
    Host,
    /// One `tt_isa::dm::TILE_SLOT` per tile, operands and outputs alike, with
    /// each output's datums at `TILE_DATA` into its slot -- so the data mover
    /// can copy any tile between GDDR and L1 under the C64 rule, and an output
    /// slot is an operand slot. FP32 in L1 only.
    Slots,
    /// [`Staging::Slots`] in the first half of the data arena, so that a
    /// second block can be staged in the other half ([`Layout::shifted`] by
    /// [`half`]) while this one computes (checklist 9.15).
    SlotsHalf,
}

pub use crate::l1::half;
/// The arena's halves, where [`Staging::SlotsHalf`] stages a run (`crate::l1::half`).
pub(crate) use crate::l1::half_arena;

/// [`plan_layout_in`] in slots ([`Staging::Slots`] or [`Staging::SlotsHalf`]) for a product
/// whose `A` is read packed (`crate::tensor`'s packed `A`): its ring holds the `a_slots` slots
/// the packed rows span, not `mt * kt` (at `K` = 2048, 3 slots against 64: 254 KB of a unit's
/// arena freed). Under [`Staging::Slots`], `B`'s ring sits at the arena's end, `A` and the
/// outputs at its start ([`matmul_requirements_top_b`]), so a prefetch of `B` lands above what the
/// ops before the product plan. The pairs name `A`'s unpacked slots as [`plan_layout_in`]'s do;
/// the caller relays them onto the packed rows.
pub fn plan_layout_packed_a(
    tiles: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
    a_slots: usize,
    b_slot: u64,
) -> Result<Layout, crate::runtime::RunError> {
    assert!(staging != Staging::Host, "a packed A is read into slots");
    planned_slots(
        tiles,
        in_fmt,
        staging,
        a_slots,
        staging == Staging::Slots,
        Slots {
            a: tt_isa::dm::TILE_SLOT,
            b: b_slot,
        },
    )
}

/// [`plan_layout`] for either [`Staging`].
pub fn plan_layout_in(
    tiles: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
) -> Result<Layout, crate::runtime::RunError> {
    plan_layout_route(tiles, in_fmt, staging, Slots::FP32)
}

/// [`plan_layout_in`] with a slot staging's operand tiles their slots apart ([`SrcRoute::slots`]).
/// [`Staging::Host`] lays both operands out at `in_fmt`'s image, whatever `slots`.
pub fn plan_layout_route(
    [mt, kt, nt]: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
    slots: Slots,
) -> Result<Layout, crate::runtime::RunError> {
    use crate::runtime::RunError;
    match staging {
        Staging::Slots | Staging::SlotsHalf => {
            return planned_slots([mt, kt, nt], in_fmt, staging, mt * kt, false, slots)
        }
        Staging::Host => {}
    }
    let (img, align, out_stride, out_skip) = match staging {
        Staging::Host => (tile_image_bytes(in_fmt), 16, 1024 * 4, 0),
        Staging::Slots | Staging::SlotsHalf => unreachable!("planned by plan_slots"),
    };
    let a_bytes = (mt * kt) as u64 * img;
    let b_at = (MATMUL_STAGE + a_bytes).next_multiple_of(align);
    let b_end = b_at + (kt * nt) as u64 * img;
    if b_end > MATMUL_OUT {
        return Err(RunError::DoesNotFit {
            what: "the operand tiles",
            bytes: b_end - MATMUL_STAGE,
            limit: MATMUL_OUT - MATMUL_STAGE,
        });
    }
    let out_bytes = (mt * nt) as u64 * out_stride;
    // The arena's end: the mailboxes, or a planned capture's persistent region (`crate::l1::arena`).
    let end = crate::l1::arena().end;
    if MATMUL_OUT + out_bytes > end {
        return Err(RunError::DoesNotFit {
            what: "the output tiles",
            bytes: out_bytes,
            limit: end.saturating_sub(MATMUL_OUT),
        });
    }
    crate::l1::note_planned_top(MATMUL_OUT + out_bytes);
    let mut outputs = Vec::with_capacity(mt * nt);
    for i in 0..mt {
        for j in 0..nt {
            let pairs = (0..kt)
                .map(|kk| {
                    (
                        MATMUL_STAGE + (i * kt + kk) as u64 * img,
                        b_at + (kk * nt + j) as u64 * img,
                    )
                })
                .collect();
            outputs.push(OutputTile {
                pairs,
                out: MATMUL_OUT + (i * nt + j) as u64 * out_stride + out_skip,
            });
        }
    }
    let (sems, init) = MatmulSemaphores::alone();
    Ok(Layout {
        a_at: MATMUL_STAGE,
        b_at,
        outputs,
        sems,
        init,
    })
}

/// The GDDR path's L1 layout ([`Staging::Slots`]): its kernel's needs as
/// `crate::l1` requirements -- `A`'s and `B`'s tiles, rings from the mover to
/// the unpacker, and the output tiles, a ring from the packer back to the
/// mover -- planned in the data arena. One stage, so all three live at once.
pub fn matmul_requirements([mt, kt, nt]: [usize; 3]) -> MatmulBuffers {
    matmul_requirements_with([mt, kt, nt], mt * kt)
}

/// [`matmul_requirements`] with `a_slots` slots for `A` (a packed `A`'s few,
/// [`packed_a_pairs`]).
pub fn matmul_requirements_with(tiles: [usize; 3], a_slots: usize) -> MatmulBuffers {
    matmul_requirements_placed(tiles, a_slots, false, Slots::FP32)
}

/// [`matmul_requirements_with`] with `B`'s ring against the arena's end
/// ([`crate::l1::Requirements::against_end`]): `A` and the outputs first, `B` above them at the
/// end (`docs/guide/matmul.md`: the ops between two products plan low, and a
/// prefetch of the next product's `B` lands above them).
pub fn matmul_requirements_top_b(tiles: [usize; 3], a_slots: usize, slots: Slots) -> MatmulBuffers {
    matmul_requirements_placed(tiles, a_slots, true, slots)
}

/// The bytes of a slot staging's rings: `a_slots` of `A`'s slots, the outputs' FP32 slots, and
/// `B`'s `kt * nt` tiles its slot apart.
fn slot_bytes([mt, kt, nt]: [usize; 3], a_slots: usize, slots: Slots) -> u64 {
    a_slots as u64 * slots.a + (mt * nt) as u64 * tt_isa::dm::TILE_SLOT + (kt * nt) as u64 * slots.b
}

pub(crate) fn matmul_requirements_placed(
    [mt, kt, nt]: [usize; 3],
    a_slots: usize,
    top_b: bool,
    slots: Slots,
) -> MatmulBuffers {
    use crate::l1::{Endpoint, Requirements};
    use tt_isa::dm::TILE_SLOT;
    let mut req = Requirements::new(1);
    let ring = |req: &mut Requirements, name, page: u64, pages: usize, from, to| {
        // C64: a slot is read from GDDR under the 64-byte congruence rule
        // (divergence row 64), and a slot is a whole number of 64-byte units.
        req.cb(
            name,
            page,
            pages as u32,
            tt_isa::dram::ALIGN,
            from,
            to,
            0..1,
        )
    };
    let a = ring(
        &mut req,
        "matmul A",
        slots.a,
        a_slots,
        Endpoint::Mover,
        Endpoint::Unpack,
    );
    let b_ring = |req: &mut Requirements| {
        ring(
            req,
            "matmul B",
            slots.b,
            kt * nt,
            Endpoint::Mover,
            Endpoint::Unpack,
        )
    };
    let out_ring = |req: &mut Requirements| {
        ring(
            req,
            "matmul out",
            TILE_SLOT,
            mt * nt,
            Endpoint::Pack,
            Endpoint::Mover,
        )
    };
    let (b, out) = match top_b {
        false => {
            let b = b_ring(&mut req);
            (b, out_ring(&mut req))
        }
        true => {
            let out = out_ring(&mut req);
            let b = b_ring(&mut req);
            req.against_end(b);
            (b, out)
        }
    };
    let sems = MatmulSemaphores::declare(&mut req, 0..1);
    MatmulBuffers {
        req,
        a,
        b,
        out,
        sems,
    }
}

/// A matmul's declared buffers ([`matmul_requirements`]).
pub struct MatmulBuffers {
    pub req: crate::l1::Requirements,
    pub a: crate::l1::Buf,
    pub b: crate::l1::Buf,
    pub out: crate::l1::Buf,
    /// `Dst` ready and free ([`MatmulSemaphores`]).
    pub sems: (crate::l1::Sem, crate::l1::Sem),
}

/// [`plan_slots`] for a slot staging, planned once per process for each
/// shape: an op of many same-shaped blocks plans each of them, and the L1
/// planner was most of the host's time for a pipelined 1024^3 matmul's 512
/// blocks.
fn planned_slots(
    tiles: [usize; 3],
    in_fmt: L1Format,
    staging: Staging,
    a_slots: usize,
    top_b: bool,
    slots: Slots,
) -> Result<Layout, crate::runtime::RunError> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 3], L1Format, Staging, usize, bool, u64, u64, Slots);
    // Each layout with what its plan reached and needed, noted again on every hit
    // (`crate::l1::note_planned`); by the arena's end too, and the end `B`'s ring sits against
    // (`crate::l1::ring_end`).
    static CACHE: OnceLock<Mutex<HashMap<Key, (Layout, crate::l1::Planned)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (
        tiles,
        in_fmt,
        staging,
        a_slots,
        top_b,
        crate::l1::arena().end,
        crate::l1::ring_end(),
        slots,
    );
    if let Some((l, p)) = cache.lock().unwrap().get(&key) {
        crate::l1::note_planned(*p);
        return Ok(l.clone());
    }
    let arena = match staging {
        Staging::SlotsHalf => half_arena(),
        // `B` against the ring's end, `A` and the outputs at the arena's start.
        _ if top_b => tt_isa::l1::Region {
            end: crate::l1::ring_end(),
            ..crate::l1::arena()
        },
        _ => crate::l1::arena(),
    };
    let before = crate::l1::take_planned();
    let planned = plan_slots(tiles, in_fmt, arena, a_slots, top_b, slots);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let l = planned?;
    cache.lock().unwrap().insert(key, (l.clone(), p));
    Ok(l)
}

fn plan_slots(
    [mt, kt, nt]: [usize; 3],
    in_fmt: L1Format,
    arena: tt_isa::l1::Region,
    a_slots: usize,
    top_b: bool,
    slots: Slots,
) -> Result<Layout, crate::runtime::RunError> {
    use crate::l1::PlanError;
    use crate::runtime::RunError;
    use tt_isa::dm::TILE_SLOT;
    assert!(
        TileFormat::new(in_fmt).slot_bytes() <= TILE_SLOT,
        "slot staging must fit the operand image"
    );
    if top_b && slot_bytes([mt, kt, nt], a_slots, slots) > arena.len() {
        return Err(RunError::DoesNotFit {
            what: "the operand tiles",
            bytes: slot_bytes([mt, kt, nt], a_slots, slots),
            limit: arena.len(),
        });
    }
    let req =
        std::sync::Arc::new(matmul_requirements_placed([mt, kt, nt], a_slots, top_b, slots).req);
    let plan = req.plan(arena).map_err(|e| match e {
        PlanError::DoesNotFit { name, bytes, arena } => RunError::DoesNotFit {
            what: name,
            bytes,
            limit: arena,
        },
        // A K-block too long for one circular buffer's page counters is too large,
        // not malformed: report it as not fitting, so the chunk search
        // (`plan_uncached`) tries a shorter K-block as it does for L1.
        PlanError::TooManyPages { name, pages, max } => RunError::DoesNotFit {
            what: name,
            bytes: pages as u64 * TILE_SLOT,
            limit: max as u64 * TILE_SLOT,
        },
        e => panic!("the matmul's own requirements are invalid: {e}"),
    })?;
    Ok(slots_layout(
        [mt, kt, nt],
        slots,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// A slot staging's layout of `[mt, kt, nt]` tiles where its requirements
/// ([`matmul_requirements_placed`]) were placed.
pub(crate) fn slots_layout(
    [mt, kt, nt]: [usize; 3],
    slots: Slots,
    l1: &crate::l1::Placed,
) -> Layout {
    use tt_isa::dm::{TILE_DATA, TILE_SLOT};
    let (a_at, b_at, out_at) = (
        l1.addr("matmul A"),
        l1.addr("matmul B"),
        l1.addr("matmul out"),
    );
    let mut outputs = Vec::with_capacity(mt * nt);
    for i in 0..mt {
        for j in 0..nt {
            let pairs = (0..kt)
                .map(|kk| {
                    (
                        a_at + (i * kt + kk) as u64 * slots.a,
                        b_at + (kk * nt + j) as u64 * slots.b,
                    )
                })
                .collect();
            outputs.push(OutputTile {
                pairs,
                out: out_at + (i * nt + j) as u64 * TILE_SLOT + TILE_DATA,
            });
        }
    }
    Layout {
        a_at,
        b_at,
        outputs,
        sems: MatmulSemaphores::placed(l1),
        init: l1.semaphore_init(),
    }
}

/// The bytes each operand's tile takes in a GDDR-staged plan's L1 (`A`'s, `B`'s): its format's slot
/// ([`TileFormat::slot_bytes`]), as a gather reads it there, so a packed operand's ring holds more
/// tiles. The outputs are FP32 slots ([`tt_isa::dm::TILE_SLOT`]) whatever the operands.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Slots {
    pub a: u64,
    pub b: u64,
}

impl Slots {
    /// Two FP32 operands.
    pub const FP32: Slots = Slots {
        a: tt_isa::dm::TILE_SLOT,
        b: tt_isa::dm::TILE_SLOT,
    };
}
