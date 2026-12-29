//! Which of a unit's blocks share one command list ([`linked_groups`]).

use std::sync::Arc;

use tt_isa::isa::Instruction;

use crate::runtime;
use crate::tensor::{self, Step, TensorError};

/// [`crate::program_cache::admitted`], for a cache of `cache` bytes.
pub(super) fn admitted(words: usize, cache: u64) -> bool {
    words > 0 && words as u64 * 4 <= cache / 2
}

/// One double-buffered block: its gather, its kernel, its scatter.
pub(super) struct Block {
    pub(super) half: Option<u8>,
    pub(super) gather: (&'static str, Vec<[u32; 8]>),
    pub(super) roles: Arc<[Vec<Instruction>; 3]>,
    pub(super) init: Vec<runtime::SemaphoreInit>,
    pub(super) mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
    pub(super) loops: Arc<[Vec<crate::code::Loop>; 3]>,
    pub(super) scatter: (&'static str, Vec<[u32; 8]>),
}

/// A unit's steps, as [`control_segments`] lays them out.
///
/// [`control_segments`]: super::segments::control_segments
pub(super) enum Item {
    Step(Step),
    /// Consecutive double-buffered blocks to overlap.
    Group(Vec<Block>),
}

/// Blocks per group at most: a group is one list, and a block is a gather
/// record, a launch, a wait and a scatter record.
pub(crate) const GROUP_MAX: usize = 40;

/// What a linked group's list holds past its blocks' entries at most: the packet's header, launch,
/// last wait, a leading catch-up and a folded barrier ([`linked_groups`]).
pub(crate) const LINKED_LIST: usize = 8;
/// And past a block's: its credits and slot-reuse waits (`execution_groups`).
pub(crate) const LINKED_CHUNK: usize = 6 + 3;

/// Compatible gather/compute/scatter batches, including single-buffered ones.
/// For an op whose units hand each other data by credits (`tile_op::reuse`: a credit wait on
/// one of the op-level credit words), each unit's jobs cut into groups of the same chunks, in
/// order, a hole (an empty job) as a placeholder for each group it stands for; `None` for any
/// other op.
///
/// The session queues an op's segments in rounds, every unit's first, then every unit's second,
/// and waits on a unit for room or a drain in the middle of a round. That wait is safe only if
/// what the unit's queued segments wait for on other units is in segments those units already
/// have: no later than its own round. A unit's lists, cut by their own entries, are not: a
/// holder's chunks carry a credit for each reader, so its segments hold fewer chunks than its
/// readers', which ran ahead of it into segments that waited on one the host had yet to queue
/// (H1's product on 120 tiles, card 0, 2026-10-28). Cut at the same chunks, with a hole where a
/// unit sits a round out ([`crate::tile_op::distribute::Shared`]), a segment waits only on the
/// same round's or earlier.
///
/// A job is a block a chunk (a gather list, a kernel, a scatter list); every job of the op has
/// as many chunks, and a group is as many chunks as the longest unit's fit one list. Jobs of
/// different chunk counts are taken only where each unit has one, and it is one list. A unit's first
/// job may lead with a list read ahead ([`tensor::BUSY_PREFETCH`]), which waits on no unit: where any
/// does, those lists are a round of their own before the first, a hole on a unit without one.
#[allow(clippy::type_complexity)]
pub(crate) fn linked_groups(
    jobs: &[tensor::Job],
    units: usize,
) -> Result<Option<Vec<Vec<Option<Vec<Step>>>>>, TensorError> {
    use tt_isa::dm::{op, CREDITS, CREDITS_END, LIST_MAX};
    // The mesh's arrival word (`crate::mesh::ARRIVED`) is waited on by one unit's op alone,
    // filled from another card: not a link between this op's units.
    let mesh = tt_isa::dm::credit_word(crate::mesh::ARRIVED);
    let linked = jobs.iter().flatten().any(|step| match step {
        Step::List { entries, .. } => entries.iter().any(|e| {
            e[0] == op::WAIT_CREDIT
                && e[1] != mesh
                && (CREDITS..CREDITS_END).contains(&(e[1] as u64))
        }),
        _ => false,
    });
    if !linked {
        return Ok(None);
    }
    let refuse = |why: &str| Err(TensorError::Shape(format!("a linked op: {why}")));
    // A job's list read ahead, and its chunks.
    let split = |job: &'_ [Step]| -> usize {
        usize::from(
            matches!(job.first(), Some(Step::List { what, .. }) if *what == tensor::BUSY_PREFETCH),
        )
    };
    let mut leads = false;
    let mut chunks = None;
    let mut uneven = false;
    let mut widest = 0usize;
    for (j, job) in jobs.iter().enumerate().filter(|(_, j)| !j.is_empty()) {
        let (lead, job) = job.split_at(split(job));
        if let Some(Step::List { entries, .. }) = lead.first() {
            if j >= units {
                return refuse("a list read ahead of a job not its unit's first");
            }
            if entries.iter().any(|e| e[0] == op::WAIT_CREDIT) {
                return refuse("a list read ahead waits on a unit");
            }
            leads = true;
        }
        if job.len() % 3 != 0 {
            return refuse("a job is not whole chunks");
        }
        uneven |= *chunks.get_or_insert(job.len() / 3) != job.len() / 3;
        for block in job.chunks(3) {
            let (Step::List { entries: g, .. }, Step::Kernel { .. }, Step::List { entries: s, .. }) =
                (&block[0], &block[1], &block[2])
            else {
                return refuse("a chunk is not a gather, a kernel and a scatter");
            };
            widest = widest.max(g.len() + s.len());
        }
    }
    let Some(chunks) = chunks else {
        return Ok(None);
    };
    if uneven {
        // Jobs of different chunk counts cannot be cut at the same chunks: only whole, a unit's
        // one job in one list, so that all any unit waits for is in the first round.
        let entries = |job: &tensor::Job| -> usize {
            let lists = job.iter().map(|step| match step {
                Step::List { entries, .. } => entries.len(),
                _ => 0,
            });
            lists.sum::<usize>() + job.len() / 3 * LINKED_CHUNK + LINKED_LIST
        };
        let whole =
            |job: &tensor::Job| entries(job) <= LIST_MAX as usize && job.len() / 3 <= GROUP_MAX;
        if leads || jobs.len() > units || !jobs.iter().all(whole) {
            return refuse("its jobs have different chunk counts, and are not one list each");
        }
        let mut out: Vec<Vec<Option<Vec<Step>>>> = jobs
            .iter()
            .map(|job| {
                (!job.is_empty())
                    .then(|| Some(job.clone()))
                    .into_iter()
                    .collect()
            })
            .collect();
        out.resize(units, Vec::new());
        return Ok(Some(out));
    }
    let per = (LIST_MAX as usize - LINKED_LIST) / (widest + LINKED_CHUNK);
    let k = per.clamp(1, GROUP_MAX);
    // Not inside a weight-stream product's subblock: its later chunks go with its first, as many
    // subblocks a list as the entries of the unit with the most leave room for.
    let held = |c: usize| {
        jobs.iter().any(|job| {
            matches!(job.get(3 * c), Some(Step::List { what, .. })
                if *what == crate::matmul::weight_stream::HELD)
        })
    };
    let mut cuts: Vec<usize> = (0..chunks).step_by(k).collect();
    // Nor by the widest chunk where a job's first is far wider than the rest.
    let summed = jobs.iter().flatten().any(
        |step| matches!(step, Step::List { what, .. } if *what == crate::attention_bounded::GATHER),
    );
    if summed || (0..chunks).any(held) {
        let entries = |job: &tensor::Job, c: usize| -> usize {
            let lists = job[3 * c..3 * c + 3].iter().map(|step| match step {
                Step::List { entries, .. } => entries.len(),
                _ => 0,
            });
            lists.sum::<usize>() + LINKED_CHUNK
        };
        let starts: Vec<usize> = (0..chunks).filter(|&c| !held(c)).chain([chunks]).collect();
        let fits = |a: usize, b: usize| {
            let whole = |job: &tensor::Job| {
                (a..b).map(|c| entries(job, c)).sum::<usize>() + LINKED_LIST <= LIST_MAX as usize
            };
            b - a <= GROUP_MAX && jobs.iter().filter(|j| !j.is_empty()).all(whole)
        };
        cuts = vec![0];
        for w in starts.windows(2) {
            let from = *cuts.last().expect("the first");
            if !fits(from, w[1]) {
                if w[0] == from || !fits(w[0], w[1]) {
                    return refuse("a subblock's chunks do not fit one list");
                }
                cuts.push(w[0]);
            }
        }
    }
    let groups = cuts.len();
    cuts.push(chunks);
    let mut out: Vec<Vec<Option<Vec<Step>>>> = vec![Vec::new(); units];
    for (j, job) in jobs.iter().enumerate() {
        let unit = &mut out[j % units];
        let (lead, job) = job.split_at(split(job));
        if leads && j < units {
            unit.push((!lead.is_empty()).then(|| lead.to_vec()));
        }
        if job.is_empty() {
            unit.extend(std::iter::repeat_with(|| None).take(groups));
            continue;
        }
        unit.extend(
            cuts.windows(2)
                .map(|w| Some(job[3 * w[0]..3 * w[1]].to_vec())),
        );
    }
    // Trailing holes stand for nothing.
    for unit in &mut out {
        while unit.last().is_some_and(Option::is_none) {
            unit.pop();
        }
    }
    Ok(Some(out))
}

pub(super) fn execution_groups(steps: Vec<Step>, cache: u64) -> Vec<Item> {
    use tt_isa::dm::LIST_MAX;
    let mut items: Vec<Item> = Vec::new();
    let mut run: Vec<Block> = Vec::new();
    let mut run_entries = 0usize;
    let flush = |run: &mut Vec<Block>, items: &mut Vec<Item>| {
        if !run.is_empty() {
            items.push(Item::Group(std::mem::take(run)));
        }
    };
    let mut steps = steps.into_iter().peekable();
    let mut last_half: Option<u8> = None;
    let mut resident_bytes = 0u64;
    let mut seen: Vec<Arc<[Vec<Instruction>; 3]>> = Vec::new();
    while let Some(step) = steps.next() {
        // A block: this list, then a kernel staged in a half, then a list.
        let is_block = matches!(step, Step::List { .. })
            && matches!(steps.peek(), Some(Step::Kernel { roles, .. })
                if roles.iter().all(|p| p.is_empty() || admitted(p.len(), cache)));
        if !is_block {
            flush(&mut run, &mut items);
            last_half = None;
            items.push(Item::Step(step));
            continue;
        }
        let Step::List { what, entries } = step else {
            unreachable!()
        };
        let Some(Step::Kernel {
            roles,
            init,
            mop,
            loops,
            half,
        }) = steps.next()
        else {
            unreachable!()
        };
        let scatter = match steps.next() {
            Some(Step::List { what, entries }) => (what, entries),
            other => {
                // Not a block after all: put it back as plain steps.
                flush(&mut run, &mut items);
                last_half = None;
                items.push(Item::Step(Step::List { what, entries }));
                items.push(Item::Step(Step::Kernel {
                    roles,
                    init,
                    mop,
                    loops,
                    half: None,
                }));
                if let Some(o) = other {
                    items.push(Item::Step(o));
                }
                continue;
            }
        };
        // Its credits (reserve, push, wait, pop) and up to two slot-reuse
        // waits (`streaming_segments`).
        let block_entries = entries.len() + scatter.1.len() + 6;
        let bytes: u64 = roles.iter().map(|p| p.len() as u64 * 4).sum();
        let new = !seen.iter().any(|r| Arc::ptr_eq(r, &roles));
        let joins = !run.is_empty()
            && (half != last_half && half.is_some() && last_half.is_some() || half.is_none() && last_half.is_none())
            && run.len() < GROUP_MAX
            && run_entries + block_entries + 3 < LIST_MAX as usize
            && (!new || resident_bytes + bytes + 3 * (4 + 4 * (run.len() + 1)) as u64 * 4 <= cache)
            // Not the loops: a group's programs are all resident, and a
            // resident program carries its own (`add_kernel`) -- an
            // element-wise run's repeat its tile count.
            && run
                .last()
                .is_some_and(|b| b.init == init && b.mop == *mop);
        if !joins {
            flush(&mut run, &mut items);
            run_entries = 0;
            resident_bytes = 0;
            seen.clear();
        }
        if !seen.iter().any(|r| Arc::ptr_eq(r, &roles)) {
            resident_bytes += bytes;
            seen.push(roles.clone());
        }
        run_entries += block_entries;
        last_half = half;
        run.push(Block {
            half,
            gather: (what, entries),
            roles,
            init,
            mop: *mop,
            loops,
            scatter,
        });
    }
    flush(&mut run, &mut items);
    items
}
