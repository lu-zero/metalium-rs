//! What a gate or a probe may leave out of an attention job, or cap: process-wide, results mostly wrong.

/// Which of a job's seven kernels run ([`probe_stages`]): bit `s` for kernel `s`.
pub(super) static PROBE_STAGES: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// Run only the kernels whose bit is set in `mask` (`qk`, scale and mask, maximum, `SUB_EXP`,
/// sum, `DIV`, `pv`: bits 0-6), the reads and writes kept, so a probe can time each: the result
/// is then wrong. The job's reads go with the first kernel kept and its writes with the last, so
/// `qk` may be left out too (the reads alone beside one small kernel); a mask with none of the
/// seven keeps `qk`. For `silicon_probe_attention_rows` only.
#[doc(hidden)]
pub fn probe_stages(mask: u32) {
    let mask = if mask & 0x7f == 0 { mask | 1 } else { mask };
    PROBE_STAGES.store(mask, std::sync::atomic::Ordering::SeqCst);
}

/// Whether every job's reads are left out ([`probe_skip_gathers`]).
pub(super) static PROBE_SKIP_GATHERS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Leave out every job's reads (its query rows, keys, mask and values), its kernels and writes
/// kept, so a probe can time what the reads leave: the kernels run on whatever the slots hold and
/// **the result is wrong**. For `silicon_probe_attention_rows` only (the bound of
/// reading the next job's operands ahead, `docs/learnings/failed-approaches.md`).
#[doc(hidden)]
pub fn probe_skip_gathers(on: bool) {
    PROBE_SKIP_GATHERS.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether every job's mask read is left out ([`probe_skip_mask`]).
pub(super) static PROBE_SKIP_MASK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Leave out every job's read of the mask (its `READ_RUN` of `nt` tiles), everything else kept,
/// so a probe can time what reading the mask once a job costs: the kernels add whatever the
/// mask's slots hold and **the result is wrong**. For `silicon_probe_attention_rows` only
/// (attention's read rate, `docs/guide/attention.md`).
#[doc(hidden)]
pub fn probe_skip_mask(on: bool) {
    PROBE_SKIP_MASK.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether each head's positions run as two halves on two units ([`probe_split`]).
static PROBE_SPLIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Run each head whose positions are an even number of tiles as two jobs, each over half of
/// them on its own unit, the first half's jobs then the second's, both writing the head's rows:
/// flash-decode's reads and kernels with no exchange between the halves, so a probe can time
/// them (the result is then wrong). For `silicon_probe_attention_rows` and
/// `traced_generation_stream_ceiling` only.
#[doc(hidden)]
pub fn probe_split(on: bool) {
    PROBE_SPLIT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Most heads a job of [`attention_rows`] runs ([`probe_heads_a_job`]); 0 for no cap.
///
/// [`attention_rows`]: super::attention_rows
pub(super) static PROBE_HEADS_A_JOB: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Run at most `cap` heads a job (0: as many as [`items_per_job`] holds), the deal unchanged
/// otherwise, so a probe can time one head a job against several in one process. The result
/// keeps its bits. For `silicon_probe_attention_rows` only.
#[doc(hidden)]
pub fn probe_heads_a_job(cap: usize) {
    PROBE_HEADS_A_JOB.store(cap, std::sync::atomic::Ordering::SeqCst);
}

/// How many jobs a head runs as under [`probe_split`]: 2 for an even number of position tiles.
#[doc(hidden)]
pub fn probe_runs(l: usize) -> usize {
    let nt = l / 32;
    if PROBE_SPLIT.load(std::sync::atomic::Ordering::Relaxed) && nt >= 2 && nt % 2 == 0 {
        2
    } else {
        1
    }
}
