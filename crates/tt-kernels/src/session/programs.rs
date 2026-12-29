//! Programs in the units' caches: a segment's stored form, its fused form, and its place there.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use tt_device::{Device, Transport};
use tt_isa::isa::Instruction;
use tt_isa::noc::{Noc0, NocCoord};

use super::host_dma::with_words_le_bytes;
use super::probes::PROBE_SKIP_STREAM_RESTORE;
use super::program_bytes::{op_programs_charge, program_meter_charge};
use super::segments::Segment;
use super::{program_meter, Session};
use crate::program_cache::ProgramCache;
use crate::runtime::RunError;
use crate::tensor::TensorError;
use crate::trace::{self, TraceError};

/// Make every program `seg`'s kernels name resident on the tile, uploading
/// what is missing, and return each kernel's `(address, words)` per role
/// (`(0, 0)` for an empty one). Everything placed stays pinned until the list
/// has finished. If fragmentation leaves no room beside what is pinned, the
/// cache starts again from empty: ownership grouping keeps programs within
/// the region, so they always fit a fresh one.
/// Role `t`'s program of a kernel as the cache stores it (`Code::stored`),
/// with its [`program_cache::hash`]: worked out once per program, not once
/// per kernel enqueued -- on 8 tiles, re-encoding and rehashing every
/// program on every list cost the host more than the device spent on the op.
/// Keyed by the programs' allocations, which the memo keeps alive, so a key
/// is never reused; cleared when it grows past `MEMO_MAX`, since some ops
/// build fresh programs every call.
///
/// With `fuse` ([`Session::set_ttinsn`]), the math role's program as fused `.ttinsn` code when it
/// pushes [`FUSE_MIN_WORDS`] words or more and has a fused form, its length flagged
/// `tt_isa::ttinsn::FUSED`.
pub(super) fn stored_program(
    roles: &Arc<[Vec<Instruction>; 3]>,
    loops: &Arc<[Vec<crate::code::Loop>; 3]>,
    t: usize,
    fuse: bool,
) -> Result<(Arc<[u32]>, u32, u64), TensorError> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Stored = (Arc<[u32]>, u32, u64);
    type Entry = (
        Arc<[Vec<Instruction>; 3]>,
        Arc<[Vec<crate::code::Loop>; 3]>,
        [Option<Stored>; 3],
    );
    const MEMO_MAX: usize = 4096;
    // The roles' and loops' allocations, and whether the math role is fused.
    type Key = (usize, usize, u8);
    static MEMO: OnceLock<Mutex<HashMap<Key, Entry>>> = OnceLock::new();
    // No loops is one key, whichever allocation carries it: matmuls and
    // reductions build a fresh empty table for every kernel.
    let loops_key = if loops.iter().all(Vec::is_empty) {
        0
    } else {
        Arc::as_ptr(loops) as usize
    };
    // 0 pushed, 1 fused, 2 fused and mutated ([`probe_fuse_mutation`]).
    let fuse = match (fuse && t == 1, PROBE_FUSE_MUTATION.load(Ordering::Relaxed)) {
        (false, _) => 0u8,
        (true, false) => 1,
        (true, true) => 2,
    };
    let key = (Arc::as_ptr(roles) as usize, loops_key, fuse);
    let mut memo = MEMO
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(s) = memo.get(&key).and_then(|e| e.2[t].clone()) {
        return Ok(s);
    }
    let code = crate::code::Code {
        ins: roles[t].clone(),
        loops: loops[t].clone(),
    };
    if let Some(i) = code.unsettled() {
        return Err(TensorError::Shape(format!(
            "role {t}: {i:?} reads a GPR whose sum may still be under way: put \
             datapath::gpr_settled between them"
        )));
    }
    let fused = (fuse != 0)
        .then(|| fused_form(&code))
        .flatten()
        .map(|mut w| {
            if fuse == 2 {
                mutate_fused(&mut w);
            }
            let n = w.len() as u32;
            (w, n | tt_isa::ttinsn::FUSED)
        });
    let (words, len_word) = match fused {
        Some(f) => f,
        None => code
            .stored()
            .map_err(|e| TensorError::Shape(e.to_string()))?,
    };
    let h = crate::program_cache::hash(&words);
    let stored: Stored = (Arc::from(words), len_word, h);
    if memo.len() >= MEMO_MAX && !memo.contains_key(&key) {
        memo.clear();
    }
    memo.entry(key)
        .or_insert_with(|| (roles.clone(), loops.clone(), [None, None, None]))
        .2[t] = Some(stored.clone());
    Ok(stored)
}

/// Pushed words from which the math role's program runs as fused `.ttinsn` code
/// ([`Session::set_ttinsn`]): calling it costs the runner an instruction-cache invalidation
/// (~330 cycles a run) that saves ~2.1 cycles a word pushed.
pub const FUSE_MIN_WORDS: usize = 256;

/// Kernels placed with fused math programs ([`Session::set_ttinsn`]), process-wide: what a gate
/// asserts to know the fused path ran.
static FUSED_PLACED: AtomicU64 = AtomicU64::new(0);

/// [`FUSED_PLACED`].
pub fn fused_placements() -> u64 {
    FUSED_PLACED.load(Ordering::Relaxed)
}

/// Where the last fused program was placed, on whichever unit placed it last.
static LAST_FUSED_AT: AtomicU64 = AtomicU64::new(0);

/// [`LAST_FUSED_AT`]: a gate's evidence that two fused programs ran from one address.
#[doc(hidden)]
pub fn probe_last_fused_at() -> u64 {
    LAST_FUSED_AT.load(Ordering::Relaxed)
}

static PROBE_FUSE_MUTATION: AtomicBool = AtomicBool::new(false);

/// A gate's negative control, never for use: fused code built from now on has the immediate of
/// every `SFPLOADI` (the constants its program loads) changed in its lowest bit, after the host's
/// checks (`crate::code::Code::fused`), so the card computes with other constants than the
/// program's. (The first alone was not enough: precise `GELU`'s first constant reaches none of a
/// gate's outputs.) A gate that compares fused against pushed results must then see them differ, which
/// shows the card ran the fused code. The kernel's synchronisation is left as it was.
#[doc(hidden)]
pub fn probe_fuse_mutation(on: bool) {
    PROBE_FUSE_MUTATION.store(on, Ordering::Relaxed);
}

/// [`probe_fuse_mutation`]'s change.
fn mutate_fused(words: &mut [u32]) {
    use tt_isa::isa::generated::defs::SFPLOADI;
    for w in words.iter_mut() {
        if *w & 3 != 3 && SFPLOADI.matches(w.rotate_right(2)) {
            *w = (w.rotate_right(2) ^ 1).rotate_left(2);
        }
    }
}

/// `code` as fused `.ttinsn` code, if it pushes [`FUSE_MIN_WORDS`] words or more and has a fused
/// form ([`crate::code::Code::fused`]).
fn fused_form(code: &crate::code::Code) -> Option<Vec<u32>> {
    let fused = code.fused().ok()?;
    let pushed = tt_isa::ttinsn::validate(&fused).ok()?;
    (pushed >= FUSE_MIN_WORDS as u64).then_some(fused)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn place_programs<T: Transport>(
    dev: &mut Device<T>,
    window: &tt_device::Window,
    tile: NocCoord<Noc0>,
    cache: &mut ProgramCache,
    seg: &Segment,
    in_flight: bool,
    fuse: bool,
    label: &'static str,
) -> Result<Vec<[(u32, u32); 3]>, PlaceError> {
    use crate::program_cache::{CacheError, Placed};
    type KernelKey<'a> = (usize, &'a [Vec<crate::code::Loop>; 3]);
    let use_map = seg.kernel_roles.len() > 8;
    for attempt in 0..2 {
        let mut placed: Vec<[(u32, u32); 3]> = Vec::with_capacity(seg.kernel_roles.len());
        let mut seen_kernels: Option<std::collections::HashMap<KernelKey<'_>, usize>> =
            use_map.then(|| std::collections::HashMap::with_capacity(seg.kernel_roles.len()));
        let mut full = false;
        'kernels: for (k, roles) in seg.kernel_roles.iter().enumerate() {
            let duplicate =
                match seen_kernels.as_ref() {
                    Some(map) => map
                        .get(&(Arc::as_ptr(roles) as usize, seg.kernel_loops[k].as_ref()))
                        .copied(),
                    None => seg.kernel_roles[..k].iter().enumerate().position(
                        |(index, roles_before)| {
                            Arc::ptr_eq(roles_before, roles)
                                && seg.kernel_loops[index] == seg.kernel_loops[k]
                        },
                    ),
                };
            if let Some(j) = duplicate {
                placed.push(placed[j]);
                continue;
            }
            let mut p = [(0, 0); 3];
            for (t, program) in roles.iter().enumerate() {
                if program.is_empty() {
                    continue;
                }
                let (words, len_word, h) = stored_program(roles, &seg.kernel_loops[k], t, fuse)
                    .map_err(PlaceError::Failed)?;
                // A trace's programs may make room only once nothing queued can run them: a
                // replay restores them (`Session::replay`).
                let placed_here = cache.place_hashed_evicting(&words, h, !in_flight);
                if matches!(placed_here, Ok(Placed::Hit(_) | Placed::Upload(_))) {
                    program_meter_charge(
                        tile,
                        h,
                        (words.len() as u64 * 4).next_multiple_of(16),
                        label,
                    );
                    op_programs_charge(tile, h, (words.len() as u64 * 4).next_multiple_of(16));
                }
                let at = match placed_here {
                    Ok(Placed::Hit(at)) => at,
                    Ok(Placed::Upload(at)) => {
                        with_words_le_bytes(&words, |bytes| dev.l1_write(window, tile, at, bytes))
                            .map_err(|e| PlaceError::Failed(e.into()))?;
                        at
                    }
                    Ok(Placed::Bypass) => {
                        return Err(PlaceError::Failed(TensorError::Shape(
                            "a resident list names a program too large to cache".into(),
                        )))
                    }
                    Err(CacheError::Full { .. }) => {
                        full = true;
                        break 'kernels;
                    }
                };
                if len_word & tt_isa::ttinsn::FUSED != 0 {
                    FUSED_PLACED.fetch_add(1, Ordering::Relaxed);
                    LAST_FUSED_AT.store(at, Ordering::Relaxed);
                }
                p[t] = (at as u32, len_word);
            }
            if let Some(map) = seen_kernels.as_mut() {
                map.insert(
                    (Arc::as_ptr(roles) as usize, seg.kernel_loops[k].as_ref()),
                    k,
                );
            }
            placed.push(p);
        }
        if !full && seg.streaming {
            let capacity = seg.entries[0][3];
            let mut scripts = [(0u32, 0u32); 3];
            for (role, script) in scripts.iter_mut().enumerate() {
                let mut words = vec![
                    tt_isa::dataflow::VERSION,
                    placed.len() as u32,
                    capacity,
                    role as u32,
                ];
                for programs in &placed {
                    words.extend([programs[role].0, programs[role].1, 0, 0]);
                }
                let length = words.len() as u32 | tt_isa::dataflow::STREAMED;
                let words: Arc<[u32]> = words.into();
                let hash = crate::program_cache::hash(&words);
                // As the kernels' programs above: another trace's held scripts may make room once
                // nothing queued can run them (a replay restores them, as it does its programs).
                let placed_here = cache.place_hashed_evicting(&words, hash, !in_flight);
                if matches!(placed_here, Ok(Placed::Hit(_) | Placed::Upload(_))) {
                    let bytes = (words.len() as u64 * 4).next_multiple_of(16);
                    program_meter_charge(tile, hash, bytes, "(list scripts)");
                    op_programs_charge(tile, hash, bytes);
                }
                let address = match placed_here {
                    Ok(Placed::Hit(address)) => address,
                    Ok(Placed::Upload(address)) => {
                        with_words_le_bytes(&words, |bytes| {
                            dev.l1_write(window, tile, address, bytes)
                        })
                        .map_err(|error| PlaceError::Failed(error.into()))?;
                        address
                    }
                    Err(CacheError::Full { .. }) => {
                        full = true;
                        break;
                    }
                    _ => {
                        return Err(PlaceError::Failed(TensorError::Shape(
                            "streaming program does not fit the resident cache".into(),
                        )))
                    }
                };
                *script = (address as u32, length);
            }
            if !full {
                return Ok(vec![scripts]);
            }
        }
        if !full {
            return Ok(placed);
        }
        // Lists still queued run programs pinned here: making room now would
        // overwrite them under a running list (as it did, on silicon, some
        // fourteen thousand lists into a batched MNIST run). The caller
        // drains the queue and asks again.
        if in_flight {
            return Err(PlaceError::Full);
        }
        cache.unpin_all();
        if attempt == 0 {
            // All but what a trace holds, which its replays run.
            cache.clear_unheld();
        }
    }
    // Cleared of everything no trace holds and still refused: say what the
    // traces leave and what the list asked for.
    let mut seen = std::collections::HashSet::new();
    let mut needed = 0u64;
    for (k, roles) in seg.kernel_roles.iter().enumerate() {
        for (t, program) in roles.iter().enumerate() {
            if program.is_empty() {
                continue;
            }
            let (words, _, h) =
                stored_program(roles, &seg.kernel_loops[k], t, fuse).map_err(PlaceError::Failed)?;
            if seen.insert(h) {
                needed += (words.len() as u64 * 4).next_multiple_of(16);
            }
        }
    }
    let room = cache.room();
    let (largest, metered) = program_meter(tile);
    let largest: Vec<String> = largest.iter().map(|(b, op)| format!("{op} {b}")).collect();
    let why = format!(
        "a list's programs do not fit the program cache of the unit at {tile:?}: the list needs \
         {needed} bytes in {} programs; the capture in progress holds {} of its {} bytes, and \
         the largest run it leaves is {} bytes ({}); the capture's programs there, \
         {metered} bytes, by op (`{label}` refused): {}",
        seen.len(),
        room.protected,
        room.region,
        room.largest,
        room.who(),
        largest.join(", ")
    );
    Err(PlaceError::Failed(room_refusal(&room, needed, why)))
}

/// `refused`, a capture's list refused for room, with why no program segment was begun
/// ([`Session::segment_break`]).
pub(super) fn no_segment(refused: TensorError, why: &str) -> TensorError {
    match refused {
        TensorError::Trace(TraceError::ProgramsCrowded(d)) => {
            TraceError::ProgramsCrowded(format!("{d}; no program segment begun: {why}")).into()
        }
        TensorError::Trace(TraceError::ProgramsScattered(d)) => {
            TraceError::ProgramsScattered(format!("{d}; no program segment begun: {why}")).into()
        }
        other => other,
    }
}

/// Why a capture's list did not fit a unit's program cache (`room`, the list needing `needed`
/// bytes), typed for the retry that may fit it:
/// - **scattered**: packed, the capture's own programs would leave a run of `needed`, but as
///   placed they leave none (they went in between programs other traces held, evicted since).
///   Taken again in a cache cleared of those, they pack.
/// - **crowded**: no packing leaves the run, or the largest run already holds `needed` (what
///   fills it is the list's own and in-flight programs, which a clear keeps): dealt from a
///   hashed start unit (`Session::set_spread_capture`), the ops between products put theirs on
///   other units. Qwen4's `Chunk{16, 128}` was refused after a clear with a 10,912-byte run for
///   10,864 bytes, typed scattered, and so was never taken spread.
pub(super) fn room_refusal(
    room: &crate::program_cache::Room,
    needed: u64,
    why: String,
) -> TensorError {
    let packed_fits = needed <= room.region - room.protected;
    if room.protected == 0 {
        TensorError::Shape(why)
    } else if packed_fits && room.largest < needed {
        TraceError::ProgramsScattered(format!(
            "{why}: the capture's own programs lie scattered where other traces' were"
        ))
        .into()
    } else {
        TraceError::ProgramsCrowded(format!("{why}: the capture's own programs fill the unit"))
            .into()
    }
}

/// Why [`place_programs`] placed nothing.
pub(super) enum PlaceError {
    /// The cache is full of programs queued lists still name.
    Full,
    Failed(TensorError),
}

impl From<PlaceError> for TensorError {
    fn from(p: PlaceError) -> Self {
        match p {
            PlaceError::Full => TensorError::Shape(
                "the program cache is full of programs queued lists still run".into(),
            ),
            PlaceError::Failed(e) => e,
        }
    }
}

impl<T: Transport> Session<T> {
    /// A program-segmented capture's copies for the segment just captured on unit `u` into
    /// `out` from entry `first` on, which runs the programs at the addresses `held` names: each
    /// that a replay will not have left there by this point of the stream (not in
    /// `trace::UnitCapture::live_programs`, as that address's program) is copied back by a `READ`
    /// from the trace's program store ([`trace::PROGRAM_STORE`], its GDDR address filled in when
    /// the trace is stored), put before the segment's first entry. Every kernel before it in the
    /// stream has finished there: a list's last kernel is a `KERNEL`, or a streamed region's
    /// `KERNEL_WAIT`, both of which wait for the roles; and the B mover's `KERNEL` and `LAUNCH` wait
    /// for its reads, so the copy has landed before the segment's first kernel runs.
    pub(super) fn copy_programs(
        &mut self,
        u: usize,
        out: &mut trace::UnitCapture,
        first: usize,
        held: &[(u64, u64)],
    ) {
        let cache = &self.units[u].programs;
        let generation = cache.generation();
        let mut seen = std::collections::HashSet::new();
        let mut copies = Vec::new();
        for &(g, at) in held {
            if g != generation || !seen.insert(at) {
                continue;
            }
            let Some((words, hash)) = cache.resident_at(at) else {
                continue;
            };
            let end = at + (words.len() as u64 * 4).next_multiple_of(16);
            if out.live_programs.get(&at) == Some(&(end, hash)) {
                continue;
            }
            // What the copy lands on is no longer there in a replay.
            let over: Vec<u64> = out
                .live_programs
                .range(..end)
                .filter(|(_, &(e, _))| e > at)
                .map(|(&a, _)| a)
                .collect();
            for a in over {
                out.live_programs.remove(&a);
            }
            out.live_programs.insert(at, (end, hash));
            let next = out.stream_programs.len() as u32;
            let index = *out.stream_index.entry((at, hash)).or_insert(next);
            if index == next {
                out.stream_programs.push((at, words.clone(), hash));
            }
            copies.push([
                tt_isa::dm::op::READ,
                trace::PROGRAM_STORE,
                0,
                index,
                at as u32,
                4 * words.len() as u32,
                0,
                0,
            ]);
        }
        if copies.is_empty() || PROBE_SKIP_STREAM_RESTORE.load(Ordering::Relaxed) {
            return;
        }
        let n = copies.len();
        out.stream.splice(first..first, copies);
        for p in out.pair_calls.iter_mut().filter(|p| **p >= first) {
            *p += n;
        }
    }

    /// Put `program` in unit `u`'s program cache and hold it there for a
    /// trace: its address.
    pub(super) fn place_held(
        &mut self,
        u: usize,
        program: &[Instruction],
    ) -> Result<u64, TensorError> {
        let at = self.place_program(u, program)?;
        self.units[u].programs.hold(at);
        self.units[u].programs.protect(at);
        Ok(at)
    }

    /// Put `program` in unit `u`'s program cache, not held: its address.
    pub(super) fn place_program(
        &mut self,
        u: usize,
        program: &[Instruction],
    ) -> Result<u64, TensorError> {
        use crate::program_cache::{CacheError, Placed};
        let words: Arc<[u32]> = program.iter().map(|i| i.word()).collect();
        let hash = crate::program_cache::hash(&words);
        let mut segmented = false;
        for attempt in 0..3 {
            let Session { dev, units, .. } = self;
            let unit = &mut units[u];
            let w = unit.resident.as_ref().unwrap().window();
            // Drained, a trace's programs may make room (a replay restores them).
            let at = match unit
                .programs
                .place_hashed_evicting(&words, hash, attempt >= 1)
            {
                Ok(Placed::Hit(at)) => {
                    op_programs_charge(
                        unit.tile,
                        hash,
                        (words.len() as u64 * 4).next_multiple_of(16),
                    );
                    at
                }
                Ok(Placed::Upload(at)) => {
                    op_programs_charge(
                        unit.tile,
                        hash,
                        (words.len() as u64 * 4).next_multiple_of(16),
                    );
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    dev.l1_write(w, unit.tile, at, &bytes)?;
                    at
                }
                Ok(Placed::Bypass) => return Err(TraceError::NotResident.into()),
                // What queued lists run is pinned: room once they are done.
                Err(CacheError::Full { .. }) if attempt == 0 => {
                    self.drain_unit(u)?;
                    continue;
                }
                // What the capture in progress protects fills the unit: a program segment.
                Err(CacheError::Full { .. })
                    if !segmented
                        && unit.programs.room().protected > 0
                        && self
                            .segment_break(u, &TraceError::ProgramsCrowded(String::new()).into())
                            .is_ok() =>
                {
                    segmented = true;
                    continue;
                }
                Err(CacheError::Full { bytes }) => {
                    return Err(TensorError::Shape(format!(
                        "no {bytes} bytes in the program cache beside what traces hold"
                    )))
                }
            };
            return Ok(at);
        }
        unreachable!("the last attempt returns")
    }

    /// Wait for everything queued, then evict from every unit's program cache all it holds, the
    /// programs live traces hold too: each trace's replay puts its own back where it names them
    /// (`ProgramCache::restore`). What a capture refused with [`TraceError::ProgramsScattered`]
    /// is taken again after, so its programs pack from the cache's base. Refused while a capture
    /// is open.
    pub fn clear_unprotected_programs(&mut self) -> Result<(), TensorError> {
        self.clear_programs_of((0..self.units.len()).collect())
    }

    /// [`Session::clear_unprotected_programs`] on the units alone that refused a capture as scattered
    /// since the last one that was kept; whether there were any. The capture taken again then finds
    /// on every other unit the programs it shares with live traces where they lie: cleared too, they
    /// were packed elsewhere, and two traces replayed in turn put them back at every replay, on 120
    /// units for one that had no room (Qwen4's round and guesses at 131,072 positions).
    pub fn clear_scattered_programs(&mut self) -> Result<bool, TensorError> {
        let units = self.scattered.clone();
        let any = !units.is_empty();
        if any {
            self.clear_programs_of(units)?;
        }
        Ok(any)
    }

    fn clear_programs_of(
        &mut self,
        units: std::collections::BTreeSet<usize>,
    ) -> Result<(), TensorError> {
        if self.capture.is_some() {
            return Err(TraceError::Capturing.into());
        }
        self.sync()?;
        for &u in &units {
            let programs = &mut self.units[u].programs;
            programs.unpin_all();
            programs.clear_unprotected();
        }
        self.cleared = units;
        Ok(())
    }

    /// A gate's tool, never for use: wait for everything queued, then forget every unit's program
    /// cache (nothing held: no trace may be alive), so the next programs are placed from the
    /// region's start again, over the words of the ones before. What a gate needs to make a fused
    /// program run at an address another one's code was run from (`docs/guide/kernel-fusion.md`:
    /// the runner invalidates its instruction cache first).
    #[doc(hidden)]
    pub fn probe_forget_programs(&mut self) -> Result<(), RunError> {
        self.sync_run()?;
        for unit in &mut self.units {
            unit.programs.unpin_all();
            unit.programs.clear();
        }
        Ok(())
    }

    /// Each unit's program cache counters, in unit order.
    pub fn program_cache_stats(&self) -> Vec<crate::program_cache::CacheStats> {
        self.units.iter().map(|u| u.programs.stats()).collect()
    }

    /// Record every unit's program cache calls from now on, or stop
    /// ([`crate::program_cache::Event`]): what placed, evicted and refused each program.
    /// Dev-facing.
    #[doc(hidden)]
    pub fn set_program_log(&mut self, on: bool) {
        for unit in &mut self.units {
            unit.programs.set_log(on);
        }
    }

    /// What each unit's program cache recorded since the last take, in unit order, emptied.
    #[doc(hidden)]
    pub fn take_program_log(&mut self) -> Vec<Vec<crate::program_cache::Event>> {
        self.units
            .iter_mut()
            .map(|u| u.programs.take_log())
            .collect()
    }

    /// What the programs traces hold leave of unit `u`'s program cache, and the largest run the
    /// capture in progress leaves ([`crate::program_cache::Room`]). Dev-facing.
    #[doc(hidden)]
    pub fn program_room(&self, u: usize) -> crate::program_cache::Room {
        self.units[u].programs.room()
    }

    /// Shrink every unit's program cache to its first `bytes`, emptied: for
    /// gates that need it to fill (`step34_batching`). Waits for queued work
    /// first, since what is resident is forgotten.
    #[doc(hidden)]
    pub fn limit_program_cache(&mut self, bytes: u64) -> Result<(), TensorError> {
        self.sync()?;
        let full = tt_isa::l1::PROGRAM_CACHE;
        for unit in &mut self.units {
            unit.programs.resize(tt_isa::l1::Region {
                end: full.base + bytes.min(full.len()),
                ..full
            });
        }
        Ok(())
    }

    /// Put `words` words no unit runs (`tag` in each) in unit `u`'s program cache, held by
    /// nothing: a gate's way to have a capture's programs lie apart, as what a measurement or an
    /// eager op leaves between them does.
    #[doc(hidden)]
    pub fn probe_place_filler(
        &mut self,
        u: usize,
        tag: u32,
        words: usize,
    ) -> Result<(), TensorError> {
        self.sync()?;
        let Session { dev, units, .. } = self;
        let unit = &mut units[u];
        let filler = vec![tag; words];
        if let Ok(crate::program_cache::Placed::Upload(at)) = unit.programs.place(&filler) {
            let w = unit.resident.as_ref().unwrap().window();
            let bytes: Vec<u8> = filler.iter().flat_map(|w| w.to_le_bytes()).collect();
            dev.l1_write(w, unit.tile, at, &bytes)?;
        }
        unit.programs.unpin_all();
        Ok(())
    }

    /// [`Session::limit_program_cache`] for unit `u` alone: a gate's way to make one unit of an
    /// op refuse its programs while the others take theirs.
    #[doc(hidden)]
    pub fn limit_unit_program_cache(&mut self, u: usize, bytes: u64) -> Result<(), TensorError> {
        self.sync()?;
        let full = tt_isa::l1::PROGRAM_CACHE;
        self.units[u].programs.resize(tt_isa::l1::Region {
            end: full.base + bytes.min(full.len()),
            ..full
        });
        Ok(())
    }
}
