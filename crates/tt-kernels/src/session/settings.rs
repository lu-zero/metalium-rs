//! The session's switches: each setter, with what it is for and what it costs.

use tt_device::Transport;

use super::tuning::prefetch_cap;
use super::{PrefetchAnchor, Session, Spread};
use crate::tensor::{self, TensorError};

impl<T: Transport> Session<T> {
    /// How [`Session::softmax_rows`]' passes reach the output (`crate::softmax::Mode`): `SUB_EXP`
    /// written once and divided ([`Mode::Written`], the default), or computed twice and never
    /// written ([`Mode::Recompute`], as first built). The same bits either way.
    ///
    /// [`Mode::Written`]: crate::softmax::Mode::Written
    /// [`Mode::Recompute`]: crate::softmax::Mode::Recompute
    pub fn set_softmax_mode(&mut self, mode: crate::softmax::Mode) {
        self.softmax_mode = mode;
    }

    /// Run a decode row's RMSNorm as one op ([`Session::rms_norm`]); on by default. Off, it is
    /// the statistic op then `DIV`, for gates' and benches' comparisons.
    pub fn set_rms_divide(&mut self, on: bool) {
        self.rms_divide = on;
    }

    /// Limit K tiles per matmul block for reproducible chunking and gates.
    /// `None` lets the resident planner choose the block length.
    pub fn set_matmul_k_block_limit(&mut self, limit: Option<std::num::NonZeroUsize>) {
        self.matmul_k_block_limit = limit;
    }

    /// Whether a GDDR matmul reads only the rows of `op(A)`'s last tile row it
    /// uses, when that is 16 or fewer ([`tensor::thin_rows`]; on by default).
    /// Off, it reads whole tiles, as before: the gates compare the two.
    pub fn set_thin_matmul_reads(&mut self, on: bool) {
        self.thin_matmul_reads = on;
    }

    /// Whether a one-row product over a long `K` packs its `A` first ([`tensor::pack_row`],
    /// [`PACKED_A_K_TILES`]; on by default): each unit then reads `A` in `K / 1024` tiles, not
    /// a thin read a `K` tile. Off, every unit reads `A`'s `K / 32` tiles: the gates compare the
    /// two.
    ///
    /// [`PACKED_A_K_TILES`]: super::PACKED_A_K_TILES
    pub fn set_packed_thin_a(&mut self, on: bool) {
        self.packed_thin_a = on;
    }

    /// Whether a product of 2 to 8 rows run in one-tile-row blocks reads a BF16 `A` from a stack of
    /// those rows made first ([`tensor::stack_rows`]; on by default): each unit then reads a tile for
    /// `32 / rows` of `K`, not two faces of each tile. Off, the gates compare the two: bit for bit in
    /// the rows the product has.
    pub fn set_stacked_a(&mut self, on: bool) {
        self.stacked_a = on;
    }

    /// Whether RMSNorm's statistic of one row over a long `K` reads the row packed
    /// ([`tensor::pack_row`], [`PACKED_A_K_TILES`]; on by default): the packing spread over the
    /// units, then `K / 1024` tile reads on the statistic's one unit, where the row takes `K / 32`
    /// entries there. Bit for bit either way (`sfpu::norm::math_packed`); off, the gates compare.
    ///
    /// [`PACKED_A_K_TILES`]: super::PACKED_A_K_TILES
    pub fn set_packed_rms(&mut self, on: bool) {
        self.packed_rms = on;
    }

    /// Whether, in a capture whose one-row products prefetch their weights, the ops after one
    /// such product run on at most the units it ran on (on by default), leaving the rest idle
    /// for the next one's prefetch ([`Session::set_weight_prefetch`]). Placement only: the bits
    /// are the same either way.
    pub fn set_prefetch_keeps_units(&mut self, on: bool) {
        self.prefetch_keeps_units = on;
    }

    /// Whether a one-row F32 element-wise result over a long `K` ([`PACKED_A_K_TILES`]) also
    /// writes its row packed (`[K / 32, 32]`, [`tensor::pack_row`]'s layout) from the slots its
    /// own scatter writes out (on by default): a product's packed `A` and RMSNorm's statistic
    /// then read it with no packing op ([`tensor::packed_twin_writes`]). The twin lives as long
    /// as the result and is dropped when the result is written in place.
    ///
    /// [`PACKED_A_K_TILES`]: super::PACKED_A_K_TILES
    pub fn set_packed_twins(&mut self, on: bool) {
        self.packed_twins_on = on;
    }

    /// Whether a one-row product with a packed `A` streams each output column's `K` in chunks,
    /// the mover reading one while the kernel computes the one before (on by default; see
    /// `tile_op::matmul::Schedule::Stream`). Off, a column's whole `K` is read before its
    /// kernel starts: the gates compare the two.
    pub fn set_streamed_k(&mut self, on: bool) {
        self.streamed_k = on;
    }

    /// Whether a product of several tile rows runs as 2-D blocks of output tiles, each job
    /// streaming `K` and reading its `A` and `B` strips once ([`tensor::BlockStream`];
    /// `docs/guide/matmul.md`). Bit for bit the other paths. `TT_MATMUL_BLOCK` at
    /// open; [`tensor::BlockStream::Measured`] by default.
    pub fn set_block_stream(&mut self, mode: tensor::BlockStream) {
        self.block_stream = mode;
    }

    /// Whether a captured product that the model puts well under its blocked form streams its
    /// weight past resident strips of `A` ([`crate::matmul::weight_stream`]; the same bits), asked
    /// before any block is measured for it. On by default; `TT_WEIGHT_STREAM=0` at open.
    pub fn set_weight_stream(&mut self, on: bool) {
        self.weight_stream = on;
    }

    /// Whether the units of a product of 2-D blocks that read the same strip of `A` share its
    /// reads ([`tensor::Reuse`], `tile_op::reuse`): a few holders read it from GDDR and the
    /// others copy it from their L1. Bit for bit the unshared product. The copies read the
    /// session's own tiles' arena (`DATA`, or a capture's `TRACE_ARENA`), so turning it on lets
    /// every mover's `op::READ_L1` read there ([`crate::dm::L1Writes::reads`]) and lets none
    /// write there; a planned capture's write window leaves it. `TT_OPERAND_REUSE` at open;
    /// [`tensor::Reuse::Auto`] by default.
    pub fn set_operand_reuse(&mut self, reuse: tensor::Reuse) -> Result<(), TensorError> {
        let listed = tt_isa::l1::LISTED;
        let tiles = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        // A multicast writes its readers' slots wherever the op's arena placed them.
        let window = match reuse {
            tensor::Reuse::Multicast { .. } => listed.base..listed.end,
            _ => self.l1_writes.window.clone(),
        };
        self.set_l1_writes(crate::dm::L1Writes {
            tiles,
            reads: match reuse {
                tensor::Reuse::Off => 0..0,
                _ => listed.base..listed.end,
            },
            window,
        })?;
        self.reuse = reuse;
        Ok(())
    }

    /// Whether a captured one-row product with a packed `A` and its `K` whole puts its first
    /// columns on units idle since the last such product (or since the last they took part in,
    /// [`Session::set_prefetch_anchor`]), each reading its columns' `B` as soon as that product
    /// is done -- under the ops between the two -- and the product then reading
    /// only `A` there (on by default; `tile_op::matmul::Plan::push_prefetched_jobs`). Only in a
    /// capture, whose streams show which units ran nothing in between. Off, every column is read
    /// by the product: the gates compare the two.
    pub fn set_weight_prefetch(&mut self, on: bool) {
        self.weight_prefetch = on;
    }

    /// The most idle units one product's weight prefetch takes ([`Session::set_weight_prefetch`]):
    /// [`PREFETCH_UNITS`] by default, `TT_PREFETCH_UNITS=<n>` at open; 0 takes none.
    ///
    /// [`PREFETCH_UNITS`]: super::PREFETCH_UNITS
    pub fn set_prefetch_units(&mut self, units: usize) {
        self.prefetch_units = units;
    }

    /// Whether [`Session::set_weight_prefetch`] also takes a product whose `K` is streamed
    /// ([`Session::set_streamed_k`]; a decode step's `down`): each idle unit takes a column and
    /// reads its first two chunks' `B` ahead, the rest in the job (on by default;
    /// `TT_STREAM_PREFETCH=0` turns it off).
    pub fn set_stream_prefetch(&mut self, on: bool) {
        self.stream_prefetch = on;
    }

    /// Whether, in a capture, the units a one-row product with a packed `A` runs on read their
    /// first job's `B` ahead too, as soon as the last such product is done and under the ops
    /// between (on by default; `TT_BUSY_PREFETCH=0` turns it off;
    /// `docs/guide/matmul.md`). A unit does where every op it ran since planned `DATA` below that `B`'s ring (at
    /// the arena's end, `matmul::plan_layout_packed_a`): its reads are a prefetch
    /// (`record::GATHER_PREFETCH`), which those ops' drains leave in flight, and the job waits for
    /// them before its kernel (`tensor::BUSY_PREFETCH`). Off, those units read `B` in the job.
    pub fn set_busy_prefetch(&mut self, on: bool) {
        self.busy_prefetch = on;
    }

    /// Give every B mover the read-ahead cap [`prefetch_cap`] says for the layouts in use.
    pub(super) fn push_prefetch_cap(&mut self) -> Result<(), TensorError> {
        let cap = prefetch_cap(self.column_weights).unwrap_or(tt_isa::dm::PREFETCH_CAP_DEFAULT);
        let Session { dev, units, .. } = self;
        for unit in units.iter() {
            if let (Some(b), Some(r)) = (unit.mover.as_ref(), unit.resident.as_ref()) {
                b.set_prefetch_cap(dev, r.window(), cap)?;
            }
        }
        Ok(())
    }

    /// Whether, in a capture, a unit's `BUSY_PREFETCH` list that lands right after its arrival at
    /// a product's barrier ([`Session::set_busy_prefetch`]) moves to just before it, so the unit
    /// reads the next product's `B` as soon as its own share is done, in the product's tail, and
    /// not when its slowest unit is (on by default; `TT_READ_AHEAD_EARLY=0` turns it off;
    /// `docs/learnings/dataflow-compiler.md`, H4). B pumps the list's reads while it waits at the barrier. Its own share has
    /// landed by then (each pair ends with NC done), so it moves only where no other unit of the
    /// product touches the L1 the list's reads land in (`barriers::others_touch_l1`).
    pub fn set_read_ahead_early(&mut self, on: bool) {
        self.read_ahead_early = on;
    }

    /// Whether a residency region with too little room at `DATA`'s top goes above `DATA`, to the
    /// top of the trace arena (`tt_isa::l1::TRACE_ARENA`: `DATA`, the 88 KiB the mailboxes left and
    /// the program slots, which a trace's kernels never run from;
    /// `docs/guide/l1-residency.md`): on by default, `TT_TRACE_ARENA=0`
    /// at open turns it off. A region at `DATA`'s top takes no more than leaves every op's layout
    /// (`crate::residency::cap`), so a model whose products' blocks reach `DATA`'s top (Inkling 2
    /// Mini, `K` = 2304) kept none; above `DATA` the region narrows no op, every layout planned in
    /// `DATA` as outside a capture, so the bits are the same. A model with room for the whole
    /// region at `DATA`'s top keeps it there (`docs/guide/l1-residency.md`). Cached residency
    /// plans are dropped: they hold each op's layout.
    pub fn set_trace_arena(&mut self, on: bool) {
        self.trace_arena = on;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Whether the math role runs its long programs as fused `.ttinsn` code (on by default,
    /// `TT_TTINSN=0` at open turns it off; `docs/guide/kernel-fusion.md`): a program of [`FUSE_MIN_WORDS`] pushed words
    /// or more is placed in the program cache as RISC-V code that pushes its words by executing
    /// them (`crate::code::Code::fused`, validated and run on the host against the program's own
    /// expansion first), and the runner calls it instead of reading and storing each word (1.19
    /// cycles a word against 3.31 on silicon). A program with no fused form is pushed as before.
    /// The same words reach the coprocessor either way. For the kernels placed from now on; a
    /// capture keeps the form it was captured with.
    ///
    /// [`FUSE_MIN_WORDS`]: super::FUSE_MIN_WORDS
    pub fn set_ttinsn(&mut self, on: bool) {
        self.ttinsn = on;
    }

    /// [`Session::set_ttinsn`].
    pub fn ttinsn(&self) -> bool {
        self.ttinsn
    }

    /// Whether captures begun from now deal the ops between two products from a hashed start
    /// unit rather than unit 0 (`Session::deal_start`, `docs/guide/traced-execution.md`). Off by
    /// default: a capture refused with [`TraceError::ProgramsCrowded`] (its own programs fill a
    /// unit's program cache, unit 0's in practice) is taken again with it on
    /// (`burn_tt::TracedInference`'s captures do). On, a trace's programs spread over its units,
    /// at a cost in step time where they fit anyway: Qwen4 decode on two cards +0.58% (ABBA
    /// `1797380944`-`1797382409`), its streamed and busy weight prefetch losing units the moved ops
    /// now sit on. Bits are unchanged either way.
    ///
    /// [`TraceError::ProgramsCrowded`]: crate::trace::TraceError::ProgramsCrowded
    pub fn set_spread_capture(&mut self, on: bool) {
        self.spread_capture = on;
        self.spread_by_plan = false;
    }

    /// [`Session::set_spread_capture`].
    pub fn spread_capture(&self) -> bool {
        self.spread_capture
    }

    /// Where, in a capture, each unit starts reading a product's weights ahead of it
    /// ([`Session::set_weight_prefetch`], [`Session::set_busy_prefetch`]): after the last
    /// weight-streaming product ([`PrefetchAnchor::Last`]), or after the last one the unit itself
    /// took part in ([`PrefetchAnchor::Own`], the default), so a unit that sat out the last one
    /// reads under it and the ops before it too (`TT_PREFETCH_ANCHOR=last|own-oldest` at open;
    /// `docs/guide/matmul.md`). Placement only:
    /// a busy unit's list moves no earlier than every op after it planned `DATA` below its ring,
    /// and no `B` the capture allocated or wrote is read ahead, so the bits are the same. Cached
    /// residency plans are dropped: they hold each op's layout.
    pub fn set_prefetch_anchor(&mut self, anchor: PrefetchAnchor) {
        self.anchor_mode = anchor;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Keep `bytes` at the top of each unit's `DATA` arena for a persistent region in every capture
    /// from now on (0, the default, keeps none; `TT_L1_REGION=<bytes>` sets it at open;
    /// `docs/guide/l1-residency.md`). A capture's ops plan below it
    /// ([`crate::l1::arena`]), and one that planned into it, or did not plan its layout while
    /// captured, is refused ([`TraceError::IntoRegion`]). Ops outside a capture use the whole
    /// arena. The region is rounded up to whole 64-byte units.
    ///
    /// [`TraceError::IntoRegion`]: crate::trace::TraceError::IntoRegion
    pub fn set_l1_region(&mut self, bytes: u64) {
        self.l1_region = bytes;
        self.plans.clear();
        self.planned_base = None;
    }

    /// How a residency plan delivers a row an op reads whole on many units
    /// ([`crate::residency::Rows`]; `TT_RESIDENCY_ROWS=gddr|mcast|held:<h>` at open, default
    /// `held:2`, `docs/guide/l1-residency.md`). For the plans made from now on.
    pub fn set_residency_rows(&mut self, rows: crate::residency::Rows) {
        self.residency_rows = rows;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Whether a residency plan drops the writes of the tensors its graph makes and never reads
    /// ([`crate::residency::Plan::dropped`]; on by default, `TT_RESIDENCY_DROP=0` at open turns it
    /// off, `docs/guide/l1-residency.md`). For the plans made from now on.
    pub fn set_residency_drop(&mut self, drop: bool) {
        self.residency_drop = drop;
        self.plans.clear();
        self.planned_base = None;
    }

    /// Let the next captures reuse their own tensors' GDDR (`docs/guide/l1-residency.md`):
    /// a tensor made during a capture (not uploaded or written by the host) and freed during it
    /// gives its slots to the capture's later allocations, instead of the trace holding every
    /// intermediate until it is released. Safe on the card because every captured op ends in a
    /// barrier counting every earlier one, on more than one unit (with one unit it does nothing).
    /// Off by default (`TT_CAPTURE_REUSE=1` turns it on). A capture that reuses is planned for L1
    /// residency as one that does not: the planner finds the tensor an address held at each op
    /// (`crate::residency::Index`, G2).
    /// Whether traces captured from here on keep their programs in GDDR, so a replay's B movers
    /// put back what another trace evicted (on by default; `TT_MOVER_RESTORE=0` off, when the
    /// host writes them back over PCIe with the card idle, about 8 ms a MB on 120 units).
    /// Roadmap item 1a.
    /// Cut every trace stored from now on into pieces of at most `bytes` (whole 64-entry chunks of a
    /// stream; a section or a program never cut), each on whichever channel has room, from the
    /// unit's own on: what a stream that does not fit one region on its channel gets anyway
    /// (`Session::place_pieces`). `None`, the default: one region where one fits. Dev-facing.
    #[doc(hidden)]
    pub fn set_trace_piece_bytes(&mut self, bytes: Option<u64>) {
        self.trace_piece_bytes = bytes;
    }

    pub fn set_mover_restore(&mut self, on: bool) {
        self.mover_restore = on;
    }

    /// [`Session::set_mover_restore`].
    pub fn mover_restore(&self) -> bool {
        self.mover_restore
    }

    /// Whether a capture whose own programs fill a unit's program cache begins a program segment
    /// there instead of being refused with [`TraceError::ProgramsCrowded`] (on by default;
    /// `docs/guide/traced-execution.md`). The programs it held on the unit become
    /// evictable, and its stream copies back, by the unit's B mover from the trace's program
    /// store in GDDR, each program it runs from there on that a replay will not have left in the
    /// cache (`trace::UnitCapture::program_segments`). A trace whose programs fit is captured as
    /// before, entry for entry. Off, such a capture is refused as before, and burn-tt takes it
    /// again with its small ops spread (`Session::set_spread_capture`).
    ///
    /// [`TraceError::ProgramsCrowded`]: crate::trace::TraceError::ProgramsCrowded
    pub fn set_program_segments(&mut self, on: bool) {
        self.program_segments = on;
    }

    /// [`Session::set_program_segments`].
    pub fn program_segments(&self) -> bool {
        self.program_segments
    }

    pub fn set_capture_reuse(&mut self, on: bool) {
        self.capture_reuse = on;
    }

    /// [`Session::set_capture_reuse`].
    pub fn capture_reuse(&self) -> bool {
        self.capture_reuse
    }

    /// Whether the next capture reuses: asked for, and ordered by the barrier every captured op
    /// ends in, which one unit does not have.
    pub(super) fn reuses_captures(&self) -> bool {
        self.capture_reuse && self.units.len() > 1
    }

    /// Whether a GDDR matmul's later blocks on a unit skip reading the `A` rows its previous block
    /// there read to the same slots ([`tt_isa::dm::record::GATHER_A_RESIDENT`]; on by default).
    /// Off, every block reads its `A`: the gates compare the two.
    pub fn set_resident_matmul_a(&mut self, on: bool) {
        self.resident_matmul_a = on;
    }

    /// Whether a matmul's transposed `B` (on the TF32 route) is transposed by the kernel's
    /// unpacker (`record::GATHER_B_UNPACK_TRANSPOSE`): on by default. Off, the mover transposes
    /// each tile as it reads it (`READ_TRANSPOSED`, ~10 us a tile on silicon), the same bits.
    pub fn set_unpack_transposed_b(&mut self, on: bool) {
        self.unpack_transposed_b = on;
    }

    /// Whether a product asked for at [`Fidelity::HiFi4`] (every mantissa bit) runs only the
    /// phases its operands' edge formats need ([`SrcRoute::full_precision`], hypothesis H3 of
    /// `docs/learnings/dataflow-compiler.md`): fewer `MVMUL`s where an edge brings fewer bits.
    /// Opt-in (`TT_DERIVED_FIDELITY=1`): the bits are HiFi4's wherever no product overflows FP32,
    /// and differ where one does (`step241`), so it is another numeric contract, not a schedule of
    /// the default one (ADR 0005). A product asked for at fewer phases runs at them either way.
    ///
    /// [`Fidelity::HiFi4`]: crate::matmul::Fidelity::HiFi4
    /// [`SrcRoute::full_precision`]: crate::matmul::SrcRoute::full_precision
    pub fn set_derived_fidelity(&mut self, on: bool) {
        self.derived_fidelity = on;
    }

    /// How [`Session::matmul_grouped_dense`] writes its rows (`tensor::RowsWrite`): `None`, the
    /// transport's own -- the packer untilize on silicon, face-row writes on the simulator, which
    /// refuses the untilize (divergence rows 111, 112). The two are the same bytes; a gate sets one
    /// to check it against the other on the card.
    pub fn set_rows_write(&mut self, how: Option<tensor::RowsWrite>) {
        self.rows_write = how;
    }

    /// [`Session::set_rows_write`]'s choice, or the transport's own.
    pub fn rows_write(&mut self) -> tensor::RowsWrite {
        let simulated = self.is_simulated();
        match self.rows_write {
            Some(how) => how,
            None if simulated => tensor::RowsWrite::FaceRows,
            None => tensor::RowsWrite::Untilize,
        }
    }

    /// How [`Session::dense_rows`] lays its blocks out as rows (`index::DenseBuild`): `None`, the
    /// transport's own -- the packer untilize in a copy kernel on silicon, B's `UNTILIZE` on the
    /// simulator, which refuses the packer untilize (divergence rows 111, 112). The two are the
    /// same bytes; a gate sets one to check it against the other on the card.
    pub fn set_dense_build(&mut self, how: Option<crate::index::DenseBuild>) {
        self.dense_build = how;
    }

    /// [`Session::set_dense_build`]'s choice, or the transport's own.
    pub fn dense_build(&mut self) -> crate::index::DenseBuild {
        let simulated = self.is_simulated();
        match self.dense_build {
            Some(how) => how,
            None if simulated => crate::index::DenseBuild::Mover,
            None => crate::index::DenseBuild::Packer,
        }
    }

    /// Whether a one-tile-row GDDR product over a long `K` (at least [`THIN_STREAM_K_TILES`]
    /// tiles: a decode step's weight stream) runs on at most [`THIN_STREAM_UNITS`] units (on by
    /// default). The bits are the same on any number of units.
    ///
    /// [`THIN_STREAM_K_TILES`]: super::THIN_STREAM_K_TILES
    /// [`THIN_STREAM_UNITS`]: super::THIN_STREAM_UNITS
    pub fn set_thin_stream_units(&mut self, on: bool) {
        self.thin_stream_units = on;
    }

    /// How many units [`Session::set_thin_stream_units`] holds a weight stream to:
    /// [`THIN_STREAM_UNITS`] by default, `TT_THIN_STREAM_UNITS=<n>` at open. At least 1.
    ///
    /// [`THIN_STREAM_UNITS`]: super::THIN_STREAM_UNITS
    pub fn set_thin_stream_count(&mut self, units: usize) {
        self.thin_stream_count = units.max(1);
    }

    /// How the transcendentals run from the next element-wise op on
    /// (`sfpu::approx::MathMode`, S10; `TT_MATH=approx` sets it at open).
    /// `Precise`, the default, is the full-accuracy programs; `Approx` runs
    /// the fast ones, within their own looser bounds, for the ops that have
    /// one. Traces captured before the change keep the mode they recorded.
    pub fn set_math_mode(&mut self, mode: crate::sfpu::approx::MathMode) {
        self.math = mode;
    }

    /// The mode [`Session::set_math_mode`] set.
    pub fn math_mode(&self) -> crate::sfpu::approx::MathMode {
        self.math
    }

    /// Double-buffer GDDR matmuls from the next op on (checklist 9.15; on by
    /// default): each block staged in half the data arena, a unit's
    /// consecutive blocks in alternate halves, so its mover gathers the next
    /// block and scatters the last while the roles compute one
    /// (`tt_isa::dm::op::LAUNCH`, `KERNEL_WAIT`). Only where it pays
    /// (`tensor::pipelining_pays`): two blocks a unit or more, and at most
    /// twice the operand tiles gathered. The bits are the same. Captures retain
    /// the selected schedule, and replays do not replan it. Streaming mode with
    /// this disabled still uses NC, but waits for each output before slot reuse.
    /// How many of the session's units each op runs on ([`Spread`]); [`Spread::All`],
    /// every unit, by default. The results are the same bits whatever it is: a job runs
    /// the same wherever it runs, and an op's barrier involves the units it ran on
    /// ([`Session::catch_up`]).
    pub fn set_spread(&mut self, spread: Spread) {
        self.spread = spread;
    }

    /// See [`Session::set_spread`].
    pub fn spread(&self) -> Spread {
        self.spread
    }

    /// The spread of the ops queued while a capture is open, instead of
    /// [`Session::set_spread`]'s; `None` (the default) for the same. A fresh op pays the host
    /// ~5 us for every unit it runs on, a replayed one nothing, so the two want different
    /// spreads: on every tile of card 0 (2026-11-09) eager training was fastest at a work
    /// spread and traced training at every unit (`docs/learnings/performance-log.md`,
    /// "Training on every tile"). The bits are the same either way.
    pub fn set_capture_spread(&mut self, spread: Option<Spread>) {
        self.capture_spread = spread;
    }

    pub fn set_pipeline(&mut self, on: bool) {
        self.pipeline = on;
    }

    /// How an element-wise op or reduction queued now may overlap its runs
    /// ([`tensor::Overlap`]): not at all with pipelining off, as a capture
    /// plans it while one is open, as a fresh op otherwise.
    pub(super) fn overlap(&self) -> tensor::Overlap {
        match (self.pipeline, self.capture.is_some()) {
            (false, _) => tensor::Overlap::Off,
            (true, true) => tensor::Overlap::Captured,
            (true, false) => tensor::Overlap::Fresh,
        }
    }

    /// How many blocks have run overlapped with their neighbours' moves
    /// (`Session::set_pipeline`), since the session opened.
    pub fn pipelined_blocks(&self) -> u64 {
        self.pipelined
    }

    /// How many times the host has waited for a unit's queued lists to finish
    /// before it could go on enqueueing -- for programs to place, or role
    /// configuration to change -- since the session opened. Each one stops
    /// that unit's work overlapping the host's.
    pub fn drains(&self) -> u64 {
        self.drains
    }

    /// Program bytes replays have put back in the program caches, where another trace's
    /// programs had taken the room (`ProgramCache::restore`): what paging the traces' programs
    /// costs, in uploads.
    pub fn restored_bytes(&self) -> u64 {
        self.restored_bytes
    }

    /// Program bytes replays' B movers have copied back into the units' caches from GDDR
    /// ([`Session::set_mover_restore`]); [`Session::restored_bytes`] counts the host's.
    pub fn mover_restored_bytes(&self) -> u64 {
        self.mover_restored_bytes
    }

    /// How many times a unit's records of a segmented trace's replay were put back whole, the trace's
    /// own last replay having left its cache, instead of walked
    /// ([`crate::program_cache::ProgramCache::settle`]).
    pub fn kept_replays(&self) -> u64 {
        self.kept_replays
    }

    /// How many times a unit's programs of a trace were put back from where another trace's
    /// replay left its cache by what an earlier replay from the same cache did, instead of walked
    /// ([`crate::program_cache::ProgramCache::transition`]).
    pub fn moved_replays(&self) -> u64 {
        self.moved_replays
    }

    /// Unit replays whose first programs were put back by the trace's own stored list of copies,
    /// one `CALL` queued ([`trace::UnitTrace::restore_calls`]), not by copies the host sent.
    ///
    /// [`trace::UnitTrace::restore_calls`]: crate::trace::UnitTrace::restore_calls
    pub fn stored_restores(&self) -> u64 {
        self.stored_restores
    }

    /// Give the timestamper `bytes` of L1 at the top of the program cache instead of the
    /// fixed 1,024-event buffer, the cache shrunk to what is left below them and emptied
    /// ([`Session::limit_program_cache`]); `None` puts both back. For profiling a stretch
    /// of ops the fixed buffer cannot hold, one stream to a [`Session::sync`] -- a trace
    /// replay above all, which runs to its end with no sync inside
    /// (`docs/learnings/profiling.md`). Refused while a capture is open, a trace
    /// lives (it holds programs in the cache) or a profile runs.
    #[doc(hidden)]
    /// Count what each op of every trace stored from here on moves through GDDR
    /// ([`trace::OpRecord::bytes`]), as the profile mode does, without the profile mode: host
    /// work at the trace's store, nothing on the card, so it runs on the simulator too.
    pub fn set_count_trace_bytes(&mut self, on: bool) {
        self.count_trace_bytes = on;
    }
}
