//! `docs/guide/matmul.md`: in a capture, the units a one-row product with a packed
//! `A` runs on read their first job's `B` ahead, as soon as the last such product is done and under
//! the ops between (`Session::set_busy_prefetch`, `tensor::BUSY_PREFETCH`). The list is queued with
//! the product, and the capture moves it back in the unit's stream to just after the last product;
//! its reads are a prefetch (`record::GATHER_PREFETCH`), which the ops' drains leave in flight, and
//! the job waits for them before its kernel. `B`'s ring sits at the top of `DATA`
//! (`matmul::plan_layout_packed_a`), above what the element-wise ops between plan.
//!
//! Three products chained on four units of eight, an element-wise op between each two on the same
//! four units; the prefetch on idle units off, so only the busy one is seen. The claims:
//! - **Same bits.** With it on, the capture's own run and replays over new inputs are the ops run
//!   fresh, bit for bit, as with it off.
//! - **Taken, and moved back.** With it on, the element-wise op before each later product starts at
//!   least five entries later on each of units 0-3 (the `GATHER` moved in ahead of it) with its
//!   own entries unchanged, and the product holds four fewer there (the `GATHER` gone, its `WAIT`
//!   added).
//!
//! - **Counted as the product's.** What a product's units read ahead, busy and idle alike, is the
//!   product's in the trace's byte count (`OpBytes::ahead`): each product's `B` is its weight's
//!   tiles, once, the trace moves as many bytes with the prefetch as without, and the products
//!   after the first read part of their `B` ahead -- the part the count missed before, when a
//!   moved list was no op's (the control: the bytes in the products' own spans fall short).
//!
//! Whether a unit qualifies (the ops before planned below `B`'s ring, each known) is
//! `tensor`'s unit test `a_units_first_job_reads_its_b_ahead_where_the_ops_before_plan_below_it`.

use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, Spread, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_ttsim::fork_scope;

const K: usize = 1024;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn assert_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}: element {i}: {g} vs {w}");
    }
}

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// `x @ w0`, a scale, `@ w1`, a relu, `@ w2`: every op on four units.
fn forward<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
) -> DramTensor {
    let mm = |s: &mut Session<T>, a: &DramTensor, b: &DramTensor| {
        s.matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
        )
        .unwrap()
    };
    let ew = |s: &mut Session<T>, kind, scalar, a: &DramTensor| {
        s.eltwise(
            Eltwise {
                kind,
                scalar,
                scalar2: 0.0,
            },
            a,
            None,
        )
        .unwrap()
    };
    let h = mm(s, x, &w[0]);
    let hs = ew(s, kind::MUL_SCALAR, 0.5, &h);
    let g = mm(s, &hs, &w[1]);
    let gr = ew(s, kind::RELU, 0.0, &g);
    let y = mm(s, &gr, &w[2]);
    for t in [h, hs, g, gr] {
        s.free(t).unwrap();
    }
    y
}

/// Each captured op's ranges on units 0-3.
type Ranges = Vec<Vec<std::ops::Range<usize>>>;

/// Capture [`forward`] with busy prefetch `on` (and its lists moved to before the arrival at the
/// product before's barrier with `early`), replay it over `inputs`, and return the replays'
/// results (the capture's own run first) and each op's ranges on units 0-3.
fn captured<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
    (on, early): (bool, bool),
    inputs: &[u64],
) -> (Vec<Vec<f32>>, Ranges) {
    let n = x.rows * x.cols;
    s.write(x, &values(inputs[0], n)).unwrap();
    s.set_busy_prefetch(on);
    s.set_read_ahead_early(early);
    s.begin_trace().unwrap();
    let y = forward(s, w, x);
    let id = s.end_trace().unwrap();
    s.set_busy_prefetch(true);
    s.set_read_ahead_early(true);
    let mut runs = vec![s.download(&y).unwrap()];
    for &seed in &inputs[1..] {
        s.write(x, &values(seed, n)).unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        runs.push(s.download(&y).unwrap());
    }
    let ranges = s
        .trace_ops(id)
        .unwrap()
        .iter()
        .map(|op| op.entries[..4].to_vec())
        .collect();
    s.release_trace(id).unwrap();
    s.free(y).unwrap();
    (runs, ranges)
}

#[test]
fn a_products_units_read_their_b_under_the_ops_before_it() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        s.set_weight_prefetch(false);
        let w = [(1, K), (2, K), (3, 256)]
            .map(|(seed, n)| s.upload(&values(seed, K * n), K, n).unwrap());
        let x = s.upload(&values(10, K), 1, K).unwrap();
        let warm = forward(s, &w, &x);
        s.free(warm).unwrap();
        let inputs = [10, 20, 21];
        let (off, off_ranges) = captured(s, &w, &x, (false, false), &inputs);
        let (on, on_ranges) = captured(s, &w, &x, (true, false), &inputs);
        // The ops run fresh on each input: no capture, so no prefetch.
        for (i, &seed) in inputs.iter().enumerate() {
            s.write(&x, &values(seed, K)).unwrap();
            let y = forward(s, &w, &x);
            let want = s.download(&y).unwrap();
            s.free(y).unwrap();
            assert_bits(&format!("busy prefetch off, run {i}"), &off[i], &want);
            assert_bits(&format!("busy prefetch on, run {i}"), &on[i], &want);
        }
        // The ops in capture order: the products (the packed-A packing ops among them) and
        // the element-wise ops. The two element-wise ops are the ones whose range differs.
        assert_eq!(off_ranges.len(), on_ranges.len(), "the same ops");
        let mut moved = 0;
        for (k, (a, b)) in off_ranges.iter().zip(&on_ranges).enumerate() {
            for u in 0..4 {
                let (a, b) = (&a[u], &b[u]);
                if a.start == a.end {
                    continue;
                }
                if b.len() == a.len() && b.start >= a.start + 5 {
                    // An op the prefetch moved in ahead of (earlier moves add to the shift).
                    moved += 1;
                } else if b.len() + 4 != a.len() {
                    // Not a product whose first job read ahead (its `GATHER` gone, its `WAIT`
                    // added): the op's own entries are the same.
                    assert_eq!(b.len(), a.len(), "op {k}, unit {u}: its own entries");
                }
            }
        }
        println!("ops moved down by a prefetch moved in ahead of them, unit by unit: {moved}");
        assert!(
            moved >= 8,
            "each of the two later products' prefetches moved ahead of the op before it on four units"
        );
        for t in w.into_iter().chain([x]) {
            s.free(t).unwrap();
        }
    });
}

/// A batched step's products, four rows in one tile row, `K` streamed in blocks (`[1, 8, 2]` tiles):
/// each unit's first job reads its first two chunks' `B`, both halves of its ring, under the
/// element-wise op before. The same bits, fresh and replayed; the lists of both later products, two
/// records of five entries on each of units 0-3, moved ahead of the op before them; and off, the
/// control, none is. All of it again with `A` pulled from two of the four units, whose copies are
/// counted.
#[test]
fn a_few_rows_products_read_two_chunks_of_their_b_under_the_ops_before_it() {
    use tt_kernels::tensor::{BlockStream, Reuse};
    use tt_kernels::tile_op::reuse::copies;
    let pull = Reuse::Pull {
        holders: 2,
        b_holders: None,
    };
    let run = |reuse: Reuse| {
        with_session(|s| {
            s.set_spread(Spread::Fixed(4));
            s.set_operand_reuse(reuse).unwrap();
            let before = copies();
            s.set_block_stream(BlockStream::Fixed([1, 8, 2]));
            let w = [(1, K), (2, K), (3, 256)]
                .map(|(seed, n)| s.upload(&values(seed, K * n), K, n).unwrap());
            let x = s.upload(&values(10, 4 * K), 4, K).unwrap();
            let inputs = [10, 20, 21];
            let (off, off_ranges) = captured(s, &w, &x, (false, false), &inputs);
            let (on, on_ranges) = captured(s, &w, &x, (true, false), &inputs);
            for (i, &seed) in inputs.iter().enumerate() {
                s.write(&x, &values(seed, 4 * K)).unwrap();
                let y = forward(s, &w, &x);
                let want = s.download(&y).unwrap();
                s.free(y).unwrap();
                assert_bits(&format!("busy prefetch off, run {i}"), &off[i], &want);
                assert_bits(&format!("busy prefetch on, run {i}"), &on[i], &want);
            }
            assert_eq!(off_ranges.len(), on_ranges.len(), "the same ops");
            // How much later each op starts on a unit than without: the lists moved in ahead of it, and
            // the entry each product before it grew by (its first gather's `WAIT`).
            for u in 0..4 {
                let shift: Vec<usize> = off_ranges
                    .iter()
                    .zip(&on_ranges)
                    .map(|(a, b)| b[u].start - a[u].start)
                    .collect();
                let steps: Vec<usize> = shift.windows(2).map(|p| p[1] - p[0]).collect();
                let lists = steps.iter().filter(|&&d| d >= 10).count();
                println!("unit {u}: ops start {shift:?} entries later");
                assert_eq!(lists, 2, "unit {u}: a list ahead of each element-wise op");
            }
            assert_eq!(copies() > before, reuse == pull, "{reuse:?}: `A` copied");
            s.set_operand_reuse(Reuse::Off).unwrap();
            s.set_block_stream(BlockStream::Auto);
            for t in w.into_iter().chain([x]) {
                s.free(t).unwrap();
            }
        })
    };
    run(Reuse::Off);
    run(pull);
}

/// Read-ahead moved early (`docs/learnings/performance-log.md`): with `Session::set_read_ahead_early`, a unit's list
/// moves on to just before its arrival at the barrier of the product before, so it reads the next
/// product's `B` as soon as its own share is done. The claims: the same bits, fresh and replayed;
/// and on each of units 0-3 the last product's list (the middle one runs four jobs pipelined and
/// reads nothing ahead) is now the middle product's own (its range holds it), so the ops' ranges
/// there hold more entries than with the list after the arrival -- exactly the list's. The control
/// is that count with the list after the arrival: no op holds it.
#[test]
fn a_products_units_read_their_b_before_the_product_befores_barrier() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        s.set_weight_prefetch(false);
        let w = [(1, K), (2, K), (3, 256)]
            .map(|(seed, n)| s.upload(&values(seed, K * n), K, n).unwrap());
        let x = s.upload(&values(10, K), 1, K).unwrap();
        let warm = forward(s, &w, &x);
        s.free(warm).unwrap();
        let inputs = [10, 20, 21];
        let (after, after_ranges) = captured(s, &w, &x, (true, false), &inputs);
        let (early, early_ranges) = captured(s, &w, &x, (true, true), &inputs);
        for (i, &seed) in inputs.iter().enumerate() {
            s.write(&x, &values(seed, K)).unwrap();
            let y = forward(s, &w, &x);
            let want = s.download(&y).unwrap();
            s.free(y).unwrap();
            assert_bits(&format!("after the arrival, run {i}"), &after[i], &want);
            assert_bits(&format!("before the arrival, run {i}"), &early[i], &want);
        }
        assert_eq!(after_ranges.len(), early_ranges.len(), "the same ops");
        let held = |ranges: &Ranges, u: usize| -> usize { ranges.iter().map(|r| r[u].len()).sum() };
        for u in 0..4 {
            let (a, e) = (held(&after_ranges, u), held(&early_ranges, u));
            println!("unit {u}: ops hold {a} entries with the lists after the arrival, {e} before");
            // A list is its `GATHER` (four entries) and its prefetch's start.
            assert_eq!(e, a + 5, "unit {u}: the last product's list held by an op");
        }
        for t in w.into_iter().chain([x]) {
            s.free(t).unwrap();
        }
    });
}

/// [`forward`] with its first product on all eight units, the rest on four: units 4-7 then sit
/// out the later products, each having arrived at the first one's barrier, so they are the idle
/// units whose `PREFETCH` lists read the second product's `B` (`tensor::PREFETCH`).
fn forward_wide_first<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
) -> DramTensor {
    let mm = |s: &mut Session<T>, a: &DramTensor, b: &DramTensor| {
        s.matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
        )
        .unwrap()
    };
    let ew = |s: &mut Session<T>, kind, scalar, a: &DramTensor| {
        s.eltwise(
            Eltwise {
                kind,
                scalar,
                scalar2: 0.0,
            },
            a,
            None,
        )
        .unwrap()
    };
    s.set_spread(Spread::Fixed(8));
    let h = mm(s, x, &w[0]);
    s.set_spread(Spread::Fixed(4));
    let hs = ew(s, kind::MUL_SCALAR, 0.5, &h);
    let g = mm(s, &hs, &w[1]);
    let gr = ew(s, kind::RELU, 0.0, &g);
    let y = mm(s, &gr, &w[2]);
    for t in [h, hs, g, gr] {
        s.free(t).unwrap();
    }
    y
}

/// Each captured op's ranges on every unit, and its lists read ahead.
type Ops = Vec<(
    Vec<std::ops::Range<usize>>,
    Vec<(usize, std::ops::Range<usize>)>,
)>;

/// Capture [`forward_wide_first`] with the busy units' lists off, replay it over `inputs`, and return the replays' results
/// (the capture's own run first) and each op's ranges and lists read ahead.
fn captured_idle<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
    inputs: &[u64],
) -> (Vec<Vec<f32>>, Ops) {
    s.write(x, &values(inputs[0], K)).unwrap();
    s.set_busy_prefetch(false);
    s.begin_trace().unwrap();
    let y = forward_wide_first(s, w, x);
    let id = s.end_trace().unwrap();
    s.set_busy_prefetch(true);
    let mut runs = vec![s.download(&y).unwrap()];
    for &seed in &inputs[1..] {
        s.write(x, &values(seed, K)).unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        runs.push(s.download(&y).unwrap());
    }
    let ops = s
        .trace_ops(id)
        .unwrap()
        .iter()
        .map(|op| (op.entries.clone(), op.ahead.clone()))
        .collect();
    s.release_trace(id).unwrap();
    s.free(y).unwrap();
    (runs, ops)
}

/// The same for idle units: a unit idle since its own anchor product reads the next product's `B`
/// with a pumped list (`record::GATHER_PREFETCH`, the job's gather ending with `WAIT_PREFETCH`). The
/// claims: the same bits, fresh and replayed; and each list stays after the unit's arrival at its
/// anchor's barrier, held by the product it reads for (moved before the arrival it was slower:
/// `docs/learnings/failed-approaches.md`).
#[test]
fn an_idle_units_list_reads_its_b_after_its_anchors_barrier() {
    with_session(|s| {
        s.set_weight_prefetch(true);
        let w = [(1, K), (2, K), (3, 256)]
            .map(|(seed, n)| s.upload(&values(seed, K * n), K, n).unwrap());
        let x = s.upload(&values(10, K), 1, K).unwrap();
        let warm = forward_wide_first(s, &w, &x);
        s.free(warm).unwrap();
        let inputs = [10, 20, 21];
        let (runs, ops) = captured_idle(s, &w, &x, &inputs);
        for (i, &seed) in inputs.iter().enumerate() {
            s.write(&x, &values(seed, K)).unwrap();
            let y = forward_wide_first(s, &w, &x);
            let want = s.download(&y).unwrap();
            s.free(y).unwrap();
            assert_bits(&format!("run {i}"), &runs[i], &want);
        }
        let mut lists = 0;
        for (k, (_, ahead)) in ops.iter().enumerate() {
            for (u, r) in ahead.iter().filter(|(u, _)| *u >= 4) {
                let holder = ops
                    .iter()
                    .position(|(e, _)| e[*u].start <= r.start && r.end <= e[*u].end);
                assert_eq!(
                    holder,
                    Some(k),
                    "unit {u}: the product it reads for holds the list {r:?}"
                );
                lists += 1;
            }
        }
        assert!(lists > 0, "the idle units read a product's B ahead");
        s.set_spread(Spread::All);
        for t in w.into_iter().chain([x]) {
            s.free(t).unwrap();
        }
    });
}

/// Each captured op's bytes, with busy prefetch `on` (and the idle units' as the session has it).
fn counted<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
    on: bool,
) -> Vec<tt_kernels::profile_mode::OpBytes> {
    s.set_busy_prefetch(on);
    s.begin_trace().unwrap();
    let y = forward(s, w, x);
    let id = s.end_trace().unwrap();
    s.set_busy_prefetch(true);
    let ops = s.trace_ops(id).unwrap();
    // Unit by unit, the same bytes: they sum to the op's, and only a unit with a list read
    // ahead counts any ahead.
    for (i, op) in ops.iter().enumerate() {
        let mut sum = tt_kernels::profile_mode::OpBytes::default();
        for (u, b) in &op.unit_bytes {
            sum.add(b);
            assert!(
                b.ahead == 0 || op.ahead.iter().any(|(v, _)| *v == *u as usize),
                "op {i}: unit {u} counts {} bytes ahead with no list read ahead",
                b.ahead
            );
        }
        assert_eq!(sum, op.bytes, "op {i}: its units' bytes sum to its own");
    }
    let bytes = ops.iter().map(|op| op.bytes).collect();
    s.release_trace(id).unwrap();
    s.free(y).unwrap();
    bytes
}

#[test]
fn what_a_product_reads_ahead_is_counted_as_its_own() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        s.set_count_trace_bytes(true);
        let ns = [K, K, 256];
        let w = [(1, ns[0]), (2, ns[1]), (3, ns[2])]
            .map(|(seed, n)| s.upload(&values(seed, K * n), K, n).unwrap());
        let x = s.upload(&values(10, K), 1, K).unwrap();
        let warm = forward(s, &w, &x);
        s.free(warm).unwrap();
        let weights = ns.map(|n| ((K / 32) * n.div_ceil(32)) as u64 * tt_isa::dm::TILE_SLOT);
        for idle in [false, true] {
            s.set_weight_prefetch(idle);
            let off = counted(s, &w, &x, false);
            let on = counted(s, &w, &x, true);
            for (what, ops) in [("busy prefetch off", &off), ("busy prefetch on", &on)] {
                let products: Vec<_> = ops.iter().filter(|b| b.b > 0).collect();
                let b: Vec<u64> = products.iter().map(|b| b.b).collect();
                let ahead: Vec<u64> = products.iter().map(|b| b.ahead).collect();
                println!("idle prefetch {idle}, {what}: products' B {b:?}, read ahead {ahead:?}");
                assert_eq!(b, weights, "idle {idle}, {what}: each product's B, once");
                assert_eq!(ahead[0], 0, "idle {idle}, {what}: nothing before the first");
            }
            let total = |ops: &[tt_kernels::profile_mode::OpBytes]| -> (u64, u64) {
                ops.iter()
                    .fold((0, 0), |(r, w), b| (r + b.read, w + b.write))
            };
            assert_eq!(
                total(&on),
                total(&off),
                "idle {idle}: the same bytes, moved or not"
            );
            // The last product's units read its whole `B` ahead (one job a unit); the middle
            // one's run four jobs pipelined, which reads nothing ahead on a busy unit.
            let products: Vec<_> = on.iter().filter(|b| b.b > 0).collect();
            assert!(
                products[2].ahead > 0,
                "idle {idle}: the last product read nothing ahead"
            );
            for (k, p) in products.iter().enumerate().filter(|(_, p)| p.ahead > 0) {
                // The control: what the count gave when a moved list was no op's.
                assert!(
                    p.b - p.ahead < weights[k],
                    "idle {idle}: product {k}'s own span reads all of its B"
                );
            }
        }
        s.set_count_trace_bytes(false);
        s.set_weight_prefetch(true);
        for t in w.into_iter().chain([x]) {
            s.free(t).unwrap();
        }
    });
}

/// Roadmap W1: a BF16 `A` (a BF16 activation) packed reads its `B` ahead on busy units as an FP32
/// row does. Three products of uploaded BF16 rows (no op makes a BF16 activation yet), an
/// element-wise op of each product's result on the same four units after it, the prefetch on idle
/// units off: with the busy prefetch on, the capture's run and replays are the ops run fresh, bit
/// for bit, as with it off; and a later product's list moves ahead on every unit. Each one-row `A`
/// is packed outside the capture as its twin, so each element-wise op is joined with the product
/// after it ("sfpu gather + matmul gather"): one op on a unit grows by the moved list, and every op
/// after it keeps its length and starts at least five entries later.
#[test]
fn a_bf16_rows_products_read_their_b_under_the_ops_before_it() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        s.set_weight_prefetch(false);
        let w = [(1, K), (2, K), (3, 256)]
            .map(|(seed, n)| s.upload(&values(seed, K * n), K, n).unwrap());
        let xs: Vec<DramTensor> = (0..3)
            .map(|i| {
                let bits: Vec<u16> = values(40 + i, K)
                    .iter()
                    .map(|v| (v.to_bits() >> 16) as u16)
                    .collect();
                let t = s.upload_bf16(&bits, 1, K).unwrap();
                DramTensor::from_bf16(t, tt_kernels::tensor::Pad::Zero)
            })
            .collect();
        let forward = |s: &mut Session<_>| {
            let mm = |s: &mut Session<_>, a: &DramTensor, b: &DramTensor| {
                s.matmul_dram(
                    a,
                    false,
                    b,
                    false,
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                    1 << 40,
                )
                .unwrap()
            };
            let ew = |s: &mut Session<_>, kind, scalar, a: &DramTensor| {
                s.eltwise(
                    Eltwise {
                        kind,
                        scalar,
                        scalar2: 0.0,
                    },
                    a,
                    None,
                )
                .unwrap()
            };
            let h = mm(s, &xs[0], &w[0]);
            let hs = ew(s, kind::MUL_SCALAR, 0.5, &h);
            let g = mm(s, &xs[1], &w[1]);
            let gr = ew(s, kind::RELU, 0.0, &g);
            let y = mm(s, &xs[2], &w[2]);
            for t in [h, g] {
                s.free(t).unwrap();
            }
            [hs, gr, y]
        };
        let fresh_out = forward(s);
        let fresh: Vec<Vec<f32>> = fresh_out.iter().map(|t| s.download(t).unwrap()).collect();
        for t in fresh_out {
            s.free(t).unwrap();
        }
        let mut ranges: Vec<Ranges> = Vec::new();
        for on in [false, true] {
            s.set_busy_prefetch(on);
            s.begin_trace().unwrap();
            let out = forward(s);
            let id = s.end_trace().unwrap();
            s.set_busy_prefetch(true);
            for run in 0..3 {
                if run > 0 {
                    s.replay(id).unwrap();
                    s.sync().unwrap();
                }
                for (o, (t, want)) in out.iter().zip(&fresh).enumerate() {
                    let label = format!("busy prefetch {on}, run {run}, output {o}");
                    assert_bits(&label, &s.download(t).unwrap(), want);
                }
            }
            ranges.push(
                s.trace_ops(id)
                    .unwrap()
                    .iter()
                    .map(|op| op.entries[..4].to_vec())
                    .collect(),
            );
            s.release_trace(id).unwrap();
            for t in out {
                s.free(t).unwrap();
            }
        }
        let (off_ranges, on_ranges) = (&ranges[0], &ranges[1]);
        assert_eq!(off_ranges.len(), on_ranges.len(), "the same ops");
        let mut moved = 0;
        for u in 0..4 {
            let grew = (0..off_ranges.len())
                .find(|&o| on_ranges[o][u].len() > off_ranges[o][u].len())
                .unwrap_or_else(|| panic!("unit {u}: no op took a moved list"));
            assert!(
                grew + 1 < off_ranges.len(),
                "unit {u}: the list moved into the last op"
            );
            for o in grew + 1..off_ranges.len() {
                let (a, b) = (&off_ranges[o][u], &on_ranges[o][u]);
                assert!(
                    a.start != a.end && b.len() == a.len() && b.start >= a.start + 5,
                    "unit {u}, op {o}: not moved down by the list ahead of it ({a:?} -> {b:?})"
                );
                moved += 1;
            }
        }
        println!("BF16 rows: ops moved down by a prefetch moved in ahead of them: {moved}");
        for t in w.into_iter().chain(xs) {
            s.free(t).unwrap();
        }
    });
}
