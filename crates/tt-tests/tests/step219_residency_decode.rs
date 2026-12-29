//! `docs/guide/l1-residency.md`: a planned capture keeps its graph's tensors
//! in the units' L1 between the ops that make and read them (`Session::set_residency`,
//! `Session::begin_trace_planned`, `tt_kernels::residency::Applied`).
//!
//! The claims, on a session, over a decode row's residual stream (an add, RMSNorm, `gamma`'s
//! multiply, the next add):
//! - **Bit for bit.** The planned trace's capture and replays over new inputs equal the ops run
//!   fresh, as the plain trace's do.
//! - **Through L1, not GDDR.** The planned trace moves fewer GDDR bytes than the plain one, by what
//!   its resident tensors moved: none of them is read or written in GDDR.
//! - **A capture that is not its plan's is refused by name**, keeps nothing, and the session runs
//!   on: a planned capture of another graph.
//! - **The negative control:** the plan with one resident tensor moved onto another still to be
//!   read is refused by `Plan::check`, and, applied anyway, gives other bits than the ops run fresh.
//! - **Never-read writes dropped**: the tensors the step makes and never reads are written
//!   nowhere, bit for bit, fewer GDDR bytes written; a plan dropping a read tensor is refused.
//! - **A product half never read:** a resident product's output tiles that no op reads are written
//!   nowhere; a unit that made only those writes nothing, and the planned trace is bit for bit.
//! - **A row read whole, held by two of its readers** (`Rows::Held(2)`): a multiply's packed
//!   twin, read by the one-row product on each of its units, is held by two of them; the planned
//!   trace equals the ops run fresh bit for bit and moves fewer GDDR bytes. A reader sent to a unit
//!   that holds nothing is refused by `Plan::check` and, applied anyway, by the rewrite.
//! - **The region sized by its plan**: the plan pass keeps no region, the planned capture
//!   what its plan uses, under `residency::cap` (what leaves every op laid out as in the plan
//!   pass). Bit for bit at the plan's region and at exactly the cap; 64 bytes past the cap, a
//!   product's blocks narrow and the capture is refused by name.
//! - **Two cards' captures on one thread:** another session's capture opened and ended while a
//!   planned one is open leaves it as it was where each claims the thread
//!   (`Session::claim_thread`); unclaimed, an op planning into the region is refused before it runs.
//! - **Plans cached by key**: a plan kept under its graph's key is applied in one capture,
//!   bit for bit; another graph under the key is refused by name and the key forgotten. Through
//!   Burn, a second build captures each trace once.
//! - **Plans kept by name** (`tt_kernels::plan_store`): a later process's session applies the plan an
//!   earlier one's kept, in one capture and at other GDDR addresses, bit for bit; another graph under
//!   the name is refused and the file forgotten.
//!
//! And through Burn: a traced generation of a synthetic four-layer Llama on `Tt` (step197's), its
//! decode steps and prefill chunk captured twice with residency on (`burn_tt::set_residency`,
//! `SharedStateTraces::capture`), gives the tokens and the logits of the generation without, bit
//! for bit, and each of its traces moves fewer GDDR bytes than the same trace without. Phase 4:
//! on a two-layer Llama with 64-wide heads and `o`'s `K` of 1,024 on every tile (the 1.7B's paths:
//! the native RoPE, attention as one op, a packed `A`), attention's operands are resident -- RoPE's
//! query, attention's context twin, the step's mask, RoPE's tables -- and its unread rows dropped.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_ttsim::fork_scope;

const K: usize = 2048;
const EPS: f32 = 1e-5;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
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
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// `x + a`, its norm times `gamma`, plus `x + a` again: what a layer's residual stream does
/// between two products. Frees what it made but the result.
fn step<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    a: &DramTensor,
    gamma: &DramTensor,
) -> DramTensor {
    use tt_kernels::kind;
    let h = s.eltwise(op(kind::ADD), x, Some(a)).unwrap();
    let n = s.rms_norm(&h, None, EPS).unwrap();
    let g = s.eltwise(op(kind::MUL), &n, Some(gamma)).unwrap();
    let out = s.eltwise(op(kind::ADD), &g, Some(&h)).unwrap();
    for t in [h, n, g] {
        s.free(t).unwrap();
    }
    out
}

/// The capture's own result and its replays' over each seed after the first, and the GDDR bytes
/// its ops move.
fn run_trace<T: tt_device::Transport>(
    s: &mut Session<T>,
    id: tt_kernels::trace::TraceId,
    x: &DramTensor,
    out: &DramTensor,
    seeds: &[u64],
) -> (Vec<Vec<u32>>, u64) {
    let mut got = vec![bits(&s.download(out).unwrap())];
    for &seed in &seeds[1..] {
        s.write(x, &values(seed, K)).unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        got.push(bits(&s.download(out).unwrap()));
    }
    let bytes = s
        .trace_ops(id)
        .unwrap()
        .iter()
        .map(|o| o.bytes.read + o.bytes.write)
        .sum();
    (got, bytes)
}

#[test]
fn a_planned_capture_keeps_the_residual_stream_in_l1_bit_for_bit() {
    with_session(|s| {
        s.set_count_trace_bytes(true);
        let seeds = [10u64, 20, 21];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        // Fresh.
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = step(s, &x, &a, &gamma);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        // The plain capture, which plans.
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = step(s, &x, &a, &gamma);
        let plain = s.end_trace().unwrap();
        let (got, plain_bytes) = run_trace(s, plain, &x, &out, &seeds);
        assert_eq!(got, fresh, "the plain trace");
        // The planned capture of the same step.
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(
            s.begin_trace_planned().unwrap(),
            "a plan with something resident"
        );
        let planned_out = step(s, &x, &a, &gamma);
        let planned = s.end_trace().unwrap();
        let (got, planned_bytes) = run_trace(s, planned, &x, &planned_out, &seeds);
        eprintln!("GDDR bytes: plain {plain_bytes}, planned {planned_bytes}");
        assert_eq!(got, fresh, "the planned trace");
        assert!(
            planned_bytes < plain_bytes,
            "the planned trace moves {planned_bytes} B of GDDR, the plain {plain_bytes}"
        );
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        for t in [out, planned_out, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}

/// A plan pass only to plan (`Session::begin_trace_planning`), as burn-tt's
/// planned capture takes it: its plan made, its capture is not stored (no unit has a stream) and
/// refuses a replay by name, and the planned capture after its release is the planned capture
/// after a stored pass's release: its regions where that one's were, byte for byte, and its
/// replays the ops run fresh, bit for bit.
#[test]
fn a_plan_pass_only_to_plan_is_not_stored_and_the_planned_trace_is_the_same() {
    with_session(|s| {
        let seeds = [10u64, 20, 21];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = step(s, &x, &a, &gamma);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        type Regions = Vec<Option<tt_kernels::session::StoredRegion>>;
        let round = |s: &mut Session<_>, planning: bool| -> (Regions, Vec<Vec<u32>>) {
            // From the same start each round: no planned region kept from the last.
            s.set_residency(tt_kernels::session::RESIDENCY_REGION);
            s.write(&x, &values(seeds[0], K)).unwrap();
            match planning {
                true => s.begin_trace_planning().unwrap(),
                false => s.begin_trace_plan_pass().unwrap(),
            }
            let out = step(s, &x, &a, &gamma);
            let pass = s.end_trace().unwrap();
            assert!(s.has_pending_plan(), "the pass made a plan");
            let stored = s.trace_footprint(pass).unwrap();
            assert_eq!(
                stored.iter().all(Option::is_none),
                planning,
                "a pass only to plan stores no stream, a plan pass does"
            );
            if planning {
                let e = s.replay(pass).unwrap_err().to_string();
                assert!(e.contains("plan pass"), "refused by name: {e}");
            }
            s.release_trace(pass).unwrap();
            s.free(out).unwrap();
            s.write(&x, &values(seeds[0], K)).unwrap();
            assert!(s.begin_trace_planned().unwrap());
            let out = step(s, &x, &a, &gamma);
            let planned = s.end_trace().unwrap();
            let (got, _) = run_trace(s, planned, &x, &out, &seeds);
            let regions = s.probe_trace_regions(planned).unwrap();
            s.release_trace(planned).unwrap();
            s.free(out).unwrap();
            (regions, got)
        };
        let (stored_regions, stored_got) = round(s, false);
        let (regions, got) = round(s, true);
        assert_eq!(stored_got, fresh, "after a stored plan pass");
        assert_eq!(got, fresh, "after a pass only to plan");
        assert_eq!(regions.len(), stored_regions.len());
        for (u, (a, b)) in stored_regions.iter().zip(&regions).enumerate() {
            match (a, b) {
                (None, None) => {}
                (Some((ca, oa, a)), Some((cb, ob, b))) => {
                    assert_eq!((ca, oa), (cb, ob), "unit {u}: the region is where it was");
                    assert!(a == b, "unit {u}: the planned trace's stored bytes differ");
                }
                _ => panic!("unit {u}: one planned trace uses it, the other not"),
            }
        }
        for t in [x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}

/// `y = x + a`, `z = y * gamma`, `z + y`: `y` waits in L1 while `z` is written.
fn chain<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    a: &DramTensor,
    gamma: &DramTensor,
) -> DramTensor {
    use tt_kernels::kind;
    let y = s.eltwise(op(kind::ADD), x, Some(a)).unwrap();
    let z = s.eltwise(op(kind::MUL), &y, Some(gamma)).unwrap();
    let out = s.eltwise(op(kind::ADD), &z, Some(&y)).unwrap();
    for t in [y, z] {
        s.free(t).unwrap();
    }
    out
}

#[test]
fn a_slot_reused_before_its_last_reader_gives_other_bits() {
    use tt_kernels::residency::Place;
    with_session(|s| {
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(10, K), 1, K).unwrap();
        let out = chain(s, &x, &a, &gamma);
        let fresh = bits(&s.download(&out).unwrap());
        s.free(out).unwrap();
        // Rows read whole on many units too (held by two of them), so more is resident.
        s.set_residency_rows(tt_kernels::residency::Rows::Held(2));
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.begin_trace_plan_pass().unwrap();
        let plain_out = chain(s, &x, &a, &gamma);
        let plain = s.end_trace().unwrap();
        // A tensor written while another, already resident, is still to be read: put it there.
        let mut moved = None;
        assert!(s.probe_mutate_plan(|g, plan| {
            let resident: Vec<usize> = plan.resident().collect();
            let pair = resident.iter().find_map(|&b| {
                let (sb, _) = g.tensors[b].lifetime()?;
                resident
                    .iter()
                    .copied()
                    .find(|&a| {
                        let (sa, ea) = g.tensors[a].lifetime().unwrap();
                        a != b && sa < sb && sb < ea
                    })
                    .map(|a| (a, b))
            });
            let (a, b) = pair.expect("two resident tensors, one written while the other waits");
            let Place::Resident { offset: to, .. } = plan.place[a] else {
                unreachable!()
            };
            if let Place::Resident { offset, .. } = &mut plan.place[b] {
                *offset = to;
            }
            assert!(
                plan.check(g).is_err(),
                "the check took a slot reused before its reader"
            );
            moved = Some((a, b));
        }));
        eprintln!("tensor {:?} moved onto the other", moved);
        assert!(s.begin_trace_planned().unwrap());
        let planned_out = chain(s, &x, &a, &gamma);
        let planned = s.end_trace().unwrap();
        let got = bits(&s.download(&planned_out).unwrap());
        assert_ne!(
            got, fresh,
            "a slot overwritten before its reader changed nothing"
        );
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        for t in [plain_out, planned_out, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}

#[test]
fn a_planned_capture_of_another_graph_is_refused() {
    with_session(|s| {
        use tt_kernels::kind;
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(10, K), 1, K).unwrap();
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.begin_trace_plan_pass().unwrap();
        let out = step(s, &x, &a, &gamma);
        let plain = s.end_trace().unwrap();
        // Planned, but one op more at the start: every op after it is out of place.
        assert!(s.begin_trace_planned().unwrap());
        let extra = s.eltwise(op(kind::MUL), &x, Some(&a)).unwrap();
        let other = step(s, &x, &a, &gamma);
        let refused = s.end_trace().expect_err("a capture of another graph");
        let why = refused.to_string();
        eprintln!("refused: {why}");
        assert!(why.contains("not its plan's"), "{why}");
        // The session runs on: the plain trace replays, and an op runs fresh.
        s.replay(plain).unwrap();
        s.sync().unwrap();
        let fresh = step(s, &x, &a, &gamma);
        assert_eq!(
            bits(&s.download(&out).unwrap()),
            bits(&s.download(&fresh).unwrap())
        );
        s.release_trace(plain).unwrap();
        for t in [out, extra, other, fresh, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}

/// `y = x + a`, `z = y * gamma`, `z @ w`: the multiply writes `z` and its packed twin, which the
/// one-row product reads whole on each of its units.
fn into_product<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    a: &DramTensor,
    gamma: &DramTensor,
    w: &DramTensor,
) -> DramTensor {
    use tt_kernels::kind;
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    let y = s.eltwise(op(kind::ADD), x, Some(a)).unwrap();
    let z = s.eltwise(op(kind::MUL), &y, Some(gamma)).unwrap();
    let out = s
        .matmul_dram(
            &z,
            false,
            w,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            tt_tests::harness::BUDGET,
        )
        .unwrap();
    for t in [y, z] {
        s.free(t).unwrap();
    }
    out
}

/// The packed twin the product reads whole on its units is held by two of them
/// (`Rows::Held(2)`): bit for bit, fewer GDDR bytes than the plain trace, and the negative control
/// -- a reader sent to a unit that holds nothing -- refused by the check and, applied anyway, by
/// the rewrite, which finds no copy there to read: the planned capture is refused by name.
#[test]
fn a_row_read_whole_is_held_by_two_units_bit_for_bit() {
    use tt_kernels::residency::{Hazard, Rows};
    with_session(|s| {
        s.set_count_trace_bytes(true);
        const N: usize = 256;
        let seeds = [30u64, 31, 32];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * N), K, N).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = into_product(s, &x, &a, &gamma, &w);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        s.set_residency_rows(Rows::Held(2));
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = into_product(s, &x, &a, &gamma, &w);
        let plain = s.end_trace().unwrap();
        let (got, plain_bytes) = run_trace(s, plain, &x, &out, &seeds);
        assert_eq!(got, fresh, "the plain trace");
        // The plan holds a row on two of its readers: the twin.
        let mut held = 0;
        assert!(s.probe_mutate_plan(|g, plan| {
            for (&t, h) in &plan.held {
                assert_eq!(h.holders.len(), 2, "tensor {t}");
                assert!(g.tensors[t].replicated() && g.tensors[t].read_alike());
                assert!(h.of.len() > 2, "tensor {t} is read by {} units", h.of.len());
            }
            held = plan.held.len();
        }));
        assert!(held > 0, "no row held");
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_planned().unwrap());
        let planned_out = into_product(s, &x, &a, &gamma, &w);
        let planned = s.end_trace().unwrap();
        let (got, planned_bytes) = run_trace(s, planned, &x, &planned_out, &seeds);
        eprintln!("GDDR bytes: plain {plain_bytes}, planned {planned_bytes}; {held} rows held");
        assert_eq!(got, fresh, "the planned trace");
        assert!(planned_bytes < plain_bytes);
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        // The negative control: plan again, then send one reader to a unit that holds nothing.
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let again = into_product(s, &x, &a, &gamma, &w);
        let plain = s.end_trace().unwrap();
        assert!(s.probe_mutate_plan(|g, plan| {
            let (&t, h) = plan.held.iter().next().expect("a held row");
            let reader = *h
                .of
                .keys()
                .find(|r| !h.holders.contains(r))
                .expect("a reader that holds nothing");
            let elsewhere = *h
                .of
                .keys()
                .find(|&&r| r != reader && !h.holders.contains(&r))
                .expect("another");
            plan.held.get_mut(&t).unwrap().of.insert(reader, elsewhere);
            assert_eq!(plan.check(g), Err(Hazard::NotHeld { tensor: t }));
        }));
        // A unit with no copy has no address to read from: the rewrite stops, and the planned
        // capture is refused by name.
        assert!(s.begin_trace_planned().unwrap());
        let wrong_out = into_product(s, &x, &a, &gamma, &w);
        let why = s
            .end_trace()
            .expect_err("a reader sent to no holder")
            .to_string();
        eprintln!("refused: {why}");
        assert!(
            why.contains("not its plan's") && why.contains("not hold"),
            "{why}"
        );
        s.release_trace(plain).unwrap();
        for t in [out, planned_out, again, wrong_out, x, a, gamma, w] {
            s.free(t).unwrap();
        }
    });
}

/// `y = x + a`, `z = y * gamma`, `p = z @ w`, `p + y`: a layer's `o` or `down` product and the
/// residual add after it. `p` is made and read inside the graph.
fn product_into_add<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    a: &DramTensor,
    gamma: &DramTensor,
    w: &DramTensor,
) -> DramTensor {
    use tt_kernels::kind;
    let y = s.eltwise(op(kind::ADD), x, Some(a)).unwrap();
    let p = into_product(s, &y, a, gamma, w);
    let out = s.eltwise(op(kind::ADD), &p, Some(&y)).unwrap();
    for t in [y, p] {
        s.free(t).unwrap();
    }
    out
}

/// The resident tensors of `plan` that a product (an op whose first list is the matmul's) writes.
fn product_outputs(
    g: &tt_kernels::residency::Graph,
    plan: &tt_kernels::residency::Plan,
) -> Vec<usize> {
    plan.resident()
        .filter(|&t| {
            g.tensors[t]
                .uses
                .iter()
                .any(|u| !u.writes.is_empty() && g.ops[u.op].what.starts_with("matmul"))
        })
        .collect()
}

/// Phase 3: a product's output (its `SCATTER`) goes straight into the L1 of the units that read
/// it, the residual add's: bit for bit, the output resident, and the planned trace moves fewer
/// GDDR bytes than the plain one by at least what the output moved there. **The negative
/// control:** the output placed on the slot of a tensor still to be read when it is written is
/// refused by `Plan::check` and, applied anyway, gives other bits.
#[test]
fn a_product_writes_into_the_residual_add_bit_for_bit() {
    use tt_kernels::residency::Place;
    with_session(|s| {
        s.set_count_trace_bytes(true);
        let seeds = [60u64, 61, 62];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * K), K, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = product_into_add(s, &x, &a, &gamma, &w);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = product_into_add(s, &x, &a, &gamma, &w);
        let plain = s.end_trace().unwrap();
        let (got, plain_bytes) = run_trace(s, plain, &x, &out, &seeds);
        assert_eq!(got, fresh, "the plain trace");
        let mut moved_by_output = 0;
        assert!(s.probe_mutate_plan(|g, plan| {
            let outputs = product_outputs(g, plan);
            assert_eq!(outputs.len(), 1, "the product's output is resident");
            let t = outputs[0];
            moved_by_output = g.tensors[t]
                .uses
                .iter()
                .map(|u| u.bytes[0] + u.bytes[1])
                .sum();
            for u in &g.tensors[t].uses {
                eprintln!(
                    "tensor {t}: op {} `{}` reads on {} units, writes on {}",
                    u.op,
                    g.ops[u.op].what,
                    u.reads.len(),
                    u.writes.len()
                );
            }
        }));
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_planned().unwrap());
        let planned_out = product_into_add(s, &x, &a, &gamma, &w);
        let planned = s.end_trace().unwrap();
        let (got, planned_bytes) = run_trace(s, planned, &x, &planned_out, &seeds);
        eprintln!(
            "GDDR bytes: plain {plain_bytes}, planned {planned_bytes}; the output moved \
             {moved_by_output}"
        );
        assert_eq!(got, fresh, "the planned trace");
        assert!(
            planned_bytes + moved_by_output <= plain_bytes,
            "the planned trace moves {planned_bytes} B, the plain {plain_bytes} B, the output \
             {moved_by_output} B"
        );
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        // The negative control: the output put on the slot of `y`, which the add reads after it.
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let again = product_into_add(s, &x, &a, &gamma, &w);
        let plain = s.end_trace().unwrap();
        assert!(s.probe_mutate_plan(|g, plan| {
            let p = product_outputs(g, plan)[0];
            let (sp, _) = g.tensors[p].lifetime().unwrap();
            let live = plan
                .resident()
                .find(|&t| {
                    let (st, et) = g.tensors[t].lifetime().unwrap();
                    t != p && st < sp && sp < et
                })
                .expect("a resident tensor live across the product");
            let Place::Resident { offset: to, .. } = plan.place[live] else {
                unreachable!()
            };
            if let Place::Resident { offset, .. } = &mut plan.place[p] {
                *offset = to;
            }
            assert!(
                plan.check(g).is_err(),
                "the check took the output over {live}"
            );
        }));
        assert!(s.begin_trace_planned().unwrap());
        let wrong_out = product_into_add(s, &x, &a, &gamma, &w);
        let wrong = s.end_trace().unwrap();
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.replay(wrong).unwrap();
        s.sync().unwrap();
        assert_ne!(
            bits(&s.download(&wrong_out).unwrap()),
            fresh[0],
            "an output written over a tensor still to be read changed nothing"
        );
        for id in [plain, wrong] {
            s.release_trace(id).unwrap();
        }
        for t in [out, planned_out, again, wrong_out, x, a, gamma, w] {
            s.free(t).unwrap();
        }
    });
}

/// Phase 3 under busy-unit prefetch (`Session::set_busy_prefetch`): two layers of
/// [`product_into_add`], the second product's `B` read ahead on its own units while the first
/// layer's add runs, as the first product's output arrives in their L1. Bit for bit, both outputs
/// resident.
#[test]
fn products_under_busy_prefetch_are_bit_for_bit() {
    with_session(|s| {
        s.set_count_trace_bytes(true);
        s.set_busy_prefetch(true);
        let seeds = [70u64, 71];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = [
            s.upload(&values(4, K * K), K, K).unwrap(),
            s.upload(&values(5, K * K), K, K).unwrap(),
        ];
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let layers = |s: &mut Session<_>| {
            let h = product_into_add(s, &x, &a, &gamma, &w[0]);
            let out = product_into_add(s, &h, &a, &gamma, &w[1]);
            s.free(h).unwrap();
            out
        };
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = layers(s);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = layers(s);
        let plain = s.end_trace().unwrap();
        let (got, plain_bytes) = run_trace(s, plain, &x, &out, &seeds);
        assert_eq!(got, fresh, "the plain trace");
        assert!(s.probe_mutate_plan(|g, plan| {
            assert_eq!(
                product_outputs(g, plan).len(),
                2,
                "both products' outputs resident"
            );
        }));
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_planned().unwrap());
        let planned_out = layers(s);
        let planned = s.end_trace().unwrap();
        let (got, planned_bytes) = run_trace(s, planned, &x, &planned_out, &seeds);
        eprintln!("GDDR bytes: plain {plain_bytes}, planned {planned_bytes}");
        assert_eq!(got, fresh, "the planned trace");
        assert!(planned_bytes < plain_bytes);
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        s.set_busy_prefetch(false);
        let [w0, w1] = w;
        for t in [out, planned_out, x, a, gamma, w0, w1] {
            s.free(t).unwrap();
        }
    });
}

/// The region is sized by the plan pass, never more than leaves every op laid out as in it
/// (`residency::cap`), nor than the 96 KiB ceiling. Here a product whose `K` = 2048 and whose
/// columns outnumber its units twice over, so a narrower block is a different deal: its widest
/// block's probe leaves 110,464 bytes of `DATA`, which is the graph's cap. The planned capture of
/// the plan's own region is bit for bit; so is one keeping exactly the cap (the rule is tight);
/// **the negative control:** one keeping 64 bytes past it narrows the product, and the capture is
/// refused by name, keeping the plain trace.
#[test]
fn the_region_is_sized_by_its_plan_and_never_past_its_cap() {
    use tt_isa::l1::DATA;
    use tt_kernels::session::RESIDENCY_REGION;
    with_session(|s| {
        s.set_count_trace_bytes(true);
        const N: usize = 1024;
        let seeds = [50u64, 51];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * N), K, N).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = into_product(s, &x, &a, &gamma, &w);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        s.set_residency(RESIDENCY_REGION);
        // The cap is what a region inside `DATA` may take: off here, whatever the environment (in
        // the trace arena the region is above `DATA`, `step222`).
        s.set_trace_arena(false);
        // A plan pass, then its planned capture keeping `region` (`None`: the plan's own); the
        // planned trace's results, or why it was refused.
        let capture = |s: &mut Session<_>, region: Option<u64>| {
            s.probe_planned_region(region);
            s.write(&x, &values(seeds[0], K)).unwrap();
            s.begin_trace_plan_pass().unwrap();
            let out = into_product(s, &x, &a, &gamma, &w);
            let plain = s.end_trace().unwrap();
            // The plan pass kept no region: its product took the widest block.
            assert!(s
                .trace_ops(plain)
                .unwrap()
                .iter()
                .any(|o| o.l1_top > DATA.end - 4096));
            let applied = s.probe_last_plan().expect("a plan");
            let cap = tt_kernels::residency::cap(&applied.graph, DATA.end);
            s.write(&x, &values(seeds[0], K)).unwrap();
            assert!(s.begin_trace_planned().unwrap());
            let planned_out = into_product(s, &x, &a, &gamma, &w);
            let result = s.end_trace().map(|planned| {
                let ops = s.trace_ops(planned).unwrap().to_vec();
                let (got, _) = run_trace(s, planned, &x, &planned_out, &seeds);
                s.release_trace(planned).unwrap();
                (got, ops)
            });
            s.release_trace(plain).unwrap();
            for t in [out, planned_out] {
                s.free(t).unwrap();
            }
            s.probe_planned_region(None);
            (applied, cap, result)
        };
        // The plan's own region: the cap, or the 96 KiB ceiling under it, what the plan uses
        // inside it.
        let (applied, cap, result) = capture(s, None);
        assert_eq!(
            cap, 110_464,
            "the K = 2048 product's widest block sets the cap"
        );
        let region = DATA.end - applied.region_base;
        eprintln!(
            "region {region} bytes (plan {}), cap {cap}",
            applied.plan.region
        );
        assert_eq!(region, cap.min(RESIDENCY_REGION));
        assert!(applied.plan.region > 0 && applied.plan.region <= region);
        let (got, ops) = result.expect("the plan's own region");
        assert_eq!(got, fresh, "the planned trace, in its plan's region");
        assert!(ops.iter().all(|o| o.l1_top <= applied.region_base));
        // Exactly the cap: every op laid out as in the plan pass.
        let (applied, _, result) = capture(s, Some(cap));
        assert_eq!(applied.region_base, DATA.end - cap);
        let (got, _) = result.expect("a region of exactly the cap");
        assert_eq!(got, fresh, "the planned trace, in a region of the cap");
        // The negative control: 64 bytes past it, the product's blocks narrow.
        let (_, _, result) = capture(s, Some(cap + 64));
        let why = result.expect_err("a region past the cap").to_string();
        eprintln!("refused: {why}");
        assert!(why.contains("laid out unlike the plan pass's"), "{why}");
        // The session runs on.
        let out = into_product(s, &x, &a, &gamma, &w);
        s.free(out).unwrap();
        for t in [x, a, gamma, w] {
            s.free(t).unwrap();
        }
    });
}

/// Two cards' sessions served by one thread, each with a capture open (`burn_tt::mesh_pair`, a
/// pipeline building its two stages at once): with the thread claimed before each session's work
/// (`Session::claim_thread`), the other's captures opened and ended in between leave a planned
/// capture its arena and its place in its plan, and its trace is the ops run fresh, bit for bit.
/// The negative control: not claimed, the product plans in the whole arena, into the region its
/// plan keeps, and is refused by name before it is queued (it ran over what was resident there,
/// and a later op read that: run `1798119300`).
#[cfg(not(feature = "silicon"))]
#[test]
fn a_capture_on_another_card_of_the_thread_leaves_a_planned_one_as_it_was() {
    if let Err(e) = fork_scope(|| {
        const N: usize = 1024;
        let mut sim = tt_ttsim::Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<_> = sim
            .transports()
            .into_iter()
            .take(2)
            .map(|t| {
                let mut s = Session::open(
                    tt_device::Device::open(t).unwrap(),
                    tt_firmware_images::ROLES,
                    TileChoice::Count(8),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let [mut s, mut other]: [_; 2] = sessions.try_into().ok().expect("two chips");
        let seeds = [50u64, 51];
        s.claim_thread();
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * N), K, N).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = into_product(&mut s, &x, &a, &gamma, &w);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        other.claim_thread();
        let y = other.upload(&values(7, K), 1, K).unwrap();
        // The region inside `DATA`, where it takes the product's room.
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.set_trace_arena(false);
        for claimed in [true, false] {
            s.claim_thread();
            s.write(&x, &values(seeds[0], K)).unwrap();
            s.begin_trace_planning().unwrap();
            let out = into_product(&mut s, &x, &a, &gamma, &w);
            let pass = s.end_trace().unwrap();
            s.release_trace(pass).unwrap();
            s.free(out).unwrap();
            s.write(&x, &values(seeds[0], K)).unwrap();
            assert!(s.begin_trace_planned().unwrap());
            // The other card's capture, whole, while this one is open.
            other.claim_thread();
            other.begin_trace().unwrap();
            let sum = (other.eltwise(op(tt_kernels::kind::ADD), &y, Some(&y))).unwrap();
            let theirs = other.end_trace().unwrap();
            if claimed {
                s.claim_thread();
            }
            let out = into_product(&mut s, &x, &a, &gamma, &w);
            match (claimed, s.end_trace()) {
                (true, planned) => {
                    let planned = planned.expect("a planned capture left as it was");
                    let (got, _) = run_trace(&mut s, planned, &x, &out, &seeds);
                    assert_eq!(got, fresh, "the planned trace");
                    s.release_trace(planned).unwrap();
                }
                (false, planned) => {
                    let why = planned.expect_err("another card's arena").to_string();
                    eprintln!("refused: {why}");
                    assert!(why.contains("into the persistent region"), "{why}");
                }
            }
            s.free(out).unwrap();
            other.claim_thread();
            other.release_trace(theirs).unwrap();
            other.free(sum).unwrap();
        }
    }) {
        panic!("{e}");
    }
}

/// One card's session worked on by two threads in turn, as card 1's of a mesh pair is
/// (`burn_tt::mesh_pair`): by its own, and by card 0's for what both cards do. A capture the other
/// thread opens has its arena on this one too, once this one claims the session again
/// (`Session::claim_thread`): the planned trace is the ops run fresh, bit for bit. Taking its earlier
/// claim to hold still, this thread would plan the product in the whole arena, into the region the
/// plan keeps, which is refused by name.
#[test]
fn a_planned_capture_another_thread_opened_goes_on_here() {
    const N: usize = 1024;
    with_session(|s| {
        let seeds = [70u64, 71];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * N), K, N).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.set_trace_arena(false);
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.claim_thread();
            s.write(&x, &values(seed, K)).unwrap();
            let out = into_product(s, &x, &a, &gamma, &w);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        // The pass, then the capture its plan is applied in, each opened and ended there, run here.
        for planned in [false, true] {
            s.write(&x, &values(seeds[0], K)).unwrap();
            s.claim_thread();
            there(s, |s| match planned {
                true => assert!(s.begin_trace_planned().unwrap(), "a plan to apply"),
                false => s.begin_trace_planning().unwrap(),
            });
            s.claim_thread();
            let out = into_product(s, &x, &a, &gamma, &w);
            let trace = there(s, |s| s.end_trace().map_err(|e| e.to_string())).unwrap();
            if planned {
                let (got, _) = run_trace(s, trace, &x, &out, &seeds);
                assert_eq!(got, fresh);
            }
            s.release_trace(trace).unwrap();
            s.free(out).unwrap();
        }
    });
}

/// `f` on another thread, which claims `s` first.
fn there<T: tt_device::Transport + Send, R: Send>(
    s: &mut Session<T>,
    f: impl FnOnce(&mut Session<T>) -> R + Send,
) -> R {
    std::thread::scope(|scope| {
        let other = scope.spawn(move || {
            s.claim_thread();
            f(s)
        });
        other.join().unwrap()
    })
}

/// A plan kept under a key (`Session::begin_trace_planned_as`) is applied with no plan pass
/// (`Session::begin_trace_cached`), bit for bit. **The negative controls:** another graph captured
/// under the same key is refused by name, and the key forgotten; a graph rewired at its fourth op
/// is refused before that op is queued, and the session runs on bit for bit.
#[test]
fn a_cached_plan_is_applied_once_and_forgotten_for_another_graph() {
    use tt_kernels::session::RESIDENCY_REGION;
    with_session(|s| {
        let seeds = [60u64, 61];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = step(s, &x, &a, &gamma);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        const KEY: u64 = 0x2b;
        s.set_residency(RESIDENCY_REGION);
        assert!(!s.begin_trace_cached(KEY).unwrap(), "nothing kept yet");
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = step(s, &x, &a, &gamma);
        let plain = s.end_trace().unwrap();
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_planned_as(KEY).unwrap());
        let planned_out = step(s, &x, &a, &gamma);
        let planned = s.end_trace().unwrap();
        // Kept: one capture, under the plan.
        let before = s.probe_captures();
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_cached(KEY).unwrap());
        let cached_out = step(s, &x, &a, &gamma);
        let cached = s.end_trace().unwrap();
        assert_eq!(s.probe_captures() - before, 1);
        let (got, _) = run_trace(s, cached, &x, &cached_out, &seeds);
        assert_eq!(got, fresh, "the trace captured under the cached plan");
        // The negative control: another graph under the key.
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_cached(KEY).unwrap());
        let other = s
            .eltwise(op(tt_kernels::kind::ADD), &x, Some(&gamma))
            .unwrap();
        let why = s
            .end_trace()
            .expect_err("another graph under the key")
            .to_string();
        eprintln!("refused: {why}");
        assert!(why.contains("not its plan's"), "{why}");
        assert!(!s.begin_trace_cached(KEY).unwrap(), "the key forgotten");
        // A graph the plan's for three ops, its last add reading the norm where the plan's reads
        // the sum: refused before that op is queued, which would read from GDDR what the plan put
        // in L1, and nothing after it runs. The session runs on, bit for bit.
        let rewired = |s: &mut Session<_>| {
            use tt_kernels::kind;
            let h = s.eltwise(op(kind::ADD), &x, Some(&a)).unwrap();
            let n = s.rms_norm(&h, None, EPS).unwrap();
            let g = s.eltwise(op(kind::MUL), &n, Some(&gamma)).unwrap();
            let out = s.eltwise(op(kind::ADD), &g, Some(&n)).unwrap();
            for t in [h, n, g] {
                s.free(t).unwrap();
            }
            out
        };
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let again = step(s, &x, &a, &gamma);
        let plain_again = s.end_trace().unwrap();
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_planned_as(KEY).unwrap());
        let wrong = rewired(s);
        let why = s
            .end_trace()
            .expect_err("a graph rewired at op 3")
            .to_string();
        eprintln!("refused: {why}");
        assert!(why.contains("op 3 moves other tensors"), "{why}");
        s.write(&x, &values(seeds[1], K)).unwrap();
        let after = step(s, &x, &a, &gamma);
        assert_eq!(
            bits(&s.download(&after).unwrap()),
            fresh[1],
            "the session after"
        );
        s.release_trace(plain_again).unwrap();
        for t in [again, wrong, after] {
            s.free(t).unwrap();
        }
        // A settings change forgets every plan.
        s.set_residency(RESIDENCY_REGION);
        for id in [plain, planned, cached] {
            s.release_trace(id).unwrap();
        }
        for t in [out, planned_out, cached_out, other, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}

/// A plan kept by name (`Session::keep_plan_as`, `tt_kernels::plan_store`) is a later process's:
/// it captures the graph once, with no plan pass, its tensors at other GDDR addresses, bit for bit
/// what the ops run fresh give. **The negative controls:** without the store, under another name
/// and under another residency setting there is no plan; another graph under the name is refused by
/// name, its file forgotten, and the session goes on to plan the graph itself.
#[test]
fn a_plan_kept_by_name_is_applied_by_a_later_process() {
    use tt_kernels::plan_store::PlanStore;
    use tt_kernels::session::RESIDENCY_REGION;
    const KEY: u64 = 0x2c;
    let dir = std::env::temp_dir().join(format!("tt-step219-plans-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = PlanStore::new(&dir);
    let files = || std::fs::read_dir(&dir).map_or(0, |d| d.count());
    let seeds = [70u64, 71];
    // The first process: a plan pass, then the capture that applies its plan and keeps it.
    let kept = store.clone();
    with_session(move |s| {
        s.set_plan_store(Some(kept.clone()));
        s.set_residency(RESIDENCY_REGION);
        s.keep_plan_as(KEY, "a step");
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        assert!(!s.begin_trace_cached(KEY).unwrap(), "nothing kept yet");
        s.begin_trace_planning().unwrap();
        let out = step(s, &x, &a, &gamma);
        let pass = s.end_trace().unwrap();
        s.release_trace(pass).unwrap();
        s.free(out).unwrap();
        assert!(s.begin_trace_planned_as(KEY).unwrap());
        let out = step(s, &x, &a, &gamma);
        let planned = s.end_trace().unwrap();
        s.release_trace(planned).unwrap();
        for t in [out, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
    assert_eq!(files(), 1, "the plan's file");
    // A later one.
    let kept = store.clone();
    with_session(move |s| {
        s.set_plan_store(None);
        s.set_residency(RESIDENCY_REGION);
        // The graph's tensors at other addresses than the first process's.
        let moved = s.upload(&values(1, 3 * K), 3, K).unwrap();
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = step(s, &x, &a, &gamma);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.keep_plan_as(KEY, "a step");
        assert!(!s.begin_trace_cached(KEY).unwrap(), "no store");
        s.set_plan_store(Some(kept.clone()));
        s.keep_plan_as(KEY, "another step");
        assert!(!s.begin_trace_cached(KEY).unwrap(), "another name");
        s.keep_plan_as(KEY, "a step");
        s.set_residency(RESIDENCY_REGION / 2);
        assert!(!s.begin_trace_cached(KEY).unwrap(), "another setting");
        s.set_residency(RESIDENCY_REGION);
        let before = s.probe_captures();
        assert!(
            s.begin_trace_cached(KEY).unwrap(),
            "the first process's plan"
        );
        let out = step(s, &x, &a, &gamma);
        let cached = s.end_trace().unwrap();
        assert_eq!(s.probe_captures() - before, 1, "no plan pass");
        let (got, _) = run_trace(s, cached, &x, &out, &seeds);
        assert_eq!(got, fresh, "the trace captured under the kept plan");
        s.release_trace(cached).unwrap();
        for t in [out, moved, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
    assert_eq!(files(), 1, "read, not written again");
    // A process whose graph is another's.
    let kept = store.clone();
    with_session(move |s| {
        s.set_plan_store(Some(kept.clone()));
        s.set_residency(RESIDENCY_REGION);
        s.keep_plan_as(KEY, "a step");
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        assert!(s.begin_trace_cached(KEY).unwrap());
        let other = s.eltwise(op(tt_kernels::kind::MUL), &x, Some(&a)).unwrap();
        let why = s.end_trace().expect_err("another graph").to_string();
        eprintln!("refused: {why}");
        assert!(why.contains("not its plan's"), "{why}");
        assert!(
            !s.begin_trace_cached(KEY).unwrap(),
            "forgotten, on disk too"
        );
        for t in [other, x, a] {
            s.free(t).unwrap();
        }
    });
    assert_eq!(files(), 0, "the refused plan's file");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A constant first needed in a capture that applies a kept plan, whose plan pass, in the process
/// that kept it, made it outside its capture: a short softmax's mask and a constant one-row `A`'s
/// packed twin. The capture pauses to make each, as a plan pass does, with the residual sum resident
/// in L1 across both: the plan's ops, no more, and bit for bit the ops run fresh, replays too.
#[test]
fn a_kept_plan_s_capture_makes_the_constants_its_plan_pass_made() {
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::plan_store::PlanStore;
    use tt_kernels::session::RESIDENCY_REGION;
    const KEY: u64 = 0x2d;
    let dir = std::env::temp_dir().join(format!("tt-step219-constants-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = PlanStore::new(&dir);
    let seeds = [80u64, 81];
    /// The step with the softmax and the product between the sum and its last reader:
    /// `[the step's, the softmax, the product]`.
    fn graph<T: tt_device::Transport>(s: &mut Session<T>, t: &[DramTensor; 6]) -> [DramTensor; 3] {
        use tt_kernels::kind;
        let [x, a, gamma, scores, c, w] = t;
        let h = s.eltwise(op(kind::ADD), x, Some(a)).unwrap();
        let p = s.softmax_short(scores, None).unwrap();
        let (route, fidelity) = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
        let budget = tt_tests::harness::BUDGET;
        let y = s
            .matmul_dram(c, false, w, false, route, fidelity, budget)
            .unwrap();
        let g = s.eltwise(op(kind::MUL), &h, Some(gamma)).unwrap();
        let out = s.eltwise(op(kind::ADD), &g, Some(&h)).unwrap();
        for t in [h, g] {
            s.free(t).unwrap();
        }
        [out, p, y]
    }
    fn inputs<T: tt_device::Transport>(s: &mut Session<T>, seed: u64) -> [DramTensor; 6] {
        [
            s.upload(&values(seed, K), 1, K).unwrap(),
            s.upload(&values(2, K), 1, K).unwrap(),
            s.upload(&values(3, K), 1, K).unwrap(),
            s.upload(&values(4, 5 * 20), 5, 20).unwrap(),
            s.upload(&values(5, K), 1, K).unwrap(),
            s.upload(&values(6, K * 256), K, 256).unwrap(),
        ]
    }
    let kept = store.clone();
    with_session(move |s| {
        s.set_plan_store(Some(kept.clone()));
        s.set_residency(RESIDENCY_REGION);
        s.keep_plan_as(KEY, "constants");
        let t = inputs(s, seeds[0]);
        s.begin_trace_planning().unwrap();
        let out = graph(s, &t);
        let pass = s.end_trace().unwrap();
        s.release_trace(pass).unwrap();
        for o in out {
            s.free(o).unwrap();
        }
        assert!(s.begin_trace_planned_as(KEY).unwrap());
        let _ = graph(s, &t);
        s.end_trace().unwrap();
    });
    with_session(move |s| {
        s.set_plan_store(Some(store.clone()));
        s.set_residency(RESIDENCY_REGION);
        s.keep_plan_as(KEY, "constants");
        let t = inputs(s, seeds[0]);
        // First of all, before any run makes the constants.
        assert!(s.begin_trace_cached(KEY).unwrap(), "the kept plan");
        let out = graph(s, &t);
        let id = s.end_trace().expect("the plan pass's graph");
        let mut got = Vec::new();
        for (i, &seed) in seeds.iter().enumerate() {
            if i > 0 {
                s.write(&t[0], &values(seed, K)).unwrap();
                s.replay(id).unwrap();
                s.sync().unwrap();
            }
            got.push(out.each_ref().map(|o| bits(&s.download(o).unwrap())));
        }
        for (i, &seed) in seeds.iter().enumerate() {
            s.write(&t[0], &values(seed, K)).unwrap();
            let fresh = graph(s, &t);
            let want = fresh.each_ref().map(|o| bits(&s.download(o).unwrap()));
            for (k, what) in ["the step", "the softmax", "the product"]
                .iter()
                .enumerate()
            {
                assert!(got[i][k] == want[k], "{what}, seed {seed}");
            }
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}

/// `into_product`'s product, then only its right half read (`p[:, K/2..] + p[:, K/2..]`): what a
/// fused projection leaves when one of its parts is never read.
fn half_read<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    a: &DramTensor,
    gamma: &DramTensor,
    w: &DramTensor,
) -> DramTensor {
    use tt_kernels::kind;
    use tt_kernels::tensor::BlockOperand;
    let p = into_product(s, x, a, gamma, w);
    let right = BlockOperand {
        tensor: &p,
        at: [0, K / 2],
        dims: [1, K / 2],
    };
    let out = s
        .eltwise_blocks(op(kind::ADD), right, Some(right), None)
        .unwrap();
    s.free(p).unwrap();
    out
}

/// A resident product's output tile that no op reads is written nowhere, so a unit whose output
/// tiles are all in the unread half writes nothing: its streamed pair's writer section keeps only
/// its credits, and the planned trace equals the ops run fresh, bit for bit. Found by a
/// timing probe, where such a unit's scatter left `apply_plan`'s
/// `WAIT` in NC's writer section and the capture was refused ("breaks the ownership rules").
#[test]
fn a_product_half_never_read_is_bit_for_bit() {
    with_session(|s| {
        let seeds = [70u64, 71, 72];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let w = s.upload(&values(4, K * K), K, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = half_read(s, &x, &a, &gamma, &w);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = half_read(s, &x, &a, &gamma, &w);
        let plain = s.end_trace().unwrap();
        let mut resident = 0;
        assert!(s.probe_mutate_plan(|g, plan| resident = product_outputs(g, plan).len()));
        assert_eq!(resident, 1, "the product's output is resident");
        s.write(&x, &values(seeds[0], K)).unwrap();
        assert!(s.begin_trace_planned().unwrap());
        let planned_out = half_read(s, &x, &a, &gamma, &w);
        let planned = s.end_trace().unwrap();
        let (got, _) = run_trace(s, planned, &x, &planned_out, &seeds);
        assert_eq!(got, fresh, "the planned trace");
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        for t in [out, planned_out, x, a, gamma, w] {
            s.free(t).unwrap();
        }
    });
}

/// The GDDR bytes a trace's ops write.
fn written<T: tt_device::Transport>(s: &mut Session<T>, id: tt_kernels::trace::TraceId) -> u64 {
    s.trace_ops(id).unwrap().iter().map(|o| o.bytes.write).sum()
}

/// The step's never-read tensors (a row's packed twin no op reads, beside its tiles) are
/// written nowhere in the planned trace: bit for bit, fewer GDDR bytes written than the same plan
/// with the drops off. The negative control: a plan dropping a tensor that is read is refused by
/// its check and, applied anyway, by the rewrite, which finds the read; the planned capture is
/// refused by name.
#[test]
fn never_read_writes_are_dropped_bit_for_bit() {
    use tt_kernels::residency::Hazard;
    with_session(|s| {
        s.set_count_trace_bytes(true);
        let seeds = [40u64, 41, 42];
        let a = s.upload(&values(2, K), 1, K).unwrap();
        let gamma = s.upload(&values(3, K), 1, K).unwrap();
        let x = s.upload(&values(seeds[0], K), 1, K).unwrap();
        let mut fresh = Vec::new();
        for &seed in &seeds {
            s.write(&x, &values(seed, K)).unwrap();
            let out = step(s, &x, &a, &gamma);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        let mut writes = Vec::new();
        for drop in [false, true] {
            s.set_residency_drop(drop);
            s.write(&x, &values(seeds[0], K)).unwrap();
            s.begin_trace_plan_pass().unwrap();
            let out = step(s, &x, &a, &gamma);
            let plain = s.end_trace().unwrap();
            let mut dropped = 0;
            assert!(s.probe_mutate_plan(|_, plan| dropped = plan.dropped.len()));
            assert_eq!(dropped > 0, drop, "tensors dropped: {dropped}");
            s.write(&x, &values(seeds[0], K)).unwrap();
            assert!(s.begin_trace_planned().unwrap());
            let planned_out = step(s, &x, &a, &gamma);
            let planned = s.end_trace().unwrap();
            let (got, _) = run_trace(s, planned, &x, &planned_out, &seeds);
            assert_eq!(got, fresh, "drops {drop}");
            writes.push(written(s, planned));
            for id in [plain, planned] {
                s.release_trace(id).unwrap();
            }
            for t in [out, planned_out] {
                s.free(t).unwrap();
            }
        }
        eprintln!(
            "GDDR bytes written: drops off {}, on {}",
            writes[0], writes[1]
        );
        assert!(writes[1] < writes[0]);
        // The negative control: drop a tensor some op reads.
        s.write(&x, &values(seeds[0], K)).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = step(s, &x, &a, &gamma);
        let plain = s.end_trace().unwrap();
        assert!(s.probe_mutate_plan(|g, plan| {
            let t = (0..g.tensors.len())
                .find(|&t| {
                    g.tensors[t].internal
                        && g.tensors[t].uses.iter().any(|u| !u.reads.is_empty())
                        && g.tensors[t].uses.iter().all(|u| u.plain)
                        && !plan.resident().any(|r| r == t)
                })
                .expect("a tensor read in GDDR");
            plan.dropped.insert(t);
            assert_eq!(plan.check(g), Err(Hazard::ReadDropped { tensor: t }));
        }));
        assert!(s.begin_trace_planned().unwrap());
        let wrong = step(s, &x, &a, &gamma);
        let why = s
            .end_trace()
            .expect_err("a dropped tensor that is read")
            .to_string();
        eprintln!("refused: {why}");
        assert!(
            why.contains("not its plan's") && why.contains("dropped"),
            "{why}"
        );
        s.release_trace(plain).unwrap();
        for t in [out, wrong, x, a, gamma] {
            s.free(t).unwrap();
        }
    });
}

mod ladder_support;

/// Each planned trace moves fewer GDDR bytes than its plain capture, by trace key: a chunk's
/// capture, which reuses its own GDDR on more than one unit (`TracedGenerator`,
/// `docs/guide/l1-residency.md`), is planned over the reused slots.
fn planned_moves_less(plain: &[(String, u64)], planned: &[(String, u64)]) {
    for ((key, p), (k2, q)) in plain.iter().zip(planned) {
        assert_eq!(key, k2);
        eprintln!("{key}: GDDR {p} B plain, {q} B planned");
        assert!(
            q < p,
            "{key}: the planned trace moves {q} B, the plain {p} B"
        );
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step219_residency_decode"
)]
fn a_traced_decoder_keeps_its_planned_traces_bit_for_bit() {
    use burn_tt::{Tt, TtDevice};
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::llama::{Llama, LlamaConfig};
    use tt_tests::burn_device::{with_device_uncached, Config};
    let config = LlamaConfig {
        hidden: 64,
        heads: 2,
        kv_heads: 2,
        head_dim: 32,
        ff: 96,
        vocab: 100,
        layers: 4,
        rope_theta: 10_000.0,
        eps: 1e-5,
        tied_head: true,
    };
    let bytes = |g: &TracedGenerator<'_, Llama<Tt>, Tt>| -> Vec<(String, u64)> {
        g.trace_ops()
            .unwrap()
            .into_iter()
            .map(|(k, ops)| (k, ops.iter().map(|o| o.bytes.read + o.bytes.write).sum()))
            .collect()
    };
    with_device_uncached(Config::default(), |d: TtDevice| {
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let model = Llama::<Tt>::new(&config, &d).fused();
        let (shapes, prompt) = (Shapes::new(16, &[4]), [3, 14, 15, 92, 65]);
        burn_tt::set_residency(d, 0).unwrap();
        let plain = TracedGenerator::<_, Tt>::new(&model, &shapes, &d).unwrap();
        let want = plain.generate(&prompt, 4).unwrap();
        let plain_bytes = bytes(&plain);
        drop(plain);
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        let before = burn_tt::probe_captures(d).unwrap();
        tt_kernels::residency::probe_residency_plan(true);
        let planned = TracedGenerator::<_, Tt>::new(&model, &shapes, &d).unwrap();
        tt_kernels::residency::probe_residency_plan(false);
        let first_build = burn_tt::probe_captures(d).unwrap() - before;
        // Phase 3: every trace keeps its products' outputs in L1 for what reads them (`qkv` for
        // RoPE and the cache write, `gate|up` for `silu_mul`, `o` and `down` for the adds).
        for (g, plan) in tt_kernels::residency::take_plans() {
            let outputs = product_outputs(&g, &plan);
            let mut readers: Vec<&str> = outputs
                .iter()
                .flat_map(|&t| &g.tensors[t].uses)
                .filter(|u| !u.reads.is_empty())
                .map(|u| g.ops[u.op].label)
                .collect();
            readers.sort();
            readers.dedup();
            eprintln!(
                "{} ops: {} product outputs resident, read by {readers:?}",
                g.ops.len(),
                outputs.len()
            );
            assert!(
                outputs.len() >= 4 * config.layers,
                "{} of a step's {} layers' product outputs resident",
                outputs.len(),
                config.layers
            );
        }
        let got = planned.generate(&prompt, 4).unwrap();
        ladder_support::assert_same(&got, &want, "residency-planned traces");
        let planned_bytes = bytes(&planned);
        planned_moves_less(&plain_bytes, &planned_bytes);
        drop(planned);
        // The plans are kept by their steps' keys, so a second build captures each trace
        // once, under its plan, and generates the same, bit for bit, moving the same bytes.
        let traces = planned_bytes.len() as u64;
        assert_eq!(
            first_build,
            2 * traces,
            "a plan pass and a planned capture each"
        );
        let before = burn_tt::probe_captures(d).unwrap();
        let again = TracedGenerator::<_, Tt>::new(&model, &shapes, &d).unwrap();
        assert_eq!(
            burn_tt::probe_captures(d).unwrap() - before,
            traces,
            "one capture a trace, its plan cached"
        );
        let got = again.generate(&prompt, 4).unwrap();
        ladder_support::assert_same(&got, &want, "traces captured under cached plans");
        assert_eq!(bytes(&again), planned_bytes);
        drop(again);
        burn_tt::set_residency(d, 0).unwrap();
        burn_tt::set_count_trace_bytes(d, false).unwrap();
    });
}

/// The capture's tensors that an op labelled `writer` writes and one labelled `reader` reads.
fn between(g: &tt_kernels::residency::Graph, writer: &str, reader: &str) -> Vec<usize> {
    (0..g.tensors.len())
        .filter(|&t| {
            let uses = &g.tensors[t].uses;
            uses.iter()
                .any(|u| !u.writes.is_empty() && g.ops[u.op].label == writer)
                && uses
                    .iter()
                    .any(|u| !u.reads.is_empty() && g.ops[u.op].label == reader)
        })
        .collect()
}

/// Phase 4: attention's operands stay in L1, on a decoder whose heads are 64 wide (the native
/// RoPE's, which the 32-wide one above does not take): RoPE's query for attention, attention's
/// packed context for `o`, the step's mask for every layer's attention and RoPE's tables for
/// every layer's RoPE, each resident, and the context's own row, which nothing reads, never
/// written. The KV cache is the trace's state and stays in GDDR. Bit for bit against the
/// unplanned traces, moving fewer GDDR bytes.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step219_residency_decode"
)]
fn a_decoder_s_attention_operands_stay_in_l1_bit_for_bit() {
    use burn_tt::{Tt, TtDevice};
    use tt_kernels::residency::{Place, Reason};
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::llama::{Llama, LlamaConfig};
    use tt_tests::burn_device::{with_device_uncached, Config};
    let config = LlamaConfig {
        // `o`'s `K` of 1,024 reads its `A` as a packed row (`PACKED_A_K_TILES`), the 1.7B's path;
        // a narrower product gathers the context, which has no L1 path.
        hidden: 1024,
        heads: 16,
        kv_heads: 16,
        head_dim: 64,
        ff: 1024,
        vocab: 100,
        layers: 2,
        rope_theta: 10_000.0,
        eps: 1e-5,
        tied_head: true,
    };
    let bytes = |g: &TracedGenerator<'_, Llama<Tt>, Tt>| -> Vec<(String, u64)> {
        g.trace_ops()
            .unwrap()
            .into_iter()
            .map(|(k, ops)| (k, ops.iter().map(|o| o.bytes.read + o.bytes.write).sum()))
            .collect()
    };
    // Every tile, as the 1.7B runs: a head a unit, the region a unit's share.
    let every = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device_uncached(every, |d: TtDevice| {
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let model = Llama::<Tt>::new(&config, &d).fused();
        // A step attends whole tiles of positions to run attention as one op (`attention::fits`).
        let (shapes, prompt) = (Shapes::new(64, &[4]), [3, 14, 15, 92, 65]);
        burn_tt::set_residency(d, 0).unwrap();
        let plain = TracedGenerator::<_, Tt>::new(&model, &shapes, &d).unwrap();
        let want = plain.generate(&prompt, 4).unwrap();
        let plain_bytes = bytes(&plain);
        drop(plain);
        burn_tt::set_residency(d, tt_kernels::session::RESIDENCY_REGION).unwrap();
        tt_kernels::residency::probe_residency_plan(true);
        let planned = TracedGenerator::<_, Tt>::new(&model, &shapes, &d).unwrap();
        tt_kernels::residency::probe_residency_plan(false);
        let mut steps = 0;
        for (g, plan) in tt_kernels::residency::take_plans() {
            if !g.ops.iter().any(|o| o.label == "attention/rows") {
                continue;
            }
            steps += 1;
            let resident = |what: &str, ts: &[usize], at_least: usize| {
                let places: Vec<&Place> = ts.iter().map(|&t| &plan.place[t]).collect();
                eprintln!("{} ops: {what}: {places:?}", g.ops.len());
                assert!(
                    ts.len() >= at_least,
                    "{what}: {} tensors, at least {at_least} wanted",
                    ts.len()
                );
                assert!(
                    places.iter().all(|p| matches!(p, Place::Resident { .. })),
                    "{what}: {places:?}"
                );
            };
            let layers = config.layers;
            resident(
                "RoPE's query for attention",
                &between(&g, "rope/native", "attention/rows"),
                layers,
            );
            resident(
                "attention's context for `o`",
                &between(&g, "attention/rows", "float_matmul"),
                layers,
            );
            resident("the mask", &between(&g, "int_greater", "attention/rows"), 1);
            resident("RoPE's tables", &between(&g, "rope", "rope/native"), 2);
            let unread: Vec<usize> = (0..g.tensors.len())
                .filter(|&t| {
                    plan.place[t] == Place::Gddr(Reason::NeverRead)
                        && g.tensors[t]
                            .uses
                            .iter()
                            .any(|u| g.ops[u.op].label == "attention/rows")
                })
                .collect();
            assert!(
                unread.len() >= layers && unread.iter().all(|t| plan.dropped.contains(t)),
                "attention's unread context rows dropped: {unread:?} of {:?}",
                plan.dropped
            );
        }
        assert!(steps > 0, "no planned trace ran attention as one op");
        let got = planned.generate(&prompt, 4).unwrap();
        ladder_support::assert_same(&got, &want, "residency-planned traces, 64-wide heads");
        planned_moves_less(&plain_bytes, &bytes(&planned));
        drop(planned);
        burn_tt::set_residency(d, 0).unwrap();
        burn_tt::set_count_trace_bytes(d, false).unwrap();
    });
}
