use super::*;

use burn::tensor::{Int, Tensor};

use crate::generate::{FixedShapeCache, FixedShapeDecoder};

/// Qwen4: layers 0-19, then 20-39.
const QWEN4: &[usize] = &[0, 1];
/// Inkling 2 Mini, whose middle layers run three times (`docs/guide/multi-card.md`).
const LOOPED: &[usize] = &[0, 0, 1, 0, 1, 0, 1, 1];

fn visit(chunk: usize, stage: usize) -> Option<Visit> {
    Some(Visit { chunk, stage })
}

#[test]
fn two_stages_overlap_by_one_chunk() {
    let s = Schedule::new(QWEN4, 3);
    assert_eq!(
        s.slots,
        [
            vec![visit(0, 0), None],
            vec![visit(1, 0), visit(0, 1)],
            vec![visit(2, 0), visit(1, 1)],
            vec![None, visit(2, 1)],
        ]
    );
    assert_eq!(Schedule::new(QWEN4, 16).slots.len(), 17);
}

#[test]
fn a_looped_model_takes_the_designs_slots() {
    let s = Schedule::new(LOOPED, 16);
    assert_eq!(s.slots.len(), 69);
    let first: Vec<usize> = s.at(16)[0].iter().map(|k| k.unwrap()).collect();
    assert_eq!(first, [0, 1, 2, 3, 5, 6, 7, 8]);
}

/// Four stages on four cards: a chunk is a slot behind the one before it on every card, and each
/// card but the first starts as many slots late as there are stages before it.
#[test]
fn four_stages_overlap_by_three_chunks() {
    let s = Schedule::new(&[0, 1, 2, 3], 5);
    assert_eq!(s.slots.len(), 5 + 3);
    for (k, slot) in s.slots.iter().enumerate() {
        for (stage, v) in slot.iter().enumerate() {
            let chunk = k.checked_sub(stage).filter(|&c| c < 5);
            assert_eq!(*v, chunk.and_then(|c| visit(c, stage)), "slot {k}");
        }
    }
    assert_eq!(Schedule::new(&[0], 5).slots.len(), 5);
}

/// Every list of up to five stages on up to four cards, looped ones and cards of no stage
/// included.
#[test]
fn every_schedule_over_more_cards_is_sound() {
    for n in 1..=5u32 {
        for code in 0..4usize.pow(n) {
            let cards: Vec<usize> = (0..n).map(|i| code / 4usize.pow(i) % 4).collect();
            for chunks in [1, 2, 7] {
                let s = Schedule::new(&cards, chunks);
                assert_eq!(s.check(chunks), Ok(()), "{cards:?}, {chunks} chunks");
            }
        }
    }
}

/// Every list of up to seven stages on two cards, for a few chunk counts, passes the check.
#[test]
fn every_schedule_made_is_sound() {
    for n in 1..=7u32 {
        for bits in 0..1usize << n {
            let cards: Vec<usize> = (0..n).map(|i| bits >> i & 1).collect();
            for chunks in [1, 2, 3, 9] {
                let s = Schedule::new(&cards, chunks);
                assert_eq!(s.check(chunks), Ok(()), "{cards:?}, {chunks} chunks");
            }
        }
    }
    assert_eq!(Schedule::new(LOOPED, 16).check(16), Ok(()));
}

#[test]
fn one_chunk_at_a_time_is_sound_and_overlaps_nothing() {
    for cards in [QWEN4, LOOPED] {
        let s = Schedule::one_at_a_time(cards, 5);
        assert_eq!(s.check(5), Ok(()));
        assert_eq!(s.slots.len(), 5 * cards.len());
        assert!(s.slots.iter().all(|s| s.iter().flatten().count() == 1));
    }
}

/// The control: any visit moved to the slot before or after, where its card is free or by
/// changing places with what is there, is refused.
#[test]
fn a_visit_moved_by_one_slot_is_refused() {
    for cards in [QWEN4, LOOPED, &[0, 1, 2], &[0, 1, 2, 3]] {
        let chunks = 5;
        let good = Schedule::new(cards, chunks);
        let (mut moved, mut kept) = (0, Vec::new());
        for k in 0..good.slots.len() - 1 {
            for card in 0..good.slots[k].len() {
                if good.slots[k][card] == good.slots[k + 1][card] {
                    continue;
                }
                let mut bad = good.clone();
                let v = bad.slots[k][card];
                bad.slots[k][card] = bad.slots[k + 1][card];
                bad.slots[k + 1][card] = v;
                match bad.check(chunks) {
                    Err(_) => moved += 1,
                    Ok(()) => kept.push((k, card)),
                }
            }
        }
        // A stage a card leaves no slack at all. The looped model has idle slots a visit can move
        // into and still follow its input and its state.
        assert!(moved > 0);
        if cards != LOOPED {
            assert!(kept.is_empty(), "{kept:?}");
        }
    }
    // Each rule by name.
    let faults = |f: &dyn Fn(&mut Schedule)| {
        let mut s = Schedule::new(QWEN4, 3);
        f(&mut s);
        s.check(3)
    };
    assert_eq!(
        faults(&|s| s.slots.swap(0, 1)),
        Err(Fault::BeforeItsInput(Visit { chunk: 0, stage: 1 }))
    );
    assert_eq!(
        faults(&|s| s.slots[3][1] = None),
        Err(Fault::NotOnce(Visit { chunk: 2, stage: 1 }))
    );
    assert_eq!(
        faults(&|s| s.slots[0].swap(0, 1)),
        Err(Fault::WrongCard(Visit { chunk: 0, stage: 0 }))
    );
    // Chunk 0's second stage held back while chunk 1's first overwrites its input.
    assert_eq!(
        faults(&|s| {
            s.slots.insert(2, vec![None, visit(0, 1)]);
            s.slots[1][1] = None;
        }),
        Err(Fault::InputOverwritten(Visit { chunk: 0, stage: 1 }))
    );
    // The second stage of chunks 0 and 1 in the wrong order.
    assert_eq!(
        faults(&|s| {
            s.slots[2][1] = visit(1, 1);
            s.slots[1][1] = None;
            s.slots[3][1] = visit(0, 1);
            s.slots.push(vec![None, visit(2, 1)]);
        }),
        Err(Fault::InputOverwritten(Visit { chunk: 0, stage: 1 }))
    );
}

mod parallel_build {
    use super::*;
    use crate::generate::TracedGenerator;
    use burn_tt::{attach, AttachGuard, BufferId, Elem, Engine, Numerics, TtBackend, TtError};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU16, Ordering};
    use std::sync::{Arc, Condvar};

    static NEXT_CHIP: AtomicU16 = AtomicU16::new(200);

    fn fresh_device() -> TtDevice {
        TtDevice::new(NEXT_CHIP.fetch_add(1, Ordering::Relaxed))
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum MockEvent {
        Clear,
        ClearUnsupported,
        BeginTrace { cleared: bool },
    }

    #[derive(Clone)]
    enum ClearMode {
        Ok,
        Unsupported,
        Fail(&'static str),
    }

    struct MockEngine {
        next_buf: BufferId,
        bufs: HashMap<BufferId, (Vec<u32>, usize, usize)>,
        next_trace: u64,
        cleared: bool,
        reuse: bool,
        clear_mode: ClearMode,
        fail_begin_trace: Option<&'static str>,
        events: Arc<Mutex<Vec<MockEvent>>>,
    }

    impl MockEngine {
        fn insert(&mut self, bits: Vec<u32>, r: usize, c: usize) -> BufferId {
            self.next_buf += 1;
            self.bufs.insert(self.next_buf, (bits, r, c));
            self.next_buf
        }

        fn get(&self, id: BufferId) -> Result<&(Vec<u32>, usize, usize), TtError> {
            self.bufs
                .get(&id)
                .ok_or_else(|| TtError::Device(format!("missing mock buffer {id}")))
        }
    }

    impl Engine for MockEngine {
        fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
            Err(TtError::Device("unused".into()))
        }
        fn supports_dram(&self) -> bool {
            true
        }
        fn upload(&mut self, v: &[f32], r: usize, c: usize) -> Result<BufferId, TtError> {
            Ok(self.insert(v.iter().map(|x| x.to_bits()).collect(), r, c))
        }
        fn upload_bits(
            &mut self,
            bits: &[u32],
            r: usize,
            c: usize,
            _: Elem,
        ) -> Result<BufferId, TtError> {
            Ok(self.insert(bits.to_vec(), r, c))
        }
        fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
            Ok(self.get(id)?.0.iter().map(|&b| f32::from_bits(b)).collect())
        }
        fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
            Ok(self.get(id)?.0.clone())
        }
        fn free(&mut self, id: BufferId) {
            self.bufs.remove(&id);
        }
        fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
            let data = self.get(src)?.clone();
            self.bufs.insert(dst, data);
            Ok(())
        }
        fn eltwise(
            &mut self,
            _: u32,
            _: f32,
            a: BufferId,
            _: Option<BufferId>,
        ) -> Result<(BufferId, [usize; 2]), TtError> {
            let (bits, r, c) = self.get(a)?.clone();
            Ok((self.insert(bits, r, c), [r, c]))
        }
        fn argmax_row(&mut self, _: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
            Ok((self.insert(vec![0], 1, 1), [1, 1]))
        }
        fn begin_trace(&mut self) -> Result<(), TtError> {
            self.events.lock().unwrap().push(MockEvent::BeginTrace {
                cleared: self.cleared,
            });
            if let Some(msg) = self.fail_begin_trace {
                return Err(TtError::Device(msg.into()));
            }
            Ok(())
        }
        fn end_trace(&mut self) -> Result<u64, TtError> {
            self.cleared = false;
            self.next_trace += 1;
            Ok(self.next_trace)
        }
        fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
            Ok(std::mem::replace(&mut self.reuse, on))
        }
        fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
            match self.clear_mode {
                ClearMode::Ok => {
                    self.events.lock().unwrap().push(MockEvent::Clear);
                    self.cleared = true;
                    Ok(())
                }
                ClearMode::Unsupported => {
                    self.events
                        .lock()
                        .unwrap()
                        .push(MockEvent::ClearUnsupported);
                    Err(TtError::unsupported("mock engine has no program cache"))
                }
                ClearMode::Fail(msg) => Err(TtError::Device(msg.into())),
            }
        }
    }

    fn attach_mock(
        device: TtDevice,
        clear_mode: ClearMode,
        fail_begin_trace: Option<&'static str>,
    ) -> (AttachGuard, Arc<Mutex<Vec<MockEvent>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&events);
        let guard = attach(device, move |serve| {
            serve.serve(&mut MockEngine {
                next_buf: 0,
                bufs: HashMap::new(),
                next_trace: 0,
                cleared: false,
                reuse: false,
                clear_mode,
                fail_begin_trace,
                events: log,
            });
            Ok(())
        })
        .unwrap();
        (guard, events)
    }

    struct MockCache {
        max_len: usize,
        state: Vec<Tensor<TtBackend, 4>>,
    }

    impl FixedShapeCache<TtBackend> for MockCache {
        fn max_len(&self) -> usize {
            self.max_len
        }
        fn state(&self) -> Vec<Tensor<TtBackend, 4>> {
            self.state.clone()
        }
        fn set_state(&mut self, state: Vec<Tensor<TtBackend, 4>>) {
            self.state = state;
        }
        fn running(&self) -> Vec<usize> {
            Vec::new()
        }
    }

    struct Rendezvous {
        arrived: Mutex<usize>,
        cv: Condvar,
    }

    impl Rendezvous {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                arrived: Mutex::new(0),
                cv: Condvar::new(),
            })
        }

        fn meet(&self) -> bool {
            let mut n = self.arrived.lock().unwrap();
            *n += 1;
            self.cv.notify_all();
            let (n, _) = self
                .cv
                .wait_timeout_while(n, Duration::from_secs(2), |n| *n < 2)
                .unwrap();
            *n >= 2
        }
    }

    struct MockStage {
        ends: [bool; 2],
        numerics: Option<Numerics>,
        rendezvous: Option<Arc<Rendezvous>>,
        met_concurrently: Mutex<Option<bool>>,
        seen_numerics: Mutex<Vec<Numerics>>,
    }

    impl MockStage {
        fn new(
            ends: [bool; 2],
            numerics: Option<Numerics>,
            rendezvous: Option<Arc<Rendezvous>>,
        ) -> Self {
            Self {
                ends,
                numerics,
                rendezvous,
                met_concurrently: Mutex::new(None),
                seen_numerics: Mutex::new(Vec::new()),
            }
        }

        fn produce(
            &self,
            rows: usize,
            cache: &MockCache,
        ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
            let device = cache.state[0].device();
            self.seen_numerics
                .lock()
                .unwrap()
                .push(burn_tt::numerics(device).unwrap());
            // A device op on the cache produces a resident output tensor on `device`.
            let out_rows = if self.ends[1] { 1 } else { rows };
            let y = Tensor::<TtBackend, 2>::zeros([out_rows, 4], &device)
                .to_device(&device)
                .mul_scalar(1.0);
            let state = cache
                .state
                .iter()
                .map(|s| s.clone().mul_scalar(1.0))
                .collect();
            (y, state)
        }
    }

    impl FixedShapeDecoder<TtBackend> for MockStage {
        type Cache = MockCache;

        fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
            None
        }

        fn numerics(&self) -> Option<Numerics> {
            self.numerics
        }

        fn new_cache(&self, max_len: usize, device: &TtDevice) -> MockCache {
            if let Some(rv) = &self.rendezvous {
                *self.met_concurrently.lock().unwrap() = Some(rv.meet());
            }
            let t = Tensor::<TtBackend, 4>::zeros([1, 1, 1, 4], device)
                .to_device(device)
                .mul_scalar(1.0);
            MockCache {
                max_len,
                state: vec![t],
            }
        }

        fn chunk(
            &self,
            tokens: Tensor<TtBackend, 2, Int>,
            _: Tensor<TtBackend, 1, Int>,
            _: Tensor<TtBackend, 1, Int>,
            _: usize,
            cache: &MockCache,
        ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
            self.produce(tokens.dims()[1], cache)
        }

        fn step(
            &self,
            _: Tensor<TtBackend, 2, Int>,
            _: Tensor<TtBackend, 1, Int>,
            _: usize,
            cache: &MockCache,
        ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
            self.produce(1, cache)
        }
    }

    impl StagedDecoder<TtBackend> for MockStage {
        fn ends(&self) -> [bool; 2] {
            self.ends
        }
        fn width(&self) -> usize {
            4
        }
        fn chunk_from(
            &self,
            enter: Enter<TtBackend>,
            _: Tensor<TtBackend, 1, Int>,
            _: Tensor<TtBackend, 1, Int>,
            _: Option<Tensor<TtBackend, 3>>,
            _: usize,
            cache: &MockCache,
        ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
            let rows = match enter {
                Enter::Tokens(t) => t.dims()[1],
                Enter::Streams(s) => s.dims()[0],
            };
            self.produce(rows, cache)
        }
        fn step_from(
            &self,
            _: Enter<TtBackend>,
            _: Tensor<TtBackend, 1, Int>,
            _: Option<Tensor<TtBackend, 3>>,
            _: usize,
            cache: &MockCache,
        ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
            self.produce(1, cache)
        }
    }

    #[test]
    fn stages_build_concurrently_with_per_thread_numerics_and_preclear() {
        let d = [fresh_device(), fresh_device()];
        let (_g0, e0) = attach_mock(d[0], ClearMode::Ok, None);
        let (_g1, e1) = attach_mock(d[1], ClearMode::Ok, None);
        let rv = Rendezvous::new();
        let s0 = MockStage::new([true, false], Some(Numerics::Performance), Some(rv.clone()));
        let s1 = MockStage::new([false, true], Some(Numerics::Reference), Some(rv));
        let shapes = Shapes::new(16, &[4, 8]).with_prefixes(&[]);

        let pipe = TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap();
        assert_eq!(*s0.met_concurrently.lock().unwrap(), Some(true));
        assert_eq!(*s1.met_concurrently.lock().unwrap(), Some(true));
        assert_eq!(StagedDecoder::ends(pipe.stages[0].model), [true, false]);
        assert_eq!(StagedDecoder::ends(pipe.stages[1].model), [false, true]);
        assert!(s0
            .seen_numerics
            .lock()
            .unwrap()
            .iter()
            .all(|&n| n == Numerics::Performance));
        assert!(s1
            .seen_numerics
            .lock()
            .unwrap()
            .iter()
            .all(|&n| n == Numerics::Reference));

        // Step(16) captures without clearing; both Chunk(4) and Chunk(8) pre-clear first.
        let expected = vec![
            MockEvent::BeginTrace { cleared: false },
            MockEvent::Clear,
            MockEvent::BeginTrace { cleared: true },
            MockEvent::Clear,
            MockEvent::BeginTrace { cleared: true },
        ];
        assert_eq!(*e0.lock().unwrap(), expected);
        assert_eq!(*e1.lock().unwrap(), expected);

        // Single-card TracedGenerator also pre-clears before every chunk capture.
        let d_gen = fresh_device();
        let (_g, ev) = attach_mock(d_gen, ClearMode::Ok, None);
        let single = MockStage::new([true, true], Some(Numerics::Reference), None);
        let _gen = TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen).unwrap();
        assert_eq!(*ev.lock().unwrap(), expected);
    }

    #[test]
    fn parent_with_numerics_reaches_both_stage_threads() {
        let d = [fresh_device(), fresh_device()];
        let (_g0, _) = attach_mock(d[0], ClearMode::Ok, None);
        let (_g1, _) = attach_mock(d[1], ClearMode::Ok, None);
        let s0 = MockStage::new([true, false], None, None);
        let s1 = MockStage::new([false, true], None, None);
        let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);

        burn_tt::with_numerics(Numerics::Performance, || {
            TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap()
        });
        for (i, s) in [&s0, &s1].iter().enumerate() {
            let seen = s.seen_numerics.lock().unwrap();
            assert!(!seen.is_empty());
            assert!(
                seen.iter().all(|&n| n == Numerics::Performance),
                "stage {i}: {seen:?}"
            );
        }
    }

    #[test]
    fn errors_propagate_from_either_stage_in_stage_order() {
        let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);
        for (f0, f1, want) in [
            (Some("stage 0 failed"), None, "stage 0 failed"),
            (None, Some("stage 1 failed"), "stage 1 failed"),
            (
                Some("stage 0 failed"),
                Some("stage 1 failed"),
                "stage 0 failed",
            ),
        ] {
            let d = [fresh_device(), fresh_device()];
            let (_g0, _) = attach_mock(d[0], ClearMode::Ok, f0);
            let (_g1, _) = attach_mock(d[1], ClearMode::Ok, f1);
            let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
            let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
            let err = match TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d) {
                Ok(_) => panic!("expected build failure ({want})"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains(want), "got {err:?}, wanted {want:?}");
        }
    }

    #[test]
    fn preclear_ignores_unsupported_and_propagates_device_errors() {
        let shapes = Shapes::new(8, &[4]).with_prefixes(&[]);

        // Unsupported clear is skipped gracefully for both TracedPipeline and TracedGenerator.
        let d = [fresh_device(), fresh_device()];
        let (_g0, e0) = attach_mock(d[0], ClearMode::Unsupported, None);
        let (_g1, e1) = attach_mock(d[1], ClearMode::Unsupported, None);
        let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
        let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
        TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d).unwrap();
        assert!(e0.lock().unwrap().contains(&MockEvent::ClearUnsupported));
        assert!(e1.lock().unwrap().contains(&MockEvent::ClearUnsupported));

        let d_gen = fresh_device();
        let (_g, ev) = attach_mock(d_gen, ClearMode::Unsupported, None);
        let single = MockStage::new([true, true], Some(Numerics::Reference), None);
        TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen).unwrap();
        assert!(ev.lock().unwrap().contains(&MockEvent::ClearUnsupported));

        // Real device errors from clear_unprotected_programs propagate immediately.
        let d_fail = [fresh_device(), fresh_device()];
        let (_g0, _) = attach_mock(d_fail[0], ClearMode::Ok, None);
        let (_g1, _) = attach_mock(d_fail[1], ClearMode::Fail("cache clear boom"), None);
        let s0 = MockStage::new([true, false], Some(Numerics::Reference), None);
        let s1 = MockStage::new([false, true], Some(Numerics::Reference), None);
        let err = match TracedPipeline::<_, TtBackend>::new([&s0, &s1], &shapes, d_fail) {
            Ok(_) => panic!("expected clear error"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("cache clear boom"), "{err}");

        let d_gen_fail = fresh_device();
        let (_g, _) = attach_mock(d_gen_fail, ClearMode::Fail("gen clear boom"), None);
        let single = MockStage::new([true, true], Some(Numerics::Reference), None);
        let err = match TracedGenerator::<_, TtBackend>::new(&single, &shapes, &d_gen_fail) {
            Ok(_) => panic!("expected clear error"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("gen clear boom"), "{err}");
    }
}
