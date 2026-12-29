//! Each request's reply is the one it gets alone, whatever else is served beside it.

use super::*;

#[test]
fn many_requests_at_once_get_the_replies_each_gets_alone() {
    // Some short, and some long enough to fill every slot at once.
    let mut asks = mixed_asks();
    asks.extend((1..=6).map(|i| talker(1000 * i, 7 * i as usize, 50, 128)));
    for slots in 1..=4 {
        for stagings in [&[128][..], &[128, 16]] {
            for share in [0.0, 0.5] {
                let d = Script::new(slots, 8, stagings, 128);
                let got = serve(&d, &asks, Policy::new(share).unwrap());
                for (a, got) in asks.iter().zip(got) {
                    assert_eq!(got, alone(a, 128), "{slots} slots, {stagings:?}: {a:?}");
                }
                // And from a decoder that drafts, in fewer steps.
                let mut drafts = Script::new(slots, 8, stagings, 128);
                drafts.block = 4;
                let got = serve(&drafts, &asks, Policy::new(share).unwrap());
                for (a, got) in asks.iter().zip(got) {
                    assert_eq!(got, alone(a, 125), "{slots} slots, drafting: {a:?}");
                }
                let steps = |d: &Script| {
                    let calls = d.calls.borrow();
                    calls.iter().filter(|c| matches!(c, Call::Step(_))).count()
                };
                // Every fifth position's draft is wrong, so a reply's five tokens between two of them take
                // two steps, and its two ends at most one more each: with replies of 20 tokens and more,
                // at most three steps for what took five.
                let (drafted, plain) = (steps(&drafts), steps(&d));
                assert!(5 * drafted <= 3 * plain, "{drafted} steps against {plain}");
                let most = d.calls.borrow().iter().fold(0, |m, c| match c {
                    Call::Step(fed) => m.max(fed.iter().flatten().count()),
                    _ => m,
                });
                assert!(most <= slots);
                assert!(share > 0.0 || most == slots, "{most} of {slots} at once");
            }
        }
    }
}

/// A pipeline gives a slot nothing until its second stage has run, and two slots overlap on its stages: the
/// same replies, and two slots take little more than one slot's steps for each of them.
#[test]
fn slots_under_way_in_a_pipeline_get_the_replies_each_gets_alone() {
    let mut asks = mixed_asks();
    asks.extend((1..=6).map(|i| talker(1000 * i, 7 * i as usize, 50, 128)));
    let pipeline = |slots: usize, block: usize, in_place: bool| {
        let mut d = Script::new(slots, 8, &[128], 128);
        (d.block, d.in_place, d.under_way) = (block, in_place, Some(RefCell::new(None)));
        d.keeps = !in_place && block == 3;
        d
    };
    for slots in 1..=4 {
        for (block, in_place) in [(1, false), (3, false), (1, true), (3, true)] {
            let d = pipeline(slots, block, in_place);
            let got = serve(&d, &asks, Policy::default());
            for (a, got) in asks.iter().zip(got) {
                let want = alone(a, 128 - (block - 1));
                assert_eq!(
                    got, want,
                    "{slots} slots, {block} tokens, in place {in_place}: {a:?}"
                );
            }
        }
    }
    // Two replies of 50 tokens at once take the steps of one, and those the first has to itself: one after
    // each chunk of the second's prompt.
    let steps = |slots: usize, asks: &[Ask]| {
        let d = pipeline(slots, 1, false);
        serve(&d, asks, Policy::new(0.0).unwrap());
        let calls = d.calls.borrow();
        calls.iter().filter(|c| matches!(c, Call::Step(_))).count()
    };
    let two = &asks[asks.len() - 2..];
    let (one, both) = (steps(1, &two[..1]), steps(2, two));
    let chunks = two[1].prompt.len().div_ceil(8);
    assert!(both <= one + chunks, "{both} steps for two, {one} for one");
    // A client that leaves between its slot's two steps: the slot's next reply is its own.
    for call in 0..60 {
        let mut d = pipeline(2, 1, true);
        d.resumes = false;
        let (tx, rx) = mpsc::channel();
        let mut replies = Vec::new();
        for (i, a) in asks.iter().enumerate() {
            let (job, mut events) = a.job();
            tx.send(job).unwrap();
            if i == 0 {
                d.at(call, move || events.close());
            } else {
                replies.push((a, events));
            }
        }
        drop(tx);
        d.serve(rx, Policy::default());
        for (a, mut events) in replies {
            assert_eq!(
                drain(&mut events),
                alone(a, 128),
                "a client gone at call {call}: {a:?}"
            );
        }
    }
}

/// The controls of every test that compares with [`alone`]: a scheduler's mistakes, made by the
/// decoder, change some reply.
#[test]
fn a_mistake_in_a_slot_a_position_a_commit_or_a_draw_changes_a_reply() {
    let asks = mixed_asks();
    for bug in [
        Bug::SwappedSlots,
        Bug::PositionOff,
        Bug::CommitElsewhere,
        Bug::DummyInANeighbour,
        Bug::DummyInStaging,
        Bug::CommitKeepsARow,
        Bug::SharedDraws,
    ] {
        let mut d = Script::new(3, 8, &[64], 64);
        d.bug = Some(bug);
        let got = serve(&d, &asks, Policy::default());
        let wrong = asks.iter().zip(&got).filter(|(a, g)| **g != alone(a, 64));
        assert!(wrong.count() > 0, "{bug:?} was not seen");
    }
}

#[test]
fn one_slot_whose_cache_is_the_staging_cache_serves_in_turn() {
    let asks = mixed_asks();
    let mut d = Script::new(1, 8, &[64], 64);
    (d.one_cache, d.resumes) = (true, false);
    for (a, got) in asks.iter().zip(serve(&d, &asks, Policy::default())) {
        assert_eq!(got, alone(a, 64), "{a:?}");
    }
}

/// Random traffic: arrivals and departures during any call, any number of slots, chunk sizes, shares
/// and staging caches. Every reply is the one its request gets alone, or a beginning of it where
/// the client left; the calls keep the policy's bounds.
#[test]
fn random_traffic_gets_the_replies_each_request_gets_alone() {
    let mut state = 12_345u64;
    let mut rand = move |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % n
    };
    let (mut whole, mut left, mut parked) = (0, 0, 0);
    for round in 0..600 {
        let slots = 1 + rand(5);
        let chunk = [4, 8, 32][rand(3)];
        let stagings = [&[128][..], &[128, 32], &[128, 128], &[32, 128, 64]][rand(4)];
        let share = [0.0, 0.3, 0.5, 0.9][rand(4)];
        let mut d = Script::new(slots, chunk, stagings, 128);
        // In half the rounds prompts are often one another's beginnings, and go on from them; in half
        // of those, from what the slots hold as well.
        d.resumes = round % 2 == 0;
        d.keeps = round % 4 == 0;
        d.in_place = round % 3 == 0;
        d.parks = d.keeps && !d.in_place && stagings.len() == 1;
        parked += usize::from(d.parks);
        let (tx, jobs) = mpsc::channel();
        // A request arrives during a call that is sure to be made: one of the chunks of those before
        // it that do not leave.
        let mut sure = 0;
        let mut asked = Vec::new();
        for i in 0..1 + rand(12) {
            let seeds = if d.resumes { 3 } else { 1 << 20 };
            let a = ask(rand(seeds) as u32, 1 + rand(128), 1 + rand(60));
            let (job, rx) = a.job();
            let rx = std::rc::Rc::new(RefCell::new(Some(rx)));
            let got = std::rc::Rc::new(RefCell::new(Vec::new()));
            let tx = tx.clone();
            if i == 0 {
                tx.send(job).unwrap();
            } else {
                d.at(rand(sure), move || tx.send(job).unwrap());
            }
            let leaves = i > 0 && rand(3) == 0;
            if leaves {
                // It may come after the reply's end: then the reply is whole.
                let (rx, got) = (rx.clone(), got.clone());
                d.at(rand(60), move || {
                    let mut rx = rx.take().unwrap();
                    got.replace(drain(&mut rx));
                });
            } else {
                sure += match d.resumes {
                    true => 1,
                    false => a.prompt.len().div_ceil(chunk),
                };
            }
            asked.push((a, rx, got, leaves));
        }
        drop(tx);
        let policy = Policy::new(share).unwrap();
        run_by(&d, jobs, policy, &|| d.clock.get(), &|_| None).unwrap();
        for (a, rx, got, leaves) in asked {
            let want = alone(&a, 128);
            if let Some(mut rx) = rx.take() {
                assert_eq!(drain(&mut rx), want, "round {round}: {a:?}");
                whole += 1;
            } else {
                let got = got.borrow();
                assert!(leaves && want.starts_with(&got), "round {round}: {a:?}");
                left += usize::from(got.len() < want.len());
            }
        }
        let (chunks, steps) = waits(&d.calls.take());
        assert!(chunks <= 1, "round {round}: a stall of {chunks} chunks");
        // Between two chunks of a prompt every cache prompts are read into has at most one turn.
        // One that is set aside waits for others' as well.
        if d.parks {
            continue;
        }
        let owed = (RELOAD + CHUNK + COMMIT).mul_f64(share / (1.0 - share));
        let a_turn = (owed.as_nanos().div_ceil(STEP.as_nanos()) as usize).max(1);
        let caches = if d.in_place { slots } else { stagings.len() };
        let most = a_turn * caches;
        assert!(steps <= most, "round {round}: {steps} steps, not {most}");
    }
    assert!(
        whole > 1600 && left > 200,
        "{whole} whole, {left} cut short"
    );
    assert!(parked > 10, "{parked} rounds");
}
