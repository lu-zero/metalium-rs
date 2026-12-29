//! Clients that leave, requests that are refused, card calls that fail.

use super::*;

/// The number of calls served for `gone`, whose client leaves during call `at`, with a request
/// waiting for its slot. What the other one is answered is checked.
fn leaves_at(gone: &Ask, at: usize, seen: usize) -> Vec<Call> {
    let other = ask(5, 6, 8);
    let d = Script::new(1, 8, &[256], 256);
    let (tx, jobs) = mpsc::channel();
    let (job, mut rx) = gone.job();
    tx.send(job).unwrap();
    let (job, mut other_rx) = other.job();
    tx.send(job).unwrap();
    drop(tx);
    let got = std::rc::Rc::new(RefCell::new(Vec::new()));
    let kept = got.clone();
    d.at(at, move || kept.replace(drain(&mut rx)).clear());
    d.serve(jobs, Policy::default());
    assert_eq!(drain(&mut other_rx), alone(&other, 256));
    assert_eq!(got.borrow()[..], alone(gone, 256)[..seen]);
    d.calls.take()
}

#[test]
fn a_client_that_leaves_frees_its_slot_at_the_next_call() {
    let long = talker(1, 80, 50, 256);
    let starts_other = |c: &Call| matches!(c, Call::Chunk { tokens, .. } if tokens.len() == 6);
    // During its third chunk of ten, before its first token.
    let calls = leaves_at(&long, 2, 0);
    assert!(starts_other(&calls[3]), "{calls:?}");
    // During its last chunk: its first token goes nowhere and nothing is committed.
    let calls = leaves_at(&long, 9, 0);
    assert!(starts_other(&calls[10]), "{calls:?}");
    // During its commit.
    let calls = leaves_at(&long, 10, 1);
    assert!(starts_other(&calls[11]), "{calls:?}");
    // During its fifth step: four steps' tokens and the prompt's.
    let calls = leaves_at(&long, 15, 5);
    assert!(matches!(calls[15], Call::Step(_)));
    assert!(starts_other(&calls[16]), "{calls:?}");
}

/// A prompt read in one call whose client leaves: no chunk is begun after the one under way, and the same
/// prompt asked for again is read from there.
#[test]
fn a_prompt_nobody_waits_for_is_read_no_further_and_gone_on_from() {
    for in_place in [false, true] {
        let a = ask(1, 60, 5);
        let mut d = Script::new(2, 8, &[128], 128);
        (d.whole, d.in_place) = (true, in_place);
        let (tx, jobs) = mpsc::channel();
        let (job, mut left) = a.job();
        tx.send(job).unwrap();
        let (again, mut rx) = a.job();
        d.at(2, move || {
            left.close();
            tx.send(again).unwrap();
        });
        d.serve(jobs, Policy::default());
        assert_eq!(drain(&mut rx), alone(&a, 128));
        let calls = d.calls.borrow();
        let read = calls.iter().filter_map(|c| match c {
            Call::Chunk { start, .. } => Some(*start),
            _ => None,
        });
        assert!(read.eq([0, 8, 16, 24, 32, 40, 48, 56]), "{calls:?}");
    }
}

#[test]
fn a_client_that_leaves_the_queue_never_takes_a_slot() {
    let d = Script::new(1, 8, &[64], 64);
    let (tx, jobs) = mpsc::channel();
    let asks = [ask(1, 9, 9), ask(2, 9, 9), ask(4, 9, 9)];
    let mut rxs = Vec::new();
    for a in &asks {
        let (job, rx) = a.job();
        tx.send(job).unwrap();
        rxs.push(rx);
    }
    drop(tx);
    let second = rxs.remove(1);
    d.at(0, move || drop(second));
    d.serve(jobs, Policy::default());
    assert_eq!(drain(&mut rxs[0]), alone(&asks[0], 64));
    assert_eq!(drain(&mut rxs[1]), alone(&asks[2], 64));
    let of_second =
        |c: &Call| matches!(c, Call::Chunk { tokens, .. } if tokens[0] == asks[1].prompt[0] as i32);
    assert!(!d.calls.borrow().iter().any(of_second));
}

#[test]
fn what_cannot_be_served_is_refused_before_it_waits() {
    let d = Script::new(1, 8, &[16], 16);
    let good = talker(1, 4, 13, 16);
    let bad = [ask(2, 0, 5), ask(3, 17, 5), ask(4, 3, 0)];
    let mut asks = vec![good.clone()];
    asks.extend(bad);
    let (tx, jobs) = mpsc::channel();
    let mut rxs: Vec<_> = asks
        .iter()
        .map(|a| {
            let (job, rx) = a.job();
            tx.send(job).unwrap();
            rx
        })
        .collect();
    drop(tx);
    let mut refused = rxs.split_off(1);
    // Refused by the first card call, though the only slot is taken.
    d.at(0, move || {
        for (rx, why) in refused.iter_mut().zip(["empty", "17 tokens", "max_tokens"]) {
            match &drain(rx)[..] {
                [Event::Failed(e)] => assert!(e.contains(why), "{e}"),
                other => panic!("{other:?}"),
            }
        }
    });
    d.serve(jobs, Policy::default());
    // A prompt of 4 and the 13 tokens that 16 positions allow, the last not fed.
    assert_eq!(drain(&mut rxs[0]), alone(&good, 16));
    // A prompt that fills the cache gets its one token.
    let full = talker(1, 16, 1, 16);
    let d = Script::new(1, 8, &[16], 16);
    assert_eq!(
        serve(&d, std::slice::from_ref(&full), Policy::default()),
        [alone(&full, 16)]
    );
}

#[test]
fn a_failed_chunk_or_commit_fails_its_own_request_only() {
    // Where the second's last chunk and its commit fall, from a run where nothing fails.
    let asks = [talker(1, 4, 40, 128), ask(2, 10, 9), ask(4, 12, 9)];
    let clean = Script::new(2, 8, &[128], 128);
    serve(&clean, &asks, Policy::default());
    let calls = clean.calls.take();
    let second_chunk = calls
        .iter()
        .position(|c| matches!(c, Call::Chunk { start: 8, tokens, .. } if tokens.len() == 2))
        .unwrap();
    assert!(matches!(calls[second_chunk + 1], Call::Commit { .. }));
    for (at, sent, why) in [
        (second_chunk, 0, "prefilling the prompt"),
        (second_chunk + 1, 1, "moving the prompt into its slot"),
    ] {
        let mut d = Script::new(2, 8, &[128], 128);
        d.fail = vec![at];
        let got = serve(&d, &asks, Policy::default());
        assert_eq!(got[0], alone(&asks[0], 128));
        assert_eq!(got[2], alone(&asks[2], 128));
        let (before, e) = failure(&got[1]);
        assert_eq!(before, &alone(&asks[1], 128)[..sent]);
        assert!(e.contains(why) && e.contains(&format!("call {at}")), "{e}");
    }
}

#[test]
fn a_failed_step_fails_every_live_reply_and_no_other() {
    // Two decode, the third's long prompt is being prefilled, the fourth waits.
    let asks = [
        talker(1, 4, 100, 256),
        talker(500, 5, 100, 256),
        ask(2, 60, 9),
        ask(4, 12, 9),
    ];
    let clean = Script::new(3, 8, &[256], 256);
    serve(&clean, &asks, Policy::default());
    let calls = clean.calls.take();
    let third = calls
        .iter()
        .position(|c| matches!(c, Call::Chunk { start: 24, .. }))
        .unwrap();
    assert!(matches!(&calls[third + 1], Call::Step(fed)
            if fed[0].is_some() && fed[1].is_some() && fed[2].is_none()));
    let mut d = Script::new(3, 8, &[256], 256);
    d.fail = vec![third + 1];
    let got = serve(&d, &asks, Policy::default());
    for i in [0, 1] {
        let (before, e) = failure(&got[i]);
        assert!(!before.is_empty());
        assert_eq!(before, &alone(&asks[i], 256)[..before.len()]);
        assert!(e.contains("a decode step failed"), "{e}");
    }
    for i in [2, 3] {
        assert_eq!(got[i], alone(&asks[i], 256), "request {i}");
    }
}

/// From some call on every one fails, a chunk's, a commit's or a step's. Where the cards are said to be
/// lost, that call is the last, every request is answered, those not yet taken from the queue too, and
/// the loop ends with the reason while its clients could still send. Where they are not, it goes on.
#[test]
fn a_card_that_is_lost_fails_every_request_and_ends() {
    let asks = mixed_asks();
    let calls = {
        let d = Script::new(3, 8, &[64], 64);
        serve(&d, &asks, Policy::default());
        d.calls.take()
    };
    let mut kinds = [false; 3];
    for (at, call) in calls.iter().enumerate() {
        kinds[match call {
            Call::Chunk { .. } => 0,
            Call::Commit { .. } => 1,
            _ => 2,
        }] = true;
        let mut d = Script::new(3, 8, &[64], 64);
        d.fail = (at..1000).collect();
        let (jobs, rx) = mpsc::channel();
        let mut events = Vec::new();
        for a in &asks {
            let (job, e) = a.job();
            jobs.send(job).unwrap();
            events.push(e);
        }
        // Sent during the last call: still in the queue when the loop ends.
        let (job, late) = asks[0].job();
        events.push(late);
        let sender = jobs.clone();
        d.at(at, move || sender.send(job).unwrap());
        let is_lost = |e: &GenerateError| Some(format!("gone, says {e}"));
        let ended = d.serve_until(rx, Policy::default(), &is_lost);
        let why = ended.unwrap_err();
        assert!(
            why.contains(&format!("call {at} was made to fail")),
            "{why}"
        );
        assert_eq!(d.calls.borrow().len(), at + 1, "a call after the loss");
        for e in &mut events {
            let got = drain(e);
            let last = got.last();
            assert!(
                matches!(last, Some(Event::Failed(_) | Event::End(_))),
                "{got:?}"
            );
        }
        assert!(
            jobs.send(asks[0].job().0).is_err(),
            "nobody is left to serve"
        );
    }
    assert_eq!(kinds, [true; 3], "a call of each kind failed first");

    // The control: the same failures, each its own call's.
    let mut d = Script::new(3, 8, &[64], 64);
    d.fail = (12..1000).collect();
    let got = serve(&d, &asks, Policy::default());
    assert!(d.calls.borrow().len() > 13, "it went on");
    assert!(got
        .iter()
        .all(|g| matches!(g.last(), Some(Event::Failed(_) | Event::End(_)))));
}
