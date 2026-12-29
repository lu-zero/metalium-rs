//! Who gets the card: the policy's bounds, a short prompt ahead of a long one, order of arrival.

use super::*;

#[test]
fn a_long_prompt_does_not_stall_the_others_beyond_the_policy() {
    // A reply under way when a prompt of 40 chunks arrives.
    let serve_with = |share: f64| {
        let a = talker(1, 4, 60, 1024);
        let long = ask(2, 40 * 8, 5);
        let d = Script::new(2, 8, &[1024], 1024);
        let (tx, jobs) = mpsc::channel();
        let (job, mut rx) = a.job();
        tx.send(job).unwrap();
        let (job, mut long_rx) = long.job();
        // Within the first step.
        d.at(2, move || tx.send(job).unwrap());
        d.serve(jobs, Policy::new(share).unwrap());
        assert_eq!(drain(&mut rx), alone(&a, 1024));
        assert_eq!(drain(&mut long_rx), alone(&long, 1024));
        let calls = d.calls.take();
        // While the first reply lasts.
        let end = calls
            .iter()
            .rposition(|c| matches!(c, Call::Step(live) if live[0].is_some()))
            .unwrap();
        (waits(&calls[..=end]), calls)
    };
    // Half the time: 500 ms of chunk, then 9 steps of 60 ms (540).
    assert_eq!(serve_with(0.5).0, (1, 9));
    // No share: one step.
    assert_eq!(serve_with(0.0).0, (1, 1));
    // Three quarters: 1,500 ms, 25 steps.
    assert_eq!(serve_with(0.75).0, (1, 25));

    // The control of `waits`: the same calls with the whole prompt done after the first step.
    let calls = serve_with(0.0).1;
    let first_step = calls.iter().position(|c| matches!(c, Call::Step(_)));
    let (mut stalled, rest) = (calls[..=first_step.unwrap()].to_vec(), &calls[3..]);
    let chunk = |c: &&Call| matches!(c, Call::Chunk { .. });
    let step = |c: &&Call| matches!(c, Call::Step(_));
    stalled.extend(rest.iter().filter(chunk).cloned());
    stalled.extend(rest.iter().filter(step).cloned());
    assert_eq!(waits(&stalled).0, 40);
}

#[test]
fn a_prompt_with_nobody_decoding_is_not_held_up() {
    let d = Script::new(4, 8, &[1024], 1024);
    let long = ask(2, 40 * 8, 1);
    assert_eq!(
        serve(&d, std::slice::from_ref(&long), Policy::default()),
        [alone(&long, 1024)]
    );
    // One token: 40 chunks, no commit, no step.
    assert_eq!(d.calls.borrow().len(), 40);
}

#[test]
fn a_share_of_all_the_time_is_refused() {
    for bad in [-0.1, 0.95, 1.0, f64::NAN] {
        assert!(Policy::new(bad).is_err(), "{bad}");
    }
    assert!(Policy::new(Policy::MAX_DECODE_SHARE).is_ok());
}

#[test]
fn a_second_staging_cache_lets_a_short_prompt_past_a_long_one() {
    let long = ask(1, 40 * 8, 5);
    let short = ask(2, 10, 5);
    let first_chunks = |stagings: &[usize]| {
        let d = Script::new(3, 8, stagings, 1024);
        let got = serve(&d, &[long.clone(), short.clone()], Policy::default());
        assert_eq!(got, [alone(&long, 1024), alone(&short, 1024)]);
        let calls = d.calls.take();
        let at = calls
            .iter()
            .position(|c| matches!(c, Call::Chunk { last: true, tokens, .. } if tokens.len() == 2));
        at.unwrap()
    };
    // Its two chunks take turns with the long one's; without the second cache it waits for all 40.
    assert_eq!(first_chunks(&[1024, 64]), 3);
    assert!(first_chunks(&[1024]) >= 40);
}

/// A decoder of `slots` slots with one staging cache, out of which prompts are set aside.
fn parking(slots: usize, fail: Vec<usize>) -> Script {
    let mut d = Script::new(slots, 8, &[1024], 1024);
    (d.keeps, d.parks, d.fail) = (true, true, fail);
    d
}

/// The prompt chunks among `calls`, each by the first token of its prompt, in order.
fn read(calls: &[Call], asks: &[Ask]) -> Vec<usize> {
    let of = |tokens: &[i32], start: usize| {
        let starts = |a: &Ask| {
            let its = a.prompt[start.min(a.prompt.len())..].iter();
            its.zip(tokens).filter(|(a, b)| **a as i32 == **b).count() == tokens.len()
        };
        asks.iter().position(starts).expect("a prompt's chunk")
    };
    let chunk = |c: &Call| match c {
        Call::Chunk { start, tokens, .. } => Some(of(tokens, *start)),
        _ => None,
    };
    calls.iter().filter_map(chunk).collect()
}

/// `asks` served by `d`, the first there from the start and the others from its third chunk on, the first's
/// client gone during call `leaves`.
fn joined(d: &Script, asks: &[Ask], leaves: Option<usize>) -> Vec<Vec<Event>> {
    let (tx, jobs) = mpsc::channel();
    let mut replies = Vec::new();
    for (i, a) in asks.iter().enumerate() {
        let (job, rx) = a.job();
        let tx = tx.clone();
        match i {
            0 => tx.send(job).unwrap(),
            _ => d.at(2, move || tx.send(job).unwrap()),
        }
        replies.push(Some(rx));
    }
    drop(tx);
    if let Some(call) = leaves {
        let gone = replies[0].take();
        d.at(call, move || drop(gone));
    }
    run_by(d, jobs, Policy::default(), &|| d.clock.get(), &|_| None).unwrap();
    let got = |rx: Option<UnboundedReceiver<Event>>| rx.map_or(Vec::new(), |mut rx| drain(&mut rx));
    replies.into_iter().map(got).collect()
}

#[test]
fn a_short_prompt_is_read_before_the_rest_of_a_long_one() {
    let asks = [
        ask(1, 40 * 8, 5),
        ask(2, 10, 5),
        ask(4, 70, 5),
        ask(5, 100, 5),
    ];
    let d = parking(4, Vec::new());
    for (a, got) in asks.iter().zip(joined(&d, &asks, None)) {
        assert_eq!(got, alone(a, 1024));
    }
    let order = read(&d.calls.take(), &asks);
    // 10 tokens, then 70, before the 296 left; 100 are more than a quarter of those.
    let want = [vec![0; 3], vec![1; 2], vec![2; 9], vec![0; 37], vec![3; 13]].concat();
    assert_eq!(order, want);
}

/// Short prompts without end: the long one is still read, for at most as many tokens of theirs as it has.
#[test]
fn a_long_prompt_is_not_starved_by_short_ones() {
    let long = ask(1, 64 * 8, 3);
    let mut asks = vec![long.clone()];
    asks.extend((0..200).map(|i| ask(10 + i, 16, 1)));
    let d = parking(3, Vec::new());
    assert_eq!(serve(&d, &asks, Policy::default())[0], alone(&long, 1024));
    let order = read(&d.calls.take(), &asks);
    let end = order.iter().rposition(|&i| i == 0).unwrap();
    let theirs = order[..end].iter().filter(|&&i| i != 0).count();
    assert!(
        (60..=64).contains(&theirs),
        "{theirs} chunks went ahead of 64"
    );
}

/// Whatever call fails, and whenever its client leaves, a prompt set aside is answered as if alone, or
/// told, and so are the others.
#[test]
fn a_prompt_set_aside_survives_what_happens_meanwhile() {
    let asks = [ask(1, 120, 4), ask(2, 20, 6), ask(3, 9, 12), ask(1, 100, 4)];
    let d = parking(3, Vec::new());
    joined(&d, &asks, None);
    let calls = d.calls.take();
    let aside = |c: &Call| matches!(c, Call::Commit { len: 24, .. });
    let back = |c: &Call| matches!(c, Call::Reload { at: 24, .. });
    assert!(calls.iter().any(aside) && calls.iter().any(back));
    let mut told = 0;
    // The others are there from call 2 on.
    for (i, call) in calls.iter().enumerate().skip(3) {
        for (a, got) in asks.iter().zip(joined(&parking(3, vec![i]), &asks, None)) {
            let want = alone(a, 1024);
            match got.last() {
                Some(Event::Failed(_)) => {
                    assert!(want.starts_with(&got[..got.len() - 1]));
                    told += 1;
                }
                _ => assert_eq!(got, want, "call {i} failed: {call:?}"),
            }
        }
        let d = parking(3, Vec::new());
        for (a, got) in asks.iter().zip(joined(&d, &asks, Some(i))).skip(1) {
            assert_eq!(got, alone(a, 1024), "left during call {i}");
        }
    }
    assert!(told > 0);
    // A mistake in what is brought back shows.
    let mut d = parking(3, Vec::new());
    d.bug = Some(Bug::ReloadElsewhere);
    assert_ne!(joined(&d, &asks, None)[0], alone(&asks[0], 1024));
}

#[test]
fn requests_past_the_slots_are_served_in_arrival_order() {
    // The short one is not let past the long one ahead of it, though the short cache is free.
    let asks: Vec<Ask> = [20, 9, 100, 7, 30, 6]
        .iter()
        .enumerate()
        .map(|(i, &n)| talker(100 * (i as u32 + 1), n, 12, 256))
        .collect();
    for (slots, stagings) in [(1, &[256][..]), (2, &[256]), (1, &[256, 16])] {
        let d = Script::new(slots, 8, stagings, 256);
        let got = serve(&d, &asks, Policy::default());
        for (a, got) in asks.iter().zip(got) {
            assert_eq!(got, alone(a, 256));
        }
        let started: Vec<i32> = d
            .calls
            .borrow()
            .iter()
            .filter_map(|c| match c {
                Call::Chunk {
                    start: 0, tokens, ..
                } => Some(tokens[0]),
                _ => None,
            })
            .collect();
        let want: Vec<i32> = asks.iter().map(|a| a.prompt[0] as i32).collect();
        assert_eq!(started, want, "{slots} slots, {stagings:?}");
    }
}
