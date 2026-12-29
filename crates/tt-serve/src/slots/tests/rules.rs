//! Replies held to rules.

use super::*;
use crate::grammar::Rules;

/// Rules of threes: a token below 20, one below 40 and one above; the end only between two threes.
fn threes() -> Rules {
    let env = llguidance::toktrie::ApproximateTokEnv::single_byte_env();
    let of = "start: (<[0-19]> <[20-39]> <[40-59]>)*";
    Rules::of(of, &env, vec![STOP])
}

/// A turn after a reply whose drafts were refused goes on from all of it but its last chunk: what was drafted
/// after a refused token is not taken for a part of what the slot holds.
#[test]
fn a_slot_holds_a_reply_held_to_rules_and_nothing_else() {
    let mut d = Script::new(2, 8, &[256], 256);
    (d.block, d.keeps) = (4, true);
    let first = ask(3, 20, 40);
    let (tx, jobs) = mpsc::channel();
    let (mut job, mut rx) = first.job();
    // It has no end id, so the reply is as long as was asked.
    (job.rules, job.stops) = (Some(threes()), Vec::new());
    tx.send(job).unwrap();
    // Another request keeps the engine at work until the conversation goes on, the reply being whole.
    let (mut other, _other) = ask(6, 8, 200).job();
    other.stops.clear();
    tx.send(other).unwrap();
    let (tx, asked) = (Cell::new(Some(tx)), first.prompt.clone());
    // Its client stays for it.
    let (mut prompt, mut waits) = (asked, Vec::new());
    let goes_on = std::rc::Rc::new(RefCell::new(move || {
        for e in drain(&mut rx) {
            match e {
                Event::Token(t) => prompt.push(t),
                _ => {
                    assert_eq!(prompt.len(), 60);
                    prompt.extend([1, 2, 3]);
                    let next = Ask {
                        prompt: prompt.clone(),
                        ..ask(9, 1, 5)
                    };
                    let (job, its) = next.job();
                    tx.take().unwrap().send(job).unwrap();
                    waits.push(its);
                }
            }
        }
    }));
    for call in 0..200 {
        let goes_on = goes_on.clone();
        d.at(call, move || goes_on.borrow_mut()());
    }
    d.serve_until(jobs, Policy::default(), &|_| None).unwrap();
    assert!(d.again.get() > 10);
    let calls = d.calls.borrow();
    let back = calls.iter().find_map(|c| match c {
        Call::Reload { at, .. } => Some(*at),
        _ => None,
    });
    // The last token said was not fed: 59 are held.
    assert_eq!(back, Some(56));
}

/// Replies held to rules: threes of a token below 20, one below 40 and one above, a reply ending only
/// between two threes. Each is what its request gets alone by those rules written out here: where one of
/// several drafted tokens is refused, what was drafted after it is not in the reply, nor in the cache.
#[test]
fn a_reply_held_to_rules_goes_on_only_as_they_allow() {
    let allowed = |i: usize, t: usize| t / 20 == i % 3 && (t != STOP as usize || i % 3 == 0);
    let by_hand = |a: &Ask, max_len: usize| {
        let mut rows: Vec<i32> = a.prompt.iter().map(|&t| t as i32).collect();
        let mut draws = Draws::new(match a.sampler {
            Sampler::Sample { seed, .. } => seed,
            Sampler::Greedy => 0,
        });
        let mut events = Vec::new();
        while events.len() < a.max_tokens && rows.len() <= max_len {
            let i = events.len();
            let mut pick = Pick {
                sampler: &a.sampler,
                draws: &mut draws,
            };
            let mut t = next_token(&rows, &mut pick);
            if !allowed(i, t as usize) {
                t = among(&rows, &|t| allowed(i, t), &mut pick);
            }
            if t as u32 == STOP {
                events.push(Event::End(Finish::Stop));
                return events;
            }
            events.push(Event::Token(t as u32));
            rows.push(t);
        }
        events.push(Event::End(Finish::Length));
        events
    };
    for slots in 1..=3 {
        for block in [1, 4] {
            for (in_place, pipeline, keeps) in [
                (false, false, false),
                (false, false, true),
                (true, false, false),
                (true, true, false),
            ] {
                // A draft that is dropped has drawn: only greedy replies are the same with drafts as without.
                let asks = mixed_asks()
                    .into_iter()
                    .chain((1..=9).map(|i| ask(3 * i, 9, 40)));
                let asks: Vec<Ask> = asks
                    .filter(|a| block == 1 || matches!(a.sampler, Sampler::Greedy))
                    .collect();
                let mut d = Script::new(slots, 8, &[128], 128);
                (d.block, d.in_place, d.keeps) = (block, in_place, keeps);
                d.under_way = pipeline.then(|| RefCell::new(None));
                let (tx, jobs) = mpsc::channel();
                let mut replies = Vec::new();
                // Twice, half of them held to nothing: the others beside them, and those that go on from
                // what a slot holds, get what they get alone.
                for (i, a) in asks.iter().chain(&asks).enumerate() {
                    let (mut job, rx) = a.job();
                    let held = i % 2 == 0;
                    job.rules = held.then(threes);
                    tx.send(job).unwrap();
                    replies.push((a, held, rx));
                }
                drop(tx);
                d.serve(jobs, Policy::default());
                let of = format!(
                    "{slots} slots, {block} tokens, in place {in_place}, {pipeline}, {keeps}"
                );
                for (a, held, mut rx) in replies {
                    let want = match held {
                        true => by_hand(a, d.max_len()),
                        false => alone(a, d.max_len()),
                    };
                    assert_eq!(drain(&mut rx), want, "{of}: held {held}, {a:?}");
                }
                assert!(d.again.get() > 50, "{of}: {}", d.again.get());
            }
        }
    }
}
