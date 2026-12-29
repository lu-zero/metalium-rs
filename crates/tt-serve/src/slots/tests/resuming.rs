//! A prompt that goes on from an earlier one, a staging cache's, a slot's or one kept, reads only what is new.

use std::sync::atomic::Ordering;

use super::*;

/// A conversation's next turn, a document asked about again, a prompt sent twice, and one cut short:
/// each reads from the last whole chunk it shares with the prompt before it, and is answered as if it
/// had read all of it.
#[test]
fn a_prompt_that_goes_on_from_the_last_one_reads_only_what_is_new() {
    let first = ask(3, 21, 5);
    let with = |keep: usize, more: u32| {
        let mut a = first.clone();
        a.prompt.truncate(keep);
        a.prompt.extend((0..more).map(|i| 100 + i));
        a
    };
    let asks = [
        first.clone(),
        with(21, 9),
        with(20, 3),
        with(20, 3),
        with(16, 0),
        ask(4, 21, 5),
    ];
    let d = Script::new(1, 8, &[64], 64);
    let (tx, jobs) = mpsc::channel();
    let (mut rxs, mut cached) = (Vec::new(), Vec::new());
    for a in &asks {
        let (job, rx) = a.job();
        cached.push(job.cached.clone());
        tx.send(job).unwrap();
        rxs.push(rx);
    }
    drop(tx);
    d.serve(jobs, Policy::default());
    for (a, rx) in asks.iter().zip(&mut rxs) {
        assert_eq!(drain(rx), alone(a, 64), "{a:?}");
    }
    // Of 16 tokens all shared the last is still read, for the reply's first token.
    let want = [0, 16, 16, 16, 8, 0];
    assert_eq!(starts(&d.calls.take()), want);
    let cached = cached.iter().map(|c| c.load(Ordering::Relaxed));
    assert_eq!(cached.collect::<Vec<_>>(), want, "what each is told");
}

/// Two conversations taking turns over one cache, by a decoder that keeps earlier prompts: each reads
/// only what is new. The last one read is gone on from where it lies, and one that cannot be put back
/// is read whole.
#[test]
fn conversations_taking_turns_go_on_from_the_prompts_kept() {
    let more = |a: &Ask, n: u32| {
        let mut a = a.clone();
        a.prompt.extend((0..n).map(|i| 200 + i));
        a
    };
    let (a, b) = (ask(3, 21, 5), ask(4, 30, 5));
    let (a2, b2) = (more(&a, 9), more(&b, 4));
    let asks = [a, b, a2.clone(), more(&a2, 2), b2.clone(), more(&a2, 7)];
    for fail in [None, Some(())] {
        let mut d = Script::new(1, 8, &[64], 64);
        d.recalls = Some(RefCell::default());
        if fail.is_some() {
            // The first call of the third prompt.
            let calls = {
                let first = Script::new(1, 8, &[64], 64);
                serve(&first, &asks[..2], Policy::default());
                first.calls.take().len()
            };
            d.fail = vec![calls];
        }
        for (a, got) in asks.iter().zip(serve(&d, &asks, Policy::default())) {
            assert_eq!(got, alone(a, 64), "{a:?}");
        }
        let calls = d.calls.take();
        let third = if fail.is_some() { 0 } else { 16 };
        // The last begins with the whole of the fourth, 32 tokens.
        assert_eq!(starts(&calls), [0, 0, third, 24, 24, 32]);
        let recalls = calls.iter().filter(|c| matches!(c, Call::Recall { .. }));
        assert_eq!(
            recalls.count(),
            3,
            "none where the cache itself holds as much"
        );
    }
}

/// Talks of 20 tokens or so, a turn each in the order `turns` over two slots that keep what they hold:
/// how many replies were not [`alone`]'s, and each turn's calls. A turn goes on from its talk's reply.
fn talk(turns: &[usize], bug: Option<Bug>, fail: Vec<usize>) -> (usize, Vec<Vec<Call>>) {
    talk_by(1, turns, bug, fail)
}

/// [`talk`] with a decoder whose steps check `block` tokens a slot.
fn talk_by(
    block: usize,
    turns: &[usize],
    bug: Option<Bug>,
    fail: Vec<usize>,
) -> (usize, Vec<Vec<Call>>) {
    let mut d = Script::new(2, 8, &[256], 256);
    (d.keeps, d.bug, d.fail, d.block) = (true, bug, fail, block);
    talk_on(&d, turns)
}

/// `turns` of three conversations on `d`, each asked once the one before is answered: how many were not
/// answered as they are alone, and each turn's calls.
fn talk_on(d: &Script, turns: &[usize]) -> (usize, Vec<Vec<Call>>) {
    let now = || d.clock.get();
    let mut s = Scheduler::new(d, Policy::default(), &now, &|_| None);
    let mut talks: Vec<Ask> = (0..3)
        .map(|i| talker(1000 * i, 20 + i as usize, 9, 256))
        .collect();
    let (mut wrong, mut calls) = (0, Vec::new());
    for &t in turns {
        let a = &mut talks[t];
        let before = d.calls.borrow().len();
        let (job, mut rx) = a.job();
        s.arrive(job);
        loop {
            s.admit();
            match s.turn() {
                Turn::Prefill { staging } => s.prefill(staging),
                Turn::Step => s.step(),
                Turn::Nothing => break,
            }
        }
        let got = drain(&mut rx);
        wrong += usize::from(got != alone(a, 256));
        a.prompt.extend(got.iter().filter_map(|e| match e {
            Event::Token(id) => Some(*id),
            _ => None,
        }));
        a.prompt.extend([90 + t as u32; 3]);
        calls.push(d.calls.borrow()[before..].to_vec());
    }
    (wrong, calls)
}

/// Conversations that take turns, over a decoder that keeps its slots: each goes on from its own slot,
/// reads only what is new, and is answered as if it had read all of it. One more than there are slots
/// takes the one unused longest.
#[test]
fn conversations_taking_turns_go_on_from_their_slots() {
    let (wrong, calls) = talk(&[0, 1, 0, 1, 1, 2, 1, 0], None, Vec::new());
    assert_eq!(wrong, 0);
    let read = |calls: &[Call]| (starts(calls)[0], commits(calls)[0]);
    let read: Vec<_> = calls.iter().map(|c| read(c)).collect();
    // Talk 0 holds 28 tokens fed after its first turn, then goes on; talk 2 takes its slot.
    assert_eq!(
        read,
        [
            (0, 0),
            (0, 1),
            (24, 0),
            (24, 1),
            (40, 1),
            (0, 0),
            (48, 1),
            (0, 0)
        ]
    );
    let reloads = |calls: &[Call]| {
        let of = |c: &&Call| matches!(c, Call::Reload { .. });
        calls.iter().filter(of).count()
    };
    // The turn after its own finds the staging cache holding its prompt, but not the reply.
    let reloads: Vec<usize> = calls.iter().map(|c| reloads(c)).collect();
    assert_eq!(reloads, [0, 0, 1, 1, 1, 0, 1, 0]);

    // Drafting, whose steps leave refused tokens in the slots, live and idle: the same turns.
    let (wrong, drafted) = talk_by(4, &[0, 1, 0, 1, 1, 2, 1, 0], None, Vec::new());
    assert_eq!(wrong, 0);
    assert!(starts(&drafted[2])[0] >= 24 && starts(&drafted[4])[0] >= 40);

    // The controls: a slot not kept, and another copied back.
    for bug in [Bug::DummyInAKeptSlot, Bug::ReloadElsewhere] {
        for block in [1, 4] {
            let (wrong, _) = talk_by(block, &[0, 1, 0, 1], Some(bug), Vec::new());
            assert!(wrong > 0, "{bug:?} was not seen, {block} tokens a step");
        }
    }
}

/// The same where prompts are read into their slots: nothing is copied, each goes on from the last chunk
/// boundary of its last prompt, and a conversation nobody holds takes the slot unused longest.
#[test]
fn conversations_go_on_in_place() {
    for block in [1, 4] {
        let mut d = Script::new(2, 8, &[], 256);
        (d.in_place, d.block) = (true, block);
        let (wrong, calls) = talk_on(&d, &[0, 1, 0, 1, 1, 2, 1, 0]);
        assert_eq!(wrong, 0);
        let first = |calls: &Vec<Call>| match calls[0] {
            Call::Chunk { staging, start, .. } => (start, staging),
            ref c => panic!("{c:?}"),
        };
        let read: Vec<_> = calls.iter().map(first).collect();
        let want = [
            (0, 0),
            (0, 1),
            (16, 0),
            (16, 1),
            (32, 1),
            (0, 0),
            (40, 1),
            (0, 0),
        ];
        assert_eq!(read, want);
    }
    // The control: a step that wrote to an idle slot, which holds a conversation.
    let mut d = Script::new(2, 8, &[], 256);
    (d.in_place, d.bug) = (true, Some(Bug::DummyInAKeptSlot));
    assert!(talk_on(&d, &[0, 1, 0, 1]).0 > 0, "not seen");
}

/// The slots of `calls`' commits, in order.
fn commits(calls: &[Call]) -> Vec<usize> {
    let slot = |c: &Call| match c {
        Call::Commit { slot, .. } => Some(*slot),
        _ => None,
    };
    calls.iter().filter_map(slot).collect()
}

/// A slot that cannot be copied back is not gone on from: the prompt is read whole.
#[test]
fn a_failed_reload_reads_the_whole_prompt() {
    let (_, calls) = talk(&[0, 1, 0], None, Vec::new());
    assert!(matches!(calls[2][0], Call::Reload { .. }));
    let reload = calls[..2].iter().flatten().count();
    let (wrong, calls) = talk(&[0, 1, 0], None, vec![reload]);
    assert!(matches!(calls[2][0], Call::Reload { .. }));
    assert_eq!((wrong, starts(&calls[2])[0]), (0, 0));
}

/// What a failed chunk left is not gone on from, and what the chunks before a leaver's end left is.
#[test]
fn a_staging_cache_is_gone_on_from_only_as_far_as_it_is_known() {
    let a = ask(3, 40, 5);
    let mut d = Script::new(1, 8, &[64], 64);
    d.fail = vec![2];
    let got = serve(&d, &[a.clone(), a.clone()], Policy::default());
    assert!(failure(&got[0]).1.contains("call 2"));
    assert_eq!(got[1], alone(&a, 64));
    assert_eq!(starts(&d.calls.take())[0], 0);
    let calls = {
        let d = Script::new(1, 8, &[64], 64);
        let (tx, jobs) = mpsc::channel();
        let ((one, gone), (two, mut rx)) = (a.job(), a.job());
        tx.send(one).unwrap();
        tx.send(two).unwrap();
        drop(tx);
        // The first leaves while its third chunk runs.
        d.at(2, move || drop(gone));
        d.serve(jobs, Policy::default());
        assert_eq!(drain(&mut rx), alone(&a, 64));
        d.calls.take()
    };
    let read: Vec<usize> = calls
        .iter()
        .filter_map(|c| match c {
            Call::Chunk { start, .. } => Some(*start),
            _ => None,
        })
        .collect();
    assert_eq!(read, [0, 8, 16, 24, 32]);
}
