//! A settled or transit record does what its walk does.

use super::*;

/// A segmented trace: its first programs, each clear of the others, then copies over them and
/// each other, at addresses of their own.
type Traced = (Vec<(u64, Arc<[u32]>, u64)>, Vec<(u64, Arc<[u32]>, u64)>);

fn random_trace(r: &mut impl FnMut(u64) -> u64, base: u64, bytes: u64, tag: u32) -> Traced {
    let made = |tag: u32, at: u64, len: u64| {
        let words: Arc<[u32]> = prog(tag, len as usize / 4).into();
        let h = hash(&words);
        (base + at, words, h)
    };
    let (mut first, mut at, mut n) = (Vec::new(), 0, tag);
    loop {
        at += 16 * r(4);
        let len = 16 * (1 + r(8));
        if at + len > bytes {
            break;
        }
        n += 1;
        first.push(made(n, at, len));
        at += len;
    }
    let mut copies: Vec<(u64, Arc<[u32]>, u64)> = Vec::new();
    for _ in 0..3 + r(20) {
        // Some copied twice: the stream copies back what it copied over.
        if !copies.is_empty() && r(3) == 0 {
            copies.push(copies[r(copies.len() as u64) as usize].clone());
            continue;
        }
        let len = 16 * (1 + r(8));
        n += 1;
        copies.push(made(n, 16 * r((bytes - len) / 16 + 1), len));
    }
    (first, copies)
}

fn walk(c: &mut ProgramCache, t: &Traced) {
    for (at, words, h) in t.0.iter().chain(&t.1) {
        c.restore_queued(words, *h, *at).unwrap();
    }
}

/// The kept record of a trace's replay against its walk, over random traces, replays in a row
/// and everything else a cache is asked between them.
#[test]
fn a_settled_replay_records_what_its_walk_does() {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut r = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) % n
    };
    let (mut kept, mut again, mut by_contents) = (0, 0, 0);
    for round in 0..300u32 {
        let bytes = 16 * (32 + r(64));
        let mut c = ProgramCache::new(region(bytes));
        let traces =
            [1, 2].map(|k| random_trace(&mut r, c.region().base, bytes, round % 7 * 64 + k * 1000));
        let mut settled: [Option<Settled>; 2] = [None, None];
        let mut walked: [Option<u64>; 2] = [None, None];
        for step in 0..40 {
            let k = (r(8) == 0) as usize;
            if settled[k].as_ref().is_some_and(|s| c.is_settled(s)) {
                let s = settled[k].as_mut().unwrap();
                c.note_settled(s);
                by_contents += u32::from(c.edits() != s.edits);
                let s = &*s;
                let mut by_walk = c.clone();
                walk(&mut by_walk, &traces[k]);
                c.replay_settled(s);
                assert_eq!(by_walk.differs(&c), None, "round {round}, step {step}");
                assert!(s.host_bytes() <= bytes * 4, "bounded by the region");
                kept += 1;
            } else {
                let before = (walked[k] == Some(c.edits())).then(|| c.before());
                again += before.is_some() as u32;
                walk(&mut c, &traces[k]);
                walked[k] = Some(c.edits());
                settled[k] = before.and_then(|b| c.settle(&b));
            }
            // In flight, nothing may be settled: the next replay's fences add to these.
            assert!(settled.iter().flatten().all(|s| !c.is_settled(s)));
            if r(12) != 0 {
                c.unpin_all();
            }
            let (edits, programs, op) = (c.edits(), c.resident.len(), r(14));
            match op {
                0 => drop(c.place(&prog(50_000 + r(40) as u32, 4 * (1 + r(8) as usize)))),
                1 => c.clear(),
                2 => c.clear_unheld(),
                3 => {
                    c.unpin_all();
                    c.clear_unprotected();
                }
                4 => {
                    let at = c.resident.first().map_or(0, |p| p.at);
                    c.hold(at);
                    c.release(at);
                }
                5 => {
                    let at = c.resident.first().map_or(0, |p| p.at);
                    c.protect(at);
                    assert!(settled.iter().flatten().all(|s| !c.is_settled(s)));
                    c.unprotect_all();
                }
                _ => continue,
            }
            // Clearing what nothing holds may find nothing: the cache is untouched then.
            assert_eq!(
                edits != c.edits(),
                !(2..=3).contains(&op) || programs != c.resident.len()
            );
            // A cache that was touched is walked again, unless its contents are back as a record
            // holds at (kept then, and checked against the walk above).
            assert!(
                edits == c.edits()
                    || settled
                        .iter()
                        .flatten()
                        .all(|s| !c.is_settled(s) || s.holds_at == Some(c.fingerprint())),
                "a cache that was touched is walked again"
            );
        }
    }
    assert!(kept > 1000 && again > 300, "{kept} kept, {again} recorded");
    eprintln!("{by_contents} of {kept} kept by their contents");
}

/// A cache's fingerprint is its contents, not how it got there: two caches that hold the same
/// programs at the same addresses, with the same holds and the same ages, by different calls
/// and in a different order, are equal; any one thing placement reads, changed, is not.
#[test]
fn a_fingerprint_is_the_contents_not_the_path() {
    let base = region(0x200).base;
    let p = |tag| -> (Arc<[u32]>, u64) {
        let w: Arc<[u32]> = prog(tag, 16).into();
        let h = hash(&w);
        (w, h)
    };
    let ((a, ha), (b, hb), (x, hx)) = (p(1), p(2), p(3));
    // `a` then `b`.
    let mut one = ProgramCache::new(region(0x200));
    one.restore(&a, ha, base, true).unwrap();
    one.restore(&b, hb, base + 0x40, true).unwrap();
    one.unpin_all();
    // `b`, `x` (later evicted by a clear of what nothing holds), `a`, a hold taken and given
    // back, then `b` used again: `a` and `b` are as old as in `one`, listed the other way.
    let mut two = ProgramCache::new(region(0x200));
    two.restore(&b, hb, base + 0x40, true).unwrap();
    two.unpin_all();
    two.restore(&x, hx, base + 0x80, true).unwrap();
    two.unpin_all();
    assert!(two.hold(base + 0x40));
    // A restore holds what it puts back: `x` given up twice, it is evicted.
    assert!(two.hold(base + 0x80));
    two.release(base + 0x80);
    two.release(base + 0x80);
    two.clear_unheld();
    two.release(base + 0x40);
    two.restore(&a, ha, base, true).unwrap();
    two.restore(&b, hb, base + 0x40, true).unwrap();
    two.unpin_all();
    assert_ne!(one.edits(), two.edits(), "different paths");
    let contents = |c: &ProgramCache| {
        let mut v: Vec<_> = c
            .resident
            .iter()
            .map(|r| (r.at, r.hash, r.held, c.clock - r.last_use))
            .collect();
        v.sort_unstable();
        (v, c.free.clone(), c.fenced.clone())
    };
    assert_eq!(contents(&one), contents(&two), "the same contents and ages");
    assert_ne!(
        one.resident.iter().map(|r| r.at).collect::<Vec<_>>(),
        two.resident.iter().map(|r| r.at).collect::<Vec<_>>(),
        "listed in another order"
    );
    assert_eq!(one.fingerprint(), two.fingerprint());
    // The control: each thing placement reads, changed alone.
    type Change = fn(&mut ProgramCache);
    let changes: [(&str, Change); 16] = [
        ("region", |c| c.region.end += 16),
        ("free", |c| {
            c.free.insert(c.region.end, 16);
        }),
        ("fenced", |c| c.fenced.push((c.region.base, 16))),
        ("clears", |c| c.clears += 1),
        ("idle", |c| c.idle = !c.idle),
        ("any_protected", |c| c.any_protected = !c.any_protected),
        ("reserving", |c| c.reserving = !c.reserving),
        ("any_reserved", |c| c.any_reserved = !c.any_reserved),
        ("at", |c| c.resident[0].at += 16),
        ("hash", |c| c.resident[0].hash ^= 1),
        ("length", |c| c.resident[0].words = prog(9, 8).into()),
        ("held", |c| c.resident[0].held += 1),
        ("pinned", |c| c.resident[0].pinned = !c.resident[0].pinned),
        ("protected", |c| {
            c.resident[0].protected = !c.resident[0].protected
        }),
        ("reserved", |c| {
            c.resident[0].reserved = !c.resident[0].reserved
        }),
        ("order of last uses", |c| {
            let (x, y) = (c.resident[0].last_use, c.resident[1].last_use);
            c.resident[0].last_use = y;
            c.resident[1].last_use = x;
        }),
    ];
    for (what, change) in changes {
        let mut c = one.clone();
        change(&mut c);
        assert_ne!(c.fingerprint(), one.fingerprint(), "{what}");
    }
    // And what it leaves out on purpose: the clock and last uses moved alike, a program
    // aging while it keeps its rank, the statistics.
    let mut c = one.clone();
    c.clock += 5;
    for r in &mut c.resident {
        r.last_use += 5;
    }
    let oldest = c.resident.iter_mut().min_by_key(|r| r.last_use).unwrap();
    oldest.last_use -= 1;
    c.stats.hits += 3;
    c.changes += 1;
    assert_eq!(c.fingerprint(), one.fingerprint());
}

/// A trace's record holds where another trace's walk and its own first walk after it leave the
/// cache as the record found it: the replay is kept, and is what the walk does. Control: with
/// the other trace's program still resident, it is walked.
#[test]
fn a_record_holds_where_the_contents_come_back() {
    let mut c = ProgramCache::new(region(0x100));
    let base = c.region().base;
    let p = |tag, at, words| {
        let w: Arc<[u32]> = prog(tag, words).into();
        (base + at, w.clone(), hash(&w))
    };
    let t: Traced = (vec![p(1, 0, 16), p(2, 0x40, 16)], Vec::new());
    // The other trace lies over `t`'s second program.
    let u: Traced = (vec![p(3, 0x40, 16)], Vec::new());
    walk(&mut c, &t);
    c.unpin_all();
    let before = c.before();
    walk(&mut c, &t);
    let mut s = c.settle(&before).expect("the same programs again");
    c.unpin_all();
    assert!(c.is_settled(&s));
    c.note_settled(&mut s);
    c.replay_settled(&s);
    c.unpin_all();
    // The other trace, then `t` walked once: its programs are back where they were.
    walk(&mut c, &u);
    c.unpin_all();
    assert!(!c.is_settled(&s), "the other trace's program is resident");
    walk(&mut c, &t);
    c.unpin_all();
    assert_ne!(c.edits(), s.edits);
    assert!(c.is_settled(&s), "kept by its contents");
    let mut by_walk = c.clone();
    walk(&mut by_walk, &t);
    let mut kept = c.clone();
    kept.replay_settled(&s);
    assert_eq!(by_walk.differs(&kept), None);
    // A record never noted at its own edits holds only there.
    let mut fresh = s.clone();
    fresh.holds_at = None;
    assert!(!c.is_settled(&fresh));
}

/// A walk's uploads, by index into its trace's programs (the copies a session would queue).
fn walk_uploads(c: &mut ProgramCache, t: &Traced) -> Vec<usize> {
    (t.0.iter().chain(&t.1).enumerate())
        .filter(|(_, (at, words, h))| {
            matches!(c.restore_queued(words, *h, *at), Ok(Placed::Upload(_)))
        })
        .map(|(i, _)| i)
        .collect()
}

/// Three traces taking turns in one cache, each walk from a cache it has not left recorded as
/// a transition, and each later walk from a cache of a recorded fingerprint taken from it
/// instead: the cache and the copies are the walk's, whatever other calls came between.
/// Control: the same with the last use forgotten is told from the walk.
#[test]
fn a_transition_does_what_its_walk_does() {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut r = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) % n
    };
    let (mut moved, mut recorded, mut caught) = (0, 0, 0);
    for round in 0..200u32 {
        let bytes = 16 * (32 + r(64));
        let mut c = ProgramCache::new(region(bytes));
        let traces = [1, 2, 3]
            .map(|k| random_trace(&mut r, c.region().base, bytes, round % 7 * 64 + k * 1000));
        let mut kept: [Vec<(Transition, Vec<usize>)>; 3] = Default::default();
        for step in 0..60 {
            // Mostly in a fixed turn, as a server alternates prefill and decode.
            let k = match r(6) {
                0 => r(3) as usize,
                _ => step % 3,
            };
            match c.transition_from(kept[k].iter().map(|(t, _)| t), 0) {
                Some(i) => {
                    let mut by_walk = c.clone();
                    let uploads = walk_uploads(&mut by_walk, &traces[k]);
                    let (t, recorded_uploads) = &kept[k][i];
                    assert_eq!(&uploads, recorded_uploads, "round {round}, step {step}");
                    let mut wrong = c.clone();
                    let mut w = t.clone();
                    w.probe_wrong();
                    wrong.transit(&w, 0);
                    caught += u32::from(by_walk.differs(&wrong).is_some());
                    c.transit(t, 0);
                    assert_eq!(by_walk.differs(&c), None, "round {round}, step {step}");
                    assert_eq!(by_walk.fingerprint(), c.fingerprint());
                    moved += 1;
                }
                None => {
                    let start = c.start(0);
                    let uploads = walk_uploads(&mut c, &traces[k]);
                    let t = c.transition(&start).expect("not logging");
                    if kept[k].len() == 4 {
                        kept[k].remove(0);
                    }
                    kept[k].push((t, uploads));
                    recorded += 1;
                }
            }
            if r(10) != 0 {
                c.unpin_all();
            }
            match r(16) {
                0 => drop(c.place(&prog(50_000 + r(40) as u32, 4 * (1 + r(8) as usize)))),
                1 => c.clear_unheld(),
                2 => {
                    let at = c.resident.first().map_or(0, |p| p.at);
                    c.hold(at);
                }
                _ => {}
            }
        }
    }
    assert!(
        moved > 2000 && recorded > 500,
        "{moved} moved, {recorded} recorded"
    );
    // Every wrong record whose last use mattered is told; one that used nothing is not wrong.
    assert!(
        caught * 10 > moved * 9,
        "{caught} of {moved} wrong transitions told"
    );
}

/// A start's key reads what else the walk reads: the same cache with another leave to evict is
/// another start.
#[test]
fn a_transition_is_keyed_by_what_else_its_walk_reads() {
    let mut c = ProgramCache::new(region(0x100));
    let at = c.region().base;
    let w: Arc<[u32]> = prog(1, 16).into();
    let start = c.start(2);
    c.restore(&w, hash(&w), at, true).unwrap();
    let t = c.transition(&start).unwrap();
    let fresh = ProgramCache::new(region(0x100));
    assert_eq!(fresh.transition_from([&t], 2), Some(0));
    assert_eq!(fresh.transition_from([&t], 1), None);
    assert_eq!(c.transition_from([&t], 2), None, "another cache");
}

/// The check's control: a record with one use forgotten and no fences is told from the walk.
#[test]
fn a_wrong_settled_record_differs_from_the_walk() {
    let mut c = ProgramCache::new(region(0x100));
    let base = c.region().base;
    let p = |tag, at, words| {
        let w: Arc<[u32]> = prog(tag, words).into();
        (base + at, w.clone(), hash(&w))
    };
    // The second program lies over half of the first: the other half is fenced.
    let t: Traced = (vec![p(1, 0, 32)], vec![p(2, 0x40, 16)]);
    walk(&mut c, &t);
    c.unpin_all();
    let before = c.before();
    walk(&mut c, &t);
    let mut s = c.settle(&before).expect("the same programs again");
    c.unpin_all();
    let mut by_walk = c.clone();
    walk(&mut by_walk, &t);
    let mut right = c.clone();
    right.replay_settled(&s);
    assert_eq!(by_walk.differs(&right), None);
    s.probe_wrong();
    c.replay_settled(&s);
    assert_eq!(by_walk.differs(&c), Some("the resident programs"));
}
