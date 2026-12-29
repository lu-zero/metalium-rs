//! Placement, eviction, holds and restores.

mod transitions;

use super::*;

fn region(bytes: u64) -> Region {
    Region {
        name: "test",
        base: 0x14_1000,
        end: 0x14_1000 + bytes,
    }
}

fn prog(tag: u32, words: usize) -> Vec<u32> {
    (0..words as u32).map(|i| tag << 16 | i).collect()
}

#[test]
fn a_second_placement_is_a_hit_at_the_same_address() {
    let mut c = ProgramCache::new(region(0x1000));
    let p = prog(1, 10);
    let Placed::Upload(at) = c.place(&p).unwrap() else {
        panic!()
    };
    c.unpin_all();
    assert_eq!(c.place(&p).unwrap(), Placed::Hit(at));
    // Different words are a different program, even of the same length.
    assert!(matches!(c.place(&prog(2, 10)).unwrap(), Placed::Upload(b) if b != at));
    let s = c.stats();
    assert_eq!((s.hits, s.misses, s.bytes_uploaded), (1, 2, 80));
}

#[test]
fn the_least_recently_used_is_evicted_and_its_bytes_reused() {
    // Room for two 256-byte programs.
    let mut c = ProgramCache::new(region(0x200));
    let (a, b, d) = (prog(1, 64), prog(2, 64), prog(3, 64));
    let Placed::Upload(at_a) = c.place(&a).unwrap() else {
        panic!()
    };
    c.place(&b).unwrap();
    c.unpin_all();
    c.place(&b).unwrap(); // b is now the more recent
    c.unpin_all();
    assert_eq!(c.place(&d).unwrap(), Placed::Upload(at_a), "a was evicted");
    assert_eq!(c.stats().evictions, 1);
    c.unpin_all();
    assert!(
        matches!(c.place(&a).unwrap(), Placed::Upload(_)),
        "a is gone"
    );
}

#[test]
fn a_pinned_program_is_never_evicted() {
    let mut c = ProgramCache::new(region(0x200));
    c.place(&prog(1, 64)).unwrap();
    c.place(&prog(2, 64)).unwrap();
    // Both pinned: a third does not fit, and nothing may make room.
    assert_eq!(c.place(&prog(3, 64)), Err(CacheError::Full { bytes: 256 }));
    c.unpin_all();
    assert!(c.place(&prog(3, 64)).is_ok());
}

#[test]
fn a_program_over_half_the_region_bypasses_the_cache() {
    let mut c = ProgramCache::new(region(0x400));
    assert!(c.admits(128));
    assert!(!c.admits(129));
    assert_eq!(c.place(&prog(1, 129)).unwrap(), Placed::Bypass);
    assert_eq!(c.stats().bypassed, 1);
    assert_eq!(c.resident_bytes(), 0);
}

#[test]
fn freed_space_coalesces_and_clear_forgets_everything() {
    // Three 256-byte programs leave 256 bytes free, at the far end.
    let mut c = ProgramCache::new(region(0x400));
    for t in 0..3 {
        c.place(&prog(t, 64)).unwrap();
    }
    c.unpin_all();
    // A 512-byte program needs the two oldest evicted and merged.
    assert!(matches!(c.place(&prog(9, 128)).unwrap(), Placed::Upload(_)));
    assert_eq!(c.stats().evictions, 2);
    c.clear();
    assert_eq!(c.resident_bytes(), 0);
    assert!(matches!(c.place(&prog(9, 128)).unwrap(), Placed::Upload(_)));
}

/// Random placements: nothing resident overlaps, everything is inside the
/// region and aligned, and a pinned program keeps its address.
#[test]
fn random_placements_never_overlap() {
    let mut c = ProgramCache::new(region(0x4000));
    let mut seed = 0x9e37_u64;
    let mut next = |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let mut seen: Vec<(u64, Vec<u32>)> = Vec::new();
    for step in 0..3000 {
        let p = prog(next(40) as u32, 1 + next(600) as usize);
        match c.place(&p) {
            Ok(Placed::Hit(at)) | Ok(Placed::Upload(at)) => {
                assert!(at % ALIGN == 0 && c.region.contains(at, p.len() as u64 * 4));
                seen.push((at, p));
            }
            Ok(Placed::Bypass) | Err(CacheError::Full { .. }) => {}
        }
        // Now and then a program put back where it once was, as a replay does.
        if next(3) == 0 && !seen.is_empty() {
            let (at, w) = &seen[next(seen.len() as u64) as usize];
            let _ = c.restore(&Arc::from(&w[..]), hash(w), *at, next(2) == 0);
        }
        // The hash index names every resident once, at its index.
        let mut rebuilt: HashMap<u64, Vec<usize>> = HashMap::new();
        for (i, r) in c.resident.iter().enumerate() {
            rebuilt.entry(r.hash).or_default().push(i);
        }
        let mut index = c.by_hash.clone();
        for v in index.values_mut().chain(rebuilt.values_mut()) {
            v.sort_unstable();
        }
        assert_eq!(index, rebuilt, "step {step}: the hash index");
        let mut spans: Vec<(u64, u64)> = c
            .resident
            .iter()
            .map(|r| (r.at, r.at + r.words.len() as u64 * 4))
            .collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0, "step {step}: {w:?} overlap");
        }
        if next(4) == 0 {
            c.unpin_all();
        }
    }
    assert!(c.stats().hits > 0 && c.stats().evictions > 0);
}

#[test]
fn programs_taken_out_come_back_where_and_as_they_were() {
    let mut c = ProgramCache::new(region(4096));
    for tag in 0..6 {
        let words: Arc<[u32]> = prog(tag, 40 + 8 * tag as usize).into();
        let at = match c.place_hashed(&words, hash(&words)).unwrap() {
            Placed::Upload(at) => at,
            other => panic!("{other:?}"),
        };
        for _ in 0..tag % 3 {
            c.hold(at);
        }
        if tag % 2 == 1 {
            c.protect(at);
        }
    }
    c.unpin_all();
    let before = c.programs();
    let (room, generation) = (c.room(), c.generation());
    let edits = c.edits();
    c.take_out();
    assert_eq!(c.resident_bytes(), 0);
    // Another program in their place, then evicted.
    assert!(matches!(c.place(&prog(99, 200)), Ok(Placed::Upload(_))));
    c.unpin_all();
    c.take_out();
    for p in &before {
        assert_eq!(c.put_back(p), Ok(Placed::Upload(p.at)));
    }
    c.unpin_all();
    assert_eq!(c.programs(), before);
    assert_eq!((c.room(), c.generation()), (room, generation));
    // A replay's kept record names the cache as it was before.
    assert_ne!(c.edits(), edits);
    // Evicted in the order they would have been.
    let kept: Vec<u64> = before
        .iter()
        .filter(|p| p.protected)
        .map(|p| p.at)
        .collect();
    c.clear_unprotected();
    assert_eq!(c.programs().iter().map(|p| p.at).collect::<Vec<_>>(), kept);
}

#[test]
fn clearing_for_room_keeps_held_programs() {
    let mut c = ProgramCache::new(tt_isa::l1::PROGRAM_CACHE);
    let Ok(Placed::Upload(a)) = c.place(&[1, 2, 3]) else {
        panic!("a first program is uploaded")
    };
    let Ok(Placed::Upload(b)) = c.place(&[4, 5, 6]) else {
        panic!("a second program is uploaded")
    };
    assert!(c.hold(a));
    c.unpin_all();
    c.clear_unheld();
    assert!(matches!(c.place(&[1, 2, 3]), Ok(Placed::Hit(at)) if at == a));
    assert!(!c.hold(b), "the unheld program was evicted");
}

/// A capture whose programs went in between another trace's is refused a program its bytes
/// would fit once the other's are evicted: its own are scattered. Taken again after
/// [`ProgramCache::clear_unprotected`], its programs pack from the base and the program fits;
/// the other trace's still restore where they name, evicting the new one's.
#[test]
fn a_capture_scattered_between_held_programs_fits_once_taken_again_in_a_cleared_cache() {
    let mut c = ProgramCache::new(region(0x1000));
    let held: Vec<Arc<[u32]>> = (0..8).map(|t| prog(t, 64).into()).collect();
    let capture: Vec<Arc<[u32]>> = (8..16).map(|t| prog(t, 64).into()).collect();
    let wide: Arc<[u32]> = prog(99, 256).into();
    let take = |c: &mut ProgramCache, programs: &[Arc<[u32]>]| -> Vec<u64> {
        programs
            .iter()
            .map(|p| match c.place_hashed(p, hash(p)) {
                Ok(Placed::Upload(at)) => at,
                other => panic!("{other:?}"),
            })
            .collect()
    };
    // The other trace's programs and the capture's, alternating over the region.
    let mut held_at = Vec::new();
    for (h, p) in held.iter().zip(&capture) {
        held_at.extend(take(&mut c, std::slice::from_ref(h)));
        let at = take(&mut c, std::slice::from_ref(p))[0];
        c.protect(at);
    }
    for &at in &held_at {
        assert!(c.hold(at));
    }
    c.unpin_all();
    assert!(matches!(
        c.place_hashed_evicting(&wide, hash(&wide), true),
        Err(CacheError::Full { .. })
    ));
    let room = c.room();
    assert_eq!((room.protected, room.largest), (2048, 256));
    assert!(room.region - room.protected >= wide.len() as u64 * 4);
    // The refused capture ends; taken again in a cleared cache.
    c.unprotect_all();
    c.unpin_all();
    c.clear_unprotected();
    assert_eq!(c.resident_bytes(), 0, "held programs are evicted too");
    let again = take(&mut c, &capture);
    assert_eq!(
        again,
        (0..8).map(|i| 0x14_1000 + i * 256).collect::<Vec<_>>()
    );
    for &at in &again {
        c.protect(at);
    }
    assert!(matches!(
        c.place_hashed_evicting(&wide, hash(&wide), true),
        Ok(Placed::Upload(_))
    ));
    // The other trace's replay puts its first program back where it names it.
    c.unprotect_all();
    c.unpin_all();
    assert_eq!(
        c.restore(&held[0], hash(&held[0]), held_at[0], true),
        Ok(Placed::Upload(held_at[0]))
    );
}

#[test]
fn a_release_after_a_clear_leaves_the_new_hold_alone() {
    let mut c = ProgramCache::new(tt_isa::l1::PROGRAM_CACHE);
    let Ok(Placed::Upload(old)) = c.place(&[1, 2, 3]) else {
        panic!("a first program is uploaded")
    };
    assert!(c.hold(old));
    let before = c.generation();
    c.clear();
    assert_ne!(c.generation(), before);
    // A later trace's program lands where the first one was.
    let Ok(Placed::Upload(new)) = c.place(&[4, 5, 6]) else {
        panic!("the cleared cache uploads again")
    };
    assert_eq!(new, old);
    assert!(c.hold(new));
    // The first trace is released late: it must not unhold the second.
    c.release_held(before, old);
    c.unpin_all();
    c.clear_unheld();
    assert!(matches!(c.place(&[4, 5, 6]), Ok(Placed::Hit(at)) if at == new));
    c.release_held(c.generation(), new);
    c.clear_unheld();
    assert!(!c.hold(new), "released in its own life, it is evictable");
}

#[test]
fn room_is_what_the_capture_in_progress_protects_and_the_largest_gap_it_leaves() {
    let mut c = ProgramCache::new(region(0x400));
    let Ok(Placed::Upload(a)) = c.place(&prog(1, 64)) else {
        panic!("a is uploaded")
    };
    c.place(&prog(2, 64)).unwrap();
    let Ok(Placed::Upload(b)) = c.place(&prog(3, 64)) else {
        panic!("b is uploaded")
    };
    assert!(c.hold(a) && c.hold(b));
    c.protect(a);
    c.protect(b);
    let room = c.room();
    assert_eq!((room.region, room.held, room.protected), (0x400, 512, 512));
    // Free once the rest goes: the 256 between them and the 256 after.
    assert_eq!(room.largest, 256);
    // Who has the bytes: the middle program is pinned (placed, nothing drained), unheld.
    assert_eq!((room.others, room.busy, room.used), (0, 256, 768));
    assert!(
        room.who().ends_with("queued work 256, 256 are free"),
        "{}",
        room.who()
    );
    c.unprotect_all();
    let room = c.room();
    assert_eq!(room.largest, 0x400, "a held program is evictable");
    assert_eq!(
        (room.protected, room.others),
        (0, 512),
        "held by traces, not the capture"
    );
}

#[test]
fn a_held_program_is_evicted_after_unheld_ones_and_a_protected_one_never() {
    let region = Region {
        name: "test",
        base: 0,
        end: 1024,
    };
    let mut c = ProgramCache::new(region);
    let a = vec![1u32; 96]; // 384 bytes
    let Placed::Upload(at_a) = c.place(&a).unwrap() else {
        panic!()
    };
    assert!(c.hold(at_a));
    c.unpin_all();
    // Two more of the same size do not fit beside `a`: the unheld one goes first.
    let b = vec![2u32; 96];
    assert!(matches!(c.place(&b), Ok(Placed::Upload(_))));
    c.unpin_all();
    let d = vec![3u32; 96];
    assert!(
        matches!(c.place(&d), Ok(Placed::Upload(_))),
        "b is evicted, a is not"
    );
    c.unpin_all();
    assert_eq!(c.place(&a).unwrap(), Placed::Hit(at_a));
    c.unpin_all();
    // Held but not protected, a held program goes when nothing else makes room: `d` held
    // too, a 480-byte program beside the two takes the least recently used of them.
    let Placed::Hit(at_d) = c.place(&d).unwrap() else {
        panic!("d is resident")
    };
    assert!(c.hold(at_d));
    c.unpin_all();
    assert_eq!(c.place(&a).unwrap(), Placed::Hit(at_a));
    c.unpin_all();
    let e = vec![4u32; 120];
    let ae: Arc<[u32]> = e.clone().into();
    assert_eq!(
        c.place(&e),
        Err(CacheError::Full { bytes: 480 }),
        "not while a queued replay may run a held program"
    );
    assert!(matches!(
        c.place_hashed_evicting(&ae, hash(&ae), true),
        Ok(Placed::Upload(_))
    ));
    let holds = |at: u64, p: &[u32]| c.resident_at(at).is_some_and(|(w, _)| *w == *p);
    assert!(!holds(at_d, &d) && holds(at_a, &a), "d goes, a stays");
    // Protected, they stay.
    c.clear();
    let Placed::Upload(at_a) = c.place(&a).unwrap() else {
        panic!()
    };
    let Placed::Upload(at_e) = c.place(&e).unwrap() else {
        panic!()
    };
    for at in [at_a, at_e] {
        c.hold(at);
        c.protect(at);
    }
    c.unpin_all();
    let f: Arc<[u32]> = vec![5u32; 120].into();
    assert_eq!(
        c.place_hashed_evicting(&f, hash(&f), true),
        Err(CacheError::Full { bytes: 480 })
    );
}

/// A program restored where a trace named it: there already, a hit; evicted, put back at
/// its address over what lies there now; refused across a pinned program.
#[test]
fn restore_puts_a_program_back_at_its_address() {
    let mut c = ProgramCache::new(region(0x400));
    let a: Arc<[u32]> = prog(1, 64).into();
    let ha = hash(&a);
    let Ok(Placed::Upload(at)) = c.place_hashed(&a, ha) else {
        panic!("a is uploaded")
    };
    c.unpin_all();
    assert_eq!(c.restore(&a, ha, at, true), Ok(Placed::Hit(at)));
    c.unpin_all();
    c.clear();
    // Two others now span `a`'s address.
    c.place(&prog(2, 32)).unwrap();
    c.place(&prog(3, 64)).unwrap();
    assert_eq!(
        c.restore(&a, ha, at, true),
        Err(CacheError::Full { bytes: 256 }),
        "pinned programs lie across it"
    );
    c.unpin_all();
    assert_eq!(c.restore(&a, ha, at, true), Ok(Placed::Upload(at)));
    assert_eq!(c.resident_at(at).map(|(w, _)| w), Some(a.clone()));
    // The rest of the region is still first fit, nothing overlapping.
    c.unpin_all();
    let Ok(Placed::Upload(other)) = c.place(&prog(4, 64)) else {
        panic!("room after it")
    };
    assert!(other >= at + 256 || other + 256 <= at);
}

/// A copy queued behind what is in flight (a segmented trace's B-mover copy): it evicts a
/// pinned program across its address, the evicted bytes it does not cover are fenced -- no
/// placement takes them and a host restore over them is refused -- until nothing is in
/// flight, and a program the capture in progress protects refuses it.
#[test]
fn a_queued_copy_evicts_what_is_pinned_and_fences_the_rest() {
    let mut c = ProgramCache::new(region(0x400));
    // `a` 512 bytes at the base, pinned (a list in flight runs it); 512 bytes free after it.
    let a: Arc<[u32]> = prog(1, 128).into();
    let Ok(Placed::Upload(base)) = c.place_hashed(&a, hash(&a)) else {
        panic!("a is uploaded")
    };
    let b: Arc<[u32]> = prog(2, 64).into();
    assert_eq!(
        c.restore_queued(&b, hash(&b), base),
        Ok(Placed::Upload(base))
    );
    assert!(c.resident_at(base).is_some_and(|(w, _)| w == b));
    assert_eq!(c.fenced_bytes(), 256, "a's bytes past b's are fenced");
    // A placement now finds only the 512 bytes past `a`: none of the fenced ones.
    let Ok(Placed::Upload(at)) = c.place(&prog(3, 128)) else {
        panic!("room past a")
    };
    assert_eq!(at, base + 512);
    // A host restore into the fence waits (the caller drains); a queued copy may go there.
    let d: Arc<[u32]> = prog(4, 32).into();
    assert_eq!(
        c.restore(&d, hash(&d), base + 256, false),
        Err(CacheError::Full { bytes: 128 })
    );
    assert_eq!(
        c.restore_queued(&d, hash(&d), base + 256),
        Ok(Placed::Upload(base + 256))
    );
    assert_eq!(c.fenced_bytes(), 128);
    // Nothing in flight: the fence is free again, and first fit finds it.
    c.unpin_all();
    assert_eq!(c.fenced_bytes(), 0);
    let Ok(Placed::Upload(at)) = c.place(&prog(5, 32)) else {
        panic!("the fence is free")
    };
    assert_eq!(at, base + 384);
    // Protected: refused.
    c.protect(base);
    let e: Arc<[u32]> = prog(6, 16).into();
    assert_eq!(
        c.restore_queued(&e, hash(&e), base),
        Err(CacheError::Full { bytes: 64 })
    );
    // Every resident and fenced byte apart, inside the region.
    let mut spans: Vec<(u64, u64)> = c
        .resident
        .iter()
        .map(|r| (r.at, (r.words.len() as u64 * 4).next_multiple_of(ALIGN)))
        .chain(c.fenced.iter().copied())
        .chain(c.free.iter().map(|(&s, &l)| (s, l)))
        .collect();
    spans.sort_unstable();
    let mut end = c.region.base;
    for (s, l) in spans {
        assert_eq!(s, end, "a gap or an overlap at {s:#x}");
        end = s + l;
    }
    assert_eq!(end, c.region.end);
}

/// A 4 KiB cache whose even 256-byte slots another trace holds and whose odd ones are free,
/// then a capture of eight 256-byte programs, each protected as it lands.
fn fragmented_capture(log: bool) -> ProgramCache {
    let mut c = ProgramCache::new(region(0x1000));
    c.set_log(log);
    let mut slots = Vec::new();
    for t in 0..16 {
        let Ok(Placed::Upload(at)) = c.place(&prog(t, 64)) else {
            panic!("the cache fills in order")
        };
        slots.push(at);
    }
    for &at in slots.iter().step_by(2) {
        c.hold(at);
    }
    c.unpin_all();
    c.clear_unheld();
    for t in 100..108 {
        let w: Arc<[u32]> = prog(t, 64).into();
        let at = match c.place_hashed_evicting(&w, hash(&w), true) {
            Ok(Placed::Upload(at)) => at,
            other => panic!("placed: {other:?}"),
        };
        c.hold(at);
        c.protect(at);
    }
    c
}

/// First fit puts a capture in the gaps held programs leave: nothing larger than one slot is
/// left beside it, and no held program is evicted. (Packing it instead, at the cost of the
/// held programs under it, lost on the card: `docs/learnings/failed-approaches.md`.)
#[test]
fn first_fit_places_a_capture_in_the_gaps_held_programs_leave() {
    let c = fragmented_capture(false);
    assert_eq!(c.room().largest, 256);
    assert_eq!(c.stats().held_evictions, 0);
}

/// A log begun on a cache that already holds programs starts with them, least recently used
/// first (the order eviction takes them in), each with its holds.
#[test]
fn a_log_begun_mid_life_starts_with_the_residents() {
    let mut c = fragmented_capture(false);
    c.unprotect_all();
    c.unpin_all();
    // Recency against address order: the highest-addressed programs used longest ago.
    let order: Vec<u32> = (0..16).step_by(2).rev().chain((100..108).rev()).collect();
    for &t in &order {
        let w: Arc<[u32]> = prog(t, 64).into();
        assert!(matches!(c.place_hashed(&w, hash(&w)), Ok(Placed::Hit(_))));
    }
    c.unpin_all();
    c.set_log(true);
    let residents: Vec<_> = c
        .take_log()
        .into_iter()
        .map(|e| match e {
            Event::Resident {
                hash,
                held,
                protected,
                pinned,
                ..
            } => (hash, held, protected, pinned),
            other => panic!("only residents: {other:?}"),
        })
        .collect();
    let want: Vec<_> = order
        .iter()
        .map(|&t| (hash(&prog(t, 64)), 1, false, false))
        .collect();
    assert_eq!(residents, want);
}

#[test]
fn a_log_reads_back() {
    let mut c = fragmented_capture(true);
    c.unprotect_all();
    let w: Arc<[u32]> = prog(0, 64).into();
    let at = c.resident_at(0x14_1000).map(|_| 0x14_1000).unwrap();
    assert_eq!(c.restore(&w, hash(&w), at, true), Ok(Placed::Hit(at)));
    let log = c.take_log();
    assert!(c.take_log().is_empty(), "taken");
    for e in &log {
        assert_eq!(Event::parse(&e.line()).as_ref(), Some(e), "{}", e.line());
    }
    assert_eq!(Event::parse("bogus\t1"), None);
}

/// A linked op's programs, reserved while its lists are queued (`Session::place_linked`):
/// whatever unpins or clears the cache, no placement, restore or clear evicts them, so a
/// later list of the op is refused while nothing of it is queued, never after. Unreserved,
/// they are evictable as any.
#[test]
fn reserved_programs_stay_until_unreserved() {
    // Four 256-byte programs fill a 1 KiB cache; the third alone is not reserved.
    let mut c = ProgramCache::new(region(0x400));
    let (a, b, f, g) = (prog(1, 64), prog(2, 64), prog(3, 64), prog(4, 64));
    c.set_reserving(true);
    let Placed::Upload(at_a) = c.place(&a).unwrap() else {
        panic!("a placed")
    };
    let Placed::Upload(at_b) = c.place(&b).unwrap() else {
        panic!("b placed")
    };
    c.set_reserving(false);
    let Placed::Upload(at_f) = c.place(&f).unwrap() else {
        panic!("f placed")
    };
    c.set_reserving(true);
    let Placed::Upload(at_g) = c.place(&g).unwrap() else {
        panic!("g placed")
    };
    c.set_reserving(false);
    assert_eq!(c.reserved_bytes(), 3 * 256);
    // What a queueing's drains and a full placement's retry do.
    c.unpin_all();
    c.clear_unheld();
    c.clear_unprotected();
    for at in [at_a, at_b, at_g] {
        assert!(c.resident_at(at).is_some(), "reserved at {at:#x} evicted");
    }
    assert!(
        c.resident_at(at_f).is_none(),
        "the unreserved one is evictable"
    );
    // A 512-byte program fits only over a reserved one: refused, even evicting held ones.
    let e: Arc<[u32]> = prog(5, 128).into();
    assert!(matches!(
        c.place_hashed_evicting(&e, hash(&e), true),
        Err(CacheError::Full { .. })
    ));
    // Nor can a trace's restore, or a queued copy, put a program over one.
    let r: Arc<[u32]> = prog(6, 64).into();
    assert!(matches!(
        c.restore(&r, hash(&r), at_b, true),
        Err(CacheError::Full { .. })
    ));
    assert!(matches!(
        c.restore_queued(&r, hash(&r), at_g),
        Err(CacheError::Full { .. })
    ));
    // Once the op is queued, they go as any unpinned program does.
    c.unreserve_all();
    assert_eq!(c.reserved_bytes(), 0);
    assert!(matches!(
        c.place_hashed_evicting(&e, hash(&e), true),
        Ok(Placed::Upload(_))
    ));
}

/// Unreserving where nothing was reserved logs and changes nothing: every op calls it.
#[test]
fn unreserving_nothing_is_free() {
    let mut c = ProgramCache::new(region(0x400));
    c.set_log(true);
    c.unreserve_all();
    assert!(c.take_log().is_empty());
}

#[test]
fn free_run_matches_reference_across_multi_evictions_and_ties() {
    fn free_run_ref(c: &mut ProgramCache, bytes: u64, held_too: bool) -> Result<u64, CacheError> {
        loop {
            if let Some((&at, _)) = c.free.iter().find(|(_, &len)| len >= bytes) {
                return Ok(at);
            }
            let victim = c
                .resident
                .iter()
                .enumerate()
                .filter(|(_, r)| {
                    !r.pinned && !r.protected && !r.reserved && (r.held == 0 || held_too)
                })
                .min_by_key(|(_, r)| (r.held > 0, r.last_use))
                .map(|(i, _)| i)
                .ok_or(CacheError::Full { bytes })?;
            c.evict(victim);
        }
    }

    let mut x = 0x517c_c1b7_2722_0a95u64;
    let mut next = |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % m
    };
    for case in 0..40 {
        let mut a = ProgramCache::new(region(4096));
        let mut k = 0u32;
        while a.free.values().copied().max().unwrap_or(0) >= 64 {
            let words = 4 + (next(20) as usize) * 4; // 16..320 bytes
            let w: Arc<[u32]> = (0..words as u32).map(|i| k << 16 | i).collect();
            let h = hash(&w);
            if let Ok(Placed::Upload(at)) = a.place_hashed(&w, h) {
                a.unpin_all();
                if next(4) == 0 {
                    a.hold(at);
                }
                if next(9) == 0 {
                    a.protect(at);
                }
                k += 1;
            } else {
                break;
            }
        }
        // Exercise duplicate `last_use` tie-breaking on half the cases.
        if case % 2 == 1 {
            for r in &mut a.resident {
                r.last_use /= 4;
            }
        }
        let mut b = a.clone();
        let need = (64 + next(20) * 64).min(1536);
        let held_too = case % 3 == 0;
        let got = a.free_run(need, held_too);
        let want = free_run_ref(&mut b, need, held_too);
        assert_eq!(got, want, "case {case}: free_run result differs");
        assert_eq!(
            a.differs(&b),
            None,
            "case {case}: cache state differs after free_run"
        );
    }
}
