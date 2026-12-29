use super::*;

/// A long prompt's last few tokens go in a large chunk where no small one attends that far, and
/// every prompt's schedule (whole largest chunks, then the rest) has its trace.
#[test]
fn a_chunk_runs_the_smallest_trace_that_holds_it() {
    let plan = Plan::for_context(262_144, 4, &[128, 960]);
    assert_eq!(plan.lens, [263_040, 131_520, 66_240, 17_280, 4_800]);
    let small: Vec<_> = plan.chunk_keys().filter(|k| k.0 == 128).collect();
    assert_eq!(small, [(128, 17_280), (128, 4_800)]);
    assert_eq!(plan.chunk_keys().count(), 7);
    assert_eq!(plan.chunk_for(20, 0).unwrap(), (128, 4_800));
    assert_eq!(plan.chunk_for(129, 0).unwrap(), (960, 4_800));
    assert_eq!(plan.chunk_for(128, 16_320).unwrap(), (128, 17_280));
    assert_eq!(plan.chunk_for(1, 17_280).unwrap(), (960, 66_240));
    assert_eq!(plan.chunk_for(1, 66_240).unwrap(), (960, 131_520));
    assert_eq!(plan.chunk_for(1, 262_080).unwrap(), (960, 263_040));
    assert!(plan.chunk_for(1, 263_040).is_err());
    assert!(plan.chunk_for(0, 0).is_err());
    assert!(plan.chunk_for(961, 0).is_err());
    // One size attends to every length, however small it is.
    let one = Plan::for_context(262_144, 1, &[128]);
    assert_eq!(one.chunk_keys().count(), one.lens.len());
    // A chunk of a half or a quarter of the cache, or more: no length rounds back up to the one before.
    for chunk in [16_384, 65_536, 262_144] {
        let lens = Plan::for_context(262_144, 4, &[chunk]).lens;
        assert!(lens.windows(2).all(|w| w[1] < w[0]), "{chunk}: {lens:?}");
    }
}

/// Every start [`Plan::resumes`] gives finds the whole window before it in a ring that the staged
/// prompt's chunks, padding and all, were written round; and a prompt that goes on from the whole
/// of the staged one never starts over, but where that ends within a chunk past the boundary.
#[test]
fn a_prompt_resumes_only_where_the_ring_still_holds_the_window() {
    let plan = Plan::for_context(262_144, 4, &[128, 960]);
    let config = &crate::glimmer::MUSE_GLIMMER_1_5;
    let (ring, window) = (config.ring(960), config.sliding_window);
    let (mut resumed, mut over) = (0, 0);
    for held in (1..12_000).step_by(37) {
        // The position each row holds after the staged prompt.
        let mut rows = vec![usize::MAX; ring];
        for start in (0..held).step_by(960) {
            let c = plan.chunk_for((held - start).min(960), start).unwrap().0;
            (start..start + c).for_each(|p| rows[p % ring] = p);
        }
        for common in [held, held - held / 9, held / 2, 0] {
            let at = plan.resumes(config, held, common);
            assert!(at <= common && at % 960 == 0);
            let seen = (at + 1).saturating_sub(window)..at;
            assert!(
                seen.into_iter().all(|p| rows[p % ring] == p),
                "{held}, {common}: {at}"
            );
            resumed += usize::from(at > 0);
            over += usize::from(at == 0 && common >= 960);
        }
        assert_eq!(plan.resumes(config, held, held), held / 960 * 960);
    }
    assert!(
        resumed > 300 && over > 100,
        "{resumed} resumed, {over} started over"
    );
}
