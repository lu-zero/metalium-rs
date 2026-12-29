//! What restoring programs costs the host.

use super::*;

/// Not a gate: the host's cost of restoring a trace's programs, three traces of ~100 KB taking
/// turns in a 240 KB cache (`cargo test -p tt-kernels --release restore_cost -- --ignored
/// --nocapture`).
#[test]
#[ignore = "timing probe"]
fn three_traces_taking_turns() {
    let region = Region {
        name: "test",
        base: 0x14_1000,
        end: 0x14_1000 + 240 * 1024,
    };
    let mut c = ProgramCache::new(region);
    let mut s = 7u64;
    let mut traces = Vec::new();
    for t in 0..3u32 {
        // Place the trace's programs as a capture would, evicting what it must, and keep where
        // they landed.
        let mut programs = Vec::new();
        let mut bytes = 0;
        let mut k = 0;
        while bytes < 100 * 1024 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let words = 16 + (s >> 33) as usize % 400;
            let w: Arc<[u32]> = (0..words as u32).map(|i| t << 24 | k << 12 | i).collect();
            let h = hash(&w);
            let Ok(Placed::Upload(at)) = c.place_hashed_evicting(&w, h, true) else {
                panic!("placed")
            };
            c.unpin_all();
            programs.push((at, w, h));
            bytes += words * 4;
            k += 1;
        }
        traces.push(programs);
    }
    let start = std::time::Instant::now();
    let mut n = 0;
    for round in 0..300 {
        for (at, w, h) in &traces[round % 3] {
            c.restore(w, *h, *at, true).unwrap();
        }
        c.unpin_all();
        n += 1;
    }
    eprintln!(
        "{} programs a trace, {} resident, {:?} a trace restored, {} evictions",
        traces[0].len(),
        c.resident.len(),
        start.elapsed() / n,
        c.stats.evictions
    );
}
