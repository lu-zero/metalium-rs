//! The shared hosts' card lock against a job: which tests open both cards, and what a lock covers.

/// Test binaries every test of which opens both cards: the mesh's, Ethernet's, and the tensor- and
/// data-parallel engines'.
const TWO_CARD_BINARIES: &[&str] = &[
    "step2_multichip",
    "step291_mesh_gather",
    "step396_link_bringup",
    "silicon_link_bringup",
    "step292_tp_engine",
    "step293_dp_all_reduce",
    "step294_dp_mnist",
    "step296_dp_ethernet",
    "step388_layer_pipeline",
    "step474_pair_snapshot",
    "silicon_two_cards",
    "silicon_eth_link",
    "silicon_eth_clock",
    "silicon_bench_eth",
    "silicon_bench_eth_hop",
    "silicon_bench_eth_ring",
    "silicon_bench_mesh_exchange",
    "silicon_mesh_stream",
    "silicon_tp_decode",
    "silicon_tp_gather",
    "silicon_tp_inkling",
    "silicon_tp_qwen4",
    "silicon_pipeline_qwen4",
];

/// Words in a test's name that say it opens both cards, in any binary.
const TWO_CARD_WORDS: &[&str] = &[
    "two_card",
    "two_chips",
    "both_card",
    "on_cards",
    "mesh",
    "multichip",
    "data_parallel",
    "tensor_parallel",
];

/// Whether test `full` (`binary::path::name`) opens both cards, as far as its name says. A test this
/// misses is still refused where it opens the other card (`tt_kmd`'s `TT_LOCK_CARD` check).
pub(super) fn two_card(full: &str) -> bool {
    let bin = full.split("::").next().unwrap_or("");
    TWO_CARD_BINARIES.contains(&bin) || TWO_CARD_WORDS.iter().any(|w| full.contains(w))
}

/// The shared hosts' card lock (`tt-lock.sh 0|1|all`, which exports `TT_LOCK_CARD`) must cover the
/// job: a single-card lock lets the other card run another job at the same time, so a job under it
/// may touch no other card. Refused: no lock; under `0` or `1`, `--device all` or another card, or a
/// `TT_TOPOLOGY` naming another card. Under `all`, anything.
pub(super) fn lock_guard(
    lock: Option<&str>,
    devices: &[u16],
    device_all: bool,
    topology: Option<&str>,
) -> Result<(), String> {
    let Some(lock) = lock else {
        return Err(
            "no card lock: run card jobs under tt-lock.sh 0|1|all, which sets \
                    TT_LOCK_CARD (a listing, --list, needs none)"
                .into(),
        );
    };
    if lock == "all" {
        return Ok(());
    }
    let card: u16 = lock
        .parse()
        .map_err(|_| format!("TT_LOCK_CARD={lock}: expected 0, 1 or all"))?;
    let all = "the lock of every card (tt-lock.sh all)";
    if device_all {
        return Err(format!(
            "--device all under a lock of card {card} only: a job on every card needs {all}"
        ));
    }
    if let Some(&d) = devices.iter().find(|&&d| d != card) {
        return Err(format!(
            "--device {d} under a lock of card {card} only: take card {d}'s lock"
        ));
    }
    if let Some(t) = topology {
        let others: Vec<u16> = t
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|n| n.parse().ok())
            .filter(|&n| n != card)
            .collect();
        if !others.is_empty() {
            return Err(format!(
                "TT_TOPOLOGY={t} names card(s) {others:?} under a lock of card {card} only: \
                 a job on two cards needs {all}"
            ));
        }
    }
    Ok(())
}

/// [`lock_guard`] for the selected tests: under a single-card lock, none that opens both cards.
pub(super) fn lock_guard_tests(lock: Option<&str>, tests: &[String]) -> Result<(), String> {
    if matches!(lock, None | Some("all")) {
        return Ok(());
    }
    let two: Vec<&String> = tests.iter().filter(|t| two_card(t)).collect();
    if two.is_empty() {
        return Ok(());
    }
    Err(format!(
        "under a lock of card {} only, these tests open both cards: {two:?}; run them under \
         tt-lock.sh all, or narrow the filter",
        lock.unwrap_or("?")
    ))
}
