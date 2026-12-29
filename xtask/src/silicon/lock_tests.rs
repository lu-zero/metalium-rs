//! The card lock's refusals, and every two-card test of `tt-tests` found from its source.

use super::lock::two_card;
use super::reset::reset_command;
use super::*;

/// What opens more than one card in a test's source: tt-tests' multi-card helpers, a mesh, the
/// second card by number, or a two-card topology.
const OPENERS: &[&str] = &[
    "with_mesh_device(",
    "with_devices(",
    "with_mesh_pair(",
    "with_mesh_group(",
    "attach_mesh(",
    "Mesh::new(",
    "Mesh::new_ring(",
    "open_card(1)",
    "\"tp:",
];

/// One function of a source file: its name, the text of its attributes and its body.
struct Func<'a> {
    name: &'a str,
    attrs: &'a str,
    body: &'a str,
}

/// The end of the braced block opening at `open` (`src[open] == '{'`): past its `}`. Skips
/// strings, raw strings, character literals and comments.
fn block_end(src: &str, open: usize) -> usize {
    let b = src.as_bytes();
    let (mut i, mut depth) = (open, 0usize);
    while i < b.len() {
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i = src[i + 2..].find("*/").map_or(b.len(), |e| i + 2 + e + 1);
            }
            b'r' if matches!(b.get(i + 1), Some(b'"' | b'#'))
                && !b[i.saturating_sub(1)].is_ascii_alphanumeric() =>
            {
                let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
                let close = format!("\"{}", "#".repeat(hashes));
                let start = i + 2 + hashes;
                i = src[start..]
                    .find(&close)
                    .map_or(b.len(), |e| start + e + close.len() - 1);
            }
            b'"' => {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'\'' if b.get(i + 2) == Some(&b'\'') => i += 2,
            b'\'' if b.get(i + 1) == Some(&b'\\') => {
                i = src[i + 2..].find('\'').map_or(b.len(), |e| i + 2 + e);
            }
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    b.len()
}

/// Every function of `src`, nested ones too.
fn funcs(src: &str) -> Vec<Func<'_>> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(k) = src[at..].find("fn ") {
        let k = at + k;
        at = k + 3;
        if k > 0 && (src.as_bytes()[k - 1].is_ascii_alphanumeric() || src.as_bytes()[k - 1] == b'_')
        {
            continue;
        }
        let rest = &src[k + 3..];
        let len = rest
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(0);
        if len == 0 {
            continue;
        }
        let name = &rest[..len];
        // Its body: the first `{` after the name, unless a `;` (a declaration) comes first.
        let Some(open) = src[k..].find(['{', ';']).map(|o| k + o) else {
            break;
        };
        if src.as_bytes()[open] == b';' {
            continue;
        }
        // Its attributes: back to the end of the item before it.
        let before = &src[..k];
        let from = before.rfind(['}', ';']).map_or(0, |p| p + 1);
        let end = block_end(src, open);
        out.push(Func {
            name,
            attrs: &src[from..k],
            body: &src[open..end],
        });
    }
    out
}

/// The tests of a silicon build in `src` that open more than one card, directly or through a
/// function of the same file.
fn multi_card_tests(src: &str) -> Vec<String> {
    if src.contains("#![cfg(not(feature = \"silicon\"))]") {
        return Vec::new();
    }
    let fs = funcs(src);
    let mut multi: Vec<bool> = fs
        .iter()
        .map(|f| OPENERS.iter().any(|o| f.body.contains(o)))
        .collect();
    loop {
        let mut grew = false;
        for i in 0..fs.len() {
            if multi[i] {
                continue;
            }
            let calls = |g: &Func| {
                [format!("{}(", g.name), format!("{}::<", g.name)]
                    .iter()
                    .any(|c| {
                        fs[i].body.match_indices(c.as_str()).any(|(p, _)| {
                            p == 0 || {
                                let c = fs[i].body.as_bytes()[p - 1];
                                !(c.is_ascii_alphanumeric() || c == b'_')
                            }
                        })
                    })
            };
            if fs
                .iter()
                .zip(&multi)
                .any(|(g, &m)| m && g.name != fs[i].name && calls(g))
            {
                multi[i] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    fs.iter()
        .zip(multi)
        .filter(|(f, m)| {
            *m && f.attrs.contains("#[test]")
                && !f.attrs.contains("#[cfg(not(feature = \"silicon\"))]")
        })
        .map(|(f, _)| f.name.to_string())
        .collect()
}

/// Every test of tt-tests that opens more than one card is classified two-card ([`two_card`]),
/// found from its source: a test that calls a multi-card helper, a mesh, or card 1, itself or
/// through a function of its file. A new two-card test cannot run under `tt-lock.sh 0|1` unseen
/// (`step12_mnist`'s sharded test did, 2026-12-18).
#[test]
fn every_test_that_opens_two_cards_is_classified_so() {
    let dir = workspace_root().join("crates/tt-tests/tests");
    let mut found = Vec::new();
    let mut missed = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "rs"))
        .collect();
    files.sort();
    for path in files {
        let bin = path.file_stem().unwrap().to_string_lossy().to_string();
        let src = std::fs::read_to_string(&path).unwrap();
        for name in multi_card_tests(&src) {
            let full = format!("{bin}::{name}");
            if !two_card(&full) {
                missed.push(full.clone());
            }
            found.push(full);
        }
    }
    assert!(
        found.iter().any(|t| t.starts_with("step294_dp_mnist::")),
        "the scan found no known two-card test: {found:?}"
    );
    assert!(
        missed.is_empty(),
        "these tests open more than one card, but the card lock's classifier (TWO_CARD_BINARIES, \
             TWO_CARD_WORDS) does not say so: {missed:#?}"
    );
}

/// The scan follows a test's calls into its file's functions, skips tests a silicon build leaves
/// out, and a brace in a string or a comment does not end a function.
#[test]
fn the_scan_follows_calls_and_skips_simulator_only_tests() {
    let src = r##"
            fn helper(n: usize) { let s = "}"; /* } */ with_mesh_device(Config::default(), n, |d| {}); }
            fn indirect() { helper(2) }
            #[test]
            fn on_two() { indirect(); }
            #[test]
            #[cfg(not(feature = "silicon"))]
            fn on_ttsim() { helper(2) }
            #[test]
            fn on_one() { let c = '}'; with_device(Config::default(), |d| {}); }
        "##;
    assert_eq!(multi_card_tests(src), ["on_two"]);
}

/// The card lock refuses what it does not cover, and lets through what it does.
#[test]
fn the_card_lock_refuses_what_it_does_not_cover() {
    // No lock: refused.
    assert!(lock_guard(None, &[0], false, None)
        .unwrap_err()
        .contains("no card lock"));
    // Card 0's lock: card 0 runs, card 1, `--device all` and a two-card topology do not.
    assert!(lock_guard(Some("0"), &[0], false, None).is_ok());
    assert!(lock_guard(Some("0"), &[0], false, Some("tp:0")).is_ok());
    assert!(lock_guard(Some("0"), &[1], false, None)
        .unwrap_err()
        .contains("--device 1"));
    assert!(lock_guard(Some("1"), &[0], false, None).is_err());
    assert!(lock_guard(Some("0"), &[0, 1], true, None)
        .unwrap_err()
        .contains("--device all"));
    assert!(lock_guard(Some("0"), &[0], false, Some("tp:0,1"))
        .unwrap_err()
        .contains("TT_TOPOLOGY"));
    assert!(lock_guard(Some("1"), &[1], false, Some("tp:1,0")).is_err());
    assert!(
        lock_guard(Some("2"), &[0], false, None).is_err()
            && lock_guard(Some("x"), &[0], false, None).is_err()
    );
    // Every card's lock: anything.
    assert!(lock_guard(Some("all"), &[0, 1], true, Some("tp:0,1")).is_ok());
    // Two-card tests under a single-card lock: refused by binary or by name.
    let t = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let one = t(&["step324_route::products::a_lost_lane_is_caught"]);
    assert!(lock_guard_tests(Some("0"), &one).is_ok());
    for two in [
        "step324_route::two_cards_run_the_router_as_the_composition",
        "step291_mesh_gather::anything",
        "silicon_tp_qwen4::four_layers_on_two_cards_are_the_one_card_oracles_bit_for_bit",
        "step147_mesh_trace::x",
        "silicon_bench_eth::y",
    ] {
        let e = lock_guard_tests(Some("0"), &t(&[two])).unwrap_err();
        assert!(e.contains(two), "{e}");
        assert!(lock_guard_tests(Some("all"), &t(&[two])).is_ok());
    }
    // A reset names the lock's own cards and nothing else.
    assert_eq!(
        reset_command(Some("0"), Some("0000:01:00.0")).unwrap(),
        ["-r", "0000:01:00.0"]
    );
    assert_eq!(
        reset_command(Some("all"), Some("0000:01:00.0 0000:02:00.0"))
            .unwrap()
            .len(),
        3
    );
    assert!(reset_command(None, None).is_err());
    assert!(reset_command(Some("0"), Some("0000:01:00.0 0000:02:00.0")).is_err());
    assert!(reset_command(Some("0"), Some("0")).is_err());
}
