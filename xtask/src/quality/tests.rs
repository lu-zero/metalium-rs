use std::collections::{BTreeMap, BTreeSet};

use super::docs::{self, External, Files};
use super::ratchet::{render, Problem, Ratchet};
use super::source::{scan, Source};
use super::{survey, Counts, Found, Metric, Texts, LONG_FILE, METRICS, NOTED_FILE};

fn lines(src: &str, metric: Metric) -> Vec<usize> {
    let source = scan(src, false).unwrap();
    let hits = source.hits.iter().filter(|h| h.metric == metric);
    hits.map(|h| h.line).collect()
}

#[test]
fn text_that_only_looks_like_code_does_not_count() {
    let src = r####"
/// `x.unwrap()` and panic!("no")
//! x.expect("no")
/* x.unwrap() /* unsafe { } */ panic!() */
const A: &str = "x.unwrap() // \" panic!()";
const B: &str = r#"x.unwrap(); "std::env::var("A")" #[allow(clippy::all)]"#;
const C: (char, char, u8) = ('"', '\'', b'"');
fn f<'a>(x: &'a str) -> &'a str { x }
"####;
    for &metric in METRICS {
        assert_eq!(lines(src, metric), [0usize; 0], "{metric:?}");
    }
}

#[test]
fn literals_and_comments_hide_no_code_after_them() {
    let src = r####"fn f() {
    let q = '"'; a.unwrap(); let r = '"';
    let s = "\\"; a.unwrap(); // "
    /* /* */ */ a.unwrap(); /* " */
    let t = r##""# "##; a.unwrap();
    let u = "/*"; a.unwrap(); let v = "*/";
    'l: loop { a.unwrap(); break 'l; }
}"####;
    assert_eq!(lines(src, Metric::Unwraps), [2, 3, 4, 5, 6, 7]);
}

#[test]
fn a_panicking_method_counts_however_it_is_written() {
    let src = "fn f() {
    x.unwrap();
    x
        . unwrap ( );
    x.map(Option::unwrap);
    Result::unwrap(x);
    x.unwrap_err();
    x /* why */ .unwrap();
    x.0.unwrap();
}";
    assert_eq!(lines(src, Metric::Unwraps), [2, 4, 5, 6, 7, 8, 9]);
    assert_eq!(
        lines(
            "fn unwrap() {} x.unwrap_or(1); x.unwrap_or_default(); unwrap(); x.unwrap(1);",
            Metric::Unwraps
        ),
        [0usize; 0]
    );
}

#[test]
fn expect_takes_one_argument() {
    let src = "fn f() {
    x.expect(\"a, b\");
    x.expect(
        \"over lines\",
    );
    x.expect(&g::<A, B>());
    x.expect(&g(1, 2));
    x.expect_err(\"a\");
    x.map(|r| Result::expect(r, \"a\"));
}";
    assert_eq!(lines(src, Metric::Expects), [2, 3, 6, 7, 8, 9]);
    // Another type's method of the same name, and the lint attribute.
    let other = "fn f() { t.expect(\"a write\", Elem::F32)?; } #[expect(dead_code)] fn g() {}";
    assert_eq!(lines(other, Metric::Expects), [0usize; 0]);
}

#[test]
fn every_macro_that_panics_counts() {
    let src = "fn f() {
    panic!(\"{}\", 1);
    std::panic!{\"x\"}
    unreachable!();
    todo![];
    unimplemented!();
    std::panic::panic_any(1);
    if panic != x { assert!(x); }
}
macro_rules! m { () => { panic!() } }";
    assert_eq!(lines(src, Metric::Panics), [2, 3, 4, 5, 6, 7, 10]);
}

#[test]
fn test_code_ends_where_its_item_ends() {
    let src = "#[cfg(test)]
mod tests { fn f() { x.unwrap(); } }
fn a() { x.unwrap(); }
#[test]
#[should_panic]
fn t() -> [u8; 3] { x.unwrap(); }
fn b() { x.unwrap(); }
#[cfg(test)]
use a::{b, c};
fn c() { x.unwrap(); }
#[cfg(test)]
fn w<T>(t: T)
where
    T: A,
{ x.unwrap(); }
fn d() { x.unwrap(); }
#[cfg(all(test, feature = \"x\"))]
impl Foo<{ N }> { fn f() { x.unwrap(); } }
fn e() { x.unwrap(); }
#[tokio::test(flavor = \"multi_thread\")]
async fn g() { x.unwrap(); }
#[cfg(test)]
const X: A = A { b: c.unwrap() };
static Y: A = A { b: c.unwrap() };
#[cfg(test)]
pub(crate) struct Z(u32);
fn h() { x.unwrap(); }";
    assert_eq!(lines(src, Metric::Unwraps), [3, 7, 10, 16, 19, 24, 27]);
}

#[test]
fn test_code_inside_a_body_hides_only_itself() {
    let src = "struct S {
    #[cfg(test)]
    a: u32,
}
fn f() {
    #[cfg(test)]
    x.unwrap();
    x.unwrap();
    #[cfg(test)]
    { x.unwrap(); }
    x.unwrap();
    match y {
        #[cfg(test)]
        A => x.unwrap(),
        B => x.unwrap(),
        #[cfg(test)]
        C => { x.unwrap() }
        D => x.unwrap(),
    }
    let s = S { #[cfg(test)] a: x.unwrap(), b: x.unwrap() };
    #[cfg(test)]
    const { x.unwrap() }
    x.unwrap();
    #[cfg(test)]
    x.unwrap()
}
fn g() { x.unwrap(); }";
    assert_eq!(lines(src, Metric::Unwraps), [8, 11, 15, 18, 20, 23, 27]);
}

#[test]
fn only_a_cfg_that_needs_test_is_test_code() {
    let count = |cfg: &str| {
        let src = format!("#[cfg({cfg})]\nfn f() {{ x.unwrap(); }}");
        lines(&src, Metric::Unwraps).len()
    };
    for shipped in [
        "any(test, feature = \"probes\")",
        "not(test)",
        "feature = \"test\"",
        "all(unix, any(test, debug_assertions))",
        "not(all(test, unix))",
        "not(any(test, unix))",
        "all()",
        "testing",
    ] {
        assert_eq!(count(shipped), 1, "{shipped}");
    }
    for test in [
        "test",
        "all(test, unix)",
        "all(unix, any(test))",
        "not(not(test))",
        "any(test, all(test, unix))",
    ] {
        assert_eq!(count(test), 0, "{test}");
    }
    // `cfg_attr(test, ..)` adds an attribute in tests, and the item ships.
    assert_eq!(
        lines(
            "#[cfg_attr(test, derive(Debug))] fn f() { x.unwrap(); }",
            Metric::Unwraps
        )
        .len(),
        1
    );
}

#[test]
fn inner_attributes_cover_what_they_are_in() {
    let src = "mod a { #![cfg(test)] fn f() { x.unwrap(); } }\nfn g() { x.unwrap(); }";
    assert_eq!(lines(src, Metric::Unwraps), [2]);
    let whole = scan("//! Doc.\n#![cfg(test)]\nfn f() { x.unwrap(); }", false).unwrap();
    assert!(whole.test_only && whole.hits.is_empty());
}

#[test]
fn each_allowed_lint_counts_in_tests_too() {
    let src = "#![allow(clippy::all, unused, warnings)]
#[allow(dead_code, clippy::a, clippy::b, reason = \"clippy::c\")]
#[cfg_attr(feature = \"x\", inline, allow(clippy::a), expect(clippy::b))]
#[expect(
    clippy::a
)]
fn f() {}
#[cfg(test)]
mod tests { #[allow(clippy::a)] fn g() {} }
#[warn(clippy::a)]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(clippy, deny(clippy::a))]
fn h() { x.allow(clippy::a); }";
    assert_eq!(lines(src, Metric::ClippyAllows), [1, 1, 2, 2, 3, 3, 5, 9]);
    // Counted by itself, and not in tests.
    let src = "#[allow(clippy::too_many_arguments, clippy::a)]
fn f() {}
#[cfg(test)]
mod tests { #[allow(clippy::too_many_arguments)] fn g() {} }";
    assert_eq!(lines(src, Metric::ManyArguments), [1]);
    assert_eq!(lines(src, Metric::ClippyAllows), [1]);
}

#[test]
fn environment_reads_are_seen_through_imports() {
    let src = "use std::{env as e, fs};
use std::env::{self, var, var_os as raw};
fn f() {
    std::env::var(\"A\");
    env::var_os(\"A\");
    e::vars();
    var(\"A\");
    raw(\"A\");
    names.map(env::var);
    map.var(\"A\"); other::var(\"A\"); env!(\"A\"); env::args(); env::set_var(\"A\", \"B\");
}
fn var(x: u8) {}";
    assert_eq!(lines(src, Metric::EnvReads), [4, 5, 6, 7, 8, 9]);
    assert!(scan(src, true).unwrap().hits.is_empty());
    assert_eq!(
        lines("pub use std::env::var as read;", Metric::EnvReads),
        [1]
    );
    // A test's own reads do not count, inline or in a file of its own.
    let tests = "use std::env::var;
fn f() { var(\"A\"); }
#[cfg(test)]
mod tests { pub use std::env::vars as all; fn g() { std::env::var(\"A\"); } }";
    assert_eq!(lines(tests, Metric::EnvReads), [2]);
    // Without the import, `var` is any function.
    assert_eq!(lines("fn f() { var(1); }", Metric::EnvReads), [0usize; 0]);
}

#[test]
fn a_safety_comment_is_right_above_the_block_or_its_statement() {
    let documented = "fn f() {
    // SAFETY: it holds.
    unsafe { a() };
    // SAFETY: a long
    // reason.

    #[allow(unused)]
    let x = b(unsafe { a() });
    /* Safety: a block
       comment. */
    unsafe { a() };
    let y =
        // SAFETY: beside it.
        unsafe { a() };
    // SAFETY: above the statement.
    let z = c
        .d(unsafe { a() });
}
// SAFETY: no state.
unsafe impl Send for A {}
unsafe fn g() {}
unsafe extern \"C\" { fn h(); }
#[unsafe(no_mangle)] fn i() {}
type F = unsafe fn();";
    assert_eq!(lines(documented, Metric::UndocumentedUnsafe), [0usize; 0]);
}

#[test]
fn a_safety_comment_elsewhere_or_empty_does_not_do() {
    let src = "fn f() {
    // SAFETY: for the first.
    unsafe { a() };
    unsafe { a() };
    // SAFETY:
    unsafe { a() };
    let s = \"
    // SAFETY: a string.
    \"; unsafe { a() };
    b(); // SAFETY: at the end of a line of code.
    unsafe { a() };
    // SAFETY: something is between.
    b();
    unsafe { a() };
    // It is fine.
    unsafe { a() };
    // SAFETY: of the outer statement.
    b(|| {
        unsafe { a() }
    });
}
// SAFETY: the first only.
unsafe impl Send for A {}
unsafe impl Sync for A {}";
    assert_eq!(
        lines(src, Metric::UndocumentedUnsafe),
        [4, 6, 9, 11, 14, 16, 19, 24]
    );
}

/// A workspace of one crate and what else the survey asks for.
fn workspace(files: &[(&str, &str)]) -> Texts {
    let mut texts: Texts = [
        (
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/a\", \"crates/burn-tt\", \"crates/tt-isa\"]\nexclude = [\"crates/tt-firmware\"]\n",
        ),
        ("crates/a/Cargo.toml", "[package]\nname = \"a\"\n"),
        ("crates/burn-tt/Cargo.toml", ""),
        ("crates/tt-isa/Cargo.toml", "[dependencies]\n"),
        (
            "crates/tt-firmware/Cargo.toml",
            "[workspace]\n[dependencies]\ntt-isa = { path = \"../tt-isa\" }\n",
        ),
    ]
    .iter()
    .chain(files)
    .map(|(path, text)| ((*path).to_string(), (*text).to_string()))
    .collect();
    for path in super::GENERATED {
        texts.insert((*path).to_string(), "x!();\n".repeat(LONG_FILE + 1));
    }
    texts
}

const UNWRAP: &str = "fn f() { x.unwrap(); }";

fn unwraps(files: &[(&str, &str)]) -> Vec<String> {
    let found = survey(&workspace(files), |_| false).unwrap();
    assert_eq!(found.problems, [""; 0]);
    let counts = &found.crates["a"];
    counts.found.iter().map(|f| f.path.clone()).collect()
}

#[test]
fn a_file_is_a_test_only_if_every_way_to_it_is() {
    // Beside the root, in a folder of the module's name, `mod.rs`, by path, below a test module, in an inline module.
    let tests = [
        (
            "crates/a/src/lib.rs",
            "#[cfg(test)] mod t; mod b; #[cfg(test)] #[path = \"odd.rs\"] pub(crate) mod p;
             mod inline { #[cfg(test)] mod deep; }",
        ),
        ("crates/a/src/t/mod.rs", "mod below;"),
        ("crates/a/src/t/below.rs", UNWRAP),
        ("crates/a/src/b.rs", "#[cfg(test)] mod tests;"),
        ("crates/a/src/b/tests.rs", UNWRAP),
        ("crates/a/src/odd.rs", UNWRAP),
        ("crates/a/src/inline/deep.rs", UNWRAP),
        ("crates/a/tests/x.rs", UNWRAP),
        ("crates/a/benches/x/main.rs", UNWRAP),
    ];
    assert_eq!(unwraps(&tests), [""; 0]);

    // A shipped file that uses a tests folder's, one that both builds use, one nobody declares, and folders of these
    // names that are not the crate's own.
    let shipped = [
        (
            "crates/a/src/lib.rs",
            "#[path = \"../tests/x.rs\"] mod x; #[cfg(test)] mod b; #[cfg(not(test))] mod b; mod tests;
             #[cfg(any(test, feature = \"p\"))] mod p; include!(\"i.rs\");",
        ),
        ("crates/a/tests/x.rs", UNWRAP),
        ("crates/a/src/b.rs", UNWRAP),
        ("crates/a/src/orphan.rs", UNWRAP),
        ("crates/a/src/tests/mod.rs", UNWRAP),
        ("crates/a/src/p.rs", UNWRAP),
        ("crates/a/src/i.rs", UNWRAP),
    ];
    assert_eq!(unwraps(&shipped).len(), 6);
}

#[test]
fn length_leaves_out_tests_and_generated_files_and_only_notes_a_middling_one() {
    let long = "// x\n".repeat(LONG_FILE + 1);
    // `n` lines that ship, around and after test-only items of any length.
    let with_tests = |n: usize| {
        format!(
            "fn a() {{}}\n#[cfg(test)]\nmod tests {{\n{}}}\n#[test]\nfn t() {{\n}}\n{}",
            "// x\n".repeat(LONG_FILE),
            "fn b() {}\n".repeat(n - 1)
        )
    };
    let found = survey(
        &workspace(&[
            ("crates/a/src/lib.rs", "#[cfg(test)] mod t;"),
            ("crates/a/src/t.rs", &long),
            ("crates/a/tests/x.rs", &long),
            ("crates/a/src/long.rs", &long),
            ("crates/a/src/inline.rs", &with_tests(LONG_FILE + 1)),
            ("crates/a/src/noted.rs", &with_tests(NOTED_FILE + 1)),
            ("crates/a/src/short.rs", &with_tests(NOTED_FILE)),
            ("crates/a/src/hidden.in", &long),
            ("crates/a/src/cap.rs", &"// x\n".repeat(LONG_FILE)),
        ]),
        |_| false,
    )
    .unwrap();
    let files: Vec<&str> = found.crates["a"]
        .long_files
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(files, ["src/hidden.in", "src/inline.rs", "src/long.rs"]);
    assert_eq!(found.crates["a"].long_files["src/inline.rs"], LONG_FILE + 1);
    let noted = BTreeMap::from([
        ("src/cap.rs".to_string(), LONG_FILE),
        ("src/noted.rs".to_string(), NOTED_FILE + 1),
    ]);
    assert_eq!(found.crates["a"].noted_files, noted);
    assert!(found.crates["tt-isa"].long_files.is_empty());
}

#[test]
fn an_invariant_counts_only_where_something_outside_can_break_it() {
    let says = "fn f() { x.expect(\"made above\"); panic!(); y.unwrap(); std::env::var(z); }";
    let found = survey(
        &workspace(&[
            ("crates/a/src/lib.rs", says),
            ("crates/a/src/load.rs", says),
            ("crates/a/src/model/loader/shard.rs", says),
            ("crates/a/src/reload.rs", says),
            ("crates/a/tests/x.rs", says),
        ]),
        |_| false,
    )
    .unwrap();
    let paths = |metric: Metric| -> Vec<&str> {
        let hits = found.crates["a"].found.iter();
        hits.filter(|f| f.metric == metric)
            .map(|f| f.path.as_str())
            .collect()
    };
    let loaders = ["crates/a/src/load.rs", "crates/a/src/model/loader/shard.rs"];
    assert_eq!(paths(Metric::Expects), loaders);
    assert_eq!(paths(Metric::Panics), loaders);
    // Not in the integration test, and in every other file.
    assert_eq!(paths(Metric::Unwraps).len(), 4);
    assert_eq!(paths(Metric::EnvReads).len(), 4);
    assert!(Metric::Expects.counts_in("crates/tt-serve/src/api.rs"));
}

#[test]
fn manifests_and_files_outside_the_count_are_problems() {
    let found = survey(
        &workspace(&[
            ("crates/a/Cargo.toml", "[lints.clippy]\nall = { level = \"allow\", priority = -1 }\npedantic = \"warn\"\nundocumented_unsafe_blocks = \"allow\"\n"),
            ("crates/a/src/lib.rs", "include!(\"code.inc\");"),
            ("stray.rs", ""),
            ("crates/tt-isa/Cargo.toml", "[dev-dependencies]\nlibc = \"0.2\"\n[target.'cfg(unix)'.dependencies.b]\nversion = \"1\"\n"),
            (
                "crates/tt-firmware/Cargo.toml",
                "[dependencies]\ntt-isa = \"1\"\n[build-dependencies]\ntt-isa = { path = \"../tt-isa\" }\n",
            ),
        ]),
        |path| path == "crates/a/src/code.inc",
    )
    .unwrap();
    assert_eq!(found.crates["a"].of(Metric::ClippyAllows), 1);
    let expected = [
        "crates/a/src/lib.rs:1: brings in crates/a/src/code.inc",
        "stray.rs: not in a crate",
        "crates/tt-isa/Cargo.toml:3: depends on b",
        "crates/tt-isa/Cargo.toml:2: depends on libc",
        "crates/tt-firmware/Cargo.toml:2: depends on tt-isa",
    ];
    assert_eq!(
        found.problems.len(),
        expected.len(),
        "{:#?}",
        found.problems
    );
    for (found, expected) in found.problems.iter().zip(expected) {
        assert!(found.starts_with(expected), "{found}");
    }
}

fn counts(unwraps: usize, long: &[(&str, usize)]) -> Counts {
    let found = Found {
        metric: Metric::Unwraps,
        path: "crates/a/src/lib.rs".into(),
        line: 1,
    };
    Counts {
        found: vec![found; unwraps],
        long_files: long.iter().map(|(f, n)| ((*f).to_string(), *n)).collect(),
        ..Counts::default()
    }
}

fn found(crates: &[(&str, Counts)]) -> BTreeMap<String, Counts> {
    let crates = crates.iter();
    crates.map(|(n, c)| ((*n).to_string(), c.clone())).collect()
}

fn ratchet_of(crates: &[(&str, Counts)]) -> String {
    let tables: Vec<String> = crates.iter().map(|(n, c)| render(n, c)).collect();
    let text = format!("# A note.\n\n{}", tables.join("\n"));
    // A person writes why a file is long.
    let lines = text.lines().map(|l| match l.starts_with('"') {
        true => format!("{l} # one = table\n"),
        false => format!("{l}\n"),
    });
    lines.collect()
}

#[test]
fn a_long_file_is_listed_with_its_reason() {
    let text = ratchet_of(&[("a", counts(0, &[("src/x.rs", 3200)]))]);
    let bare = Ratchet::parse(&text.replace(" # one = table", "")).unwrap();
    let now = found(&[("a", counts(0, &[("src/x.rs", 3100)]))]);
    let comparison = bare.compare(&now);
    match &comparison.problems[..] {
        [Problem::Other(why)] => assert!(why.contains("say why"), "{why}"),
        other => panic!("{other:?}"),
    }
    // Lowering a ceiling keeps the reason.
    let ratchet = Ratchet::parse(&text).unwrap();
    let comparison = ratchet.compare(&now);
    assert!(comparison.problems.is_empty());
    let tight = ratchet.tighten(&text, &comparison);
    assert_eq!(tight, text.replace("3200", "3100"));
}

#[test]
fn a_count_at_its_ceiling_passes_and_one_over_it_fails() {
    let text = ratchet_of(&[("a", counts(2, &[("src/x.rs", 3200)]))]);
    let ratchet = Ratchet::parse(&text).unwrap();
    let at = ratchet.compare(&found(&[("a", counts(2, &[("src/x.rs", 3200)]))]));
    assert!(at.problems.is_empty() && at.lower.is_empty() && at.delete.is_empty());

    let over = ratchet.compare(&found(&[(
        "a",
        counts(3, &[("src/x.rs", 3201), ("src/y.rs", 2501)]),
    )]));
    assert_eq!(over.problems.len(), 3);
    assert_eq!(
        over.problems[0],
        Problem::Count {
            krate: "a".into(),
            metric: Metric::Unwraps,
            count: 3,
            ceiling: 2
        }
    );
    // Nothing for `--tighten` to write.
    assert_eq!(ratchet.tighten(&text, &over), text);
}

#[test]
fn tighten_lowers_deletes_and_never_raises() {
    let old = [
        ("a", counts(5, &[("src/gone.rs", 3500), ("src/x.rs", 3200)])),
        ("b", counts(1, &[("src/split.rs", 9000)])),
        ("c", counts(7, &[])),
    ];
    let text = ratchet_of(&old);
    let now = found(&[
        ("a", counts(3, &[("src/x.rs", 3300)])),
        ("b", counts(4, &[])),
    ]);
    let ratchet = Ratchet::parse(&text).unwrap();
    let comparison = ratchet.compare(&now);
    // Over: a's x.rs, b's unwraps. Stale: gone.rs, split.rs, c.
    assert_eq!(comparison.problems.len(), 5);
    let tight = ratchet.tighten(&text, &comparison);
    let expected = ratchet_of(&[
        ("a", counts(3, &[("src/x.rs", 3200)])),
        ("b", counts(1, &[])),
    ]);
    assert_eq!(tight, expected);
    let again = Ratchet::parse(&tight).unwrap();
    assert!(again.raised_since(&ratchet).is_empty());
    let left = again.compare(&now);
    assert_eq!(
        (left.problems.len(), left.lower.len(), left.delete.len()),
        (2, 0, 0)
    );
}

#[test]
fn a_crate_without_ceilings_is_a_problem_with_its_table_in_it() {
    let ratchet = Ratchet::parse(&ratchet_of(&[("a", counts(0, &[]))])).unwrap();
    let new = counts(2, &[("src/x.rs", 3200)]);
    let comparison = ratchet.compare(&found(&[("a", counts(0, &[])), ("b", new.clone())]));
    assert!(comparison.lower.is_empty() && comparison.delete.is_empty());
    match &comparison.problems[..] {
        [Problem::Other(text)] => assert!(text.contains(&render("b", &new)), "{text}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_raise_by_hand_is_told() {
    let old = Ratchet::parse(&ratchet_of(&[("a", counts(1, &[]))])).unwrap();
    let new = ratchet_of(&[("a", counts(2, &[("src/x.rs", 3200)]))]);
    assert_eq!(
        Ratchet::parse(&new).unwrap().raised_since(&old),
        ["a: unwraps 1 -> 2", "a: src/x.rs: lines 2500 -> 3200"]
    );
}

#[test]
fn a_ratchet_that_could_mislead_is_refused() {
    let good = ratchet_of(&[("a", counts(1, &[])), ("b", counts(1, &[]))]);
    assert!(Ratchet::parse(&good).is_ok());
    for (from, to, why) in [
        ("unwraps = 1\n", "", "no `unwraps`"),
        ("unwraps = 1\n", "unwraps = 1\nunwraps = 2\n", "each once"),
        ("unwraps = 1\n", "unwraps = lots\n", "not a count"),
        ("unwraps = 1\n", "unwraps = -1\n", "not a count"),
        ("unwraps = 1\n", "unwraps = 1\nzeal = 2\n", "unknown count"),
        (
            "env_reads = 0\nexpects = 0\n",
            "expects = 0\nenv_reads = 0\n",
            "alphabetical",
        ),
        ("[crates.b]", "[crates.a]", "twice"),
        ("[crates.a]", "[crates.c]", "alphabetical"),
        ("[crates.b]", "[other]", "unknown table"),
        ("[crates.b]", "<<<<<<< ours\n[crates.b]", "merge conflict"),
    ] {
        let bad = good.replacen(from, to, 1);
        assert_ne!(bad, good);
        let error = Ratchet::parse(&bad).unwrap_err();
        assert!(error.contains(why), "{error} for {to}");
    }
}

/// The dead references of one document in a small repository.
fn dead_in(doc: &str, text: &str) -> Vec<String> {
    let docs = Texts::from([
        (doc.to_string(), text.to_string()),
        (
            "docs/guide/a.md".to_string(),
            "# The `TT_X` guide: *one*, two_three & [four](a.md)\n## Same\n## Same\n<a id=\"own\"></a>\nUnder\n---\n```\n# not a heading\n```\n"
                .to_string(),
        ),
    ]);
    let files = [
        "Cargo.toml",
        "crates/m/Cargo.toml",
        "crates/m/README.md",
        "crates/m/src/llama.rs",
        "crates/m/src/session/mod.rs",
        "crates/m/src/session/trace.rs",
        "crates/m/src/qwen/README.md",
        "crates/n/src/mover.rs",
        "docs/plans/p.md",
    ];
    let files = Files::new(
        files
            .map(String::from)
            .into_iter()
            .chain(docs.keys().cloned()),
    );
    let external =
        [("Dst.md", "the specification"), ("TTM/", "tt-metal")].map(|(name, place)| External {
            name: name.into(),
            place: place.into(),
        });
    docs::check(&docs, &files, &external, &["docs/log.md"])
        .dead
        .into_iter()
        .map(|d| format!("{}: {}", d.line, d.what))
        .collect()
}

#[test]
fn names_resolve_beside_the_document_from_the_root_and_as_the_end_of_a_path() {
    let text = "`../llama.rs` `crates/m/src/llama.rs:12` `src/llama.rs:3-9` `mover.rs::pump` `session/trace.rs#L4`
`crates/m/src/{llama.rs, session/{mod,trace}.rs}` `crates/*/Cargo.toml` `crates/<name>/README.md`
`cargo test --manifest-path=crates/m/Cargo.toml` `n/src/mover.rs`

`Dst.md` `TTM/models/README.md` [`fused.py`](https://example.com/fused.py) `vendor/a/B.md` `/etc/x.toml` `~/x.toml`
`.rs` `x.unwrap()` `include!(\"gone.rs\")` `https://example.com/gone.rs`

```
gone.rs `gone.rs`
```
";
    assert_eq!(dead_in("crates/m/src/qwen/README.md", text), [""; 0]);
}

#[test]
fn a_moved_file_leaves_its_old_names_dead() {
    // `session.rs` became `session/mod.rs`, and `ver.rs` is no component of `mover.rs`.
    let text = "See `session.rs`,\nthen `crates/m/src/session.rs:40` and `ver.rs`.\n\n- `../session.rs`\n- `m/mover.rs`\n";
    assert_eq!(
        dead_in("crates/m/README.md", text),
        [
            "1: `session.rs` matches no file; nearest: crates/m/src/session/mod.rs",
            "2: `crates/m/src/session.rs` matches no file; nearest: crates/m/src/session/mod.rs",
            "2: `ver.rs` matches no file",
            "4: `../session.rs` matches no file; nearest: crates/m/src/session/mod.rs",
            "5: `m/mover.rs` matches no file; nearest: crates/n/src/mover.rs",
        ]
    );
    // History keeps its names, and its links are still checked.
    let log = dead_in("docs/log.md", "`session.rs` [x](session.rs)");
    assert_eq!(log.len(), 1);
    assert!(log[0].starts_with("1: link to `session.rs`"), "{log:?}");
}

#[test]
fn a_plan_may_name_a_file_only_where_it_says_that_it_is_new() {
    let text = "Split `llama.rs` → `llama/{mod,cache}.rs`; NEW `kind.rs`; `cmd.rs` (new), `{memo.rs (new),mover.rs}`.\n\n\
                - `llama/cache.rs` takes the tables, `crates/m/src/kind.rs` the enum.\n";
    assert_eq!(dead_in("docs/plans/p.md", text), [""; 0]);
    // Named without saying so, as a file renamed since would be.
    assert_eq!(
        dead_in(
            "docs/plans/p.md",
            "Split `gone.rs` → `llama/a.rs`. RENEW `b.rs`."
        )
        .len(),
        2
    );
    // Only a plan may.
    assert_eq!(dead_in("docs/guide/g.md", "`cmd.rs` (new)").len(), 1);
}

#[test]
fn a_plan_item_whose_files_all_exist_is_pointed_out() {
    let plan = "docs/plans/p.md".to_string();
    let docs = Texts::from([(
        plan.clone(),
        "`a.rs` → `a/{mod,b}.rs`\n\n`a.rs` → `a/{mod,c}.rs`\n".to_string(),
    )]);
    let files = ["a.rs", "a/mod.rs", "a/b.rs"].map(String::from);
    let report = docs::check(&docs, &Files::new(files), &[], &[]);
    let done: Vec<usize> = report.done.iter().map(|d| d.line).collect();
    assert_eq!((report.dead.len(), done), (0, vec![1]));
}

#[test]
fn links_need_their_file_and_their_heading() {
    let text = "[a](a.md) [b](a.md#the-tt_x-guide-one-two_three--four) [c](a.md#same-1) [d](a.md#own) [e](a.md#under)
[f](../../crates/m/) [g](/Cargo.toml) [h](https://example.com/x.md#y) [i](#here) [`j`](<a.md>) ![k](a.md \"title\")
`[l](gone)` \\[m](gone.md)

[ref]: a.md#same

# Here
";
    assert_eq!(dead_in("docs/guide/g.md", text), [""; 0]);
    let text = "[a](gone.md) [b](a.md#same-2)
[c over
lines](../plans/a.md) [d](#not-a-heading) [e](a.md#The-Guide)

[ref]: ../gone.rs
<a href=\"gone.md\">x</a>
[f](../../crates/m/src/session.rs#L10)
";
    let dead = dead_in("docs/guide/g.md", text);
    let lines: BTreeSet<&str> = dead.iter().filter_map(|d| d.split(':').next()).collect();
    assert_eq!(dead.len(), 8, "{dead:#?}");
    assert_eq!(lines, BTreeSet::from(["1", "2", "3", "5", "6", "7"]));
    assert!(
        dead[7].ends_with("nearest: crates/m/src/session/mod.rs"),
        "{dead:#?}"
    );
}

#[test]
fn a_file_this_cannot_read_is_an_error() {
    assert!(
        survey(&workspace(&[("crates/a/src/lib.rs", "fn f() {")]), |_| {
            false
        })
        .err()
        .is_some_and(|e| e.starts_with("crates/a/src/lib.rs: line 1"))
    );
    let Source { lines, .. } = scan("", false).unwrap();
    assert_eq!(lines, 0);
}
