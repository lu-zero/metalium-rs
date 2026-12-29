//! What a measured layout is refused for, and the real tables against the gates they cite.

use super::*;

const SPEC: &str = r#"
DIAGRAMS = {
    "FOO": diagram(
        (0, 10, "Imm"),
        (15, 2, "AddrMod"),
        (20, 1, "0"),
        (24, 8, "0x26"),
    ),
}
"#;

const GOOD: &str = r#"
DIAGRAMS = {
    "FOO_BH": diagram(
        (0, 10, "Imm"),
        (14, 2, "AddrMod"),
        (20, 1, "0"),
        (24, 8, "0x26"),
    ),
}
"#;

const ROW: Measured = Measured {
    key: "FOO_BH",
    supersedes: "FOO",
    replaced_fixed: &[],
    added_fixed: &[],
    moved: &["AddrMod"],
    dropped: &[],
    widened: &[],
    words: &[],
    evidence: &[("some/test.rs", "measured_it")],
};

fn run(source: &str, table: &[Measured], prov: Provenance) -> Result<Vec<Diagram>, String> {
    let mut diagrams = bits32::parse(SPEC).unwrap();
    let mut provenance = BTreeMap::from([("FOO".to_string(), (prov, "WH/FOO.md".to_string()))]);
    let mut mnemonics = BTreeMap::from([("FOO".to_string(), "TT_FOO".to_string())]);
    let exists = |f: &str, n: &str| f == "some/test.rs" && n == "measured_it";
    apply(
        source,
        table,
        &exists,
        &[],
        &mut diagrams,
        &mut provenance,
        &mut mnemonics,
    )?;
    assert_eq!(
        provenance["FOO"].0,
        Provenance::SupersededOnBlackhole {
            by: "FOO_BH".into()
        }
    );
    assert!(matches!(
        provenance["FOO_BH"].0,
        Provenance::Measured { .. }
    ));
    assert_eq!(provenance["FOO_BH"].1, "WH/FOO.md");
    assert_eq!(mnemonics["FOO_BH"], "TT_FOO");
    Ok(diagrams)
}

fn rejects(source: &str, table: &[Measured], prov: Provenance, expected: &str) {
    let err = run(source, table, prov).expect_err("should have been refused");
    assert!(err.contains(expected), "wrong refusal: {err}");
}

#[test]
fn a_good_override_supersedes_its_wormhole_diagram() {
    let diagrams = run(GOOD, &[ROW], Provenance::WormholeOnly).unwrap();
    assert!(diagrams.iter().any(|d| d.key == "FOO_BH"));
    assert!(diagrams.iter().any(|d| d.key == "FOO"));
}

#[test]
fn required_fixed_bits_need_credentials_and_undrawn_positions() {
    let source = GOOD.replace("(20, 1, \"0\")", "(19, 1, \"1\"),\n        (20, 1, \"0\")");
    rejects(
        &source,
        &[ROW],
        Provenance::WormholeOnly,
        "changes a fixed field",
    );
    let row = Measured {
        added_fixed: &[(19, 1, 1)],
        ..ROW
    };
    run(&source, &[row], Provenance::WormholeOnly).unwrap();
    let row = Measured {
        added_fixed: &[(20, 1, 1)],
        ..ROW
    };
    rejects(
        &source,
        &[row],
        Provenance::WormholeOnly,
        "over documented bits",
    );
    let row = Measured {
        added_fixed: &[(19, 1, 2)],
        ..ROW
    };
    rejects(
        &source,
        &[row],
        Provenance::WormholeOnly,
        "invalid added fixed field",
    );
}

#[test]
fn fixed_mode_replacements_require_exact_credentials_and_protected_bits() {
    let source = GOOD.replace("(20, 1, \"0\")", "(20, 2, \"3\")");
    rejects(
        &source,
        &[ROW],
        Provenance::WormholeOnly,
        "changes a fixed field",
    );
    let row = Measured {
        replaced_fixed: &[((20, 1, 0), (20, 2, 3))],
        ..ROW
    };
    run(&source, &[row], Provenance::WormholeOnly).unwrap();
    let absent = Measured {
        replaced_fixed: &[((20, 1, 1), (20, 2, 3))],
        ..ROW
    };
    rejects(
        &source,
        &[absent],
        Provenance::WormholeOnly,
        "absent fixed field",
    );
    let protected = Measured {
        replaced_fixed: &[((20, 1, 0), (8, 2, 3))],
        ..ROW
    };
    rejects(
        &source,
        &[protected],
        Provenance::WormholeOnly,
        "protected bits",
    );
    let too_wide = Measured {
        replaced_fixed: &[((20, 1, 0), (20, 1, 3))],
        ..ROW
    };
    rejects(
        &source,
        &[too_wide],
        Provenance::WormholeOnly,
        "invalid replacement fixed field",
    );
}

#[test]
fn an_override_without_credentials_is_refused() {
    rejects(
        GOOD,
        &[],
        Provenance::WormholeOnly,
        "has no row in `MEASURED`",
    );
}

#[test]
fn credentials_without_an_override_are_refused() {
    let empty = "\nDIAGRAMS = {\n    \"BAR_BH\": diagram(\n        (24, 8, \"0x01\"),\n    ),\n}\n";
    let row = Measured {
        key: "BAR_BH",
        supersedes: "BAR",
        replaced_fixed: &[],
        added_fixed: &[],
        moved: &[],
        dropped: &[],
        widened: &[],
        words: &[],
        evidence: &[],
    };
    rejects(
        empty,
        &[ROW, row],
        Provenance::WormholeOnly,
        "which `Bits32_BH.py` does not define",
    );
}

#[test]
fn a_documented_instruction_cannot_be_overridden() {
    rejects(
        GOOD,
        &[ROW],
        Provenance::Blackhole,
        "no longer Wormhole-only",
    );
    rejects(
        GOOD,
        &[ROW],
        Provenance::SharedWithWormhole,
        "no longer Wormhole-only",
    );
}

#[test]
fn a_missing_gate_is_refused() {
    let row = Measured {
        evidence: &[("some/test.rs", "deleted")],
        ..ROW
    };
    rejects(
        GOOD,
        &[row],
        Provenance::WormholeOnly,
        "there is no such test",
    );
    let row = Measured {
        evidence: &[],
        ..ROW
    };
    rejects(GOOD, &[row], Provenance::WormholeOnly, "names no gate");
}

#[test]
fn an_unlisted_relocation_is_refused() {
    let row = Measured { moved: &[], ..ROW };
    rejects(
        GOOD,
        &[row],
        Provenance::WormholeOnly,
        "without listing it as moved",
    );
}

#[test]
fn a_stale_listing_is_refused() {
    let same = GOOD.replace("(14, 2, \"AddrMod\")", "(15, 2, \"AddrMod\")");
    rejects(&same, &[ROW], Provenance::WormholeOnly, "A stale listing");
}

#[test]
fn a_changed_opcode_width_or_fixed_field_is_refused() {
    rejects(
        &GOOD.replace("0x26", "0x27"),
        &[ROW],
        Provenance::WormholeOnly,
        "different opcode",
    );
    rejects(
        &GOOD.replace("(14, 2, \"AddrMod\")", "(14, 1, \"AddrMod\")"),
        &[ROW],
        Provenance::WormholeOnly,
        "changes the width",
    );
    rejects(
        &GOOD.replace("(20, 1, \"0\")", "(21, 1, \"0\")"),
        &[ROW],
        Provenance::WormholeOnly,
        "fixed field",
    );
}

#[test]
fn renamed_fields_are_refused() {
    rejects(
        &GOOD.replace("\"Imm\"", "\"Imm10\""),
        &[ROW],
        Provenance::WormholeOnly,
        "name different fields",
    );
}

/// `FOO` with a `Revert` bit at 18, which the Blackhole layout below drops.
const SPEC_WITH_REVERT: &str = r#"
DIAGRAMS = {
    "FOO": diagram(
        (0, 10, "Imm"),
        (15, 2, "AddrMod"),
        (18, 1, "Revert"),
        (20, 1, "0"),
        (24, 8, "0x26"),
    ),
}
"#;

fn run_with_revert(source: &str, table: &[Measured]) -> Result<(), String> {
    let mut diagrams = bits32::parse(SPEC_WITH_REVERT).unwrap();
    let mut provenance = BTreeMap::from([(
        "FOO".to_string(),
        (Provenance::WormholeOnly, "WH/FOO.md".to_string()),
    )]);
    let mut mnemonics = BTreeMap::new();
    let exists = |f: &str, n: &str| f == "some/test.rs" && n == "measured_it";
    apply(
        source,
        table,
        &exists,
        &[],
        &mut diagrams,
        &mut provenance,
        &mut mnemonics,
    )
}

#[test]
fn a_dropped_field_must_be_listed_with_a_reason() {
    let dropped = |dropped: &'static [(&'static str, &'static str)]| Measured { dropped, ..ROW };
    // GOOD omits `Revert`: accepted only when the row says so, and why.
    run_with_revert(
        GOOD,
        &[dropped(&[("Revert", "its bit is another field's")])],
    )
    .unwrap();
    let err = run_with_revert(GOOD, &[ROW]).unwrap_err();
    assert!(err.contains("name different fields"), "{err}");
    let err = run_with_revert(GOOD, &[dropped(&[("Revert", " ")])]).unwrap_err();
    assert!(err.contains("without saying why"), "{err}");
    let err = run_with_revert(GOOD, &[dropped(&[("Nope", "x")])]).unwrap_err();
    assert!(err.contains("does not have"), "{err}");
}

#[test]
fn a_field_still_drawn_cannot_be_dropped() {
    let row = Measured {
        dropped: &[("Imm", "x")],
        ..ROW
    };
    rejects(GOOD, &[row], Provenance::WormholeOnly, "still draws it");
}

#[test]
fn a_width_change_must_be_listed_and_real() {
    const WIDE: &str = r#"
DIAGRAMS = {
    "FOO_BH": diagram(
        (0, 10, "Imm"),
        (14, 3, "AddrMod"),
        (20, 1, "0"),
        (24, 8, "0x26"),
    ),
}
"#;
    let widened = Measured {
        widened: &["AddrMod"],
        ..ROW
    };
    run(WIDE, &[widened], Provenance::WormholeOnly).unwrap();
    rejects(
        WIDE,
        &[ROW],
        Provenance::WormholeOnly,
        "without listing it as widened",
    );
    let stale = Measured {
        widened: &["AddrMod"],
        ..ROW
    };
    rejects(GOOD, &[stale], Provenance::WormholeOnly, "as wide as");
    let missing = Measured {
        widened: &["Nope"],
        ..ROW
    };
    rejects(WIDE, &[missing], Provenance::WormholeOnly, "no such field");
}

#[test]
fn the_name_must_follow_the_superseded_diagram() {
    let src = GOOD.replace("FOO_BH", "FOO_MEASURED");
    let row = Measured {
        key: "FOO_MEASURED",
        ..ROW
    };
    let mut diagrams = bits32::parse(SPEC).unwrap();
    let mut provenance = BTreeMap::from([(
        "FOO".to_string(),
        (Provenance::WormholeOnly, "p".to_string()),
    )]);
    let err = apply(
        &src,
        &[row],
        &|_, _| true,
        &[],
        &mut diagrams,
        &mut provenance,
        &mut BTreeMap::new(),
    )
    .unwrap_err();
    assert!(err.contains("must be named `FOO_BH`"), "{err}");
}

/// The real table passes its own checks against a synthetic MVMUL shaped like
/// the specification's, and cites gates that exist in this workspace.
#[test]
fn the_real_table_cites_gates_that_exist() {
    let root = crate::util::workspace_root();
    let exists = gate_exists(&root);
    for m in MEASURED {
        for (file, name) in m.evidence {
            assert!(exists(file, name), "{}: {file}::{name} is missing", m.key);
        }
    }
    for c in CORROBORATED {
        for (file, name) in c.evidence {
            assert!(exists(file, name), "{}: {file}::{name} is missing", c.key);
        }
    }
    let parsed = bits32::parse(SOURCE).unwrap();
    assert_eq!(parsed.len(), MEASURED.len());
}

/// The page's words are a second source: a fixed or named field that they put elsewhere
/// is refused.
#[test]
fn a_layout_in_words_must_agree() {
    let d = &bits32::parse(GOOD).unwrap()[0];
    let row = Measured {
        words: &[("Imm", "Number"), ("AddrMod", "AddrMod")],
        ..ROW
    };
    let words = |addr_mod: u8| Worded {
        chips: Chips::BLACKHOLE,
        fields: vec![
            ("Number".into(), 0, 10),
            ("AddrMod".into(), addr_mod, 2),
            ("Zero".into(), 20, 1),
        ],
    };
    agrees_in_words(d, &row, Some(&words(14))).unwrap();
    let err = agrees_in_words(d, &row, Some(&words(15))).unwrap_err();
    assert!(err.contains("disagree with the page's words"), "{err}");
    // A fixed bit the words do not name.
    let mut unnamed = words(14);
    unnamed.fields.pop();
    assert!(agrees_in_words(d, &row, Some(&unnamed)).is_err());
    // A field of ours the row does not pair.
    assert!(agrees_in_words(d, &ROW, Some(&words(14))).is_err());
    // And words that have gone.
    let err = agrees_in_words(d, &row, None).unwrap_err();
    assert!(err.contains("no longer gives it in words"), "{err}");
}

const CORROBORATE: Corroborated = Corroborated {
    key: "FOO",
    fields: &[("AddrMod", 15, 2), ("", 20, 1)],
    narrower: &[],
    evidence: &[("some/test.rs", "measured_it")],
};

fn corroborating(row: Corroborated, prov: Provenance) -> Result<String, String> {
    let diagrams = bits32::parse(SPEC).unwrap();
    let provenance = BTreeMap::from([("FOO".to_string(), (prov, "FOO.md".to_string()))]);
    let exists = |f: &str, n: &str| f == "some/test.rs" && n == "measured_it";
    corroborate(&[row], &exists, &diagrams, &provenance).map(|mut m| m.remove("FOO").unwrap())
}

#[test]
fn a_documented_layout_is_held_to_its_measurement() {
    assert_eq!(
        corroborating(CORROBORATE, Provenance::Blackhole).unwrap(),
        "some/test.rs::measured_it"
    );
    let refuse = |row: Corroborated, prov: Provenance, expected: &str| {
        let err = corroborating(row, prov).unwrap_err();
        assert!(err.contains(expected), "{err}");
    };
    // Drawn one bit from where it was measured, or wider without saying so.
    let moved = Corroborated {
        fields: &[("AddrMod", 14, 2)],
        ..CORROBORATE
    };
    refuse(moved, Provenance::Blackhole, "measured at bit 14");
    let wider = Corroborated {
        fields: &[("AddrMod", 15, 1)],
        ..CORROBORATE
    };
    refuse(wider, Provenance::Blackhole, "2 wide");
    let said = Corroborated {
        fields: &[("AddrMod", 15, 1)],
        narrower: &[("AddrMod", "its second bit")],
        ..CORROBORATE
    };
    corroborating(said, Provenance::Blackhole).unwrap();
    // A claim that it is narrower, when it is not.
    let stale = Corroborated {
        narrower: &[("AddrMod", "x")],
        ..CORROBORATE
    };
    refuse(stale, Provenance::Blackhole, "2 wide");
    // The specification stops documenting it, or the gate goes.
    refuse(CORROBORATE, Provenance::WormholeOnly, "no longer documents");
    let gone = Corroborated {
        evidence: &[("some/test.rs", "deleted")],
        ..CORROBORATE
    };
    refuse(gone, Provenance::Blackhole, "there is no such test");
}
