//! Blackhole layouts measured on ttsim or silicon, where the specification has only
//! Wormhole's.
//!
//! The specification's `Bits32.py` is the only encoding source this generator
//! trusts, and for most of the Matrix Unit it draws only Wormhole. Phase 6 found
//! that one of those drawings is wrong for Blackhole: `MVMUL`'s `AddrMod` sits at
//! bits 14..15, not 15..16 (`docs/learnings/ttsim-divergence.md` row 42), so an encoder
//! generated from the Wormhole diagram applies the wrong address modifier and
//! nothing says so.
//!
//! Hand-writing the Blackhole encoder would put a second source of truth beside
//! the generated table. Instead the measurement enters the table *through* the
//! generator, as data with its evidence attached, and is held to rules that keep
//! it honest:
//!
//! * **It supersedes a `WormholeOnly` diagram and nothing else.** A measurement
//!   never overrides documentation. When the specification documents the
//!   instruction for Blackhole, the override is refused, so the day upstream fills
//!   the gap is a build failure that says to reconcile the two -- not a silent
//!   preference for either.
//! * **Only the fields it lists as moved may differ**, and each listed field must
//!   really have moved. Every other field is carried from the Wormhole diagram bit
//!   for bit, and stays exactly as unverified as it was.
//! * **It names the gate that measured it**, and that gate must exist. Deleting the
//!   test deletes the licence for the layout.
//!
//! The superseded Wormhole diagram stays in the table under `wormhole::`, as the
//! specification's own superseded layouts do, so it can still be reached
//! deliberately.

use std::collections::BTreeMap;
use std::path::Path;

use super::bits32;
use super::check;
use super::model::{Diagram, Label};
use super::provenance::Provenance;
use super::syntax::{Chips, Page, Worded};

/// The measured layouts, in `Bits32.py`'s dialect.
pub const SOURCE: &str = include_str!("Bits32_BH.py");

/// One measured layout's credentials.
type FixedBits = (u8, u8, u32);

pub struct Measured {
    /// Key in [`SOURCE`], always `<supersedes>_BH`.
    pub key: &'static str,
    /// The `WormholeOnly` diagram this replaces on Blackhole.
    pub supersedes: &'static str,
    /// Fields whose position differs from the Wormhole diagram's.
    pub moved: &'static [&'static str],
    /// Exact (documented, measured) fixed-mode replacements, with gate evidence.
    pub replaced_fixed: &'static [(FixedBits, FixedBits)],
    /// Required fixed bits measured in positions the Wormhole diagram leaves undrawn.
    pub added_fixed: &'static [(u8, u8, u32)],
    /// Wormhole fields the Blackhole layout does not carry, each with the reason.
    /// A field whose Wormhole bits the evidence showed to hold something else on
    /// Blackhole, and whose own Blackhole position is unknown, is dropped rather
    /// than guessed: an encoder that cannot set it is honest; one that sets a
    /// guessed bit is not.
    pub dropped: &'static [(&'static str, &'static str)],
    /// Fields whose width differs from the Wormhole diagram's. Each must really
    /// have changed width, and the evidence must exercise the bits it gained.
    pub widened: &'static [&'static str],
    /// `(our name, the page's)` of every named field, where the page gives Blackhole's
    /// layout in words: each must sit where the words put it.
    pub words: &'static [(&'static str, &'static str)],
    /// `(file, test function)` pairs that measured the moved fields.
    pub evidence: &'static [(&'static str, &'static str)],
}

pub const MEASURED: &[Measured] = &[
    Measured {
        key: "UNPACR_NOP_SETDVALID_BH",
        supersedes: "UNPACR_NOP_SETDVALID",
        moved: &[],
        // BH uses UNP_CLR_SRC, clear-to-one selection and repurposed format 3
        // to preserve data. The WH fixed mode 7 is a stream-pop on BH.
        replaced_fixed: &[((0, 3, 7), (0, 9, 0x1e9))],
        added_fixed: &[],
        dropped: &[],
        widened: &[],
        words: &[("WhichUnpacker", "WhichUnpacker")],
        evidence: &[
            (
                "crates/tt-tests/tests/step104_unpacker_handover.rs",
                "llk_nonclearing_dvalid_a",
            ),
            (
                "crates/tt-tests/tests/step104_unpacker_handover.rs",
                "llk_nonclearing_dvalid_b",
            ),
        ],
    },
    Measured {
        key: "UNPACR_NOP_ZEROSRC_BH",
        supersedes: "UNPACR_NOP_ZEROSRC",
        moved: &["BothBanks", "WaitLikeUnpacr"],
        replaced_fixed: &[],
        added_fixed: &[],
        dropped: &[],
        // The inherited name is historical: BH uses a two-bit clear-value
        // code, not a negative-infinity flag. Checked APIs expose only zero.
        widened: &["NegativeInfSrcA"],
        words: &[
            ("NegativeInfSrcA", "ClearValue"),
            ("BothBanks", "BothBanks"),
            ("WaitLikeUnpacr", "WaitLikeUnpacr"),
            ("WhichUnpacker", "WhichUnpacker"),
        ],
        evidence: &[
            (
                "crates/tt-tests/tests/step103_source_banks.rs",
                "unpacr_zero_blackhole_bank_and_clear_value_fields",
            ),
            (
                "crates/tt-tests/tests/step103_source_banks.rs",
                "unpacr_zero_waits_on_current_unpacker_bank_with_matrix_bank_held",
            ),
        ],
    },
];

/// A layout the gates measured on Blackhole before the specification drew it, and that it
/// now does. `gen-isa` holds the drawing to the measurement.
pub struct Corroborated {
    /// The diagram that Blackhole uses.
    pub key: &'static str,
    /// `(name, first bit, width)` of what the evidence measured: for a relocated layout the
    /// fields that moved, for one shared with Wormhole every field. A fixed field has no name.
    pub fields: &'static [(&'static str, u8, u8)],
    /// Fields the specification draws wider than was measured, each with what is unmeasured.
    pub narrower: &'static [(&'static str, &'static str)],
    pub evidence: &'static [(&'static str, &'static str)],
}

pub const CORROBORATED: &[Corroborated] = &[
    Corroborated {
        key: "GMPOOL_BH",
        fields: &[("AddrMod", 15, 2), ("ArgMax", 14, 1), ("", 19, 1)],
        narrower: &[("AddrMod", "its third bit, 17: no gate sets it")],
        evidence: &[(
            "crates/tt-tests/tests/step75_fpu_pooling.rs",
            "matrix_pooling_uses_explicit_weights_and_releases_banks",
        )],
    },
    Corroborated {
        key: "GAPOOL_BH",
        fields: &[("AddrMod", 15, 2), ("", 19, 1)],
        narrower: &[("AddrMod", "as `GMPOOL_BH`")],
        evidence: &[(
            "crates/tt-tests/tests/step75_fpu_pooling.rs",
            "matrix_pooling_uses_explicit_weights_and_releases_banks",
        )],
    },
    Corroborated {
        key: "MVMUL_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "mvmul_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "MOVA2D_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/probe_src.rs",
            "mov_to_dst_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "MOVB2D_BH",
        fields: &[("Move4Rows", 13, 1), ("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[
            (
                "crates/tt-tests/tests/probe_src.rs",
                "movb2d_move4_rows_is_bit_13_on_blackhole",
            ),
            (
                "crates/tt-tests/tests/probe_src.rs",
                "mov_to_dst_addr_mod_sits_one_bit_lower_on_blackhole",
            ),
        ],
    },
    Corroborated {
        key: "MOVD2A_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "mov_to_src_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "MOVD2B_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "mov_to_src_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "MOVB2A_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "mov_to_src_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "ELWADD_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[
            (
                "crates/tt-tests/tests/step9_matmul.rs",
                "matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole",
            ),
            (
                "crates/tt-tests/tests/step9_matmul.rs",
                "elw_broadcast_assignment_and_destination_fields",
            ),
            (
                "crates/tt-tests/tests/step90_matrix_eltwise.rs",
                "resident_matrix_arithmetic_and_rhs_broadcasts",
            ),
        ],
    },
    Corroborated {
        key: "ELWSUB_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[
            (
                "crates/tt-tests/tests/step9_matmul.rs",
                "matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole",
            ),
            (
                "crates/tt-tests/tests/step9_matmul.rs",
                "elw_broadcast_assignment_and_destination_fields",
            ),
            (
                "crates/tt-tests/tests/step90_matrix_eltwise.rs",
                "resident_matrix_arithmetic_and_rhs_broadcasts",
            ),
        ],
    },
    Corroborated {
        key: "ELWMUL_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[
            (
                "crates/tt-tests/tests/step9_matmul.rs",
                "matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole",
            ),
            (
                "crates/tt-tests/tests/step9_matmul.rs",
                "elw_broadcast_assignment_and_destination_fields",
            ),
            (
                "crates/tt-tests/tests/step90_matrix_eltwise.rs",
                "resident_matrix_arithmetic_and_rhs_broadcasts",
            ),
        ],
    },
    Corroborated {
        key: "DOTPV_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "MOVDBGA2D_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "SHIFTXB_BH",
        fields: &[("AddrMod", 14, 3)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "shiftxb_addr_mod_sits_one_bit_lower_on_blackhole",
        )],
    },
    Corroborated {
        key: "ZEROACC_BH",
        fields: &[("AddrMod", 14, 3), ("UseDst32b", 18, 1), ("Mode", 19, 2)],
        narrower: &[("Mode", "its third bit, 21: no documented mode reaches it")],
        evidence: &[(
            "crates/tt-tests/tests/step9_matmul.rs",
            "zeroacc_addr_mod_and_use_dst32b_on_blackhole",
        )],
    },
    Corroborated {
        key: "MULDMAREG",
        fields: &[("ResultReg", 12, 6), ("RightReg", 6, 6), ("LeftReg", 0, 6)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step100_scalar_config.rs",
            "scalar_register_and_immediate_semantics",
        )],
    },
    Corroborated {
        key: "ADDDMAREG",
        fields: &[("ResultReg", 12, 6), ("RightReg", 6, 6), ("LeftReg", 0, 6)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step38_gpr_add.rs",
            "adddmareg_adds_two_registers",
        )],
    },
    Corroborated {
        key: "MOP",
        fields: &[("Template", 23, 1), ("Count1", 16, 7), ("MaskLo", 0, 16)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step36_mop.rs",
            "a_mop_expands_as_the_page_models_it",
        )],
    },
    Corroborated {
        key: "MOP_CFG",
        fields: &[("MaskHi", 0, 16)],
        narrower: &[],
        evidence: &[(
            "crates/tt-tests/tests/step36_mop.rs",
            "a_mop_expands_as_the_page_models_it",
        )],
    },
];

/// Hold the specification's drawings to what was measured, and name the gates of each.
///
/// A refusal here means documentation and silicon disagree: one of them is wrong, and which
/// has to be found out before anything is generated.
pub fn corroborate(
    table: &[Corroborated],
    gate_exists: &dyn Fn(&str, &str) -> bool,
    diagrams: &[Diagram],
    provenance: &BTreeMap<String, (Provenance, String)>,
) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    for c in table {
        match provenance.get(c.key) {
            Some((Provenance::Blackhole | Provenance::SharedWithWormhole, _)) => {}
            Some((other, page)) => {
                return Err(format!(
                    "`{}` was measured on Blackhole, and `{page}` now makes it {}: the \
                     specification no longer documents what the gates found",
                    c.key,
                    other.variant_name()
                ))
            }
            None => {
                return Err(format!(
                    "corroborated layout `{}` is not in the table",
                    c.key
                ))
            }
        }
        let d = diagrams
            .iter()
            .find(|d| d.key == c.key)
            .ok_or_else(|| format!("corroborated layout `{}` has no diagram", c.key))?;
        for &(name, first, width) in c.fields {
            let drawn = d
                .fields
                .iter()
                .find(|f| match &f.label {
                    Label::Named { name: n, .. } => n == name,
                    Label::Fixed { .. } => name.is_empty() && f.first_bit == first,
                    Label::Computed { .. } => false,
                })
                .ok_or_else(|| {
                    format!(
                        "`{}` does not draw `{name}`, measured at bit {first}",
                        c.key
                    )
                })?;
            let narrower = c.narrower.iter().any(|(n, _)| *n == name);
            if drawn.first_bit != first || drawn.width < width || (drawn.width != width) != narrower
            {
                return Err(format!(
                    "`{}` draws `{name}` at bit {}, {} wide; it was measured at bit {first}, \
                     {width} wide",
                    c.key, drawn.first_bit, drawn.width
                ));
            }
        }
        out.insert(c.key.to_string(), gates(c.key, c.evidence, gate_exists)?);
    }
    Ok(out)
}

/// The gates of a layout, joined for its documentation. Each must exist.
fn gates(
    key: &str,
    evidence: &[(&str, &str)],
    gate_exists: &dyn Fn(&str, &str) -> bool,
) -> Result<String, String> {
    if evidence.is_empty() {
        return Err(format!("`{key}` names no gate that measured it"));
    }
    for (file, name) in evidence {
        if !gate_exists(file, name) {
            return Err(format!(
                "`{key}` cites `{file}::{name}` as its evidence, and there is no such \
                 test. The layout is only as good as the gate that measured it."
            ));
        }
    }
    Ok(evidence
        .iter()
        .map(|(f, n)| format!("{f}::{n}"))
        .collect::<Vec<_>>()
        .join(", "))
}

/// Does `file` (relative to the workspace root) define `fn name(`?
pub fn gate_exists(root: &Path) -> impl Fn(&str, &str) -> bool + '_ {
    move |file, name| {
        std::fs::read_to_string(root.join(file))
            .map(|text| text.contains(&format!("fn {name}(")))
            .unwrap_or(false)
    }
}

/// Parse `source`, check every entry against `table` and the specification's own
/// diagrams, and fold the measured layouts in: each measured key joins
/// `diagrams`, the diagram it supersedes becomes `SupersededOnBlackhole`, and the
/// measured key takes the superseded one's page and mnemonic.
pub fn apply(
    source: &str,
    table: &[Measured],
    gate_exists: &dyn Fn(&str, &str) -> bool,
    pages: &[Page],
    diagrams: &mut Vec<Diagram>,
    provenance: &mut BTreeMap<String, (Provenance, String)>,
    mnemonics: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    let measured = check::dedupe(bits32::parse(source)?)?;

    for d in &measured {
        if !table.iter().any(|m| m.key == d.key) {
            return Err(format!(
                "measured layout `{}` has no row in `MEASURED`: every measured \
                 layout must say what it supersedes and which gate measured it",
                d.key
            ));
        }
    }
    for m in table {
        let Some(d) = measured.iter().find(|d| d.key == m.key) else {
            return Err(format!(
                "`MEASURED` lists `{}`, which `Bits32_BH.py` does not define",
                m.key
            ));
        };
        if m.key != format!("{}_BH", m.supersedes) {
            return Err(format!(
                "`{}` must be named `{}_BH`, after the diagram it supersedes",
                m.key, m.supersedes
            ));
        }
        if diagrams.iter().any(|s| s.key == m.key) {
            return Err(format!(
                "`{}` is defined by the specification itself; the specification now \
                 documents this layout, so compare it with the measurement and \
                 remove the override",
                m.key
            ));
        }
        let Some(wh) = diagrams.iter().find(|s| s.key == m.supersedes) else {
            return Err(format!(
                "`{}` supersedes `{}`, which the specification does not define",
                m.key, m.supersedes
            ));
        };
        match provenance.get(m.supersedes) {
            Some((Provenance::WormholeOnly, _)) => {}
            Some((other, page)) => {
                return Err(format!(
                    "`{}` is no longer Wormhole-only (it is `{}`, per `{page}`): the \
                     specification now says something about it for Blackhole, so \
                     reconcile that with the measurement and remove the override",
                    m.supersedes,
                    other.variant_name()
                ))
            }
            None => return Err(format!("`{}` has no provenance", m.supersedes)),
        }
        compare(d, wh, m)?;
        agrees_in_words(d, m, words(pages, &provenance[m.supersedes].1))?;
        gates(m.key, m.evidence, gate_exists)?;
    }

    for m in table {
        let d = measured.iter().find(|d| d.key == m.key).unwrap().clone();
        let page = provenance[m.supersedes].1.clone();
        provenance.insert(
            m.supersedes.to_string(),
            (
                Provenance::SupersededOnBlackhole {
                    by: m.key.to_string(),
                },
                page.clone(),
            ),
        );
        let evidence = gates(m.key, m.evidence, gate_exists)?;
        let worded = words(pages, &page).is_some();
        provenance.insert(
            m.key.to_string(),
            (
                Provenance::Measured {
                    evidence,
                    moved: m.moved.iter().map(|s| s.to_string()).collect(),
                    dropped: m.dropped.iter().map(|(s, _)| s.to_string()).collect(),
                    widened: m.widened.iter().map(|s| s.to_string()).collect(),
                    worded,
                },
                page,
            ),
        );
        if let Some(mnemonic) = mnemonics.get(m.supersedes).cloned() {
            mnemonics.insert(m.key.to_string(), mnemonic);
        }
        diagrams.push(d);
    }
    Ok(())
}

/// The layout `page` gives for Blackhole in words, if it does.
fn words<'a>(pages: &'a [Page], page: &str) -> Option<&'a Worded> {
    pages
        .iter()
        .find(|p| p.path == page)?
        .worded
        .iter()
        .find(|w| w.chips.has(Chips::BLACKHOLE))
}

/// Every field of a measured layout sits where the page's words put it, and a fixed one
/// covers only bits the words name.
fn agrees_in_words(d: &Diagram, m: &Measured, words: Option<&Worded>) -> Result<(), String> {
    let Some(words) = words else {
        return match m.words {
            [] => Ok(()),
            _ => Err(format!("`{}`: its page no longer gives it in words", m.key)),
        };
    };
    let mask = |first: u8, width: u8| (((1u64 << width) - 1) << first) as u32;
    let all = words
        .fields
        .iter()
        .fold(0, |a, (_, first, width)| a | mask(*first, *width));
    for f in &d.fields {
        let ok = match &f.label {
            Label::Named { name, .. } => {
                let theirs = m.words.iter().find(|(ours, _)| ours == name);
                theirs.is_some_and(|(_, theirs)| {
                    words
                        .fields
                        .iter()
                        .any(|w| w.0 == *theirs && (w.1, w.2) == (f.first_bit, f.width))
                })
            }
            _ => f.first_bit == 24 || f.mask() & !all == 0,
        };
        if !ok {
            return Err(format!(
                "`{}`: bits {}..={} disagree with the page's words {:?}",
                m.key,
                f.first_bit,
                f.last_bit(),
                words.fields
            ));
        }
    }
    Ok(())
}

/// The measured layout must be the Wormhole one with exactly `m.moved` relocated.
fn compare(measured: &Diagram, wh: &Diagram, m: &Measured) -> Result<(), String> {
    if measured.nbits != wh.nbits {
        return Err(format!(
            "`{}` and `{}` differ in width",
            m.key, m.supersedes
        ));
    }
    if measured.opcode_field().map(|f| &f.label) != wh.opcode_field().map(|f| &f.label) {
        return Err(format!(
            "`{}` has a different opcode from `{}`; a measured layout relocates \
             fields of one instruction, it does not define a new one",
            m.key, m.supersedes
        ));
    }
    let named = |d: &Diagram| -> BTreeMap<String, (u8, u8)> {
        d.fields
            .iter()
            .filter_map(|f| match &f.label {
                Label::Named { name, .. } => Some((name.clone(), (f.first_bit, f.width))),
                _ => None,
            })
            .collect()
    };
    let fixed = |d: &Diagram| -> Vec<(u8, u8, u32)> {
        d.fields
            .iter()
            .filter_map(|f| match &f.label {
                Label::Fixed { value } => Some((f.first_bit, f.width, *value)),
                _ => None,
            })
            .collect()
    };
    let mut expected_fixed = fixed(wh);
    // Fixed modes can also differ between architectures. Each replacement
    // must name an exact documented field and may occupy only its old bits or
    // undrawn bits; carried named fields and opcode bits remain protected.
    for &(before, after) in m.replaced_fixed {
        let Some(index) = expected_fixed.iter().position(|f| *f == before) else {
            return Err(format!("`{}` replaces an absent fixed field", m.key));
        };
        let (first, width, value) = after;
        if width == 0 || width >= 32 || first as u32 + width as u32 > 32 || value >= (1u32 << width)
        {
            return Err(format!(
                "`{}` has an invalid replacement fixed field",
                m.key
            ));
        }
        let old_mask = ((1u32 << before.1) - 1) << before.0;
        let new_mask = ((1u32 << width) - 1) << first;
        if before.0 >= 24 || new_mask & !(wh.undrawn() | old_mask) != 0 {
            return Err(format!(
                "`{}` replaces a fixed field over protected bits",
                m.key
            ));
        }
        expected_fixed[index] = after;
    }
    for &(first, width, value) in m.added_fixed {
        if width == 0 || width >= 32 || first as u32 + width as u32 > 32 || value >= (1u32 << width)
        {
            return Err(format!("`{}` has an invalid added fixed field", m.key));
        }
        let mask = ((1u32 << width) - 1) << first;
        if wh.undrawn() & mask != mask {
            return Err(format!(
                "`{}` adds a fixed field over documented bits",
                m.key
            ));
        }
        expected_fixed.push((first, width, value));
    }
    expected_fixed.sort_unstable();
    let mut actual_fixed = fixed(measured);
    actual_fixed.sort_unstable();
    if actual_fixed != expected_fixed {
        return Err(format!(
            "`{}` changes a fixed field of `{}` without an exact measurement credential",
            m.key, m.supersedes
        ));
    }
    let (a, mut b) = (named(measured), named(wh));
    for (name, why) in m.dropped {
        if why.trim().is_empty() {
            return Err(format!("`{}` drops `{name}` without saying why", m.key));
        }
        if a.contains_key(*name) {
            return Err(format!(
                "`{}` lists `{name}` as dropped, but still draws it",
                m.key
            ));
        }
        if b.remove(*name).is_none() {
            return Err(format!(
                "`{}` drops `{name}`, which `{}` does not have",
                m.key, m.supersedes
            ));
        }
    }
    if a.keys().ne(b.keys()) {
        return Err(format!(
            "`{}` and `{}` name different fields: {:?} against {:?}",
            m.key,
            m.supersedes,
            a.keys().collect::<Vec<_>>(),
            b.keys().collect::<Vec<_>>()
        ));
    }
    for name in m.moved {
        if !a.contains_key(*name) {
            return Err(format!(
                "`{}` lists `{name}` as moved, but has no such field",
                m.key
            ));
        }
    }
    for name in m.widened {
        if !a.contains_key(*name) {
            return Err(format!(
                "`{}` lists `{name}` as widened, but has no such field",
                m.key
            ));
        }
    }
    for (name, (bit, width)) in &a {
        let (wh_bit, wh_width) = b[name];
        match (m.widened.contains(&name.as_str()), *width == wh_width) {
            (false, false) => {
                return Err(format!(
                    "`{}` changes the width of `{name}` without listing it as widened",
                    m.key
                ))
            }
            (true, true) => {
                return Err(format!(
                    "`{}` lists `{name}` as widened, but it is as wide as in `{}`",
                    m.key, m.supersedes
                ))
            }
            _ => {}
        }
        let listed = m.moved.contains(&name.as_str());
        match (listed, *bit == wh_bit) {
            (true, true) => {
                return Err(format!(
                    "`{}` lists `{name}` as moved, but it sits where `{}` has it. A \
                     stale listing claims a measurement that no longer applies.",
                    m.key, m.supersedes
                ))
            }
            (false, false) => {
                return Err(format!(
                    "`{}` moves `{name}` from bit {wh_bit} to bit {bit} without listing \
                     it as moved; every relocation must be one the evidence measured",
                    m.key
                ))
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
