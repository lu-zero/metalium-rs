//! `cargo xtask card-reset`.

use std::path::Path;

use crate::util::workspace_root;

/// `cargo xtask card-reset [--dry-run]` (also `reset-cards`): reset the cards the job's lock holds
/// (`TT_LOCK_PCI`, set by tt-lock.sh) and no other, in ONE call of tt-smi (`TT_SMI`, else
/// `~/.tenstorrent-venv/bin/tt-smi`, else `tt-smi` on the path). Refused without a lock: a reset of
/// a card another job holds kills that job.
///
/// Under the lock of both cards it then checks the links between them ([`crate::card_links`]):
/// every end of the first two links must expect TT-link sequence number 0, read by
/// `crates/tt-kmd/examples/link_seq.rs` (built before the reset) and printed; while an end does
/// not, the reset is repeated at most twice more as card 0, then card 1, a call each
/// ([`crate::card_links::reset_calls`]), then refused by name. Under one card's lock the card is reset
/// alone and its links are not read (the other card belongs to another job).
pub fn card_reset(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") || args.iter().any(|a| a != "--dry-run") {
        return Err(
            "usage: cargo xtask card-reset [--dry-run]\n\n  Resets the cards the \
                    job's card lock holds (TT_LOCK_PCI, set by tt-lock.sh 0|1|all), and no other, \
                    in one tt-smi call;\n  under tt-lock.sh all it then checks that every end of \
                    the two cards' links expects TT-link sequence 0,\n  resetting again at most \
                    twice more (card 0, then card 1, a call each)."
                .into(),
        );
    }
    let lock = std::env::var("TT_LOCK_CARD").ok();
    let pci = std::env::var("TT_LOCK_PCI").ok();
    let cmd = reset_command(lock.as_deref(), pci.as_deref())?;
    let smi = std::env::var("TT_SMI").ok().unwrap_or_else(|| {
        let venv = std::env::var("HOME").unwrap_or_default() + "/.tenstorrent-venv/bin/tt-smi";
        if Path::new(&venv).exists() {
            venv
        } else {
            "tt-smi".into()
        }
    });
    let both = lock.as_deref() == Some("all");
    let bdfs: Vec<String> = cmd[1..].to_vec();
    let build = [
        "build",
        "--release",
        "-q",
        "-p",
        "tt-kmd",
        "--features",
        "dev-lock",
        "--example",
        "link_seq",
    ];
    let read: Vec<String> = [
        "run",
        "--release",
        "-q",
        "-p",
        "tt-kmd",
        "--features",
        "dev-lock",
    ]
    .iter()
    .chain(&["--example", "link_seq", "--"])
    .map(|s| s.to_string())
    .chain(bdfs.iter().cloned())
    .collect();
    println!("card-reset: first {smi} {}", cmd.join(" "));
    if both {
        println!(
            "card-reset: then cargo {}; while an end does not expect 0, at most twice more: \
             {smi} -r {}, then {smi} -r {}, and the read again",
            read.join(" "),
            bdfs[0],
            bdfs[1]
        );
    } else {
        println!(
            "card-reset: one card's lock: its links are not read. A mesh needs both cards reset \
             in one call (tt-lock.sh all cargo xtask card-reset): the other card's ends still \
             expect this card's old TT-link sequence numbers, and Mesh::new refuses the links"
        );
    }
    if args.iter().any(|a| a == "--dry-run") {
        return Ok(());
    }
    let root = workspace_root();
    if both {
        let status = std::process::Command::new("cargo")
            .args(build)
            .current_dir(&root)
            .status()
            .map_err(|e| format!("cargo build of link_seq: {e}"))?;
        if !status.success() {
            return Err(format!("cargo {}: {status}", build.join(" ")));
        }
    }
    let reset = |attempt: u32| {
        for call in crate::card_links::reset_calls(attempt, &bdfs) {
            println!("card-reset: reset {attempt}: {smi} {}", call.join(" "));
            let status = std::process::Command::new(&smi)
                .args(&call)
                .status()
                .map_err(|e| format!("{smi}: {e}"))?;
            if !status.success() {
                return Err(format!("{smi} {}: {status}", call.join(" ")));
            }
        }
        Ok(())
    };
    if !both {
        reset(1)?;
        println!(
            "card-reset: one card reset alone: the other card may now hold old packets; the next \
             two-card job must run cargo xtask card-reset under tt-lock.sh all"
        );
        return Ok(());
    }
    let check = || {
        let out = std::process::Command::new("cargo")
            .args(&read)
            .current_dir(&root)
            .output()
            .map_err(|e| format!("link_seq: {e}"))?;
        let text = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() {
            return Err(format!(
                "link_seq failed ({}): {}{}",
                out.status,
                text.trim(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let read = crate::card_links::parse(&text)?;
        println!(
            "card-reset: read: {} links up; {}",
            read.links,
            crate::card_links::summary(&read)
        );
        crate::card_links::verdict(&read)
    };
    let (summary, retries) = crate::card_links::reset_until_fresh(reset, check)?;
    println!("card-reset: all four ends at 0 after {retries} retries ({summary})");
    Ok(())
}

/// tt-smi's arguments resetting the PCI functions `pci` names, which must be the lock's cards.
pub(super) fn reset_command(lock: Option<&str>, pci: Option<&str>) -> Result<Vec<String>, String> {
    let (Some(lock), Some(pci)) = (lock, pci) else {
        return Err(
            "no card lock (TT_LOCK_CARD, TT_LOCK_PCI unset): reset only under \
                    tt-lock.sh 0|1|all, and only its cards"
                .into(),
        );
    };
    let functions: Vec<&str> = pci.split_whitespace().collect();
    let want = if lock == "all" { 2 } else { 1 };
    if functions.len() != want
        || !functions.iter().all(|f| {
            f.len() == 12
                && f.chars()
                    .all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.')
        })
    {
        return Err(format!(
            "TT_LOCK_PCI={pci:?} does not name the {want} PCI function(s) of TT_LOCK_CARD={lock}"
        ));
    }
    let mut out = vec!["-r".to_string()];
    out.extend(functions.iter().map(|f| f.to_string()));
    Ok(out)
}
