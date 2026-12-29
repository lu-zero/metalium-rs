use super::*;

/// The POKEs a record expands to, or the error.
fn poked(rec: &[[u32; 8]; 2]) -> Result<Vec<(u32, u32)>, u32> {
    let mut got = Vec::new();
    expand(rec, |e| {
        assert_eq!(e[0], op::POKE);
        assert_eq!(&e[3..], &[0; 5], "a POKE carries nothing past its value");
        got.push((e[1], e[2]));
        Ok(())
    })?;
    Ok(got)
}

/// The mailbox of role 1, whose words are the ones a trace pokes.
fn mailbox_word(k: u32) -> u32 {
    (crate::mailbox::role::Mailbox::of(1).base() + 0x1C + 4 * k as u64) as u32
}

#[test]
fn a_poke_run_expands_to_the_pokes_it_was_built_from() {
    for count in 1..=POKE_RUN_MAX {
        let values: Vec<u32> = (0..count as u32).map(|k| 0xA000_0000 + k).collect();
        let at = mailbox_word(0);
        let rec = poke_run(at, &values);
        assert_eq!(len(rec[0][0]), rec.len());
        let want: Vec<(u32, u32)> = values
            .iter()
            .enumerate()
            .map(|(k, &v)| (at + 4 * k as u32, v))
            .collect();
        assert_eq!(poked(&rec).unwrap(), want, "{count} words");
    }
}

#[test]
fn a_poke_run_is_refused_for_a_count_or_a_stray_word_the_pokes_would_not_have() {
    let at = mailbox_word(0);
    let mut rec = poke_run(at, &[1, 2, 3]);
    assert!(poked(&rec).is_ok());
    // A value past the count: the card's own loop would not write it, so the
    // record is not one the host built.
    let mut stray = rec;
    stray[0][6] = 9;
    assert_eq!(poked(&stray), Err(super::super::error::OP));
    let mut stray = rec;
    stray[1][7] = 9;
    assert_eq!(poked(&stray), Err(super::super::error::OP));
    for count in [0, POKE_RUN_MAX as u32 + 1, u32::MAX] {
        rec[0][2] = count;
        assert_eq!(
            poked(&rec),
            Err(super::super::error::RANGE),
            "count {count}"
        );
    }
}

#[test]
fn a_poke_run_outside_a_role_mailbox_is_refused_word_by_word() {
    let usable = 0xFF;
    let decode = |rec: &[[u32; 8]; 2]| -> Result<(), u32> {
        expand(rec, |e| super::super::Entry::decode(usable, e).map(|_| ()))
    };
    // The last word of role 2's mailbox: in, and one word past it: out.
    let last =
        (crate::mailbox::role::Mailbox::of(2).base() + crate::mailbox::MAILBOX_SIZE - 4) as u32;
    assert!(decode(&poke_run(last, &[7])).is_ok());
    assert!(decode(&poke_run(last + 4, &[7])).is_err());
    // A run that starts inside and runs past the end is refused, though its
    // first word is pokeable.
    assert!(decode(&poke_run(last - 4, &[7, 7])).is_ok());
    assert!(decode(&poke_run(last, &[7, 7])).is_err());
    // The mover's own mailbox and L1 are not pokeable at all.
    assert!(decode(&poke_run(0x2_0000, &[7, 7])).is_err());
}

#[test]
fn only_the_reader_runs_a_poke_run() {
    let rec = poke_run(mailbox_word(0), &[1, 2]);
    assert_eq!(direction(POKE_RUN), None);
    assert!(super::super::Mover::B.permits(POKE_RUN));
    assert!(!super::super::Mover::NC.permits(POKE_RUN));
    assert_eq!(
        expand_writes(&rec, |_| 0, |_| Ok(())),
        Err(super::super::error::DIRECTION)
    );
    assert!(expand_reads(&rec, &mut |_| 0, |_| Ok(())).is_ok());
}
