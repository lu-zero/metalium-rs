//! [`op::LOOP`]: what a block expands to, and what is refused.

#[test]
fn loop_record_validates_expands_and_refuses_malformed() {
    use super::*;
    let at = crate::l1::LISTED.base as u32 + 0x100;
    let header = loop_header(3, 1, 1, 1);
    let deltas = [
        loop_delta_pos(0, 1),
        64,
        loop_delta_pos(0, 2),
        (-16i32) as u32,
        0,
        0,
        0,
        0,
    ];
    let body = [op::COPY_WORDS, at, at + 4096, 4, 4, 4, 0, 0];
    let block = [header, deltas, body];
    let mut seen = [(0u32, 0u32, 0u32); 3];
    let mut idx = 0usize;
    assert_eq!(
        expand_loop(&block, |e, g| {
            seen[idx] = (e[1], e[2], g);
            idx += 1;
            Ok(())
        }),
        Ok(3)
    );
    assert_eq!(idx, 3);
    assert_eq!(
        seen,
        [
            (at, at + 4096, 0),
            (at + 64, at + 4096 - 16, 1),
            (at + 128, at + 4096 - 32, 2),
        ]
    );
    assert_eq!(entry_span(header), 3);
    assert!(Mover::B.permits(op::LOOP));
    assert!(!Mover::NC.permits(op::LOOP));
    assert!(Entry::decode(ALL, header).is_err());

    // Refusals: reps 0/1/>MAX_EXTENT, nonzero reserved header word, word 0 delta,
    // entry_idx >= body_len, forbidden body op, truncated body.
    for bad_reps in [0, 1, record::MAX_EXTENT + 1] {
        let mut b = block;
        b[0][1] = bad_reps;
        assert_eq!(validate_loop(&b), Err(error::RANGE));
    }
    let mut bad_res = block;
    bad_res[0][5] = 1;
    assert_eq!(validate_loop(&bad_res), Err(error::OP));
    let mut bad_w0 = block;
    bad_w0[1][0] = loop_delta_pos(0, 0);
    assert_eq!(validate_loop(&bad_w0), Err(error::RANGE));
    let mut bad_idx = block;
    bad_idx[1][0] = loop_delta_pos(1, 1);
    assert_eq!(validate_loop(&bad_idx), Err(error::RANGE));
    for forbidden in [
        op::LOOP,
        op::CALL,
        op::PAIR_CALL,
        op::PAIR,
        op::BARRIER,
        op::SKIP_IF,
    ] {
        let b = [loop_header(2, 1, 0, 0), [forbidden, 0, 0, 0, 0, 0, 0, 0]];
        assert_eq!(validate_loop(&b), Err(error::OP));
    }
    let nc_write = [loop_header(2, 1, 0, 0), [op::WRITE, 0, 0, 0, 0, 0, 0, 0]];
    assert_eq!(validate_loop(&nc_write), Err(error::DIRECTION));
    assert_eq!(validate_loop(&block[..2]), Err(error::LENGTH));
    let trunc_rec = [
        loop_header(2, 1, 0, 0),
        [record::GATHER, 0, 0, 0, 0, 0, 0, 0],
    ];
    assert_eq!(validate_loop(&trunc_rec), Err(error::LENGTH));
}
