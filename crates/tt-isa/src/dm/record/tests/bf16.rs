//! Tensors in BF16 slots: which records take them.

use super::*;

use crate::dm::error::RANGE;

/// `x` with BF16 slots ([`TensorRef::slot`]).
fn bf16(x: TensorRef) -> TensorRef {
    TensorRef {
        slot: BF16_TILE_SLOT as u32,
        ..x
    }
}

fn entries<const READS: bool>(rec: &[[u32; 8]]) -> Result<Vec<[u32; 8]>, u32> {
    let mut out = Vec::new();
    let push = |e| {
        out.push(e);
        Ok(())
    };
    if READS {
        expand_reads(rec, |_| 0, push)?;
    } else {
        expand_writes(rec, |_| 0, push)?;
    }
    Ok(out)
}

#[test]
fn a_tensor_ref_names_its_slot_and_refuses_any_other() {
    let x = bf16(t(3, 5));
    assert_eq!(x.encode()[0][6], BF16_TILE_SLOT as u32);
    assert_eq!(TensorRef::decode(x.encode()), Ok(x));
    assert_eq!(t(3, 5).encode()[0][6], 0, "an FP32 reference is unchanged");
    for bad in [1, 2048, TILE_SLOT as u32, 1088] {
        let mut w = x.encode();
        w[0][6] = bad;
        assert_eq!(TensorRef::decode(w), Err(RANGE), "slot {bad}");
    }
    let mut by_col = x.encode();
    by_col[0][4] = REF_BY_COLUMN;
    by_col[0][5] = 2;
    assert_eq!(TensorRef::decode(by_col), Err(RANGE), "BF16 laid by column");
}

#[test]
fn a_run_steps_and_sizes_bf16_slots_as_their_own() {
    // Tiles 2..7 of a [2, 5]-tile tensor over 3 channels: the same channels and slot numbers
    // as an FP32 tensor's, 2,112 bytes apart in GDDR and read whole; L1 keeps TILE_SLOT apart.
    let (fp32, half) = (t(3, 5), bf16(t(3, 5)));
    let run = |x: &TensorRef, op: u32| {
        let [x0, x1] = x.encode();
        [[op, 2, 5, 0x2_0000, 0, 5, 0, 0], x0, x1]
    };
    let wide = entries::<true>(&run(&fp32, READ_RUN)).unwrap();
    let narrow = entries::<true>(&run(&half, READ_RUN)).unwrap();
    assert_eq!(narrow.len(), 5);
    for (n, (w, b)) in wide.iter().zip(&narrow).enumerate() {
        let tile = 2 + n as u32;
        let (slot, c) = (tile / 3, tile % 3);
        assert_eq!(b[1], w[1], "channel of tile {tile}");
        assert_eq!(w[3], fp32.base[c as usize] + slot * TILE_SLOT as u32);
        assert_eq!(b[3], half.base[c as usize] + slot * BF16_TILE_SLOT as u32);
        assert_eq!(b[4], w[4], "L1 slot of tile {tile}");
        assert_eq!((w[5], b[5]), (TILE_SLOT as u32, BF16_TILE_SLOT as u32));
    }
    // A write moves the data, 2,048 bytes of it, to the same places.
    let writes = entries::<false>(&run(&half, WRITE_RUN)).unwrap();
    for (w, r) in writes.iter().zip(&narrow) {
        assert_eq!(
            (w[0], w[3], w[5]),
            (op::WRITE, r[3] + TILE_DATA as u32, 2048)
        );
    }
    // A row broadcast and a column read as it lies are plain reads: taken.
    for flags in [1, 2 | 16] {
        let mut rec = run(&half, READ_RUN);
        rec[0][4] = flags;
        assert!(entries::<true>(&rec).is_ok(), "flags {flags}");
    }
    // The moves on FP32 datums are not.
    for flags in [2, 8] {
        let mut rec = run(&half, READ_RUN);
        rec[0][4] = flags;
        assert_eq!(entries::<true>(&rec), Err(RANGE), "flags {flags}");
    }
}

#[test]
fn a_scatter_writes_a_bf16_tiles_data_into_its_own_slot() {
    let c = bf16(t(2, 4));
    let [c0, c1] = c.encode();
    let rec = [[SCATTER, 0x2_0000, TILE_SLOT as u32, 1, 1, 1, 2, 0], c0, c1];
    let writes = entries::<false>(&rec).unwrap();
    // Tiles (1, 1) and (1, 2): tile 5 and 6, slots 2 and 3 on channels 1 and 0.
    let want = [(1, 2, 0x2_0000), (0, 3, 0x2_0000 + TILE_SLOT as u32)];
    assert_eq!(writes.len(), 2);
    for (w, (ch, slot, from)) in writes.iter().zip(want) {
        let at = c.base[ch as usize] + slot * BF16_TILE_SLOT as u32 + TILE_DATA as u32;
        assert_eq!(
            [w[0], w[1], w[3], w[4], w[5]],
            [op::WRITE, ch, at, from, 2048]
        );
    }
}

#[test]
fn records_that_move_fp32_tiles_refuse_bf16_slots() {
    let half = bf16(t(2, 2));
    let [x0, x1] = half.encode();
    for head in [
        [SELECT_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
        [SCATTER_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
    ] {
        assert_eq!(
            expand(&[head, x0, x1], |_| Ok(())),
            Err(RANGE),
            "op {:#x}",
            head[0]
        );
    }
    // A gather's operand: a BF16 slot needs the BF16 format flag.
    let fp32 = b_gather(0, 2, 0, 2, &half, false);
    assert_eq!(expanded_reads(&fp32), Err(RANGE), "an FP32 B in BF16 slots");
    let named = b_gather(GATHER_B_BF16, 2, 0, 2, &half, false);
    let unnamed = b_gather(GATHER_B_BF16, 2, 0, 2, &t(2, 2), false);
    assert_eq!(expanded_reads(&named), expanded_reads(&unnamed));
    assert!(expanded_reads(&named).is_ok());
}
