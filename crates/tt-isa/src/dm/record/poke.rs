//! [`POKE_RUN`]: a run of words for a role's mailbox.

/// A run of consecutive words of one role's mailbox: `[POKE_RUN, address,
/// count, v0, v1, v2, v3, v4]` + `[v5, ..., v12]`, `count` in
/// `1..=`[`POKE_RUN_MAX`], the values past `count` zero. The same words
/// [`crate::dm::op::POKE`] writes one at a time and in the same order, so a descriptor
/// goes in two records (the live handshake words, `generation` and `ack`,
/// divide it) instead of seventeen entries, each of which fences. Neither a
/// GDDR read nor a write: RISCV B runs it, NC refuses it as a direction it
/// does not serve.
pub const POKE_RUN: u32 = 0x19;
/// Words one [`POKE_RUN`] carries: five in its header, eight in the entry after it.
pub const POKE_RUN_MAX: usize = 13;

/// A [`POKE_RUN`] of `values` into the words from `address`, which the caller
/// has checked is a role mailbox's (`Entry::decode` refuses what is not, of
/// every word the record expands to).
///
/// # Panics
/// If `values` is empty or longer than [`POKE_RUN_MAX`].
pub fn poke_run(address: u32, values: &[u32]) -> [[u32; 8]; 2] {
    assert!(
        !values.is_empty() && values.len() <= POKE_RUN_MAX,
        "a POKE_RUN carries 1..={POKE_RUN_MAX} words, not {}",
        values.len()
    );
    let mut rec = [[0u32; 8]; 2];
    rec[0][0] = POKE_RUN;
    rec[0][1] = address;
    rec[0][2] = values.len() as u32;
    for (k, &v) in values.iter().enumerate() {
        let (entry, slot) = if k < 5 { (0, 3 + k) } else { (1, k - 5) };
        rec[entry][slot] = v;
    }
    rec
}

/// The `k`th word a [`POKE_RUN`] carries, by the layout [`poke_run`] writes.
#[inline(always)]
pub const fn poke_run_word(rec: &[[u32; 8]], k: usize) -> u32 {
    if k < 5 {
        rec[0][3 + k]
    } else {
        rec[1][k - 5]
    }
}
