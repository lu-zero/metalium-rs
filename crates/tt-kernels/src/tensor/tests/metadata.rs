//! The transfer batches of constants.

use tt_isa::dm::op;
use tt_isa::dram::Dram;

use crate::tensor::alloc::DramAlloc;
use crate::tensor::metadata::metadata;
use crate::tensor::work::{Step, TransferBatch, TRANSFER_SIDE_MAX};
use crate::tensor::Elem;

/// The transfer batches of `metadata` for one `rows x cols` of `bits`, and how many words
/// (single-word copies) they move.
fn metadata_batches(bits: &[u32], dims: [usize; 2]) -> (Vec<TransferBatch>, usize) {
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let work = metadata(&mut alloc, bits, dims, Elem::F32).unwrap();
    let batches: Vec<_> = work
        .jobs
        .into_iter()
        .flatten()
        .flat_map(|step| match step {
            Step::Transfer { batches, .. } => batches,
            _ => unreachable!("metadata is transfers"),
        })
        .collect();
    let words = batches
        .iter()
        .flat_map(|b| &b.read)
        .filter(|e| e[0] == op::COPY_WORDS && e[3] == 1)
        .count();
    (batches, words)
}

/// A tile of constants that all differ costs a fill and a copy each: batching by word count
/// alone overran a packet ("a transfer batch of resident metadata is too long"), which
/// panicked the server thread. A tile of one value still batches 200 words at a time.
#[test]
fn metadata_batches_fit_a_packet_however_many_words_differ() {
    let different: Vec<u32> = (0..1024).map(|i| 0x3f80_0000 + i * 7919).collect();
    let (batches, words) = metadata_batches(&different, [32, 32]);
    assert_eq!(words, 1024);
    assert!(batches.len() > 6, "all-different words need more batches");
    for b in &batches {
        assert!(b.read.len() <= TRANSFER_SIDE_MAX && b.write.len() <= TRANSFER_SIDE_MAX);
    }
    let (batches, words) = metadata_batches(&[0x3f80_0000; 1024], [32, 32]);
    assert_eq!((words, batches.len()), (1024, 6));
}
