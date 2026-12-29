//! How a product reads its operands: what it holds, reuses, streams and blocks.

use crate::tensor::DramTensor;

/// How a GDDR matmul reads `A` ([`matmul_dram_limited`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reads<'a> {
    /// `A`'s last tile row is read as only its [`thin_rows`] (off, whole tiles: the output's
    /// padding rows are then what `A`'s held).
    pub thin: bool,
    /// A unit's later blocks of the same `A` rows do not read it again
    /// ([`record::GATHER_A_RESIDENT`]): with `K` whole under [`Staging::Slots`], `A` is at the
    /// same slots for every block.
    pub resident_a: bool,
    /// A transposed `B` is transposed by the kernel's unpacker (`tile_op::matmul::Plan::unpack_b`).
    pub unpack_b: bool,
    /// `A` (one row) as [`pack_row`] laid it out, `[K / 32, 32]`: each block reads its
    /// `K / 1024` tiles instead of a thin read a `K` tile (`tile_op::matmul::Plan::packed_a`).
    /// The tensor, not only its reference: the product reads it, and not `A`, from GDDR, which
    /// its description says ([`crate::graph::OpDesc`]).
    pub packed_a: Option<&'a DramTensor>,
    /// `A`'s few rows stacked ([`stack_rows`]), which a product streamed in one-tile-row blocks
    /// reads instead.
    pub stacked_a: Option<&'a DramTensor>,
    /// With `packed_a`, each output column's `K` in chunks the mover reads while the kernel
    /// computes the chunk before (`tile_op::matmul::Schedule::Stream`).
    pub stream_k: bool,
    /// A streamed product's columns may be prefetched too ([`matmul_dram_prefetching`]).
    pub stream_prefetch: bool,
    /// The most prefetching units a product takes, its `K` whole and streamed: a streamed
    /// column reads only its first chunks ahead, so the two kinds want different counts.
    pub prefetch_units: [usize; 2],
    /// Whether a product of several tile rows runs as 2-D blocks with `K` streamed
    /// ([`BlockStream`]).
    pub block_stream: BlockStream,
    /// Whether a blocked product's units share their reads of `A`, and of `B` ([`Reuse`]).
    pub reuse: Reuse,
    /// How the result is packed (`tile_op::matmul()`): FP32, or a BF16 result (roadmap W1).
    pub out: crate::matmul::Out,
}

/// Whether the units of a product of 2-D blocks with `K` streamed ([`BlockStream`]) that read
/// the same strip of `A`, or of `B`, share its reads (X4, H1; `crate::tile_op::reuse`). Bit for
/// bit the unshared product: the copies only move bytes into the slots a read would fill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Reuse {
    /// Each unit reads its own strips.
    #[default]
    Off,
    /// At most `holders` units of a group read a strip of `A` from GDDR, and the others copy it
    /// from one of them (`op::READ_L1`, credited both ways). With `b_holders`, `B`'s strips too:
    /// at most that many units of a column group read one, the groups are one size, and the
    /// units past them run nothing (`crate::tile_op::distribute::Shared`).
    Pull {
        holders: usize,
        b_holders: Option<usize>,
    },
    /// Where a measurement chose it ([`BlockStream::Measured`]); unmeasured, nothing is shared
    /// (`crate::tile_op::reuse::share`).
    Auto,
    /// The units are a grid of rows (consecutive units on one tile row, the first row's width),
    /// each grid row a group of the deal and each column of it a column group: the first unit
    /// of a grid row reads its strips of `A` from GDDR and multicasts them along the row, the
    /// first grid row's units read the strips of `B` and multicast them down their columns
    /// (`op::WRITE_L1_MCAST`, credited both ways; roadmap W2, `crate::tile_op::multicast`).
    /// `a` and `b` say which operands are shared.
    Multicast { a: bool, b: bool },
}

impl Reuse {
    /// `TT_OPERAND_REUSE`: `off`, `auto`, `pull`, `pull:<holders>` (one by default) or
    /// `pull:<holders>,<b_holders>` (`B` shared too), or `mcast` / `mcast:a|b|ab`
    /// ([`Reuse::Multicast`], both operands by default); [`Reuse::Auto`] when unset, the session's
    /// default since F4b.2 (a measured choice pulls `A` where it gains; nothing else shares).
    pub fn from_env() -> Self {
        match std::env::var("TT_OPERAND_REUSE") {
            Err(_) => Reuse::Auto,
            Ok(v) => v
                .parse()
                .unwrap_or_else(|e| panic!("TT_OPERAND_REUSE={v}: {e}")),
        }
    }
}

impl std::str::FromStr for Reuse {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.split_once(':') {
            None if s == "off" || s == "0" => Ok(Reuse::Off),
            None if s == "auto" => Ok(Reuse::Auto),
            None if s == "pull" => Ok(Reuse::Pull {
                holders: 1,
                b_holders: None,
            }),
            None if s == "mcast" => Ok(Reuse::Multicast { a: true, b: true }),
            Some(("mcast", which)) => match which {
                "a" => Ok(Reuse::Multicast { a: true, b: false }),
                "b" => Ok(Reuse::Multicast { a: false, b: true }),
                "ab" => Ok(Reuse::Multicast { a: true, b: true }),
                _ => Err(format!("`mcast:{which}`: expected `a`, `b` or `ab`")),
            },
            Some(("pull", h)) => {
                let count = |c: &str| match c.trim().parse::<usize>() {
                    Ok(n) if n > 0 => Ok(n),
                    _ => Err(format!("`pull:{h}`: expected positive holder counts")),
                };
                match h.split_once(',') {
                    None => Ok(Reuse::Pull {
                        holders: count(h)?,
                        b_holders: None,
                    }),
                    Some((a, b)) => Ok(Reuse::Pull {
                        holders: count(a)?,
                        b_holders: Some(count(b)?),
                    }),
                }
            }
            _ => Err(format!(
                "expected `off`, `auto`, `pull`, `pull:<holders>`, `pull:<holders>,<b_holders>`, \
                 `mcast` or `mcast:a|b|ab`, not `{s}`"
            )),
        }
    }
}

/// Whether a GDDR product of at least two tile rows runs as `[mb, nb]` blocks of output tiles,
/// each job streaming `K` in chunks of at most `kq` tiles and reading its `A` and `B` strips once
/// (`tile_op::matmul::Schedule::BlockStream`, `docs/guide/matmul.md`). Bit for bit the
/// other paths: each output tile's `K` chain is the same, in the same order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlockStream {
    /// Never.
    Off,
    /// Where [`block_stream_plan`] finds a shape whose modelled time beats the other paths'.
    #[default]
    Auto,
    /// Always where the product allows one, with this `[mb, kq, nb]` (each clamped to the
    /// product): a gate's or a sweep's.
    Fixed([usize; 3]),
    /// In a trace, where [`BlockStream::Auto`] blocks a product: the block and the operand reuse
    /// timed fastest on the card the first time a capture plans the product's question
    /// ([`BlockQuestion`], `Session::matmul_dram`, the capture paused for it), from
    /// [`block_stream_candidates`] and a climb ([`block_stream_neighbours`]). An eager product,
    /// and one nothing was measured for, runs [`BlockStream::Auto`]'s: what is timed is a product
    /// inside a trace, and an eager one also pays its planning every call. Bit for bit
    /// [`BlockStream::Auto`]'s product: every candidate is.
    Measured,
}

impl BlockStream {
    /// `TT_MATMUL_BLOCK`: `off`, `auto`, `measured` or `mb,kq,nb`; [`BlockStream::Measured`] when
    /// unset, the session's default since F4b.2 (on ttsim and in eager products, `Auto`'s block).
    pub fn from_env() -> Self {
        match std::env::var("TT_MATMUL_BLOCK") {
            Err(_) => BlockStream::Measured,
            Ok(v) => v
                .parse()
                .unwrap_or_else(|e| panic!("TT_MATMUL_BLOCK={v}: {e}")),
        }
    }
}

impl std::str::FromStr for BlockStream {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "off" | "0" => Ok(BlockStream::Off),
            "auto" | "1" => Ok(BlockStream::Auto),
            "measured" => Ok(BlockStream::Measured),
            _ => {
                let parts: Vec<usize> = s
                    .split(',')
                    .map(|p| p.trim().parse::<usize>())
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|e| {
                        format!("expected `off`, `auto`, `measured` or `mb,kq,nb`: {e}")
                    })?;
                match parts[..] {
                    [mb, kq, nb] if mb > 0 && kq > 0 && nb > 0 => {
                        Ok(BlockStream::Fixed([mb, kq, nb]))
                    }
                    _ => Err(
                        "expected `off`, `auto`, `measured` or three positive `mb,kq,nb`".into(),
                    ),
                }
            }
        }
    }
}

/// The rows of `op(A)`'s last tile row a matmul reads when it reads only what
/// it uses ([`record::gather_rows`]): `m % 32` when that is 1..=16 and `A` is
/// not transposed, otherwise 0 (whole tiles). An `m = 1` decode product reads
/// one row of each `A` tile instead of 32.
pub fn thin_rows(m: usize, a_transposed: bool) -> u32 {
    match m % 32 {
        r @ 1..=16 if !a_transposed => r as u32,
        _ => 0,
    }
}
