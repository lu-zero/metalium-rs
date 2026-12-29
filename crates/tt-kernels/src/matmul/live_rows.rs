//! The rows of an output tile a kernel computes, and the process-wide switch that trims them.

/// Whether a product's last tile row computes only its own rows ([`LiveRows::for_job`]): on by
/// default.
static TRIM_ROWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Turn [`LiveRows::for_job`]'s trim on or off (a gate's control, a benchmark's comparison).
/// Process-wide; the program caches key on the rows computed.
pub fn set_trim_rows(on: bool) {
    TRIM_ROWS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The rows of each output tile a kernel computes: the rest are left as `ZEROACC` (or a K
/// block's reload) left them. A product whose output rows past `m` are padding (a decode
/// product's one row) needs only the `MVMUL`s that write its rows: `A`'s faces `(0, k)` and the
/// first eight rows of `SrcB`. Each computed row takes the same products in the same order as
/// [`LiveRows::All`]'s, so its bits are the same; the rows left out are zero, which every padding
/// claim ([`crate::tensor::Pad`]) allows.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum LiveRows {
    /// All 32.
    All,
    /// Rows 0-15: `A`'s faces `(0, k)` only.
    Sixteen,
    /// Rows 0-7: `A`'s faces `(0, k)` and the first half of `SrcB`.
    Eight,
}

impl LiveRows {
    /// The fewest rows that compute the first `rows` of a tile (`1..=32`).
    pub fn for_rows(rows: usize) -> Self {
        match rows {
            1..=8 => LiveRows::Eight,
            9..=16 => LiveRows::Sixteen,
            _ => LiveRows::All,
        }
    }

    /// What a job of `rows` output tile rows from tile row `i0` computes, of a product of `m`
    /// rows: its rows' worth when it is the product's last tile row alone, else every row.
    /// Every row while [`set_trim_rows`] has it off.
    pub fn for_job(m: usize, i0: usize, rows: usize) -> Self {
        let mt = m.div_ceil(32);
        if i0 + rows == mt {
            Self::for_last(rows, (m - 32 * (mt - 1)) as u32)
        } else {
            LiveRows::All
        }
    }

    /// What a run of `rows` output tile rows computes whose last tile row holds `live` rows of
    /// data: its rows' worth when it is that one row alone, else every row. Every row while
    /// [`set_trim_rows`] has it off.
    pub fn for_last(rows: usize, live: u32) -> Self {
        if rows == 1 && TRIM_ROWS.load(std::sync::atomic::Ordering::Relaxed) {
            Self::for_rows(live as usize)
        } else {
            LiveRows::All
        }
    }

    /// The rows of each output tile computed: 32, 16 or 8.
    pub fn rows(self) -> u32 {
        match self {
            LiveRows::All => 32,
            LiveRows::Sixteen => 16,
            LiveRows::Eight => 8,
        }
    }

    /// `A`'s face rows (`fi`) unpacked: 1 or 2.
    pub(super) fn face_rows(self) -> u32 {
        match self {
            LiveRows::All => 2,
            LiveRows::Sixteen | LiveRows::Eight => 1,
        }
    }

    /// `SrcB`'s eight-row halves multiplied: 1 or 2.
    pub(super) fn halves(self) -> u32 {
        match self {
            LiveRows::Eight => 1,
            LiveRows::All | LiveRows::Sixteen => 2,
        }
    }
}
