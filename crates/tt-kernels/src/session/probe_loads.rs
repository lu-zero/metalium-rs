//! Measured loads on the NoC and GDDR (streams, gathers, row delivery, multicasts), run as lists of their own.

use tt_device::Transport;

use super::probes::PROBE_ROW_MISROUTE;
use super::{ProbeWrites, Session, StreamOrder, RESET_BUDGET};
use crate::tensor::{self, DramTensor, Step, TensorError};

/// Where [`Session::probe_row_delivery`] keeps its row on each unit (byte addresses in `DATA`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowLayout {
    /// A producer's output tiles' slots, each tile's data in row 0.
    pub src: u64,
    /// The row where a unit holds it (the L1 schemes), at the top of `DATA`.
    pub region: u64,
    /// The twin's tiles, where every reader ends with them.
    pub dst: u64,
    /// The twin's slots' bytes.
    pub bytes: u64,
}

impl<T: Transport> Session<T> {
    /// A development probe (`docs/guide/matmul.md`, the cross-op weight
    /// prefetch): read `t`'s tiles into L1 on `units`, `per_unit` consecutive tiles a unit (one
    /// `READ_RUN` each, unit `units.start + k` reading tiles `k * per_unit..`) into slots from
    /// `at`, queued without a barrier, so ops queued after it on other units do not wait for it;
    /// [`Session::sync`] does. What a prefetch on units an op leaves idle would issue. Nothing
    /// reads the slots, and an op on those units plans over them.
    #[doc(hidden)]
    pub fn probe_prefetch(
        &mut self,
        t: &DramTensor,
        units: std::ops::Range<usize>,
        at: u64,
        per_unit: usize,
    ) -> Result<(), TensorError> {
        use tt_isa::dm::{record, TILE_SLOT};
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_prefetch: {why}")));
        let [rt, ct] = t.grid();
        let data = tt_isa::l1::DATA;
        if self.capture.is_some() {
            return refuse("not in a capture".into());
        }
        if units.is_empty() || units.end > self.units.len() || per_unit == 0 {
            return refuse(format!("units {units:?} of {}", self.units.len()));
        }
        if units.len() * per_unit > rt * ct {
            return refuse(format!("{} tiles of {}", units.len() * per_unit, rt * ct));
        }
        if at % 64 != 0 || at < data.base || at + per_unit as u64 * TILE_SLOT > data.end {
            return refuse(format!("{per_unit} slots at {at:#x}"));
        }
        let x = t.tensor_ref();
        let jobs = (0..units.end)
            .map(|u| match u.checked_sub(units.start) {
                None => Vec::new(),
                Some(k) => {
                    let mut entries = vec![[
                        record::READ_RUN,
                        (k * per_unit) as u32,
                        per_unit as u32,
                        at as u32,
                        0,
                        ct as u32,
                        0,
                        0,
                    ]];
                    entries.extend(x.encode());
                    vec![Step::List {
                        what: "probe prefetch",
                        entries,
                    }]
                }
            })
            .collect();
        self.unbarriered = true;
        let desc = crate::graph::OpDesc::new("probe prefetch", [t], []);
        let r = self.submit_jobs_on(jobs, desc, units.end, RESET_BUDGET);
        self.unbarriered = false;
        r
    }

    /// A development probe of `record::GATHER_INDEXED` alone (`docs/guide/mixture-of-experts.md`),
    /// the mover's part of a routed product without its kernel: one unit reads `ids`' tile into a
    /// slot at the top of `DATA`, then one `GATHER_INDEXED` reads `b`'s first tile of block
    /// `ids[row, r]` (columns or rows, `mode`, blocks of `block` tiles) into the slot below. An id
    /// at or past `b`'s blocks stops the mover with `DOMAIN` before it reads, which
    /// [`Session::sync`] reports, the routed product's kernel not left waiting for it.
    #[doc(hidden)]
    pub fn probe_gather_indexed(
        &mut self,
        b: &DramTensor,
        ids: &DramTensor,
        [row, r]: [usize; 2],
        block: usize,
        mode: tensor::Routed,
    ) -> Result<(), TensorError> {
        use tt_isa::dm::{record, TILE_SLOT};
        let [br, bc] = b.grid();
        let bound = match mode {
            tensor::Routed::Columns => bc / block.max(1),
            tensor::Routed::Rows => br / block.max(1),
        };
        if self.capture.is_some() || block == 0 || bound == 0 || r >= 32 || row >= ids.rows {
            return Err(TensorError::Shape(format!(
                "probe_gather_indexed: row {row}, index {r}, blocks of {block} tiles"
            )));
        }
        ids.expect("probe_gather_indexed's ids", tensor::Elem::I32)?;
        let idx_slot = tt_isa::l1::DATA.end - TILE_SLOT;
        let b_at = idx_slot - TILE_SLOT;
        let format = record::gather_b_format(b.format().l1()).ok_or_else(|| {
            TensorError::Shape(format!(
                "probe_gather_indexed: no gather reads {:?}",
                b.format()
            ))
        })?;
        let (ri, rb) = (ids.tensor_ref().encode(), b.tensor_ref().encode());
        let q = row % 32;
        let idx_at = idx_slot as u32 + ((q / 16 * 512 + q % 16 * 16) * 4) as u32;
        let mut entries = vec![
            [
                record::READ_RUN,
                ((row / 32) * ids.grid()[1]) as u32,
                1,
                idx_slot as u32,
                0,
                ids.grid()[1] as u32,
                0,
                0,
            ],
            ri[0],
            ri[1],
            [
                record::GATHER_INDEXED,
                record::GATHER_A_RESIDENT | 1 << 8 | format,
                b_at as u32,
                b_at as u32,
                0,
                1,
                0,
                1,
            ],
        ];
        entries.extend(ri);
        entries.extend(rb);
        entries.push([
            idx_at,
            r as u32,
            block as u32,
            bound as u32,
            match mode {
                tensor::Routed::Columns => record::GATHER_INDEXED_COLUMNS,
                tensor::Routed::Rows => record::GATHER_INDEXED_ROWS,
            },
            0,
            0,
            0,
        ]);
        let job = vec![Step::List {
            what: "probe gather indexed",
            entries,
        }];
        let desc = crate::graph::OpDesc::new("probe gather indexed", [ids, b], []);
        self.submit_jobs_on(vec![job], desc, 1, RESET_BUDGET)
    }

    /// A development probe (`docs/guide/matmul.md`, the read ceiling): every
    /// tile of `t` read once into L1 on the first `units` units, as one op with its barrier, so it
    /// can be captured and replayed and its time is the card's. `order` deals the tiles as
    /// [`StreamOrder`] says; each unit reads them as `READ_RUN`s of at most `window` tiles into the
    /// same `window` slots at the top of `DATA`, which nothing reads. Returns, for each unit, the
    /// tiles `(i, j)` its last run left in slots `0..` (for the caller to check).
    #[doc(hidden)]
    pub fn probe_stream(
        &mut self,
        t: &DramTensor,
        units: usize,
        order: StreamOrder,
        window: usize,
    ) -> Result<Vec<Vec<[usize; 2]>>, TensorError> {
        use tt_isa::dm::{record, TILE_SLOT};
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_stream: {why}")));
        let [rt, ct] = t.grid();
        let data = tt_isa::l1::DATA;
        if units == 0 || units > self.units.len() {
            return refuse(format!("{units} units of {}", self.units.len()));
        }
        if window == 0 || data.base + window as u64 * TILE_SLOT > data.end {
            return refuse(format!("{window} slots"));
        }
        let at = (data.end - window as u64 * TILE_SLOT) as u32;
        let x = t.tensor_ref();
        // Each unit's runs, as `(first, count, column_major)` over `t`'s grid.
        let runs: Vec<Vec<(usize, usize, bool)>> = match order {
            StreamOrder::Columns => (0..units)
                .map(|u| {
                    (u..ct)
                        .step_by(units)
                        .flat_map(|j| {
                            (0..rt)
                                .step_by(window)
                                .map(move |i| (j * rt + i, window.min(rt - i), true))
                        })
                        .collect()
                })
                .collect(),
            StreamOrder::Rows => tensor::runs(rt * ct, units, usize::MAX)
                .into_iter()
                .map(|r| {
                    r.clone()
                        .step_by(window)
                        .map(|n| (n, window.min(r.end - n), false))
                        .collect()
                })
                .collect(),
        };
        let mut last = Vec::with_capacity(units);
        let mut jobs: Vec<tensor::Job> = Vec::with_capacity(units);
        for unit_runs in &runs {
            let mut entries = Vec::new();
            for &(first, count, column_major) in unit_runs {
                entries.push([
                    record::READ_RUN,
                    first as u32,
                    count as u32,
                    at,
                    if column_major { 4 } else { 0 },
                    ct as u32,
                    if column_major { rt as u32 } else { 0 },
                    0,
                ]);
                entries.extend(x.encode());
            }
            last.push(unit_runs.last().map_or(Vec::new(), |&(first, count, cm)| {
                (first..first + count)
                    .map(|n| {
                        if cm {
                            [n % rt, n / rt]
                        } else {
                            [n / ct, n % ct]
                        }
                    })
                    .collect()
            }));
            jobs.push(if entries.is_empty() {
                Vec::new()
            } else {
                vec![Step::List {
                    what: "probe stream",
                    entries,
                }]
            });
        }
        let desc = crate::graph::OpDesc::new("probe stream", [t], []);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        Ok(last)
    }

    /// A development probe (`docs/guide/l1-residency.md`): one row delivered to units
    /// that each read it whole, by `scheme` ([`crate::residency::RowScheme`]), as two ops with their
    /// barriers -- three for [`RowScheme::Relay`](crate::residency::RowScheme::Relay) -- so it can be
    /// captured and replayed and its time is the card's.
    ///
    /// The row is `twin`'s (`[rows, 32]` F32, `rows` a multiple of 32: a `[1, 32 rows]` row
    /// packed, as [`tensor::pack_row`] lays it out). Units `producers` hold its output tiles,
    /// dealt as [`tensor::runs`] deals an element-wise op's, each tile's data row in the slots from
    /// [`RowLayout::src`] (`packed_twin_writes`' source); each writes its rows' two face rows a
    /// tile. Units `readers` each end with the twin's tiles in the slots from [`RowLayout::dst`].
    /// The L1 schemes keep the row in [`RowLayout::region`] at the top of `DATA` on the units that
    /// hold it, and let every unit's movers write and read that window. Nothing else may run on
    /// these units' `DATA` between the probe's ops.
    #[doc(hidden)]
    pub fn probe_row_delivery(
        &mut self,
        scheme: crate::residency::RowScheme,
        producers: std::ops::Range<usize>,
        readers: std::ops::Range<usize>,
        twin: &DramTensor,
    ) -> Result<RowLayout, TensorError> {
        use crate::residency::{holders, rectangles, RowScheme};
        use tt_isa::dm::{mcast_corners, op, record, TILE_DATA, TILE_SLOT};
        const FACE: u64 = 1024;
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_row_delivery: {why}")));
        let n = self.units.len();
        let [rt, ct] = twin.grid();
        let rows = rt * 32;
        if ct != 1 || twin.cols != 32 || twin.rows != rows {
            return refuse(format!("a twin of [{}, {}]", twin.rows, twin.cols));
        }
        if producers.is_empty() || readers.is_empty() || producers.end > n || readers.end > n {
            return refuse(format!(
                "producers {producers:?}, readers {readers:?} of {n}"
            ));
        }
        if self.l1_region_base().is_some() {
            return refuse(
                "its row takes the top of `DATA`, which this session keeps as a region \
                 (`set_residency`, `set_l1_region`): turn them off"
                    .into(),
            );
        }
        let runs = tensor::runs(rows, producers.len(), usize::MAX);
        let most = runs.iter().map(|r| r.len()).max().unwrap_or(0) as u64;
        let bytes = rt as u64 * TILE_SLOT;
        let data = tt_isa::l1::DATA;
        let region = data.end - bytes;
        let dst = region - bytes;
        let src = (dst - most * TILE_SLOT) & !63;
        if src < data.base {
            return refuse(format!("{rows} rows over {} producers", producers.len()));
        }
        let at = |u: usize| {
            let t = self.units[u].tile;
            (t.x(), t.y())
        };
        let all: Vec<(u8, u8)> = (0..n).map(at).collect();
        if scheme != RowScheme::Gddr {
            self.set_l1_writes(crate::dm::L1Writes {
                tiles: all.clone(),
                window: region..data.end,
                reads: self.l1_writes.reads.clone(),
            })?;
        }
        let reading: Vec<usize> = readers.clone().collect();
        let (held, holder_of) = match scheme {
            RowScheme::Held(h) => holders(&reading, h),
            RowScheme::Relay => holders(&reading, 1),
            _ => (reading.clone(), reading.iter().map(|&r| (r, r)).collect()),
        };
        let xy = |(x, y): (u8, u8)| (x as u32, y as u32);
        // A producer's writes, a batch a `TRANSFER_SIDE_MAX` of entries.
        let producer = |k: usize, u: usize| -> Vec<[u32; 8]> {
            let (first, count) = (runs[k].start, runs[k].len());
            if scheme == RowScheme::Gddr {
                return tensor::packed_twin_writes(twin, first, count, src);
            }
            let others: Vec<(u8, u8)> = reading
                .iter()
                .filter(|&&r| r != u)
                .map(|&r| all[r])
                .collect();
            let rects = rectangles(&others);
            let mut out = Vec::new();
            for m in 0..count {
                let (kk, r) = (first + m, ((first + m) % 32) as u64);
                for half in 0..2u64 {
                    let from = (src + m as u64 * TILE_SLOT + TILE_DATA + half * FACE) as u32;
                    let to = (region
                        + (kk / 32) as u64 * TILE_SLOT
                        + TILE_DATA
                        + (2 * (r / 16) + half) * FACE
                        + (r % 16) * 64) as u32;
                    let unicast = |t: (u8, u8)| {
                        let (x, y) = xy(t);
                        [op::WRITE_L1, x, y, to, from, 64, 0, 0]
                    };
                    match scheme {
                        RowScheme::Multicast | RowScheme::MulticastRunAcks => {
                            let run = match scheme {
                                RowScheme::MulticastRunAcks => tt_isa::dm::MCAST_RUN_ACKS,
                                _ => 0,
                            };
                            if reading.contains(&u) {
                                out.push(unicast(all[u]));
                            }
                            out.extend(rects.iter().map(|&(s, e)| match s == e {
                                true => unicast(s),
                                false => [
                                    op::WRITE_L1_MCAST,
                                    mcast_corners(s, e),
                                    0,
                                    to,
                                    from,
                                    64,
                                    run,
                                    0,
                                ],
                            }));
                        }
                        _ => out.extend(held.iter().map(|&h| unicast(all[h]))),
                    }
                }
            }
            out
        };
        let transfer = |what: &'static str, writes: Vec<[u32; 8]>| -> Vec<Step> {
            vec![Step::Transfer {
                what,
                depth: 1,
                batches: writes
                    .chunks(tensor::TRANSFER_SIDE_MAX)
                    .map(|w| tensor::TransferBatch {
                        read: Vec::new(),
                        write: w.to_vec(),
                    })
                    .collect(),
            }]
        };
        let jobs = (0..producers.end)
            .map(|u| match u.checked_sub(producers.start) {
                None => Vec::new(),
                Some(k) => transfer("probe row writes", producer(k, u)),
            })
            .collect();
        // Through GDDR, the twin is written; the L1 schemes move the row between units' L1 only.
        let desc = match scheme {
            RowScheme::Gddr => crate::graph::OpDesc::new("probe row writes", [], [twin]),
            _ => crate::graph::OpDesc::new("probe row writes", [], []),
        };
        self.submit_jobs_on(jobs, desc, producers.end, RESET_BUDGET)?;
        // The relay: the gatherer multicasts the row whole, a request at a time, to the others.
        if scheme == RowScheme::Relay {
            let g = held[0];
            let others: Vec<(u8, u8)> = reading
                .iter()
                .filter(|&&r| r != g)
                .map(|&r| all[r])
                .collect();
            let mut writes = Vec::new();
            let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
            for off in (0..bytes).step_by(max as usize) {
                let (a, len) = ((region + off) as u32, (bytes - off).min(max) as u32);
                for (s, e) in rectangles(&others) {
                    writes.push(match s == e {
                        true => [op::WRITE_L1, s.0 as u32, s.1 as u32, a, a, len, 0, 0],
                        false => [op::WRITE_L1_MCAST, mcast_corners(s, e), 0, a, a, len, 0, 0],
                    });
                }
            }
            let jobs = (0..=g)
                .map(|u| match u == g {
                    true => transfer("probe row relay", writes.clone()),
                    false => Vec::new(),
                })
                .collect();
            // L1 to L1 only: no GDDR tensor.
            let desc = crate::graph::OpDesc::new("probe row relay", [], []);
            self.submit_jobs_on(jobs, desc, g + 1, RESET_BUDGET)?;
        }
        let reader = |u: usize| -> Vec<[u32; 8]> {
            if scheme == RowScheme::Gddr {
                let mut e = vec![[record::READ_RUN, 0, rt as u32, dst as u32, 0, 1, 0, 0]];
                e.extend(twin.tensor_ref().encode());
                return e;
            }
            let mut from = holder_of[&u];
            if PROBE_ROW_MISROUTE.load(std::sync::atomic::Ordering::Relaxed) {
                let k = reading
                    .iter()
                    .position(|&r| r == from)
                    .expect("a holder reads");
                from = reading[(k + 1) % reading.len()];
            }
            let (x, y) = xy(all[from]);
            let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
            (0..bytes)
                .step_by(max as usize)
                .map(|off| {
                    let len = (bytes - off).min(max) as u32;
                    [
                        op::READ_L1,
                        x,
                        y,
                        (region + off) as u32,
                        (dst + off) as u32,
                        len,
                        0,
                        0,
                    ]
                })
                .collect()
        };
        let jobs = (0..readers.end)
            .map(|u| match readers.contains(&u) {
                true => vec![Step::List {
                    what: "probe row reads",
                    entries: reader(u),
                }],
                false => Vec::new(),
            })
            .collect();
        // Through GDDR, the twin is read; the L1 schemes read the holders' L1 only.
        let desc = match scheme {
            RowScheme::Gddr => crate::graph::OpDesc::new("probe row reads", [twin], []),
            _ => crate::graph::OpDesc::new("probe row reads", [], []),
        };
        self.submit_jobs_on(jobs, desc, readers.end, RESET_BUDGET)?;
        Ok(RowLayout {
            src,
            region,
            dst,
            bytes,
        })
    }

    /// The rate RISCV NC moves L1 to other units' L1 (`docs/guide/matmul.md`):
    /// unit `sender`'s NC writes `bytes` from the top of its `DATA` to the same place on every unit
    /// of `receivers`, `repeats` times over, in requests of `piece` bytes, as [`ProbeWrites`] says;
    /// then every receiver's copy is checked against the sender's pattern. The host's time from
    /// queueing to the sync, which the caller differences between two `repeats` to drop the host's
    /// share. Nothing else may run on these units' `DATA` top meanwhile. Dev-facing.
    #[doc(hidden)]
    pub fn probe_multicast(
        &mut self,
        sender: usize,
        receivers: &[usize],
        bytes: u32,
        piece: u32,
        repeats: u32,
        writes: ProbeWrites,
    ) -> Result<std::time::Duration, TensorError> {
        use crate::residency::rectangles;
        use tt_isa::dm::{mcast_corners, op, MCAST_RUN_ACKS};
        let refuse = |why: String| Err(TensorError::Shape(format!("probe_multicast: {why}")));
        let n = self.units.len();
        if sender >= n || receivers.is_empty() || receivers.iter().any(|&r| r >= n || r == sender) {
            return refuse(format!(
                "sender {sender}, receivers {receivers:?} of {n} units"
            ));
        }
        let max = match writes {
            ProbeWrites::Unicast => tt_isa::noc::niu::MAX_REQUEST_BYTES,
            ProbeWrites::Multicast { .. } => tt_isa::dm::MCAST_LEN_MAX,
        };
        if piece == 0 || piece > max || piece % 64 != 0 || bytes == 0 || bytes % piece != 0 {
            return refuse(format!(
                "{bytes} bytes in pieces of {piece} (64-byte multiples to {max})"
            ));
        }
        if self.l1_region_base().is_some() {
            return refuse(
                "its window takes the top of `DATA`, which this session keeps as a region".into(),
            );
        }
        let data = tt_isa::l1::DATA;
        let region = (data.end - bytes as u64) & !63;
        if region < data.base {
            return refuse(format!("{bytes} bytes past `DATA`"));
        }
        let at = |u: usize| {
            let t = self.units[u].tile;
            (t.x(), t.y())
        };
        let all: Vec<(u8, u8)> = (0..n).map(at).collect();
        self.set_l1_writes(crate::dm::L1Writes {
            tiles: all.clone(),
            window: region..data.end,
            reads: self.l1_writes.reads.clone(),
        })?;
        // The sender's pattern, and the receivers' copies cleared.
        let pattern: Vec<u8> = (0..bytes)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        self.sync()?;
        for (u, fill) in std::iter::once((sender, &pattern[..]))
            .chain(receivers.iter().map(|&r| (r, &[0u8][..])))
            .collect::<Vec<_>>()
        {
            let unit = &self.units[u];
            let w = unit
                .resident
                .as_ref()
                .ok_or_else(|| TensorError::Shape("probe_multicast: a unit not started".into()))?;
            let buf = if fill.len() == bytes as usize {
                fill.to_vec()
            } else {
                vec![0; bytes as usize]
            };
            self.dev.write(w.window(), unit.tile, region, &buf)?;
        }
        let to: Vec<(u8, u8)> = receivers.iter().map(|&r| all[r]).collect();
        let rects = rectangles(&to);
        let a = region as u32;
        let mut list = Vec::new();
        for _ in 0..repeats {
            let pieces = bytes / piece;
            for k in 0..pieces {
                let (at, last) = (a + k * piece, k + 1 == pieces);
                match writes {
                    ProbeWrites::Unicast => list
                        .extend(to.iter().map(|&(x, y)| {
                            [op::WRITE_L1, x as u32, y as u32, at, at, piece, 0, 0]
                        })),
                    ProbeWrites::Multicast { run } => {
                        for (i, &(s, e)) in rects.iter().enumerate() {
                            // A run's acknowledgements settled at the strip's last request, as a
                            // product's sender settles a strip's (`tile_op::multicast`).
                            let in_run = run && !(last && i + 1 == rects.len());
                            // Every rectangle a multicast, one tile too, as a product's sender
                            // sends (`tile_op::multicast`).
                            list.push([
                                op::WRITE_L1_MCAST,
                                mcast_corners(s, e),
                                0,
                                at,
                                at,
                                piece,
                                if in_run { MCAST_RUN_ACKS } else { 0 },
                                0,
                            ]);
                        }
                    }
                }
            }
        }
        let job = vec![Step::Transfer {
            what: "probe multicast",
            depth: 1,
            batches: list
                .chunks(tensor::TRANSFER_SIDE_MAX)
                .map(|w| tensor::TransferBatch {
                    read: Vec::new(),
                    write: w.to_vec(),
                })
                .collect(),
        }];
        let jobs = (0..=sender)
            .map(|u| if u == sender { job.clone() } else { Vec::new() })
            .collect();
        let t0 = std::time::Instant::now();
        // L1 to L1 only: no GDDR tensor.
        let desc = crate::graph::OpDesc::new("probe multicast", [], []);
        self.submit_dma(jobs, desc, sender + 1)?;
        let took = t0.elapsed();
        for &r in receivers {
            let unit = &self.units[r];
            let w = unit.resident.as_ref().expect("checked above");
            let mut got = vec![0u8; bytes as usize];
            self.dev.read(w.window(), unit.tile, region, &mut got)?;
            if got != pattern {
                let first = got
                    .iter()
                    .zip(&pattern)
                    .position(|(g, p)| g != p)
                    .unwrap_or(0);
                return refuse(format!("receiver {r} differs from byte {first}"));
            }
        }
        Ok(took)
    }
}
