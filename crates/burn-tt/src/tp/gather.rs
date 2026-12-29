//! Making a split result whole: its exchange, where it lands, and what a capture's start gathers.
//!
//! A comment here that names the module docs means [`super`]'s.

use tt_device::Transport;
use tt_kernels::mesh::Begin;
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem};

use super::probes::{NO_EXCHANGES, PARKED, PARK_AT};
use super::reserve::Gather;
use super::{intern, Pending, Placed, TpEngine, BOTH, PICK};
use crate::error::TtError;
use crate::server::BufferId;

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// [`TpEngine::gather_for`] by no op in particular (a capture's start, a weight dealt,
    /// attention's own inputs).
    pub(super) fn gather(&mut self, id: BufferId) -> Result<(), TtError> {
        self.gather_for(id, "")
    }

    /// A split result made whole on both cards: each card's columns sent into the same columns
    /// of the other's tensor, one exchange, labelled by what made it and the op that read it
    /// whole (`reader`, if named). Nothing for any other buffer.
    pub(super) fn gather_for(&mut self, id: BufferId, reader: &'static str) -> Result<(), TtError> {
        if let Some(Placed::Halves(h)) = self.placed.get(&id).cloned() {
            // A sum not yet made: made on both cards, the same bits, then replicated.
            let mut ids = [BufferId::MAX; 2];
            for c in 0..2 {
                let t = self.bufs[c].operand(h.ids[c])?;
                let made = self.mesh.card(c).halves_sum_as(&t, h.at, h.n, h.out);
                match made {
                    Ok(sum) => ids[c] = self.bufs[c].insert_any(sum).0,
                    Err(e) => {
                        if c == 1 {
                            self.bufs[0].free(self.mesh.card(0), ids[0]);
                        }
                        return Err(e.into());
                    }
                }
            }
            for c in 0..2 {
                self.bufs[c].free(self.mesh.card(c), h.ids[c]);
            }
            self.placed.insert(id, Placed::Rep(ids));
            return Ok(());
        }
        let Some(Placed::Pending(p)) = self.placed.get(&id).cloned() else {
            return Ok(());
        };
        let whole = [
            self.bufs[0].operand(p.ids[0])?,
            self.bufs[1].operand(p.ids[1])?,
        ];
        // Card `c`'s columns from its tensor into the same columns of the other's.
        let views = |c: usize, of: usize| -> Result<Vec<DramTensor>, TtError> {
            p.cols[of]
                .iter()
                .map(|&(col0, w)| whole[c].cols_view(col0, w).map_err(TtError::from))
                .collect()
        };
        let (sent0, sent1) = (views(0, 0)?, views(1, 1)?);
        let (into0, into1) = (views(0, 1)?, views(1, 0)?);
        let s0: Vec<&DramTensor> = sent0.iter().collect();
        let s1: Vec<&DramTensor> = sent1.iter().collect();
        let i0: Vec<&DramTensor> = into0.iter().collect();
        let i1: Vec<&DramTensor> = into1.iter().collect();
        if PARK_AT.load(std::sync::atomic::Ordering::Relaxed) == self.exchanges + 1 {
            self.mesh.park_receiver(1)?;
            *PARKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        }
        // The exchange op labelled by what made the result, on both cards: the profile mode
        // times it apart from the op that read the result, and the meter names it.
        let label = intern(match reader {
            "" => format!("tp gather: {}", p.made),
            r => format!("tp gather: {}, read by {r}", p.made),
        });
        let was = [0, 1].map(|c| self.mesh.card(c).op_label());
        for c in 0..2 {
            self.mesh.card(c).set_op_label(label);
        }
        // The pick's stays: its ids index the embedding on the next step (a stale one would
        // be refused there by its bound check).
        let exchanged =
            match NO_EXCHANGES.load(std::sync::atomic::Ordering::Relaxed) && p.made != PICK {
                true => self.mesh.null_exchange(),
                false => self.mesh.exchange_many_into([&s0, &s1], [&i0, &i1]),
            };
        for c in 0..2 {
            self.mesh.card(c).set_op_label(was[c]);
        }
        exchanged?;
        self.exchanges += 1;
        self.placed.insert(id, Placed::Rep(p.ids));
        Ok(())
    }

    /// Open a capture on both cards as `begin` says: `false`, opening nothing, where a planned
    /// or cached capture finds no plan on either card.
    pub(super) fn begin_mesh_trace(&mut self, begin: Begin) -> Result<bool, TtError> {
        if self.capturing.is_some() {
            return Err(TtError::Device(
                "tensor parallelism: a capture is open".into(),
            ));
        }
        // Another trace's split result stays split: each replay of that trace rewrites each
        // card's own columns alone, so a join made now would be stale at this capture's next
        // replay. An op of the capture that reads it whole joins it inside the capture
        // (`gather_for`), and each replay joins it again. Every other split result is joined
        // now: nothing rewrites it.
        let left: Vec<(BufferId, Pending)> = self
            .split_outputs
            .values()
            .flatten()
            .filter(
                |(id, p)| matches!(self.placed.get(id), Some(Placed::Pending(q)) if q.ids == p.ids),
            )
            .cloned()
            .collect();
        let kept: Vec<BufferId> = left.iter().map(|(id, _)| *id).collect();
        self.gather_all_but(&kept)?;
        self.idle()?;
        let begun = self.mesh.begin_trace_as(&BOTH, begin)?;
        if !begun {
            return Ok(false);
        }
        self.left_split = left;
        self.next_capture += 1;
        self.capturing = Some(self.next_capture);
        Ok(true)
    }

    /// Every split result but `kept` gathered (in the order they were made): before a capture
    /// opens, so that no trace reads a result its replays do not complete. `kept` are other
    /// traces' split results, which their replays rewrite: a capture that reads one joins it
    /// itself (`begin_trace`). A capture's own split results stay split past its end, split
    /// again after each replay (`end_trace`).
    fn gather_all_but(&mut self, kept: &[BufferId]) -> Result<(), TtError> {
        let mut pending: Vec<BufferId> = self
            .placed
            .iter()
            .filter(|(_, p)| matches!(p, Placed::Pending(_) | Placed::Halves(_)))
            .map(|(&id, _)| id)
            .filter(|id| !kept.contains(id))
            .collect();
        pending.sort_unstable();
        for id in pending {
            self.gather(id)?;
        }
        Ok(())
    }

    /// A gather destination `[rows, cols]` of `elem` on both cards (module docs' rules), named.
    pub(super) fn destination(
        &mut self,
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<(BufferId, [DramTensor; 2]), TtError> {
        let Some(r) = self.reserves.iter().position(|r| r.elem == elem) else {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a {elem:?} product split over the cards (F32 and BF16 only)"
            )));
        };
        let n = cols.div_ceil(32);
        let capture = self.capturing;
        let now = self.exchanges;
        let t0 = match self.reserves[r].take(n, now, capture) {
            Some(t0) => t0,
            None => {
                // Grown: both cards idle first, so no reader of the new slots is outstanding on
                // either, and from the allocator's free space, never a capture's pool.
                self.mesh.sync()?;
                let tiles = n.max(self.step);
                let mut chunk = Vec::new();
                for c in 0..2 {
                    let t = self
                        .mesh
                        .card(c)
                        .empty_outside_pool(1, tiles * 32, elem)
                        .map_err(|e| {
                            TtError::Device(format!(
                                "tensor parallelism: the gather reserve could not grow by {tiles} \
                                 {elem:?} tiles ({} now, a destination free again two exchanges \
                                 after it is freed): {e}",
                                self.reserves[r].tiles()
                            ))
                        })?;
                    chunk.push(t);
                }
                self.reserves[r].grow(tiles);
                self.parents[r].push(chunk.try_into().map_err(|_| unreachable!()).unwrap());
                self.reserves[r]
                    .take(n, now, capture)
                    .expect("a chunk of at least the run")
            }
        };
        let (chunk, at) = self.reserves[r].chunk_of(t0);
        let mut views = Vec::new();
        let mut ids = [0; 2];
        for c in 0..2 {
            let v = self.parents[r][chunk][c]
                .run_view(at * 32, rows, cols)
                .map_err(TtError::from)?;
            ids[c] = self.bufs[c].insert_any(v.clone()).0;
            views.push(v);
        }
        let id = self.name(Placed::Rep(ids));
        self.gathers.insert(
            id,
            Gather {
                reserve: r,
                t0,
                n,
                trace: capture,
            },
        );
        Ok((id, views.try_into().map_err(|_| unreachable!()).unwrap()))
    }

    /// Both cards idle: every reserve run freed so far may be a destination again (outside a
    /// capture, whose replays will not sync where its own run did).
    pub(super) fn idle(&mut self) -> Result<(), TtError> {
        self.mesh.sync()?;
        if self.capturing.is_none() {
            for r in &mut self.reserves {
                for run in &mut r.free {
                    run.ready = 0;
                }
                r.merge();
            }
        }
        Ok(())
    }
}
