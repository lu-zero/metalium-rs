//! What a build added to an engine, written down and put back.

use std::collections::HashMap;

use crate::error::TtError;
use crate::server::{BufferId, DramBuffers};
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::session::Session;

/// [`DramBuffers`]' own state, as a snapshot holds it.
struct Tables {
    next: BufferId,
    live: HashMap<BufferId, tt_kernels::tensor::DramTensor>,
    bf16: HashMap<BufferId, tt_kernels::bf16::Bf16Tensor>,
    next_trace: u64,
    traces: HashMap<u64, tt_kernels::trace::TraceId>,
    route_plans: HashMap<tt_kernels::route::RouteShape, tt_kernels::route::RoutePlan>,
}

impl Tables {
    fn read(r: &mut Reader, of: &tt_kernels::lease::Restored) -> Option<Tables> {
        use tt_kernels::{bf16::Bf16Tensor, route::RoutePlan, tensor::DramTensor, trace::TraceId};
        Some(Tables {
            next: r.u64()?,
            live: (r.all(|r| Some((r.u64()?, DramTensor::read_from(r, of)?)))?)
                .into_iter()
                .collect(),
            bf16: (r.all(|r| Some((r.u64()?, Bf16Tensor::read_from(r, of)?)))?)
                .into_iter()
                .collect(),
            next_trace: r.u64()?,
            traces: (r.all(|r| Some((r.u64()?, TraceId::from_raw(r.u64()?))))?)
                .into_iter()
                .collect(),
            route_plans: (r.all(|r| RoutePlan::read_from(r, of))?)
                .into_iter()
                .map(|p| (p.shape, p))
                .collect(),
        })
    }
}

/// A snapshot read and found this engine's ([`DramBuffers::read_snapshot`]).
pub struct ReadEngine {
    session: tt_kernels::session::ReadSnapshot,
    tables: Tables,
}

/// What a build added to an engine ([`DramBuffers::take_snapshot`]).
#[derive(Clone, Debug, Default)]
pub struct EngineSnapshot {
    /// Everything but tensor contents, for [`DramBuffers::read_snapshot`].
    pub state: Vec<u8>,
    /// The tensors' bytes and the traces'.
    pub contents: Vec<u8>,
    /// The buffers made since, and each one's `[rows, cols]`.
    pub made: Vec<(BufferId, [usize; 2])>,
}

impl DramBuffers {
    /// The buffers and the session's state (`Session::snapshot_state`, which reads a few tiles of each
    /// buffer): engines of equal states do the same with the same jobs. An error where a trace lives.
    pub fn snapshot_state<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
    ) -> Result<Vec<u8>, TtError> {
        let mut w = Writer::default();
        w.bytes(&s.snapshot_state(&self.held())?);
        self.write_tables(&mut w)?;
        Ok(w.0)
    }

    /// The owners of the tensors of a snapshot about to be read (`Session::restoring`): what is held
    /// here keeps the one it has.
    fn restoring<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
    ) -> Result<tt_kernels::lease::Restored, TtError> {
        let plans = self.route_plans.values();
        let plans = plans.flat_map(|p| p.tensors()).map(|t| &t.placement);
        let held: Vec<_> = self.held().into_iter().chain(plans).collect();
        Ok(s.restoring(&held)?)
    }

    /// Every buffer's place, in the order of their numbers.
    fn held(&self) -> Vec<&tt_kernels::tensor::Placement> {
        let live = self.live.iter().map(|(id, t)| (id, &t.placement));
        let bf16 = self.bf16.iter().map(|(id, t)| (id, t.placement()));
        let mut all: Vec<_> = live.chain(bf16).collect();
        all.sort_unstable_by_key(|&(id, _)| id);
        all.into_iter().map(|(_, p)| p).collect()
    }

    /// What was made since the state was `start`: the session's (`Session::take_snapshot`), and the
    /// buffers and traces by number. Refused where a buffer of `start` is gone: whoever held it then holds
    /// it in the next process. `meshed`: the traces that exchange with the other card, whose snapshot is
    /// taken with this one.
    pub fn take_snapshot<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        start: &[u8],
        meshed: &[tt_kernels::trace::TraceId],
    ) -> Result<EngineSnapshot, TtError> {
        let mut r = Reader(start);
        let whole = || TtError::Device("a snapshot's start that is not whole".into());
        let of = self.restoring(s)?;
        let session = r.bytes().ok_or_else(whole)?;
        let before = Tables::read(&mut r, &of).ok_or_else(whole)?;
        let same = before
            .live
            .iter()
            .all(|(id, t)| self.live.get(id) == Some(t))
            && before
                .bf16
                .iter()
                .all(|(id, t)| self.bf16.get(id) == Some(t));
        if !same {
            return Err(TtError::Device(
                "a buffer made before the build was freed or replaced during it".into(),
            ));
        }
        let taken = s.take_snapshot_beside(session, meshed)?;
        let mut w = Writer::default();
        w.bytes(&taken.state);
        self.write_tables(&mut w)?;
        let live = self.live.iter().map(|(&id, t)| (id, [t.rows, t.cols]));
        let bf16 = self.bf16.iter().map(|(&id, t)| (id, [t.rows, t.cols]));
        let mut made: Vec<_> = live
            .chain(bf16)
            .filter(|(id, _)| !before.live.contains_key(id) && !before.bf16.contains_key(id))
            .collect();
        made.sort_unstable();
        Ok(EngineSnapshot {
            state: w.0,
            contents: taken.contents,
            made,
        })
    }

    /// Be the engine a snapshot was taken of, its build begun at `start` (`Session::put_snapshot`): each
    /// buffer and trace has its number there. Read here, and refused where the state here is not `start`;
    /// [`DramBuffers::put_read`] then changes the engine. `bytes`, `meshed`: `Session::read_snapshot`'s.
    pub fn read_snapshot<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        start: &[u8],
        state: &[u8],
        bytes: usize,
        meshed: &[tt_kernels::trace::TraceId],
    ) -> Result<ReadEngine, TtError> {
        if self.snapshot_state(s)? != start {
            return Err(TtError::Device(
                "what is on the card is not what was there when the snapshot was made".into(),
            ));
        }
        let whole = || TtError::Device("a snapshot that is not whole".into());
        let of = self.restoring(s)?;
        let session = Reader(start).bytes().ok_or_else(whole)?;
        let mut r = Reader(state);
        let after = r.bytes().ok_or_else(whole)?;
        let tables = Tables::read(&mut r, &of).filter(|_| r.0.is_empty());
        let tables = tables.ok_or_else(whole)?;
        let session = s.read_snapshot(session, &self.held(), after, bytes, meshed, &of)?;
        Ok(ReadEngine { session, tables })
    }

    /// Be the engine `read` was read of, with the snapshot's `contents`.
    pub fn put_read<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        read: ReadEngine,
        contents: &[u8],
    ) -> Result<(), TtError> {
        let ReadEngine { session, tables } = read;
        s.put_read(session, contents)?;
        self.next = tables.next;
        self.live = tables.live;
        self.bf16 = tables.bf16;
        self.next_trace = tables.next_trace;
        self.traces = tables.traces;
        self.route_plans = tables.route_plans;
        Ok(())
    }

    /// As [`Tables::read`] reads.
    fn write_tables(&self, w: &mut Writer) -> Result<(), TtError> {
        if !self.halves.is_empty() {
            return Err(TtError::Device(
                "weights held as two halves are in no snapshot".into(),
            ));
        }
        fn sorted<V>(m: &HashMap<u64, V>) -> Vec<(&u64, &V)> {
            let mut all: Vec<_> = m.iter().collect();
            all.sort_unstable_by_key(|(&id, _)| id);
            all
        }
        w.u64(self.next);
        w.all(&sorted(&self.live), |w, (&id, t)| {
            w.u64(id);
            t.write_to(w);
        });
        w.all(&sorted(&self.bf16), |w, (&id, t)| {
            w.u64(id);
            t.write_to(w);
        });
        w.u64(self.next_trace);
        w.all(&sorted(&self.traces), |w, (&id, t)| {
            w.u64(id);
            w.u64(t.raw());
        });
        let mut plans: Vec<_> = self.route_plans.values().collect();
        plans.sort_unstable_by_key(|p| (p.shape.tokens, p.shape.k, p.shape.experts));
        w.all(&plans, |w, p| p.write_to(w));
        Ok(())
    }
}
