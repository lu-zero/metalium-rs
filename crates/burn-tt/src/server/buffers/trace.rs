//! Traces: captured, replayed, profiled, and what is copied for them.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{
    BufferId, DramBuffers, GenericTraceRun, InputPayload, OutputKind, OutputPayload, RowGroup,
    TraceRun,
};
use tt_kernels::session::Session;

impl DramBuffers {
    pub fn begin_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<(), TtError> {
        s.begin_trace().map_err(TtError::from)
    }

    pub fn begin_trace_planned<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        key: u64,
    ) -> Result<bool, TtError> {
        s.begin_trace_planned_as(key).map_err(TtError::from)
    }

    pub fn begin_trace_cached<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        key: u64,
    ) -> Result<bool, TtError> {
        s.begin_trace_cached(key).map_err(TtError::from)
    }

    pub fn begin_trace_planning<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<(), TtError> {
        s.begin_trace_planning().map_err(TtError::from)
    }

    pub fn end_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<u64, TtError> {
        let id = s.end_trace().map_err(TtError::from)?;
        self.next_trace += 1;
        self.traces.insert(self.next_trace, id);
        Ok(self.next_trace)
    }

    pub fn run_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        use std::time::Instant;
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        // The write waits for what was queued first: that wait is not the
        // write's.
        s.sync().map_err(TtError::from)?;
        let t0 = Instant::now();
        s.write(self.get(input)?, values).map_err(TtError::from)?;
        let t1 = Instant::now();
        s.replay(id).map_err(TtError::from)?;
        s.sync().map_err(TtError::from)?;
        let t2 = Instant::now();
        let output = self.download(s, output)?;
        Ok(TraceRun {
            output,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        })
    }

    /// `trace`'s number in the session (`tt_kernels::trace::TraceId::raw`).
    pub fn trace_record_id(&self, trace: u64) -> Result<u64, TtError> {
        self.traces
            .get(&trace)
            .map(|id| id.raw())
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))
    }

    pub fn trace_ops<T: tt_device::Transport>(
        &self,
        s: &Session<T>,
        trace: u64,
    ) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        Ok(s.trace_ops(id).map_err(TtError::from)?.to_vec())
    }

    pub fn trace_footprint<T: tt_device::Transport>(
        &self,
        s: &Session<T>,
        trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        s.trace_footprint(id).map_err(TtError::from)
    }

    pub fn release_trace<T: tt_device::Transport>(&mut self, s: &mut Session<T>, trace: u64) {
        if let Some(id) = self.traces.remove(&trace) {
            let _ = s.release_trace(id);
        }
    }

    /// Where the tiles of each group's rows lie, whatever their storage.
    fn row_placements(
        &self,
        groups: &[RowGroup],
    ) -> Result<Vec<Vec<tt_kernels::tensor::Placement>>, TtError> {
        let one = |&(id, at, rows): &(BufferId, usize, usize)| {
            if let Some(t) = self.bf16.get(&id) {
                return Ok(t.rows_view(at, rows)?.placement().clone());
            }
            if self.is_bfp(id) {
                return Err(TtError::Device("rows of a packed tensor".into()));
            }
            Ok(self.get(id)?.rows_view(at, rows)?.placement)
        };
        let of = groups.iter().map(|g| g.iter().map(one).collect());
        of.collect()
    }

    /// [`Engine::rows_to_host`].
    pub fn rows_to_host<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        groups: &[RowGroup],
    ) -> Result<Vec<Vec<u8>>, TtError> {
        Ok(s.slots_to_host(&self.row_placements(groups)?)?)
    }

    /// [`Engine::rows_from_host`].
    pub fn rows_from_host<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        groups: &[RowGroup],
        from: &[&[u8]],
    ) -> Result<(), TtError> {
        Ok(s.slots_from_host(&self.row_placements(groups)?, from)?)
    }

    pub fn copy_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        src: BufferId,
        dst: BufferId,
    ) -> Result<(), TtError> {
        if let Ok(src_t) = self.bfp(src) {
            let dst_t = self
                .bfp(dst)
                .map_err(|_| TtError::Device("copy_into storage formats differ".into()))?;
            return s.copy_into_bfp(&src_t, &dst_t).map_err(TtError::from);
        }
        if self.is_bfp(dst) {
            return Err(TtError::Device("copy_into storage formats differ".into()));
        }
        if let Some(src_t) = self.bf16.get(&src) {
            let dst_t = self
                .bf16
                .get(&dst)
                .ok_or_else(|| TtError::Device("copy_into storage formats differ".into()))?;
            return s.copy_into_bf16(src_t, dst_t).map_err(TtError::from);
        }
        if self.bf16.contains_key(&dst) {
            return Err(TtError::Device("copy_into storage formats differ".into()));
        }
        let src_t = self.get(src)?;
        let dst_t = self.get(dst)?;
        s.copy_into(src_t, dst_t).map_err(TtError::from)
    }

    /// [`Engine::copy_all_into`]: the F32 pairs and the BF16 ones of whole tiles in one op, any other by itself.
    pub fn copy_all_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        pairs: &[(BufferId, BufferId)],
    ) -> Result<(), TtError> {
        use tt_kernels::tensor::{DramTensor, Pad};
        let mut together: Vec<(DramTensor, DramTensor)> = Vec::new();
        for &(src, dst) in pairs {
            let halves = (self.bf16.get(&src), self.bf16.get(&dst));
            if let (Some(a), Some(b)) = halves {
                let whole = [a.rows, a.cols].iter().all(|n| n % 32 == 0 && *n > 0);
                if whole && [a.rows, a.cols] == [b.rows, b.cols] {
                    let wide = |t: &tt_kernels::bf16::Bf16Tensor| {
                        DramTensor::from_bf16(t.clone(), Pad::Undefined)
                    };
                    together.push((wide(a), wide(b)));
                    continue;
                }
            }
            if halves != (None, None) || self.is_bfp(src) || self.is_bfp(dst) {
                self.copy_into(s, src, dst)?;
                continue;
            }
            together.push((self.get(src)?.clone(), self.get(dst)?.clone()));
        }
        let together: Vec<_> = together.iter().map(|(a, b)| (a, b)).collect();
        s.copy_all_into(&together).map_err(TtError::from)
    }

    pub fn run_generic_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        s.sync().map_err(TtError::from)?;
        let t0 = Instant::now();
        self.write_trace_inputs(s, inputs)?;
        let t1 = Instant::now();
        s.replay(id).map_err(TtError::from)?;
        s.sync().map_err(TtError::from)?;
        let t2 = Instant::now();
        let out_data = self.read_trace_outputs(s, outputs)?;
        let run = GenericTraceRun {
            outputs: out_data,
            write: t1 - t0,
            replay: t2 - t1,
            read: t2.elapsed(),
        };
        if let Some(times) = self.replay_times.as_mut() {
            times.entry(id.raw()).or_default().push([
                crate::profile::take_host_inputs(),
                run.write,
                run.replay,
                run.read,
            ]);
        }
        Ok(run)
    }

    /// Name trace `trace` for the profile mode's report.
    pub fn set_trace_name(&mut self, trace: u64, name: String) {
        if let Some(id) = self.traces.get(&trace) {
            self.trace_names.insert(id.raw(), name);
        }
    }

    /// Turn the profile mode on or off (`Session::profile_mode`), keeping each replay's timing
    /// while it is on; off, what it recorded, with the traces' names.
    pub fn profile_mode<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        let on = options.is_some();
        let device = s.profile_mode(options).map_err(TtError::from)?;
        let profile = device.map(|device| self.profile(s, device));
        self.replay_times = on.then(Default::default);
        Ok(profile)
    }

    /// What the profile mode has recorded so far.
    pub fn profile_report<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        let device = s.profile_report().map_err(TtError::from)?;
        Ok(device.map(|device| self.profile(s, device)))
    }

    fn profile<T: tt_device::Transport>(
        &self,
        s: &Session<T>,
        device: tt_kernels::profile_mode::ProfileReport,
    ) -> crate::profile::Profile {
        crate::profile::Profile {
            device,
            names: self.trace_names.clone(),
            replays: self.replay_times.clone().unwrap_or_default(),
            host: crate::profile::session_text(s),
        }
    }

    pub fn profile_generic_trace<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<(GenericTraceRun, tt_kernels::profile::DeviceProfile), TtError> {
        use std::time::Instant;
        let id = *self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        s.sync().map_err(TtError::from)?;
        let t0 = Instant::now();
        self.write_trace_inputs(s, inputs)?;
        // The inputs' writes land first, so the stamps hold the replay alone.
        s.sync().map_err(TtError::from)?;
        s.profile_start().map_err(TtError::from)?;
        let t1 = Instant::now();
        s.replay(id).map_err(TtError::from)?;
        s.sync().map_err(TtError::from)?;
        let t2 = Instant::now();
        let profile = s.profile_stop().map_err(TtError::from)?;
        let out_data = self.read_trace_outputs(s, outputs)?;
        Ok((
            GenericTraceRun {
                outputs: out_data,
                write: t1 - t0,
                replay: t2 - t1,
                read: t2.elapsed(),
            },
            profile,
        ))
    }

    /// Write each of a generic trace's inputs into its buffer.
    pub fn write_trace_inputs<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        inputs: &[(BufferId, InputPayload)],
    ) -> Result<(), TtError> {
        for (input_id, payload) in inputs {
            let t = self.get(*input_id)?;
            match payload {
                InputPayload::F32(v) => s.write(t, v).map_err(TtError::from)?,
                InputPayload::Bits(v) => s.write_bits(t, v).map_err(TtError::from)?,
            }
        }
        Ok(())
    }

    /// Download each of a generic trace's outputs as it asks.
    pub fn read_trace_outputs<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<Vec<OutputPayload>, TtError> {
        let mut out_data = Vec::with_capacity(outputs.len());
        for &(output_id, kind) in outputs {
            match kind {
                OutputKind::F32 => out_data.push(OutputPayload::F32(self.download(s, output_id)?)),
                OutputKind::Bits => {
                    let data = s
                        .download_bits(self.get(output_id)?)
                        .map_err(TtError::from)?;
                    out_data.push(OutputPayload::Bits(data));
                }
            }
        }
        Ok(out_data)
    }
}
