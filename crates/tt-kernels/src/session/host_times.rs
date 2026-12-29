//! Where the host's time goes, by stage ([`HostTimes`]).

use tt_device::Transport;

use super::Session;

/// Where the host's time goes queueing ops ([`Session::host_times`],
/// checklist 9.17): each stage's wall time, PCIe traffic and how often it ran,
/// summed since the session opened or [`Session::reset_host_times`].
#[derive(Clone, Debug, Default)]
pub struct HostTimes {
    pub stages: [(HostStage, HostStageTotal); HostStage::ALL.len()],
    /// Ops queued through the ownership scheduler, with or without batching.
    pub ops: u64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum HostStage {
    /// The whole of queueing an op: everything below, and what is between.
    #[default]
    Enqueue,
    /// Steps into ownership regions and control lists.
    Segments,
    /// A unit's roles and mover checked, started if they are not.
    Ensure,
    /// A kernel's descriptors checked against what queued lists read.
    IdleCheck,
    /// Programs looked up in the cache, uploaded if missing.
    Place,
    /// Kernel generations reserved (`Resident::reserve`).
    Reserve,
    /// The list decoded as the mover will, before any of it is written.
    Check,
    /// The list written to the mover's ring and its doorbell rung.
    List,
    /// Every unit's barrier entry, on a multi-unit op.
    Barrier,
    /// Waiting for a unit to drain, for programs or descriptors.
    Drain,
    /// A product's work built before it queues: its plan and its jobs
    /// (`tensor::matmul_dram_prefetching`).
    Build,
    /// A replay's programs put back in a unit's cache (`Session::restore_programs`), its drains
    /// included: what paging the traces' programs costs the host, the card idle meanwhile.
    Restore,
    /// The part of [`HostStage::Restore`] spent draining a unit whose queued work held the range a
    /// program is put back at.
    RestoreDrain,
    /// The part of [`HostStage::Restore`] spent queueing the B movers' copies.
    RestoreQueue,
    /// The part of [`HostStage::Restore`] on units whose records of the replay were kept, one count
    /// a unit ([`Session::kept_replays`]).
    RestoreKept,
    /// The whole of starting a replay ([`Session::replay`]), up to its return: what follows.
    Replay,
    /// The part of [`HostStage::Replay`] before its check: constants' twins whose operand was
    /// written since packed again ([`Session::refresh_twins`]).
    ReplayTwins,
    /// A replay's units' movers checked and their programs' residency checked, with the programs
    /// put back ([`HostStage::Restore`]).
    ReplayCheck,
    /// The part of [`HostStage::ReplayCheck`] spent checking that every unit's cores run.
    ReplayEnsure,
    /// The part of [`HostStage::ReplayCheck`] spent looking for a paused capture's programs where a
    /// segmented trace's would be copied. Timed in the profile mode only.
    ReplayScan,
    /// A replay's catch-ups: a wait-only barrier list on each unit that sat out barriers.
    ReplayCatchUp,
    /// A replay's start on its units: each unit's `CALL` written to its mover.
    ReplayCall,
    /// A replay's host bookkeeping after its last `CALL`: what each unit's cache holds once the
    /// trace has copied its own programs in. The card runs the trace meanwhile.
    ReplayRecords,
}

impl HostStage {
    pub const ALL: [HostStage; 23] = [
        HostStage::Enqueue,
        HostStage::Segments,
        HostStage::Ensure,
        HostStage::IdleCheck,
        HostStage::Place,
        HostStage::Reserve,
        HostStage::Check,
        HostStage::List,
        HostStage::Barrier,
        HostStage::Drain,
        HostStage::Build,
        HostStage::Restore,
        HostStage::RestoreDrain,
        HostStage::RestoreQueue,
        HostStage::RestoreKept,
        HostStage::Replay,
        HostStage::ReplayTwins,
        HostStage::ReplayCheck,
        HostStage::ReplayEnsure,
        HostStage::ReplayScan,
        HostStage::ReplayCatchUp,
        HostStage::ReplayCall,
        HostStage::ReplayRecords,
    ];

    /// The stage whose time this one's is part of, `None` for one that is part of no other. Only
    /// the latter add up to the host's time. A drain made while programs are placed is inside
    /// [`HostStage::Place`] too, so an op's stages can add up to more than its
    /// [`HostStage::Enqueue`].
    pub const fn parent(self) -> Option<HostStage> {
        use HostStage as S;
        match self {
            S::Enqueue | S::Build | S::Replay => None,
            S::Segments
            | S::Ensure
            | S::IdleCheck
            | S::Place
            | S::Reserve
            | S::Check
            | S::List
            | S::Barrier
            | S::Drain => Some(S::Enqueue),
            S::ReplayTwins
            | S::ReplayCheck
            | S::ReplayCatchUp
            | S::ReplayCall
            | S::ReplayRecords => Some(S::Replay),
            S::ReplayEnsure | S::ReplayScan | S::Restore => Some(S::ReplayCheck),
            S::RestoreDrain | S::RestoreQueue | S::RestoreKept => Some(S::Restore),
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct HostStageTotal {
    pub time: std::time::Duration,
    pub traffic: tt_device::Traffic,
    pub count: u64,
}

impl HostTimes {
    pub(super) fn new() -> Self {
        let mut t = HostTimes::default();
        for (i, s) in HostStage::ALL.into_iter().enumerate() {
            t.stages[i].0 = s;
        }
        t
    }

    fn add(
        &mut self,
        stage: HostStage,
        since: (std::time::Instant, tt_device::Traffic),
        now: tt_device::Traffic,
    ) {
        let i = HostStage::ALL.iter().position(|&s| s == stage).unwrap();
        let t = &mut self.stages[i].1;
        t.time += since.0.elapsed();
        t.traffic = t.traffic + diff(now, since.1);
        t.count += 1;
    }

    /// A stage's total.
    pub fn of(&self, stage: HostStage) -> HostStageTotal {
        self.stages
            .iter()
            .find(|(s, _)| *s == stage)
            .map(|&(_, t)| t)
            .unwrap_or_default()
    }

    /// The host's time in a replay's phases since `before`, less what it spends outside one
    /// ([`crate::profile_mode::replays::Phase`]). Taken inside the replay: its whole,
    /// [`HostStage::Replay`], is not known yet, so `Other` is of what its check holds.
    pub(super) fn replay_phases(&self, before: &HostTimes) -> crate::profile_mode::replays::Phases {
        use crate::profile_mode::replays::Phase as P;
        use HostStage as S;
        let us = |s: S| (self.of(s).time - before.of(s).time).as_secs_f64() * 1e6;
        let mut p = crate::profile_mode::replays::Phases::default();
        p[P::Twins as usize] = us(S::ReplayTwins);
        p[P::Ensure as usize] = us(S::ReplayEnsure);
        p[P::Scan as usize] = us(S::ReplayScan);
        p[P::Drain as usize] = us(S::RestoreDrain);
        p[P::Queue as usize] = us(S::RestoreQueue);
        p[P::Restore as usize] =
            (us(S::Restore) - us(S::RestoreDrain) - us(S::RestoreQueue)).max(0.0);
        p[P::CatchUp as usize] = us(S::ReplayCatchUp);
        p[P::Call as usize] = us(S::ReplayCall);
        p[P::Records as usize] = us(S::ReplayRecords);
        p
    }
}

fn diff(a: tt_device::Traffic, b: tt_device::Traffic) -> tt_device::Traffic {
    tt_device::Traffic {
        bytes_written: a.bytes_written - b.bytes_written,
        bytes_read: a.bytes_read - b.bytes_read,
        write_calls: a.write_calls - b.write_calls,
        read_calls: a.read_calls - b.read_calls,
        retargets: a.retargets - b.retargets,
    }
}

impl<T: Transport> Session<T> {
    pub(super) fn mark(&self) -> (std::time::Instant, tt_device::Traffic) {
        (std::time::Instant::now(), self.dev.traffic())
    }

    pub(super) fn stage(
        &mut self,
        stage: HostStage,
        since: (std::time::Instant, tt_device::Traffic),
    ) {
        let now = self.dev.traffic();
        self.host.add(stage, since, now);
    }

    /// Where the host's time went queueing ops (checklist 9.17).
    pub fn host_times(&self) -> &HostTimes {
        &self.host
    }

    pub fn reset_host_times(&mut self) {
        self.host = HostTimes::new();
    }
}
