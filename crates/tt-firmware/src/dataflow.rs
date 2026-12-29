use crate::{l1_read32, l1_write32, publish};
use tt_isa::dataflow::{self, Action, Channel, Endpoint, Release, Stream};
use tt_isa::{dm, mailbox};

fn read(address: u64) -> u32 {
    unsafe { l1_read32(address) }
}
fn write(address: u64, value: u32) {
    unsafe { l1_write32(address, value) }
}

#[inline(never)]
pub fn check() -> Result<(), u32> {
    publish();
    let abort = read(dataflow::ABORT);
    if abort != 0 {
        return Err(abort);
    }
    for role in 0..3 {
        if read(mailbox::role::Mailbox::of(role).status()) == mailbox::status::PANICKED {
            abort_with(dm::error::ROLE);
            return Err(dm::error::ROLE);
        }
    }
    for base in [dm::MAILBOX_BASE, dm::nc::MAILBOX_BASE] {
        if read(base + dm::QUEUE_ERROR - dm::MAILBOX_BASE) != 0
            || read(base + mailbox::offset::STATUS) == mailbox::status::PANICKED
        {
            abort_with(dm::error::PEER);
            return Err(dm::error::PEER);
        }
    }
    Ok(())
}

/// Polls between full [`check`]s. Every poll that finds nothing still fences and
/// reads the abort word, so a cancellation is seen at once; a peer that panicked
/// without aborting is seen within this many polls.
const CHECK_EVERY: u32 = 64;

/// The failure detection of a wait that is not over: the abort word on every
/// turn, the full [`check`] on every [`CHECK_EVERY`]th. A wait looks for what it
/// waits for first and turns here only without it: a count that arrived is proof
/// enough of the core that raised it, and a core that waits for nothing cannot
/// hang. (Starting a kernel is a wait too, one nothing cancels: `corpus::run_stream`
/// looks at its peers first.) A countdown, not a remainder: T2 has no remainder instruction.
pub struct Poll {
    until_check: u32,
}

impl Default for Poll {
    fn default() -> Self {
        Self::new()
    }
}

impl Poll {
    pub const fn new() -> Self {
        Self {
            until_check: CHECK_EVERY,
        }
    }

    /// One turn. It fences, so that what the caller reads next is fresh.
    #[inline(always)]
    pub fn tick(&mut self) -> Result<(), u32> {
        publish();
        let abort = read(dataflow::ABORT);
        if abort != 0 {
            return Err(abort);
        }
        self.count()
    }

    /// A turn whose caller has read the abort word itself.
    #[inline(always)]
    fn count(&mut self) -> Result<(), u32> {
        self.until_check -= 1;
        if self.until_check == 0 {
            self.until_check = CHECK_EVERY;
            check()?;
        }
        Ok(())
    }
}

pub fn abort_with(code: u32) {
    write(dataflow::ABORT, code);
    publish();
}

pub fn initialize() {
    let mut address = dataflow::INPUT;
    while address < dataflow::END {
        write(address, 0);
        address += 4;
    }
    publish();
}

#[inline(never)]
pub fn buffer(
    stream: Stream,
    action: Action,
    capacity: u16,
    endpoint: Endpoint,
    actor: u32,
) -> Result<(), u32> {
    let channel = Channel::of(stream, capacity).ok_or(dm::error::OP)?;
    if !channel.permits(endpoint, action) {
        return Err(dm::error::OP);
    }
    publish();
    let counts = || {
        (
            read(channel.address) as u16,
            read(channel.address + 4) as u16,
        )
    };
    let (received, consumed) = counts();
    // Its own side's counter, which nobody else moves: no wait.
    match action {
        Action::Push if dataflow::room(received, consumed, capacity, 1) => {
            write(channel.address, received.wrapping_add(1) as u32);
        }
        Action::Pop if dataflow::ready(received, consumed, 1) => {
            write(channel.address + 4, consumed.wrapping_add(1) as u32);
        }
        Action::Push | Action::Pop => return Err(dm::error::LENGTH),
        Action::Reserve | Action::Wait => {
            let over = |(received, consumed)| match action {
                Action::Reserve => dataflow::room(received, consumed, capacity, 1),
                _ => dataflow::ready(received, consumed, 1),
            };
            if over((received, consumed)) {
                return Ok(());
            }
            let reason = dataflow::WAIT_REASON + actor as u64 * 4;
            write(reason, dataflow::stream_wait(stream, action));
            let mut poll = Poll::new();
            loop {
                poll.tick()?;
                if over(counts()) {
                    break;
                }
            }
            write(reason, 0);
        }
    }
    publish();
    Ok(())
}

/// Wait until `target` output batches are packed by T2, or written out and
/// released by NC (the output counters' received or consumed count), or
/// `target` transfer batches are (the transfer counters' consumed count).
pub fn released(target: u16, which: Release) -> Result<(), u32> {
    let counter = match which {
        Release::Packed => dataflow::OUTPUT,
        Release::Written => dataflow::OUTPUT + 4,
        Release::Transferred => dataflow::TRANSFER + 4,
    };
    let over = || dataflow::reached(read(counter) as u16, target);
    publish();
    if over() {
        return Ok(());
    }
    write(dataflow::WAIT_REASON, dataflow::release_wait(which));
    let mut poll = Poll::new();
    loop {
        poll.tick()?;
        if over() {
            write(dataflow::WAIT_REASON, 0);
            return Ok(());
        }
    }
}

/// Wait until the credit word at `address` has reached `target`, signed modulo 2^32
/// (`dm::op::WAIT_CREDIT`): a cross-core channel's count, which a peer's NoC atomic raises. Every
/// poll fences, so the NoC's write is seen, and one that finds the word short reads the abort word,
/// so a wait that will never end is cancelled.
#[inline(never)]
pub fn credit(address: u64, target: u32, actor: u32) -> Result<(), u32> {
    credit_with(address, target, actor, || {})
}

/// [`credit`], calling `turn` once each poll that finds the word short: RISCV B issues its queued
/// prefetch's reads there, as in a barrier's wait (an edge credit stands where a barrier was,
/// `docs/learnings/streaming-dataflow-architecture.md`).
#[inline(always)]
pub fn credit_with(
    address: u64,
    target: u32,
    actor: u32,
    mut turn: impl FnMut(),
) -> Result<(), u32> {
    let over = || (read(address).wrapping_sub(target) as i32) >= 0;
    publish();
    if over() {
        return Ok(());
    }
    let reason = dataflow::WAIT_REASON + actor as u64 * 4;
    write(reason, dataflow::CREDIT_WAIT);
    let mut poll = Poll::new();
    loop {
        turn();
        poll.tick()?;
        if over() {
            write(reason, 0);
            publish();
            return Ok(());
        }
    }
}

/// A role's turns at its batches (`corpus::run_stream`): T0 takes input slots, T2 fills output
/// ones, T1 only keeps step. The roles share configuration and semaphores, so a batch starts only
/// once all three have retired the one before.
///
/// The role is the only one that moves its counter, so it keeps it here; and the poll that waits
/// for the other roles also reads whether the next batch's slot is there, so that a batch whose
/// slot is ready costs one meeting and no more.
pub struct Turns {
    /// `TensixThread::INDEX`.
    role: u32,
    capacity: u16,
    /// The role's own counter of its [`stream`](Self::stream): T0's consumed, T2's received.
    own: u16,
    /// The other side's, as last read.
    peer: u16,
}

impl Turns {
    /// The stream whose slots the role takes or fills, and what it waits for there.
    #[inline(always)]
    fn stream(&self) -> Option<(Stream, Action)> {
        match self.role {
            0 => Some((Stream::Input, Action::Wait)),
            2 => Some((Stream::Output, Action::Reserve)),
            _ => None,
        }
    }

    /// Where the role's own counter is and where the other side's, if it has a stream.
    #[inline(always)]
    fn counters(&self) -> Option<(u64, u64)> {
        self.stream().map(|(stream, action)| {
            let (received, consumed) = (stream.address(), stream.address() + 4);
            match action {
                Action::Wait | Action::Pop => (consumed, received),
                Action::Reserve | Action::Push => (received, consumed),
            }
        })
    }

    #[inline(always)]
    fn reason(&self) -> u64 {
        dataflow::WAIT_REASON + (self.role as u64 + 1) * 4
    }

    /// `role`'s turns of a run over a ring of `capacity` slots. The counters go on from the region's
    /// last run.
    #[inline(always)]
    pub fn new(role: u32, capacity: u16) -> Self {
        let mut turns = Self {
            role,
            capacity,
            own: 0,
            peer: 0,
        };
        if let Some((own, peer)) = turns.counters() {
            publish();
            (turns.own, turns.peer) = (read(own) as u16, read(peer) as u16);
        }
        turns
    }

    /// Whether the batch's slot is there, by the counters last read.
    #[inline(always)]
    fn ready(&self) -> bool {
        match self.stream() {
            None => true,
            Some((_, Action::Wait | Action::Pop)) => dataflow::ready(self.peer, self.own, 1),
            Some(_) => dataflow::room(self.own, self.peer, self.capacity, 1),
        }
    }

    /// Wait for the batch's slot: an operand for T0, room for T2.
    #[inline(always)]
    pub fn begin(&mut self) -> Result<(), u32> {
        let (Some((stream, action)), Some((_, peer))) = (self.stream(), self.counters()) else {
            return Ok(());
        };
        if self.ready() {
            return Ok(());
        }
        write(self.reason(), dataflow::stream_wait(stream, action));
        let mut poll = Poll::new();
        while !self.ready() {
            poll.tick()?;
            self.peer = read(peer) as u16;
        }
        write(self.reason(), 0);
        Ok(())
    }

    /// Hand the batch's slot on. The coprocessor has drained; the fence keeps this store after it.
    #[inline(always)]
    pub fn end(&mut self) {
        if let Some((own, _)) = self.counters() {
            publish();
            self.own = self.own.wrapping_add(1);
            write(own, self.own as u32);
        }
    }

    /// Retire `batch` and wait until the other roles have.
    #[inline(always)]
    pub fn meet(&mut self, batch: u32) -> Result<(), u32> {
        write(self.reason(), dataflow::RETIRE_WAIT);
        write(dataflow::ROLE_PROGRESS + self.role as u64 * 4, batch);
        let mut poll = Poll::new();
        loop {
            publish();
            // All the loads before the first is used, so that they overlap.
            let peer = self.counters().map_or(0, |(_, peer)| read(peer));
            let abort = read(dataflow::ABORT);
            let at = [0, 4, 8].map(|role| read(dataflow::ROLE_PROGRESS + role));
            // Before the meeting, though it may be over: what follows it is a kernel.
            if abort != 0 {
                return Err(abort);
            }
            if at[0] >= batch && at[1] >= batch && at[2] >= batch {
                self.peer = peer as u16;
                write(self.reason(), 0);
                return Ok(());
            }
            poll.count()?;
        }
    }

    /// Retire the run's last batch without waiting: nothing follows it in this region, and the
    /// mover's `KERNEL_WAIT` joins the roles.
    #[inline(always)]
    pub fn leave(&self, batch: u32) {
        write(dataflow::ROLE_PROGRESS + self.role as u64 * 4, batch);
        publish();
    }
}
