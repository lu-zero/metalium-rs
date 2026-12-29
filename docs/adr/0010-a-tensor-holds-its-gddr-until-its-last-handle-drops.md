---
number: 10
title: "A tensor holds its GDDR until its last handle drops"
status: "accepted"
affected_paths:
  - "crates/tt-kernels/src/lease.rs"
  - "crates/tt-kernels/src/tensor.rs"
  - "crates/tt-kernels/src/tensor/alloc.rs"
  - "crates/tt-kernels/src/tensor/layout.rs"
  - "crates/tt-kernels/src/session.rs"
  - "crates/tt-kernels/src/session/memory.rs"
  - "crates/tt-kernels/src/mesh.rs"
  - "crates/tt-kernels/src/mesh/exchange.rs"
  - "crates/tt-kernels/src/mesh/lane.rs"
  - "crates/tt-kernels/src/mesh/trace.rs"
  - "crates/burn-tt/src/tp.rs"
  - "crates/burn-tt/src/tp/run.rs"
  - "crates/burn-tt/src/tp/gather.rs"
  - "crates/burn-tt/src/tp/reserve.rs"
---

# 10. A tensor holds its GDDR until its last handle drops

## Context
A `DramTensor` named slots and owned nothing: `Session::free` gave them back, and dropping a tensor leaked them. Every
early return of an op that had allocated had to free by hand, and many did not. Freed by hand, slots could also be
given to another tensor while a view, or the other card's end of a link, still used them.

The card runs behind the host. When a handle is dropped, a queued op may still read the slots, and a trace may read
them at every replay.

## Decision
**The allocator hands out leases** (`tt_kernels::lease`). A tensor, its views and its copies share one, and the slots go
back when the last of them is dropped. `Slots` says where a tensor lies and owns nothing.

**A drop only puts the slots on a list.** The session goes through it before it allocates, along the one path that
frees: a slot waits there until the queue has run, the open capture has ended and no live trace holds it. None of this
depends on what an op declared: everything allocated when a capture ends is its trace's until the trace is released.

**A mesh holds what crosses a link** until the sender is idle. A card's own queue says nothing of what the other end
still reads.

## Rejected
- **Free on every failing path by hand,** or through an attribute on each method: something to remember for each op.
- **Free in the drop itself:** it cannot know what the card has still to run.
- **A lease held by each queued op:** the queue's own wait covers it, for no work an op.
- **An allocator on the card:** the host writes addresses into programs and traces before the card runs them.

## Consequences
- An op may fail with a plain `?`. `Session::free` is a drop that reports the queue's error at once.
- What the session keeps for a tensor (a packed twin) must not hold that tensor's lease, or it would never be freed:
  it keeps `Slots` or a `WeakTensor`.
- A replay does nothing for leases.
- What names buffers by number rather than by handle (`burn-tt`'s tables) still frees by number.
