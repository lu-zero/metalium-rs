# From a failing Burn conformance test to a working feature

Burn's own backend tests say what a Burn backend must do. Each entry of an expected-failures list is a gap in
`burn-tt`, a limit we chose, or a defect in the test. This is how to tell which, fix a gap so that it stays fixed, and
shrink the list. How to run the suite, its lanes, results and categories are in the
[crate's README](../../crates/burn-tt-conformance/README.md); what a finished operation must have is in
[adding-an-op.md](adding-an-op.md).

**A test going green is the start of the evidence, not the end.** The vendored test says the behaviour is right for
one input, often with a loose tolerance (some gradients allow 50%). It does not say that the card computed it, that
the host did nothing, or that other shapes work. Every fix gets a gate of ours that claims more, and that is seen
failing first.

## 1. Run and read

```bash
cargo xtask conformance --release                                  # the whole suite on ttsim
cargo xtask conformance --release --filter softmax --filter ctc    # a slice
```

| Outcome | Means | Do |
|---|---|---|
| unexpected failure | a regression, or a test the list has never seen | triage it |
| unexpected pass | a fix closed it, yours or a neighbour's | find out why, then remove the entry |
| stale entry | the test is gone | delete the entry |
| `todo` | listed and never explained | explain or fix it |

Each test's output, with the `TT_REPORT=1` table of what ran where, is in `target/conformance/<stamp>/out/`.

**Cluster, then order by dependency.** Group by the first line of the panic. One missing capability breaks dozens of
tests, and fixing it exposes what was behind it, so fix the one the others wait for and run again. After that, order
by what models need.

## 2. Decide what kind of failure it is

| Kind | Looks like | Verdict |
|---|---|---|
| Gap | `unsupported operation X` for a case Burn defines | Fix it. "Not needed yet" is a deferral, not a design. |
| Sharp edge | an opaque message, a panic on the server thread, an error that surfaces only at read-back | Fix it *and* make the refusal name the operation and its input. A server panic ends the attachment. |
| By design | refused for a technical reason or a recorded decision (F64 is not a Tensix dtype) | Keep it listed, with the reason. |
| Precision | `not approx eq` | Find the mechanism first (step 3). Never loosen the vendored tolerance. |
| Slow | a timeout | Run it on silicon with a long limit. If it passes there it is a `timeout` or `slow` entry. |
| Test defect | the failure is in the test or its macro | List it with the diagnosis. The vendored tree is pinned; never patch it. |

Ask whose limit a "not supported" is. "Burn leaves duplicate indices undefined" means any order is allowed, not that
the card cannot do it. A limit borrowed from another framework is not a reason either.

## 3. Reproduce and find the cause

You are done when you can state the cause in one sentence that a test could contradict.

- **Run the one test.** Build with the runner, then run the binary from the crate's directory:
  `target/release/deps/tensor-<hash> <test path> --exact --nocapture`, with `TT_REPORT=1`. The printed name is
  `<binary>::<test path>`.
- **A late error** is read with `try_into_data`, which returns the failing operation; `into_data` panics and hides it.
- **A hang** is a stack, not a guess: run the binary *under* `gdb -batch -ex run`, interrupt it and take
  `thread apply all bt`. Burn's `#[might_panic]` macro deadlocks on its own lock when the panic text differs from the
  one it expects, so a correct refusal can look like a hang.
- **Probe the neighbours** with a throwaway test to learn whether an oddity belongs to this bug.

**For a numeric miss, attribute in this order,** cheapest first:

1. `--accurate`, or `--exact`: if it passes, the cause is the Matrix Unit's matmul
   ([matmul accumulation](../learnings/silicon-operating-notes.md)), not the operation under test.
2. `--reference-flex` with the same dtype: if burn-flex misses too, the type has too few bits for the tolerance.
3. An f64 oracle on the operands *as the device holds them*, rounded to the test's dtype, not on the literals in the
   test.

What survives all three is a finding: do not list it, fix it. Reproduce the number by hand before naming a mechanism,
or write "attributed, not decomposed". Copying the neighbouring entry's reason has been wrong before.

To decompose an unknown rounding rule, vary one effect at a time, fit a model, and score its variants against the
device on random data. The right rule is the one with zero mismatches.

## 4. Design the fix

Prefer, in order: compose operations that exist; widen a guard after checking the operation really is indifferent to
what it excludes; reuse a sibling's path; decline early and by name what the device cannot hold; return a typed error
where a panic stood; a new kernel only when nothing composes.

- **No host fallback.** A read back is allowed only where the result's shape depends on the data, and then the
  smallest one.
- **No new knob** without a measured need.
- **Check what a primitive costs before the plan leans on it.** A staged gather makes the host name `outputs x axis`
  addresses. If the design stands only up to a size, make that an explicit limit, refused by name.
- **A half-precision default that rounds every step** is a precision defect in waiting: override the method, and the
  generated wrapper widens once and rounds once.
- **Do not nest autodiff in a backward step.** The outer `backward()` holds autodiff's graph lock while it runs the
  backend's method, and an inner graph waits for it for ever.
- **A fuser sees a graph, not its values.** burn-fusion hands scalars over as ids and reuses a plan for the same graph
  with other scalars. Record what a match assumed and check it when the plan executes, with the unfused operations as
  the way out.
- Clear the *inputs* of an invalid case, not only its result: `0 * NaN` is NaN.

Say what the change deliberately does not handle.

## 5. Gate it

Write `crates/tt-tests/tests/stepNNN_<what>.rs` as [adding-an-op.md](adding-an-op.md#the-gate) describes. What
conformance work has taught in addition:

- **Demand equality where the arithmetic allows it.** Choose data so that every product and sum is exact (small
  integers, quarters); then "equal to Flex" is fair even in another summation order. Keep the derived bound for the
  rest.
- **An oracle other than Flex has conditions of its own.** Assert them in the gate.
- **A control must be able to fire.** Order does not matter to `min` and `max`; a tie (`-0.0` against `+0.0`), a NaN
  or a later duplicate does. Count how many controls fired. A control that differs for a bookkeeping reason, such as a
  missing gradient, is not one.
- **Say whose arithmetic a NaN test tests.** The Matrix Unit turns NaN into infinity and `inf * 0` into 0. Run such a
  case in exact mode to test the operation.
- **A rounding test must know which results round:** a selection returns an operand's value exactly.
- **For a fused path, run each other scalar right after the plan it must not reuse.**
- **Mutate the implementation in several places.** Symmetric data hides swapped axes; random data hides `<` against
  `<=`.

## 6. Re-run

```bash
cargo xtask conformance --release --filter <module> --filter <its neighbours>
cargo xtask silicon --release --device 0 --filter stepNNN_x:: --filter <module>
```

Expect the target tests to pass, often others with them, and no new failure: a new one is a defect in the fix. Check
the number of tests that ran, not only the list of filters.

- **A dtype's suite finds bugs in the dtype beside it.** A change to what F16 does usually reaches BF16. The BF16
  suites run on silicon only.
- **Changing a declared contract** (`dtype_usage`, a limit, a refusal) breaks gates that pin the old value on purpose.
  Search for the function and the value first, then run `cargo test --workspace --release --no-fail-fast`.
- Finish with `--strict`: on a clean backend it costs nothing, and it is the evidence that nothing fell back.
- Then the checks for the layer you changed, listed in [AGENTS.md](../../AGENTS.md).

## 7. Shrink the list and write it down

- `cargo xtask conformance --release --update` drops the entries that pass, in the list of the lane it ran. **Re-read
  every surviving reason:** a group whose cause changed is now described wrongly.
- Add the gate, and the conformance modules that are now clean, to `SMOKE` in `xtask/src/silicon/smoke.rs`. A filter that
  matches nothing fails the run, so a renamed test cannot go quiet.
- Update the family's row in [burn-op-notes.md](burn-op-notes.md): the contract, the limit, the gate. Run
  `cargo xtask burn-coverage`.
- Record a hardware fact in [silicon-operating-notes.md](../learnings/silicon-operating-notes.md), a simulator quirk
  in [ttsim-divergence.md](../learnings/ttsim-divergence.md), a timing in
  [performance-log.md](../learnings/performance-log.md), and what the fix exposed in the
  [roadmap](../plans/roadmap.md).

When the simulator and silicon disagree, silicon decides: keep the gate, and give the simulator's side a divergence
row.
