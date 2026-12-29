---
name: rust-code-quality
description: >-
  Idiomatic, high-performance Rust engineering standards and code review rubric for metalium-rs.
  Use whenever writing, refactoring, designing APIs for, or reviewing Rust code across host crates,
  Burn backend, models, server, xtask, tests, or bare-metal no_std firmware.
---

# Rust Code Quality & Review Standard (`metalium-rs`)

Enforceable rules for authoring and reviewing Rust across host crates, `burn-tt`, `tt-models`, `tt-serve`, `xtask`,
tests, and `no_std` RISC-V firmware. Every rule aligns with ADRs 0001–0009 and `AGENTS.md`.

## 1. Structural Guidance

Numbers here are where to stop and ask, not limits to code against. Meeting one by cutting at a line, or by a struct used
once, makes the code worse. `cargo xtask check-quality` holds what is mechanical (its `--help` lists it).

| Unit | Ask from | What to ask |
|---|---:|---|
| Hand-written prod `.rs` file, inline tests not counted | `1,000` LOC | Does it do one job? Split by responsibility, never at a line. Over `2,500` LOC `check-quality` fails it unless `xtask/quality-ratchet.toml` lists it with a reason. |
| Function body | `120` LOC | Does it have stages with names? Extract those; keep hot/cold `#[inline]` explicit in firmware. A flat `match` or table may be long. |
| Positional parameters | `5` | Do some belong together, travel together or get swapped by mistake? Bundle those into a type with a meaning. Else keep them, and past Clippy's 7 write the `allow` with its reason: `check-quality` counts those, and the count only goes down. |
| Core stateful struct | `10` fields | Do groups of fields change together, or does the borrow checker force clones? Compose those into owned sub-structs. |
| `#[allow(clippy::...)]` | `1` | Is the lint wrong here? Say why in a comment; never module/crate-wide `#![allow(...)]`. |

## 2. Type-Driven Design (Make Illegal States Unrepresentable)

- **No primitive obsession.** Replace raw `u32` opcodes, interchangeable `u64` IDs/bytes/slots, 2-valued `usize` axes, raw `(u8, u8)` tile coords, and sentinel values (`u8::MAX`, `u64::MAX`, `usize::MAX`) with `#[repr(u8/u32)]` enums or transparent newtypes (`BufferId(u64)`, `L1Addr(u32)`, `MoverEntry([u32; 8])`, `NocCoord`).
- **Typed bitflags.** Use `bitflags!` in host crates and `#[repr(transparent)]` newtypes in dep-free `tt-isa`/`tt-firmware`; never pair raw integer bitmask constants with parallel `NAMES` arrays.
- **No boolean parameter soup.** Replace multi-`bool` signatures (`a_transposed`, `b_transposed`, `bf16`, `inverse`, `store`, `mean`) with 2-variant enums or typed option structs.
- **Typestate / variant-carrying enums over `Option` bags.** Encode lifecycle, stage, and mode invariants directly (`enum UnitState { Idle, Active(DramRuntime) }`, `enum StageRole { First, Middle, Last }`) instead of flat `Option<T>` fields guarded by `.unwrap()`/`.expect()`.
- **No stringly-typed control flow.** Never key finite caches/dispatch tables on `String`, or detect error kinds with `.contains(...)` on formatted messages.

## 3. Traits & Abstraction Over Copy-Paste

- **Rule of Three (Rule of Two for stateful infrastructure).** Extract a cohesive trait or generic struct instead of repeating runners, caches, loaders, match tables, or N-layer forwarding boilerplate.
- **Small, composable traits (`<= ~15` methods).** Split mega-traits into focused sub-traits with default/blanket delegation (e.g., `SessionBacked`) instead of copy-pasting 100+ forwarding methods across engines.
- **Static dispatch on hot paths.** Use generics/`impl Trait` in tight loops; use enum dispatch or trait objects at coarse boundaries.
- **Never downcast via `TypeId::of` + `Box<dyn Any>`** to work around a missing trait. Define an internal extension trait or shared helper instead.
- **Architecture neutrality (ADR 0001).** Generic traits and runners carry no model names, shapes, or checkpoint quirks.

## 4. Module Cohesion, Borrow Splitting & Encapsulation

- **Borrow splitting is a performance optimization.** Group fields of large structs into owned sub-structs so methods borrow `&self.a` alongside `&mut self.b` instead of cloning `Vec`s to satisfy the borrow checker.
- **Private by default.** Use `pub(crate)` for internal sharing. Never expose `pub` fields whose invariants couple (`rows`/`cols`/`elem`/`placement`), and never export internal compiler/runtime plumbing as `pub mod`.
- **Gate test hooks.** Keep fault injectors and `probe_*` entry points behind `#[cfg(any(test, feature = "test-probes"))]` — never ship intentionally-wrong fault injectors in release public APIs.
- **No `include!()` code sharing.** Write proper library modules parameterized by generics or `const` generics.

## 5. Performance & Zero-Cost Idioms

- **Zero avoidable hot-path allocations.** Return iterators over `Vec`, use stack arrays/slices for bounded payloads, borrow (`&str`, `&[T]`) instead of `.clone()`/`.to_vec()`, and prefer compact command enums over nested `Box<dyn FnOnce>`.
- **Keep enums compact.** Box cold or oversized variants (`clippy::large_enum_variant`) so common variants in maps/slices do not pay worst-case padding.
- **Zero telemetry tax when disabled (ADR 0002).** Guard `Mutex` locks and `Instant::now()` behind a relaxed `AtomicBool` fast path. Never use `Box::leak` string interners. Bound a memo cache only where its keys were seen to grow without end: evicting a compiled program means building it again in the middle of a run.
- **Direct indexing over scans.** Index fixed tables by enum discriminant instead of `.iter().position(...)` or `HashMap<String, _>`.
- **Bare-metal / `no_std` (`tt-isa`, `tt-firmware`):**
  - Strictly zero external dependencies; zero `core::fmt` or panic formatting strings.
  - Avoid RV32 `u64` register-pair tax: use `L1Addr(u32)` with `From<L1Addr> for u64` on the host boundary.
  - Outline cold/profile paths (`#[inline(never)]`); avoid vtable dispatch and monomorphization bloat in L1-constrained images.
  - Check `cargo xtask fw-size` (default and `--features profile`) on every firmware change.

## 6. Errors, Panics & Resource Safety

- **Typed errors where a caller acts on them.** A caller that matches on, maps or retries an error gets an enum with `core::error::Error` (`thiserror` allowed in host crates; manual impls in dep-free `tt-isa`/`tt-firmware`/`tt-layout`), one a subject: never one enum for a whole crate. Text is enough where it is only printed, as in `xtask`. Collapse nested `Result<Result<T, E1>, E2>` into one enum.
- **No panic that something outside can cause.** A malformed request, a bad file or environment variable, a failed allocation and a hardware error are returned, never `.expect()`ed. `check-quality` holds this in `tt-serve`, `tt-device`, `tt-kmd` and the loaders. An invariant the code itself keeps is stated with `.expect("why it holds")`: never hide a broken one behind a default or an error nobody can act on. Prefer that to a bare `.unwrap()`.
- **Checked boundary math.** Use `checked_add`, `checked_mul`, `checked_sub`, and `try_from` at every FFI, MMIO, DMA, stride, and slice-index boundary. Never let wrapping `+` guard raw pointer arithmetic or use unchecked narrowing `as` casts.
- **RAII for hardware resources.** Release GDDR tensors, DMA buffers, and device handles via `Drop` rather than manual `.free()` on every error path. Never silently discard cleanup errors affecting hardware safety (`let _ = unpin_pages(...)`).

## 7. `unsafe` Hygiene, Concurrency & Configuration

- **Forbid `unsafe` where unneeded.** Place `#![forbid(unsafe_code)]` at crate root for every crate that does not touch FFI, MMIO, DMA, or bare-metal hardware.
- **Document every proof.** Enforce `unsafe_op_in_unsafe_fn`; every `unsafe` block and `unsafe impl` requires an adjacent `// SAFETY:` comment stating the exact invariant and why it holds.
- **Sound public APIs.** Never expose a safe function that can trigger UB (e.g., `&mut` from `&self`, aliasing `&'static mut` from `static mut`, safe slice borrows over active DMA buffers). On single-core firmware, wrap globals in `LocalCell<T>` (`UnsafeCell` with `get`/`set`/`with`) instead of `static mut`.
- **Poisoning discipline.** Do not blindly call `into_inner()` on a poisoned `Mutex` guarding multi-field invariants without validating or resetting state.
- **Centralized config.** Parse and validate every `TT_*` env var once at startup into a typed `Config` struct per layer. Never re-read `std::env::var` in hot loops. Never pass settings across async or fusion worker threads via `thread_local!`.
- **Clean dependency boundaries.** Centralize shared versions in `[workspace.dependencies]`; keep `tt-ttsim*` and `burn-flex` out of shipped crates (`check-no-sim-in-ship`, `check-no-flex-in-backend`).

## 8. Authoring Workflow

1. **Discover before writing.** Query Scryer (`search_symbols`, `get_file_outline`, `query_adrs`) before adding any type, helper, or module — reuse existing traits and primitives.
2. **Ask before it grows.** Split a file when it takes on a second job, and a function when a stage of it has a name.
3. **Design types before bodies.** Nail down enums/newtypes, error type, ownership/borrow split, and visibility before writing implementation code.
4. **Keep docs accurate.** Attach every doc comment to its exact item, in present tense, with no phase numbers or dates (`AGENTS.md`).
5. **Verify before handoff.** Run `cargo fmt --all --check`, `cargo clippy` (host + silicon + firmware default and `--features profile`), `cargo xtask check-quality` (`--list <crate>` shows its hits; lower the ceilings you beat with `--tighten`, never raise one), `cargo xtask fw-size` (when touching firmware), and relevant unit/sim/silicon gates.

## 9. Review Protocol (For Review Agents)

Classify every finding strictly by severity:

| Severity | Definition | Action |
|---|---|---|
| **P0 (Blocker)** | Soundness/UB, missing `// SAFETY:`, unchecked overflow/alignment at FFI/DMA/MMIO, hardware safety/fence bug, safe API exposing mutable aliasing or DMA race, panic/unwrap on untrusted or runtime-recoverable path, broken ADR or `no-sim`/`no-flex` boundary. | Must fix; `REQUEST_CHANGES`. |
| **P1 (Major)** | A second job added to a file or function that already has one, unjustified `#[allow(clippy::...)]`, copy-pasted abstraction violating Rule of Three (or `Box<dyn Any>`/`TypeId` hack), hot-path alloc/clone/lock/syscall regression, new `Result<_, String>` or raw `env::var` outside config, release-exposed `probe_*` fault injector. | Must fix before merge; `REQUEST_CHANGES`. |
| **P2 (Minor)** | Primitive obsession where enum/newtype fits, overly wide visibility (`pub` vs `pub(crate)`), misattached or stale doc comments, minor style/naming drift. | Fix or file follow-up. |

Output **only verified findings grounded in read code**, ordered `P0 → P2`, using this exact format, followed by `APPROVE` or `REQUEST_CHANGES`:

```text
[P0|P1|P2] path/to/file.rs:LINE — <rule> — <concrete fix>
```
