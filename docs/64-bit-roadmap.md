# 64-bit (arm64) support roadmap

HyperHLE (like upstream touchHLE) emulates **32-bit** iPhone OS apps
(ARMv6/ARMv7). Every iOS app built for iOS 7 or later ships an `arm64` slice,
and from iOS 11 onward that is the *only* slice, so those apps cannot run on
the 32-bit core. Adding real 64-bit support is not a single feature: it is a
ground-up effort that touches nearly every subsystem. This document tracks the
plan so the work can proceed in reviewable phases without destabilising the
working 32-bit emulator.

Guiding principle: **the 32-bit path must keep working at every step.** 64-bit
is added as a parallel capability (new types, new code paths) and only becomes
the default for a binary once the whole pipeline for it exists.

## Why this is large

The codebase is built around 32-bit assumptions:

- `GuestUSize = u32` / `GuestISize = i32` (`src/mem.rs`), used at ~1000 call
  sites, and the `Ptr<T>`/`ConstPtr<T>`/`MutPtr<T>` type system is `u32`-backed.
- dynarmic was compiled A32-only; the C++ wrapper targeted `Dynarmic::A32::Jit`.
- The Objective-C runtime (`src/objc.rs`) uses 32-bit object/class layouts.
- All ~320 framework files assume the 32-bit ABI, where `CGFloat` is `f32` and
  `NSInteger`/`NSUInteger` are 32-bit. On arm64 `CGFloat` is `f64` and those
  integers are 64-bit, so most struct layouts and many signatures change.
- 64-bit apps target a much newer, larger framework surface (iOS 7–11+) than
  the iPhone OS 2–4 era frameworks implemented here.

## Phases

### Phase 1 — CPU core (done, foundation)

- `src/cpu/dynarmic_wrapper/build.rs`: build dynarmic with `DYNARMIC_FRONTENDS`
  = `A32;A64`.
- `src/cpu/dynarmic_wrapper/lib.cpp`: a second environment/wrapper on
  `Dynarmic::A64::UserCallbacks` / `Dynarmic::A64::Jit`, parallel to the A32
  one. Register file (X0–X30, SP, PC, V0–V31, PSTATE, FPCR/FPSR), SVC,
  exception and undefined-instruction handling, flat guest memory.
- `src/cpu/dynarmic_wrapper/lib.rs`: FFI declarations plus a safe `Cpu64`
  owner with `A64StopReason`, and unit tests that execute real A64 code
  (arithmetic, memory load/store, SVC, undefined instruction).

The A64 core runs today against a flat, identity-mapped guest region and is not
yet connected to anything else.

### Phase 2 — 64-bit address space and memory (done: core wiring)

- `src/mem64.rs`: `Mem64`, a sparse 64-bit guest address space. Regions are
  mapped on demand (`map`, `alloc`), backed by host pages only where used, with
  a guarded null region at the bottom so a guest NULL dereference faults. Typed
  and byte read/write, page-straddling handled.
- `src/cpu64.rs`: the safe `Cpu64` (moved here from the wrapper crate, matching
  how `Cpu` lives in `src/cpu.rs`) plus the `touchHLE_cpu64_*` memory callbacks.
  `Cpu64::run`/`step` take a `&mut Mem64`; the C++ A64 wrapper routes every
  guest access through those callbacks, exactly as the 32-bit core calls into
  `Mem`. Unit tests execute real A64 code against `Mem64` (arithmetic, loads and
  stores, a loop, a subroutine call, stack use, undefined-instruction and
  unmapped-access faults).

  Still to do in this phase as a performance follow-up: a dynarmic page table +
  fastmem so A64 accesses don't each cross the FFI boundary (the 32-bit path
  gained this later too — correctness first). And, when the loader needs it, a
  generic guest-pointer width so `abi`/`Ptr` can describe 64-bit pointers
  without flipping the 32-bit `GuestUSize`.

### Phase 3 — Mach-O loader and dyld (done: static image loading)

- Done: `src/mach_o64.rs` parses an `arm64` `MH_EXECUTE` Mach-O (thin or the
  `arm64` slice of a fat binary), maps every loadable `LC_SEGMENT_64` into
  [`Mem64`] with the file bytes copied and the tail zero-filled, skips
  `__PAGEZERO`/guard and zero-`vmsize` segments, and resolves the entry
  point from `LC_MAIN` (`entryoff` relative to the slid `__TEXT` base) or an
  old-style arm64 `LC_UNIXTHREAD` PC. A total-mapped budget guards against a
  corrupt `vmsize`. A real binary's entry code now executes end-to-end on
  [`Cpu64`] (unit-tested with a synthetic image). The loader records the
  linked dylibs, dylinker, and whether chained fixups / dyld info are
  present, for the linking work below. No dynamic linking happens yet.
- Done: `src/dyld64.rs` walks `LC_DYLD_CHAINED_FIXUPS` — the chained-fixup
  format modern arm64 binaries use instead of classic rebase/bind opcodes.
  It applies rebases in place (adding the slide, for pointer formats
  `DYLD_CHAINED_PTR_64` and `DYLD_CHAINED_PTR_64_OFFSET`) and collects the
  binds (imported symbol name, library ordinal, addend) for symbol
  resolution. The loader runs it after mapping and exposes the binds on
  `MachO64`. Unit-tested on synthetic blobs and end-to-end through the
  loader. arm64e (pointer authentication) is rejected for now.
- Done: host-call dispatch and bind resolution. `src/dyld64.rs` gives each
  imported symbol a one-instruction guest stub (`SVC #n`) and resolves a
  bind by writing that stub's address into its pointer slot; calling through
  the import traps, the run loop invokes the Rust implementation (AArch64
  ABI: args in X0-X7, result in X0) and returns to the caller (PC <- X30).
  `src/libc64.rs` provides a small, general libc subset (exit, strlen,
  memcpy/memset, malloc/calloc/free, write, putchar, abs). `src/run64.rs`
  ties it together — load, relocate, bind, set up a stack, run the entry
  point to exit — and is wired to a developer CLI flag, `--run64 PATH`,
  that runs an arm64 Mach-O headlessly and prints its exit status. A real
  arm64 program that calls libc through the GOT now runs end to end; see
  `dev-scripts/gen-arm64-sample.py` for a sample generator.
- Next: the classic `LC_DYLD_INFO` rebase/bind opcodes for older 64-bit
  binaries, and `LC_DYLD_EXPORTS_TRIE`. ASLR slide is plumbed through but
  passed as 0. A full argument/return ABI marshaller (the 64-bit analogue of
  `CallFromGuest`) will replace the direct register access host functions use
  now, once more than the libc subset is needed.
- Next: system frameworks live in the dyld shared cache, not as standalone
  dylibs; decide between HLE stubs (as today) and cache parsing.

### Phase 4 — Objective-C runtime (64-bit)

- 64-bit `objc_class`/`objc_object` layout, `isa` masking, tagged pointers,
  non-fragile ivars (ivar-offset variables), and the relative/"small" method
  list format.
- This, plus the frameworks below, is the bulk of the remaining work: it is
  what stands between "an arm64 C program runs" (done) and "an arm64 iOS app
  launches". A real app's entry point calls straight into UIKit/Foundation
  through the Objective-C message send, none of which exists for 64-bit yet.

### Phase 5 — Frameworks (64-bit ABI)

- Make framework bindings width-aware: `CGFloat` = `f64`, `NSInteger`/
  `NSUInteger` = 64-bit, and the struct layouts and calling convention
  (AAPCS64) that follow. Expand coverage toward the iOS 7+ surface real games
  need.

### Phase 6 — Bring-up and tests

- Launch a real arm64 app end to end; add regression tests (TestApp built for
  arm64 where possible, otherwise Rust unit tests) at each milestone.

## Testing the CPU core now

```
RUSTFLAGS="-C link-arg=-latomic" cargo test -p touchHLE_dynarmic_wrapper
```

This builds dynarmic with the A64 frontend and runs the `Cpu64` unit tests in
isolation, without the rest of the emulator.
