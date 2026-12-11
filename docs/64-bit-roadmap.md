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

### Phase 2 — 64-bit address space and memory

- Introduce a 64-bit guest address width without flipping the global
  `GuestUSize` under the 32-bit path. Likely a generic width parameter (e.g.
  `Ptr<T, const MUT, A = u32>`) or a parallel 64-bit pointer type, so 32-bit
  code is unchanged.
- A `Mem`-equivalent for the 64-bit address space, with a dynarmic page table
  and fastmem so A64 accesses do not pay an FFI crossing each.
- Wire `Cpu64`'s memory callbacks into that `Mem` instead of the flat buffer.

### Phase 3 — Mach-O loader and dyld

- Load 64-bit Mach-O (`MH_MAGIC_64`, `LC_SEGMENT_64`, 64-bit `nlist`),
  selecting the `arm64` slice from a fat binary.
- Modern binaries use `LC_DYLD_CHAINED_FIXUPS` (and `LC_DYLD_EXPORTS_TRIE`)
  rather than classic rebase/bind opcodes; implement chained-fixup walking.
- System frameworks live in the dyld shared cache, not as standalone dylibs;
  decide between HLE stubs (as today) and cache parsing.

### Phase 4 — Objective-C runtime (64-bit)

- 64-bit `objc_class`/`objc_object` layout, `isa` masking, tagged pointers,
  non-fragile ivars (ivar-offset variables), and the relative/"small" method
  list format.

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
