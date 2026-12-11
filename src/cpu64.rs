/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */
//! AArch64 (A64) CPU emulation.
//!
//! This is the 64-bit counterpart of [crate::cpu], driven by dynarmic's A64
//! frontend through [touchHLE_dynarmic_wrapper]. It is the CPU of the
//! in-progress 64-bit (arm64) app support; it executes against the 64-bit
//! guest address space [crate::mem64::Mem64]. The Mach-O loader, Objective-C
//! runtime and framework layers that turn this into a running app are later
//! phases — see `docs/64-bit-roadmap.md`.
//!
//! Guest memory accesses made by the JIT come back here through the
//! `touchHLE_cpu64_*` callbacks below, which service them from the `Mem64`
//! passed to [`Cpu64::run`] / [`Cpu64::step`], mirroring how the 32-bit core
//! calls into [crate::mem::Mem].

use crate::mem64::{Mem64, VAddr64};
use std::ffi::c_void;
use touchHLE_dynarmic_wrapper::{
    touchHLE_DynarmicA64, touchHLE_DynarmicA64_delete, touchHLE_DynarmicA64_get_fpcr,
    touchHLE_DynarmicA64_get_fpsr, touchHLE_DynarmicA64_get_pc, touchHLE_DynarmicA64_get_pstate,
    touchHLE_DynarmicA64_get_register, touchHLE_DynarmicA64_get_sp,
    touchHLE_DynarmicA64_get_vector, touchHLE_DynarmicA64_invalidate_cache_range,
    touchHLE_DynarmicA64_last_exception_pc, touchHLE_DynarmicA64_new,
    touchHLE_DynarmicA64_run_or_step, touchHLE_DynarmicA64_set_fpcr, touchHLE_DynarmicA64_set_fpsr,
    touchHLE_DynarmicA64_set_pc, touchHLE_DynarmicA64_set_pstate,
    touchHLE_DynarmicA64_set_register, touchHLE_DynarmicA64_set_sp,
    touchHLE_DynarmicA64_set_vector,
};

// --- Memory callbacks, called from the C++ A64 wrapper (see lib.cpp) --------
//
// A read sets `*error` to true on a bad access and returns 0; a write returns
// true on a bad access. The C++ side turns either into a memory abort that
// halts the core. A panic (e.g. an unexpected null-pointer dereference) must
// not unwind through the C++ frames, so each call is wrapped in
// `catch_unwind`, exactly as the 32-bit callbacks are.

fn with_mem_read<T>(
    mem: *mut c_void,
    error: *mut bool,
    f: impl FnOnce(&Mem64) -> Result<T, crate::mem64::MemError>,
) -> T
where
    T: Default,
{
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `mem` is the `&mut Mem64` handed to run_or_step, live for the
        // duration of the call; we only read through it here.
        let mem = unsafe { &*(mem as *const Mem64) };
        f(mem)
    }));
    match res {
        Ok(Ok(value)) => {
            unsafe { error.write(false) };
            value
        }
        _ => {
            unsafe { error.write(true) };
            T::default()
        }
    }
}

fn with_mem_write(
    mem: *mut c_void,
    f: impl FnOnce(&mut Mem64) -> Result<(), crate::mem64::MemError>,
) -> bool {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: as above; this call has exclusive access to the Mem64.
        let mem = unsafe { &mut *(mem as *mut Mem64) };
        f(mem)
    }));
    // Return true (memory abort) on a bad access or a panic.
    !matches!(res, Ok(Ok(())))
}

#[no_mangle]
extern "C" fn touchHLE_cpu64_read_u8(mem: *mut c_void, addr: VAddr64, error: *mut bool) -> u8 {
    with_mem_read(mem, error, |m| m.read_u8(addr))
}
#[no_mangle]
extern "C" fn touchHLE_cpu64_read_u16(mem: *mut c_void, addr: VAddr64, error: *mut bool) -> u16 {
    with_mem_read(mem, error, |m| m.read_u16(addr))
}
#[no_mangle]
extern "C" fn touchHLE_cpu64_read_u32(mem: *mut c_void, addr: VAddr64, error: *mut bool) -> u32 {
    with_mem_read(mem, error, |m| m.read_u32(addr))
}
#[no_mangle]
extern "C" fn touchHLE_cpu64_read_u64(mem: *mut c_void, addr: VAddr64, error: *mut bool) -> u64 {
    with_mem_read(mem, error, |m| m.read_u64(addr))
}
#[no_mangle]
extern "C" fn touchHLE_cpu64_write_u8(mem: *mut c_void, addr: VAddr64, value: u8) -> bool {
    with_mem_write(mem, |m| m.write_u8(addr, value))
}
#[no_mangle]
extern "C" fn touchHLE_cpu64_write_u16(mem: *mut c_void, addr: VAddr64, value: u16) -> bool {
    with_mem_write(mem, |m| m.write_u16(addr, value))
}
#[no_mangle]
extern "C" fn touchHLE_cpu64_write_u32(mem: *mut c_void, addr: VAddr64, value: u32) -> bool {
    with_mem_write(mem, |m| m.write_u32(addr, value))
}
#[no_mangle]
extern "C" fn touchHLE_cpu64_write_u64(mem: *mut c_void, addr: VAddr64, value: u64) -> bool {
    with_mem_write(mem, |m| m.write_u64(addr, value))
}

/// Why [`Cpu64::run`] / [`Cpu64::step`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A64StopReason {
    /// The tick budget was exhausted (from `run`) or a single step completed.
    DoneOrStep,
    /// A load/store or instruction fetch hit unmapped or guarded memory.
    MemoryAbort,
    /// An undefined/unallocated instruction was executed.
    UndefinedInstruction,
    /// A breakpoint (`BRK`) instruction was executed.
    Breakpoint,
    /// An `SVC #imm` instruction was executed; carries the immediate.
    Svc(u32),
}

impl A64StopReason {
    fn from_raw(raw: i32) -> A64StopReason {
        match raw {
            -1 => A64StopReason::DoneOrStep,
            -2 => A64StopReason::MemoryAbort,
            -3 => A64StopReason::UndefinedInstruction,
            -4 => A64StopReason::Breakpoint,
            svc if svc >= 0 => A64StopReason::Svc(svc as u32),
            other => panic!("Unexpected A64 stop reason {other}"),
        }
    }
}

/// An AArch64 CPU core. Owns the dynarmic A64 JIT; the guest memory it runs
/// against is supplied per [`Cpu64::run`] / [`Cpu64::step`] call.
pub struct Cpu64 {
    cpu: *mut touchHLE_DynarmicA64,
}

impl Cpu64 {
    pub fn new() -> Cpu64 {
        let cpu = unsafe { touchHLE_DynarmicA64_new() };
        assert!(!cpu.is_null());
        Cpu64 { cpu }
    }

    /// Read a general-purpose register X0-X30 (index 0-30).
    pub fn reg(&self, index: usize) -> u64 {
        assert!(index < 31);
        unsafe { touchHLE_DynarmicA64_get_register(self.cpu, index) }
    }
    /// Write a general-purpose register X0-X30 (index 0-30).
    pub fn set_reg(&mut self, index: usize, value: u64) {
        assert!(index < 31);
        unsafe { touchHLE_DynarmicA64_set_register(self.cpu, index, value) }
    }

    pub fn sp(&self) -> u64 {
        unsafe { touchHLE_DynarmicA64_get_sp(self.cpu) }
    }
    pub fn set_sp(&mut self, value: u64) {
        unsafe { touchHLE_DynarmicA64_set_sp(self.cpu, value) }
    }
    pub fn pc(&self) -> u64 {
        unsafe { touchHLE_DynarmicA64_get_pc(self.cpu) }
    }
    pub fn set_pc(&mut self, value: u64) {
        unsafe { touchHLE_DynarmicA64_set_pc(self.cpu, value) }
    }

    /// Read a SIMD/FP register V0-V31 as its two 64-bit halves (low, high).
    pub fn vector(&self, index: usize) -> [u64; 2] {
        assert!(index < 32);
        let mut out = [0u64; 2];
        unsafe { touchHLE_DynarmicA64_get_vector(self.cpu, index, out.as_mut_ptr()) }
        out
    }
    /// Write SIMD/FP register V0-V31 from its two 64-bit halves (low, high).
    pub fn set_vector(&mut self, index: usize, value: [u64; 2]) {
        assert!(index < 32);
        unsafe { touchHLE_DynarmicA64_set_vector(self.cpu, index, value.as_ptr()) }
    }

    pub fn pstate(&self) -> u32 {
        unsafe { touchHLE_DynarmicA64_get_pstate(self.cpu) }
    }
    pub fn set_pstate(&mut self, value: u32) {
        unsafe { touchHLE_DynarmicA64_set_pstate(self.cpu, value) }
    }
    pub fn fpcr(&self) -> u32 {
        unsafe { touchHLE_DynarmicA64_get_fpcr(self.cpu) }
    }
    pub fn set_fpcr(&mut self, value: u32) {
        unsafe { touchHLE_DynarmicA64_set_fpcr(self.cpu, value) }
    }
    pub fn fpsr(&self) -> u32 {
        unsafe { touchHLE_DynarmicA64_get_fpsr(self.cpu) }
    }
    pub fn set_fpsr(&mut self, value: u32) {
        unsafe { touchHLE_DynarmicA64_set_fpsr(self.cpu, value) }
    }

    /// The PC of the instruction that last raised an undefined-instruction or
    /// breakpoint exception.
    pub fn last_exception_pc(&self) -> u64 {
        unsafe { touchHLE_DynarmicA64_last_exception_pc(self.cpu) }
    }

    /// Invalidate the JIT cache for `[start, start + size)`, e.g. after guest
    /// code at those addresses is rewritten.
    pub fn invalidate_cache_range(&mut self, start: VAddr64, size: u64) {
        unsafe { touchHLE_DynarmicA64_invalidate_cache_range(self.cpu, start, size) }
    }

    /// Run until the tick budget is spent or execution halts, servicing memory
    /// accesses from `mem`. Returns the stop reason and the ticks left.
    pub fn run(&mut self, mem: &mut Mem64, ticks: u64) -> (A64StopReason, u64) {
        let mut ticks = ticks;
        let raw = unsafe {
            touchHLE_DynarmicA64_run_or_step(
                self.cpu,
                (mem as *mut Mem64).cast::<c_void>(),
                Some(&mut ticks),
            )
        };
        (A64StopReason::from_raw(raw), ticks)
    }

    /// Execute a single instruction, servicing memory accesses from `mem`.
    pub fn step(&mut self, mem: &mut Mem64) -> A64StopReason {
        let raw = unsafe {
            touchHLE_DynarmicA64_run_or_step(self.cpu, (mem as *mut Mem64).cast::<c_void>(), None)
        };
        A64StopReason::from_raw(raw)
    }
}

impl Default for Cpu64 {
    fn default() -> Cpu64 {
        Cpu64::new()
    }
}

impl Drop for Cpu64 {
    fn drop(&mut self) {
        unsafe { touchHLE_DynarmicA64_delete(self.cpu) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE: VAddr64 = 0x1000;

    /// A `Mem64` with `insns` loaded at [`CODE`] (one mapped region covering
    /// code and some scratch data/stack space), plus a `Cpu64` whose PC is set
    /// to the first instruction.
    fn setup(insns: &[u32]) -> (Cpu64, Mem64) {
        let mut mem = Mem64::new(1);
        // Map code + scratch: pages 0x1000..0x6000.
        mem.map(CODE, 0x5000).unwrap();
        for (i, insn) in insns.iter().enumerate() {
            mem.write_u32(CODE + (i as u64) * 4, *insn).unwrap();
        }
        let mut cpu = Cpu64::new();
        cpu.set_pc(CODE);
        (cpu, mem)
    }

    #[test]
    fn executes_arithmetic_and_svc() {
        // MOVZ X0, #5 ; MOVZ X1, #7 ; ADD X2, X0, X1 ; SVC #0
        let (mut cpu, mut mem) = setup(&[
            0xD2800000 | (5 << 5),
            0xD2800000 | (7 << 5) | 1,
            0x8B010002,
            0xD4000001,
        ]);
        let (reason, _) = cpu.run(&mut mem, 1000);
        assert_eq!(reason, A64StopReason::Svc(0));
        assert_eq!(cpu.reg(2), 12);
    }

    #[test]
    fn loads_and_stores_through_mem64() {
        // MOVZ X0, #0x3000 ; MOVZ X1, #0xAB ; STR X1, [X0] ; LDR X2, [X0] ;
        // SVC #1
        let (mut cpu, mut mem) = setup(&[
            0xD2800000 | (0x3000 << 5),
            0xD2800000 | (0xAB << 5) | 1,
            0xF9000001, // STR X1, [X0]
            0xF9400002, // LDR X2, [X0]
            0xD4000001 | (1 << 5),
        ]);
        let (reason, _) = cpu.run(&mut mem, 1000);
        assert_eq!(reason, A64StopReason::Svc(1));
        assert_eq!(cpu.reg(2), 0xAB);
        // The store really landed in Mem64.
        assert_eq!(mem.read_u64(0x3000).unwrap(), 0xAB);
    }

    #[test]
    fn runs_a_conditional_loop() {
        // loop body runs three times: see the wrapper-era test for the shape.
        let (mut cpu, mut mem) = setup(&[
            0xD2800000 | (3 << 5), // MOVZ X0, #3
            0xD2800000 | 1,        // MOVZ X1, #0
            0x91000421,            // ADD  X1, X1, #1
            0xF1000400,            // SUBS X0, X0, #1
            0x54FFFFC1,            // B.NE -8
            0xD4000001,            // SVC  #0
        ]);
        let (reason, _) = cpu.run(&mut mem, 1000);
        assert_eq!(reason, A64StopReason::Svc(0));
        assert_eq!(cpu.reg(1), 3);
        assert_eq!(cpu.reg(0), 0);
    }

    #[test]
    fn uses_the_stack_pointer() {
        // MOVZ X0, #0x1234 ; STR X0, [SP] ; LDR X1, [SP] ; SVC #0
        let (mut cpu, mut mem) = setup(&[
            0xD2800000 | (0x1234 << 5),
            0xF90003E0, // STR X0, [SP]
            0xF94003E1, // LDR X1, [SP]
            0xD4000001,
        ]);
        cpu.set_sp(0x5800); // inside the mapped region, 16-aligned
        let (reason, _) = cpu.run(&mut mem, 1000);
        assert_eq!(reason, A64StopReason::Svc(0));
        assert_eq!(cpu.reg(1), 0x1234);
        assert_eq!(mem.read_u64(0x5800).unwrap(), 0x1234);
    }

    #[test]
    fn calls_a_subroutine() {
        // MOVZ X0, #0 ; BL func ; SVC #0 ; func: MOVZ X0, #0x55 ; RET
        let (mut cpu, mut mem) = setup(&[
            0xD2800000,
            0x94000002, // BL +2 instructions
            0xD4000001,
            0xD2800000 | (0x55 << 5),
            0xD65F03C0, // RET
        ]);
        let (reason, _) = cpu.run(&mut mem, 1000);
        assert_eq!(reason, A64StopReason::Svc(0));
        assert_eq!(cpu.reg(0), 0x55);
        assert_eq!(cpu.reg(30), CODE + 8); // LR points past the BL
    }

    #[test]
    fn reports_undefined_instruction() {
        let (mut cpu, mut mem) = setup(&[0x00000000]); // UDF #0
        let (reason, _) = cpu.run(&mut mem, 1000);
        assert_eq!(reason, A64StopReason::UndefinedInstruction);
        assert_eq!(cpu.last_exception_pc(), CODE);
    }

    #[test]
    fn faults_on_unmapped_access() {
        // MOVZ X0, #0x9000 (unmapped) ; LDR X1, [X0] ; SVC #0
        let (mut cpu, mut mem) = setup(&[
            0xD2800000 | (0x9000 << 5),
            0xF9400001, // LDR X1, [X0]
            0xD4000001,
        ]);
        let (reason, _) = cpu.run(&mut mem, 1000);
        assert_eq!(reason, A64StopReason::MemoryAbort);
    }

    #[test]
    fn register_and_vector_round_trip() {
        let mut cpu = Cpu64::new();
        cpu.set_reg(5, 0xDEAD_BEEF_CAFE_F00D);
        cpu.set_vector(3, [0x0011_2233_4455_6677, 0x8899_AABB_CCDD_EEFF]);
        assert_eq!(cpu.reg(5), 0xDEAD_BEEF_CAFE_F00D);
        assert_eq!(
            cpu.vector(3),
            [0x0011_2233_4455_6677, 0x8899_AABB_CCDD_EEFF]
        );
    }
}
