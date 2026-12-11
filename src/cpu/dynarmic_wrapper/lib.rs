/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */
//! This is separated out into its own package so that we can avoid rebuilding
//! dynarmic more often than necessary, and to improve build-time parallelism.

// Allow the crate to have a non-snake-case name (touchHLE).
// This also allows items in the crate to have non-snake-case names.
#![allow(non_snake_case)]

/// Opaque type from C
#[allow(non_camel_case_types)]
pub type touchHLE_DynarmicWrapper = std::ffi::c_void;
/// Opaque type from Rust (this is the `Mem` type from the main crate, but
/// `c_void` is used here to avoid depending on it directly)
#[allow(non_camel_case_types)]
pub type touchHLE_Mem = std::ffi::c_void;

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Debug)]
pub struct touchHLE_DynarmicContext {
    pub regs: [u32; 16],
    pub extregs: [u32; 64],
    pub cpsr: u32,
    pub fpscr: u32,
}

impl Default for touchHLE_DynarmicContext {
    fn default() -> Self {
        Self {
            regs: [0; 16],
            extregs: [0; 64],
            cpsr: 0,
            fpscr: 0,
        }
    }
}

impl touchHLE_DynarmicContext {
    pub fn new() -> Self {
        Self::default()
    }
}
type VAddr = u32;

// Import functions from lib.cpp, see build.rs. Note that lib.cpp depends on
// some functions being exported from Rust, but those are in the main crate.
extern "C" {
    pub fn touchHLE_DynarmicWrapper_new(
        dynamic_memory_access_ptr: *mut std::ffi::c_void,
        null_page_count: usize,
        fastmem_enabled: bool,
    ) -> *mut touchHLE_DynarmicWrapper;
    pub fn touchHLE_DynarmicWrapper_delete(cpu: *mut touchHLE_DynarmicWrapper);
    pub fn touchHLE_DynarmicWrapper_regs_const(cpu: *const touchHLE_DynarmicWrapper) -> *const u32;
    pub fn touchHLE_DynarmicWrapper_regs_mut(cpu: *mut touchHLE_DynarmicWrapper) -> *mut u32;
    pub fn touchHLE_DynarmicWrapper_extregs_const(
        cpu: *const touchHLE_DynarmicWrapper,
    ) -> *const u32;
    pub fn touchHLE_DynarmicWrapper_extregs_mut(cpu: *mut touchHLE_DynarmicWrapper) -> *mut u32;
    pub fn touchHLE_DynarmicWrapper_cpsr(cpu: *const touchHLE_DynarmicWrapper) -> u32;
    pub fn touchHLE_DynarmicWrapper_set_cpsr(cpu: *mut touchHLE_DynarmicWrapper, cpsr: u32);
    pub fn touchHLE_DynarmicWrapper_fpscr(cpu: *const touchHLE_DynarmicWrapper) -> u32;
    pub fn touchHLE_DynarmicWrapper_set_fpscr(cpu: *mut touchHLE_DynarmicWrapper, fpscr: u32);
    pub fn touchHLE_DynarmicWrapper_set_tpidruro(cpu: *mut touchHLE_DynarmicWrapper, value: u32);

    pub fn touchHLE_DynarmicWrapper_last_exception_pc(
        cpu: *const touchHLE_DynarmicWrapper,
    ) -> VAddr;
    pub fn touchHLE_DynarmicWrapper_swap_context(
        cpu: *mut touchHLE_DynarmicWrapper,
        context: *mut touchHLE_DynarmicContext,
    );
    pub fn touchHLE_DynarmicWrapper_invalidate_cache_range(
        cpu: *mut touchHLE_DynarmicWrapper,
        start: VAddr,
        size: u32,
    );
    pub fn touchHLE_DynarmicWrapper_run_or_step(
        cpu: *mut touchHLE_DynarmicWrapper,
        mem: *mut touchHLE_Mem,
        ticks: Option<&mut u64>,
    ) -> i32;

}

// --- AArch64 (A64) CPU core -------------------------------------------------
//
// This is the 64-bit counterpart of the ARMv6/ARMv7 wrapper above, backed by
// dynarmic's A64 frontend (see lib.cpp). It is the CPU foundation for running
// 64-bit (arm64) iOS apps; the surrounding subsystems (64-bit `Mem`, Mach-O
// loader, Objective-C runtime and frameworks) are grown onto it in later
// phases. For now it executes against a flat, identity-mapped guest memory
// region owned on the Rust side.

/// 64-bit guest virtual address.
pub type VAddr64 = u64;

/// Opaque A64 CPU handle from C++.
#[allow(non_camel_case_types)]
pub type touchHLE_DynarmicA64 = std::ffi::c_void;

extern "C" {
    pub fn touchHLE_DynarmicA64_new(
        mem_base: *mut std::ffi::c_void,
        mem_size: u64,
    ) -> *mut touchHLE_DynarmicA64;
    pub fn touchHLE_DynarmicA64_delete(cpu: *mut touchHLE_DynarmicA64);
    pub fn touchHLE_DynarmicA64_get_register(
        cpu: *const touchHLE_DynarmicA64,
        index: usize,
    ) -> u64;
    pub fn touchHLE_DynarmicA64_set_register(
        cpu: *mut touchHLE_DynarmicA64,
        index: usize,
        value: u64,
    );
    pub fn touchHLE_DynarmicA64_get_sp(cpu: *const touchHLE_DynarmicA64) -> u64;
    pub fn touchHLE_DynarmicA64_set_sp(cpu: *mut touchHLE_DynarmicA64, value: u64);
    pub fn touchHLE_DynarmicA64_get_pc(cpu: *const touchHLE_DynarmicA64) -> u64;
    pub fn touchHLE_DynarmicA64_set_pc(cpu: *mut touchHLE_DynarmicA64, value: u64);
    pub fn touchHLE_DynarmicA64_get_vector(
        cpu: *const touchHLE_DynarmicA64,
        index: usize,
        out: *mut u64,
    );
    pub fn touchHLE_DynarmicA64_set_vector(
        cpu: *mut touchHLE_DynarmicA64,
        index: usize,
        value: *const u64,
    );
    pub fn touchHLE_DynarmicA64_get_pstate(cpu: *const touchHLE_DynarmicA64) -> u32;
    pub fn touchHLE_DynarmicA64_set_pstate(cpu: *mut touchHLE_DynarmicA64, value: u32);
    pub fn touchHLE_DynarmicA64_get_fpcr(cpu: *const touchHLE_DynarmicA64) -> u32;
    pub fn touchHLE_DynarmicA64_set_fpcr(cpu: *mut touchHLE_DynarmicA64, value: u32);
    pub fn touchHLE_DynarmicA64_get_fpsr(cpu: *const touchHLE_DynarmicA64) -> u32;
    pub fn touchHLE_DynarmicA64_set_fpsr(cpu: *mut touchHLE_DynarmicA64, value: u32);
    pub fn touchHLE_DynarmicA64_last_exception_pc(cpu: *const touchHLE_DynarmicA64) -> u64;
    pub fn touchHLE_DynarmicA64_invalidate_cache_range(
        cpu: *mut touchHLE_DynarmicA64,
        start: u64,
        size: u64,
    );
    pub fn touchHLE_DynarmicA64_run_or_step(
        cpu: *mut touchHLE_DynarmicA64,
        ticks: Option<&mut u64>,
    ) -> i32;
}

/// Why `Cpu64::run`/`step` stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A64StopReason {
    /// The tick budget was exhausted (from `run`) or a single step completed.
    DoneOrStep,
    /// A load/store or instruction fetch fell outside guest memory.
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

/// Safe owner of an A64 CPU core and its flat guest memory.
///
/// The guest memory is a single contiguous, identity-mapped region: a guest
/// virtual address is used directly as an offset into it. This is deliberately
/// simple for the foundation; real 64-bit address-space mapping arrives with
/// the loader work.
pub struct Cpu64 {
    cpu: *mut touchHLE_DynarmicA64,
    // Backing store for the guest's flat address space. The C++ side holds a
    // raw pointer into this allocation, so it must outlive `cpu` and must not
    // be reallocated; `Cpu64` never resizes it.
    mem: Vec<u8>,
}

impl Cpu64 {
    /// Create a core with `mem_size` bytes of zero-initialised guest memory.
    pub fn new(mem_size: usize) -> Cpu64 {
        let mut mem = vec![0u8; mem_size];
        let cpu = unsafe {
            touchHLE_DynarmicA64_new(mem.as_mut_ptr().cast(), mem_size as u64)
        };
        assert!(!cpu.is_null());
        Cpu64 { cpu, mem }
    }

    /// The flat guest memory.
    pub fn mem(&self) -> &[u8] {
        &self.mem
    }
    /// The flat guest memory, mutably (e.g. to load a program).
    pub fn mem_mut(&mut self) -> &mut [u8] {
        &mut self.mem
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

    /// The PC of the instruction that last raised an undefined-instruction or
    /// breakpoint exception.
    pub fn last_exception_pc(&self) -> u64 {
        unsafe { touchHLE_DynarmicA64_last_exception_pc(self.cpu) }
    }

    /// Invalidate the JIT cache for `[start, start + size)`, e.g. after guest
    /// code is rewritten.
    pub fn invalidate_cache_range(&mut self, start: u64, size: u64) {
        unsafe { touchHLE_DynarmicA64_invalidate_cache_range(self.cpu, start, size) }
    }

    /// Run until the tick budget is spent or execution halts. Returns the stop
    /// reason and the number of ticks left.
    pub fn run(&mut self, ticks: u64) -> (A64StopReason, u64) {
        let mut ticks = ticks;
        let raw = unsafe { touchHLE_DynarmicA64_run_or_step(self.cpu, Some(&mut ticks)) };
        (A64StopReason::from_raw(raw), ticks)
    }

    /// Execute a single instruction.
    pub fn step(&mut self) -> A64StopReason {
        let raw = unsafe { touchHLE_DynarmicA64_run_or_step(self.cpu, None) };
        A64StopReason::from_raw(raw)
    }
}

impl Drop for Cpu64 {
    fn drop(&mut self) {
        unsafe { touchHLE_DynarmicA64_delete(self.cpu) }
    }
}

// When this crate's own tests link, the ARMv6/ARMv7 `Environment` in lib.cpp
// still references these Rust-defined memory callbacks (they live in the main
// crate in a normal build). Provide no-op definitions so the test binary links;
// the A64 tests never drive the ARMv7 core, so they are never called.
#[cfg(test)]
mod a32_link_stubs {
    use super::VAddr;
    #[no_mangle]
    extern "C" fn touchHLE_cpu_read_u8(_m: *mut super::touchHLE_Mem, _a: VAddr, e: *mut bool) -> u8 {
        unsafe { *e = false };
        0
    }
    #[no_mangle]
    extern "C" fn touchHLE_cpu_read_u16(
        _m: *mut super::touchHLE_Mem,
        _a: VAddr,
        e: *mut bool,
    ) -> u16 {
        unsafe { *e = false };
        0
    }
    #[no_mangle]
    extern "C" fn touchHLE_cpu_read_u32(
        _m: *mut super::touchHLE_Mem,
        _a: VAddr,
        e: *mut bool,
    ) -> u32 {
        unsafe { *e = false };
        0
    }
    #[no_mangle]
    extern "C" fn touchHLE_cpu_read_u64(
        _m: *mut super::touchHLE_Mem,
        _a: VAddr,
        e: *mut bool,
    ) -> u64 {
        unsafe { *e = false };
        0
    }
    #[no_mangle]
    extern "C" fn touchHLE_cpu_write_u8(_m: *mut super::touchHLE_Mem, _a: VAddr, _v: u8) -> bool {
        false
    }
    #[no_mangle]
    extern "C" fn touchHLE_cpu_write_u16(_m: *mut super::touchHLE_Mem, _a: VAddr, _v: u16) -> bool {
        false
    }
    #[no_mangle]
    extern "C" fn touchHLE_cpu_write_u32(_m: *mut super::touchHLE_Mem, _a: VAddr, _v: u32) -> bool {
        false
    }
    #[no_mangle]
    extern "C" fn touchHLE_cpu_write_u64(_m: *mut super::touchHLE_Mem, _a: VAddr, _v: u64) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write a little-endian A64 instruction stream into guest memory at 0.
    fn load_program(cpu: &mut Cpu64, insns: &[u32]) {
        for (i, insn) in insns.iter().enumerate() {
            cpu.mem_mut()[i * 4..i * 4 + 4].copy_from_slice(&insn.to_le_bytes());
        }
    }

    #[test]
    fn a64_executes_arithmetic_and_svc() {
        let mut cpu = Cpu64::new(0x10000);
        // MOVZ X0, #5 ; MOVZ X1, #7 ; ADD X2, X0, X1 ; SVC #0
        load_program(
            &mut cpu,
            &[
                0xD2800000 | (5 << 5), // MOVZ X0, #5
                0xD2800000 | (7 << 5) | 1, // MOVZ X1, #7
                0x8B010002, // ADD X2, X0, X1
                0xD4000001, // SVC #0
            ],
        );
        cpu.set_pc(0);
        let (reason, _ticks) = cpu.run(1000);
        assert_eq!(reason, A64StopReason::Svc(0));
        assert_eq!(cpu.reg(0), 5);
        assert_eq!(cpu.reg(1), 7);
        assert_eq!(cpu.reg(2), 12);
    }

    #[test]
    fn a64_loads_and_stores_memory() {
        let mut cpu = Cpu64::new(0x10000);
        // MOVZ X0, #0x40 (address) ; MOVZ X1, #0xAB ; STR X1, [X0] ;
        // LDR X2, [X0] ; SVC #1
        load_program(
            &mut cpu,
            &[
                0xD2800000 | (0x40 << 5), // MOVZ X0, #0x40
                0xD2800000 | (0xAB << 5) | 1, // MOVZ X1, #0xAB
                0xF9000001, // STR X1, [X0]
                0xF9400002, // LDR X2, [X0]
                0xD4000001 | (1 << 5), // SVC #1
            ],
        );
        cpu.set_pc(0);
        let (reason, _ticks) = cpu.run(1000);
        assert_eq!(reason, A64StopReason::Svc(1));
        assert_eq!(cpu.reg(2), 0xAB);
        // The store landed in flat guest memory at the right offset.
        assert_eq!(cpu.mem()[0x40], 0xAB);
    }

    #[test]
    fn a64_reports_undefined_instruction() {
        let mut cpu = Cpu64::new(0x1000);
        load_program(&mut cpu, &[0x00000000]); // UDF #0 (permanently undefined)
        cpu.set_pc(0);
        let (reason, _ticks) = cpu.run(1000);
        assert_eq!(reason, A64StopReason::UndefinedInstruction);
        assert_eq!(cpu.last_exception_pc(), 0);
    }

    #[test]
    fn a64_runs_a_conditional_loop() {
        let mut cpu = Cpu64::new(0x10000);
        // Count a loop body three times:
        //   MOVZ X0, #3 ; MOVZ X1, #0
        // loop (addr 0x8):
        //   ADD  X1, X1, #1 ; SUBS X0, X0, #1 ; B.NE loop
        //   SVC  #0
        load_program(
            &mut cpu,
            &[
                0xD2800000 | (3 << 5), // MOVZ X0, #3
                0xD2800000 | 1,        // MOVZ X1, #0
                0x91000421,            // ADD  X1, X1, #1
                0xF1000400,            // SUBS X0, X0, #1
                0x54FFFFC1,            // B.NE loop (-8)
                0xD4000001,            // SVC  #0
            ],
        );
        cpu.set_pc(0);
        let (reason, _ticks) = cpu.run(1000);
        assert_eq!(reason, A64StopReason::Svc(0));
        assert_eq!(cpu.reg(1), 3); // body ran three times
        assert_eq!(cpu.reg(0), 0); // counter reached zero
    }

    #[test]
    fn a64_calls_a_subroutine_with_link_register() {
        let mut cpu = Cpu64::new(0x10000);
        //   MOVZ X0, #0 ; BL func ; SVC #0
        // func (addr 0xC):
        //   MOVZ X0, #0x55 ; RET
        load_program(
            &mut cpu,
            &[
                0xD2800000,            // MOVZ X0, #0
                0x94000002,            // BL func (+2 instructions)
                0xD4000001,            // SVC #0
                0xD2800000 | (0x55 << 5), // MOVZ X0, #0x55
                0xD65F03C0,            // RET (to X30)
            ],
        );
        cpu.set_sp(0x2000);
        cpu.set_pc(0);
        let (reason, _ticks) = cpu.run(1000);
        assert_eq!(reason, A64StopReason::Svc(0));
        assert_eq!(cpu.reg(0), 0x55); // subroutine ran and returned
        assert_eq!(cpu.reg(30), 8); // BL left LR pointing at the instr after it
    }

    #[test]
    fn a64_register_and_sp_round_trip() {
        let mut cpu = Cpu64::new(0x1000);
        cpu.set_reg(5, 0xDEAD_BEEF_CAFE_F00D);
        cpu.set_sp(0x0000_0007_FFFF_FFF0);
        assert_eq!(cpu.reg(5), 0xDEAD_BEEF_CAFE_F00D);
        assert_eq!(cpu.sp(), 0x0000_0007_FFFF_FFF0);
    }

    #[test]
    fn a64_vector_register_round_trip() {
        let mut cpu = Cpu64::new(0x1000);
        cpu.set_vector(3, [0x0011_2233_4455_6677, 0x8899_AABB_CCDD_EEFF]);
        assert_eq!(
            cpu.vector(3),
            [0x0011_2233_4455_6677, 0x8899_AABB_CCDD_EEFF]
        );
    }
}
