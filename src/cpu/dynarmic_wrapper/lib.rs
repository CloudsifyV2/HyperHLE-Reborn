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
// Raw FFI for the 64-bit counterpart of the ARMv6/ARMv7 wrapper above, backed
// by dynarmic's A64 frontend (see lib.cpp). Like the A32 wrapper, this crate
// exposes only the raw interface: the safe owner (`Cpu64`) and the 64-bit
// guest memory (`Mem64`) it runs against live in the main crate (see
// `src/cpu64.rs` and `src/mem64.rs`), which also defines the
// `touchHLE_cpu64_*` memory callbacks the C++ side calls. See
// `docs/64-bit-roadmap.md`.

/// 64-bit guest virtual address.
pub type VAddr64 = u64;

/// Opaque A64 CPU handle from C++.
#[allow(non_camel_case_types)]
pub type touchHLE_DynarmicA64 = std::ffi::c_void;

extern "C" {
    pub fn touchHLE_DynarmicA64_new() -> *mut touchHLE_DynarmicA64;
    pub fn touchHLE_DynarmicA64_delete(cpu: *mut touchHLE_DynarmicA64);
    pub fn touchHLE_DynarmicA64_get_register(cpu: *const touchHLE_DynarmicA64, index: usize)
        -> u64;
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
    /// Run (when `ticks` is `Some`) or single-step (when `None`). `mem` is the
    /// opaque `Mem64` the `touchHLE_cpu64_*` callbacks service accesses from.
    pub fn touchHLE_DynarmicA64_run_or_step(
        cpu: *mut touchHLE_DynarmicA64,
        mem: *mut touchHLE_Mem,
        ticks: Option<&mut u64>,
    ) -> i32;
}
