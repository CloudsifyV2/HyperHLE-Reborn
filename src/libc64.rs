//! A minimal set of 64-bit (arm64) host implementations of C library
//! functions, used by the 64-bit runtime foundation (see [`crate::dyld64`]).
//!
//! These are deliberately a small, general subset — enough to run an arm64
//! image's C entry code end to end — not the full libc or framework surface,
//! which is a later phase. Each follows the AArch64 calling convention:
//! integer and pointer arguments arrive in X0-X7 and the result goes in X0.
//!
//! They mirror the semantics the 32-bit emulator's `libc` module already
//! implements; nothing here is specific to any one app.

use crate::cpu64::Cpu64;
use crate::dyld64::{HostFn64, HostResult};
use crate::mem64::{Mem64, MemError};
use std::io::Write;

/// Every host function in this module, keyed by its C symbol name (with the
/// leading underscore the Mach-O import table carries).
pub const TABLE: &[(&str, HostFn64)] = &[
    ("_exit", exit),
    ("_abort", abort),
    ("_strlen", strlen),
    ("_memcpy", memcpy),
    ("_memset", memset),
    ("_malloc", malloc),
    ("_calloc", calloc),
    ("_free", free),
    ("_write", write),
    ("_putchar", putchar),
    ("_abs", abs),
];

fn exit(cpu: &mut Cpu64, _mem: &mut Mem64) -> Result<HostResult, MemError> {
    Ok(HostResult::Exit(cpu.reg(0) as u32 as i32))
}

fn abort(_cpu: &mut Cpu64, _mem: &mut Mem64) -> Result<HostResult, MemError> {
    // C `abort` raises SIGABRT, i.e. terminates with 128 + 6.
    Ok(HostResult::Exit(134))
}

fn strlen(cpu: &mut Cpu64, mem: &mut Mem64) -> Result<HostResult, MemError> {
    let mut p = cpu.reg(0);
    let mut n = 0u64;
    while mem.read_u8(p)? != 0 {
        n += 1;
        p += 1;
    }
    cpu.set_reg(0, n);
    Ok(HostResult::Continue)
}

fn memcpy(cpu: &mut Cpu64, mem: &mut Mem64) -> Result<HostResult, MemError> {
    let dst = cpu.reg(0);
    let src = cpu.reg(1);
    let n = cpu.reg(2);
    if n > 0 {
        let mut buf = vec![0u8; n as usize];
        mem.read_bytes(src, &mut buf)?;
        mem.write_bytes(dst, &buf)?;
    }
    cpu.set_reg(0, dst); // memcpy returns dst
    Ok(HostResult::Continue)
}

fn memset(cpu: &mut Cpu64, mem: &mut Mem64) -> Result<HostResult, MemError> {
    let dst = cpu.reg(0);
    let c = cpu.reg(1) as u8;
    let n = cpu.reg(2);
    if n > 0 {
        let buf = vec![c; n as usize];
        mem.write_bytes(dst, &buf)?;
    }
    cpu.set_reg(0, dst); // memset returns dst
    Ok(HostResult::Continue)
}

fn malloc(cpu: &mut Cpu64, mem: &mut Mem64) -> Result<HostResult, MemError> {
    let size = cpu.reg(0);
    let ptr = if size == 0 { 0 } else { mem.alloc(size) };
    cpu.set_reg(0, ptr);
    Ok(HostResult::Continue)
}

fn calloc(cpu: &mut Cpu64, mem: &mut Mem64) -> Result<HostResult, MemError> {
    // Fresh guest pages are already zeroed, so this is malloc of count*size.
    let total = cpu.reg(0).saturating_mul(cpu.reg(1));
    let ptr = if total == 0 { 0 } else { mem.alloc(total) };
    cpu.set_reg(0, ptr);
    Ok(HostResult::Continue)
}

fn free(_cpu: &mut Cpu64, _mem: &mut Mem64) -> Result<HostResult, MemError> {
    // The bump allocator never reclaims; freeing is a no-op.
    Ok(HostResult::Continue)
}

fn write(cpu: &mut Cpu64, mem: &mut Mem64) -> Result<HostResult, MemError> {
    let fd = cpu.reg(0);
    let buf = cpu.reg(1);
    let n = cpu.reg(2);
    let mut bytes = vec![0u8; n as usize];
    if n > 0 {
        mem.read_bytes(buf, &mut bytes)?;
    }
    // Only the standard streams are supported; anything else is dropped but
    // still reported as fully written.
    let written = match fd {
        2 => std::io::stderr().write(&bytes).unwrap_or(0),
        _ => std::io::stdout().write(&bytes).unwrap_or(0),
    };
    cpu.set_reg(0, written as u64);
    Ok(HostResult::Continue)
}

fn putchar(cpu: &mut Cpu64, _mem: &mut Mem64) -> Result<HostResult, MemError> {
    let c = cpu.reg(0) as u8;
    let _ = std::io::stdout().write(&[c]);
    cpu.set_reg(0, c as u64);
    Ok(HostResult::Continue)
}

fn abs(cpu: &mut Cpu64, _mem: &mut Mem64) -> Result<HostResult, MemError> {
    let v = cpu.reg(0) as u32 as i32;
    cpu.set_reg(0, v.unsigned_abs() as u64);
    Ok(HostResult::Continue)
}
