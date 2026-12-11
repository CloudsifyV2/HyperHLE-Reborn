//! End-to-end runner for a 64-bit (arm64) Mach-O executable.
//!
//! This ties the 64-bit foundation together: it loads an arm64 image into a
//! fresh [`Mem64`] ([`crate::mach_o64`]), resolves its chained-fixup imports to
//! host-function stubs ([`crate::dyld64`], [`crate::libc64`]), sets up a stack
//! and the initial CPU state, and runs the entry point to completion on
//! [`Cpu64`], dispatching host calls along the way. It returns the program's
//! exit status.
//!
//! It is intentionally self-contained and headless: it does not touch the full
//! [`crate::Environment`], the window system, the Objective-C runtime or the
//! frameworks, so it can only run images whose imports are covered by the
//! small [`crate::libc64`] table. It is the first path that runs a real arm64
//! binary's own code from bytes to exit status, and the harness the later
//! phases build on.

use crate::cpu64::Cpu64;
use crate::dyld64::{self, Dyld64, RunError};
use crate::mach_o64::{self, LoadError};
use crate::mem64::{Mem64, PAGE_SIZE};

/// Size of the guest stack set up for the program.
const STACK_SIZE: u64 = 1 << 20; // 1 MiB

/// Why running a 64-bit executable failed.
#[derive(Debug)]
pub enum Run64Error {
    /// The image could not be loaded.
    Load(LoadError),
    /// Execution faulted.
    Run(RunError),
    /// The image imports symbols with no host implementation.
    UnresolvedImports(Vec<String>),
}

impl From<LoadError> for Run64Error {
    fn from(e: LoadError) -> Run64Error {
        Run64Error::Load(e)
    }
}

impl From<RunError> for Run64Error {
    fn from(e: RunError) -> Run64Error {
        Run64Error::Run(e)
    }
}

/// Load the arm64 Mach-O in `bytes` and run it to completion, returning its
/// exit status. Imports are resolved against [`crate::libc64`]; an image that
/// imports anything else fails with [`Run64Error::UnresolvedImports`] rather
/// than faulting partway through.
pub fn run_executable(bytes: &[u8]) -> Result<i32, Run64Error> {
    let mut mem = Mem64::new(1);

    // No ASLR yet; load at the image's preferred address.
    let image = mach_o64::parse_and_load(bytes, &mut mem, 0)?;

    let mut dyld = Dyld64::new(&mut mem);
    dyld.register_all(&mut mem, crate::libc64::TABLE);

    let unresolved = dyld
        .resolve_binds(&mut mem, &image.binds)
        .map_err(RunError::Mem)?;
    if !unresolved.is_empty() {
        return Err(Run64Error::UnresolvedImports(unresolved));
    }

    let mut cpu = Cpu64::new();

    // Set up a stack. AArch64 requires a 16-byte-aligned SP; `alloc` is
    // 16-aligned and `STACK_SIZE` is a multiple of 16, so the top is too.
    let stack = mem.alloc(STACK_SIZE);
    cpu.set_sp(stack + STACK_SIZE);

    // C `main(argc, argv, envp)` with an empty argument vector.
    cpu.set_reg(0, 0); // argc
    cpu.set_reg(1, 0); // argv
    cpu.set_reg(2, 0); // envp

    // A returning `main` lands on the return-to-host routine.
    cpu.set_reg(30, dyld.return_to_host_addr());
    cpu.set_pc(image.entry_point);

    let status = dyld64::run_until_exit(&mut cpu, &mut mem, &dyld)?;
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const CPU_TYPE_ARM64: i32 = 0x0100_000c;
    const MH_EXECUTE: u32 = 0x2;
    const MH_PIE: u32 = 0x0020_0000;
    const LC_SEGMENT_64: u32 = 0x19;
    const LC_REQ_DYLD: u32 = 0x8000_0000;
    const LC_MAIN: u32 = 0x28 | LC_REQ_DYLD;
    const LC_DYLD_CHAINED_FIXUPS: u32 = 0x34 | LC_REQ_DYLD;

    // --- A64 instruction encoders (little-endian u32) ------------------------

    /// `MOVZ Xd, #imm16, LSL #(hw*16)`.
    fn movz(rd: u32, imm16: u16, hw: u32) -> u32 {
        0xD280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
    }
    /// `MOVK Xd, #imm16, LSL #(hw*16)`.
    fn movk(rd: u32, imm16: u16, hw: u32) -> u32 {
        0xF280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
    }
    /// `LDR Xt, [Xn]` (unsigned offset 0).
    fn ldr(rt: u32, rn: u32) -> u32 {
        0xF940_0000 | (rn << 5) | rt
    }
    /// `BLR Xn`.
    fn blr(rn: u32) -> u32 {
        0xD63F_0000 | (rn << 5)
    }

    /// Emit the four instructions that load a 64-bit constant into `rd`.
    fn load_u64(code: &mut Vec<u8>, rd: u32, value: u64) {
        let parts = [
            (value & 0xFFFF) as u16,
            ((value >> 16) & 0xFFFF) as u16,
            ((value >> 32) & 0xFFFF) as u16,
            ((value >> 48) & 0xFFFF) as u16,
        ];
        code.extend_from_slice(&movz(rd, parts[0], 0).to_le_bytes());
        code.extend_from_slice(&movk(rd, parts[1], 1).to_le_bytes());
        code.extend_from_slice(&movk(rd, parts[2], 2).to_le_bytes());
        code.extend_from_slice(&movk(rd, parts[3], 3).to_le_bytes());
    }

    /// Build an arm64 executable whose `main`:
    ///   - loads the address of an embedded C string into X0,
    ///   - calls the imported `_strlen` through the GOT,
    ///   - calls the imported `_exit` through the GOT with that length.
    /// So the process exit status equals the string's length.
    fn build_strlen_exit_program(string: &[u8]) -> Vec<u8> {
        use crate::dyld64::{test_bind_entry, test_build_blob, DYLD_CHAINED_PTR_64};

        const HEADER_SIZE: usize = 32;
        const SEG_CMD_SIZE: usize = 72;
        const MAIN_CMD_SIZE: usize = 24;
        const FIXUPS_CMD_SIZE: usize = 16;
        let text_vmaddr: u64 = 0x1_0000_0000;
        let data_vmaddr: u64 = 0x1_0000_4000;
        let got_strlen = data_vmaddr; // slot 0
        let got_exit = data_vmaddr + 8; // slot 1

        let ncmds: u32 = 5;
        let sizeofcmds = (SEG_CMD_SIZE * 3 + MAIN_CMD_SIZE + FIXUPS_CMD_SIZE) as u32;
        let headers_len = HEADER_SIZE + sizeofcmds as usize;
        let entryoff = headers_len as u64;
        let entry_vmaddr = text_vmaddr + entryoff;

        // The string follows the code in __TEXT. The code is a fixed number of
        // instructions, so compute its length up front.
        //   load_u64 x0,string (4) | load_u64 x16,got_strlen (4) | ldr | blr
        // | load_u64 x16,got_exit (4) | ldr | blr  => 16 instructions.
        let code_len = 16 * 4;
        let string_vmaddr = entry_vmaddr + code_len as u64;

        let mut code = Vec::new();
        // X0 = &string
        load_u64(&mut code, 0, string_vmaddr);
        // X16 = *got_strlen ; call
        load_u64(&mut code, 16, got_strlen);
        code.extend_from_slice(&ldr(16, 16).to_le_bytes());
        code.extend_from_slice(&blr(16).to_le_bytes());
        // X16 = *got_exit ; call (X0 still holds the length)
        load_u64(&mut code, 16, got_exit);
        code.extend_from_slice(&ldr(16, 16).to_le_bytes());
        code.extend_from_slice(&blr(16).to_le_bytes());
        assert_eq!(code.len(), code_len);

        // __TEXT file contents: headers + code + string.
        let text_filesize = (headers_len + code.len() + string.len()) as u64;

        // __DATA holds the two GOT slots (a two-entry bind chain); the
        // chained-fixups blob follows it.
        let data_fileoff = text_filesize;
        let data_filesize = 16u64;
        let blob_fileoff = data_fileoff + data_filesize;
        let blob = test_build_blob(
            data_vmaddr - text_vmaddr,
            DYLD_CHAINED_PTR_64,
            0,
            &[("_strlen", 1), ("_exit", 1)],
        );

        let mut b = Vec::new();
        // mach_header_64.
        b.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        b.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&MH_EXECUTE.to_le_bytes());
        b.extend_from_slice(&ncmds.to_le_bytes());
        b.extend_from_slice(&sizeofcmds.to_le_bytes());
        b.extend_from_slice(&MH_PIE.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());

        let mut seg =
            |name: &str, vmaddr: u64, vmsize: u64, fileoff: u64, filesize: u64, prot: i32| {
                b.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
                b.extend_from_slice(&(SEG_CMD_SIZE as u32).to_le_bytes());
                let mut segname = [0u8; 16];
                segname[..name.len()].copy_from_slice(name.as_bytes());
                b.extend_from_slice(&segname);
                b.extend_from_slice(&vmaddr.to_le_bytes());
                b.extend_from_slice(&vmsize.to_le_bytes());
                b.extend_from_slice(&fileoff.to_le_bytes());
                b.extend_from_slice(&filesize.to_le_bytes());
                b.extend_from_slice(&prot.to_le_bytes());
                b.extend_from_slice(&prot.to_le_bytes());
                b.extend_from_slice(&0u32.to_le_bytes());
                b.extend_from_slice(&0u32.to_le_bytes());
            };
        seg("__PAGEZERO", 0, text_vmaddr, 0, 0, 0);
        seg("__TEXT", text_vmaddr, 0x4000, 0, text_filesize, 5);
        seg(
            "__DATA",
            data_vmaddr,
            0x4000,
            data_fileoff,
            data_filesize,
            3,
        );

        // LC_MAIN.
        b.extend_from_slice(&LC_MAIN.to_le_bytes());
        b.extend_from_slice(&(MAIN_CMD_SIZE as u32).to_le_bytes());
        b.extend_from_slice(&entryoff.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());

        // LC_DYLD_CHAINED_FIXUPS.
        b.extend_from_slice(&LC_DYLD_CHAINED_FIXUPS.to_le_bytes());
        b.extend_from_slice(&(FIXUPS_CMD_SIZE as u32).to_le_bytes());
        b.extend_from_slice(&(blob_fileoff as u32).to_le_bytes());
        b.extend_from_slice(&(blob.len() as u32).to_le_bytes());

        assert_eq!(b.len(), headers_len);
        b.extend_from_slice(&code);
        b.extend_from_slice(string);
        // __DATA: bind _strlen (ordinal 0) then _exit (ordinal 1).
        b.extend_from_slice(&test_bind_entry(0, 0, 2).to_le_bytes());
        b.extend_from_slice(&test_bind_entry(1, 0, 0).to_le_bytes());
        b.extend_from_slice(&blob);
        b
    }

    #[test]
    fn runs_arm64_program_calling_libc() {
        let bin = build_strlen_exit_program(b"HyperHLE");
        let status = run_executable(&bin).unwrap();
        // The program exits with strlen("HyperHLE") == 8.
        assert_eq!(status, 8);
    }

    #[test]
    fn empty_string_exits_zero() {
        let bin = build_strlen_exit_program(b"");
        assert_eq!(run_executable(&bin).unwrap(), 0);
    }

    #[test]
    fn unresolved_import_is_reported() {
        use crate::dyld64::{test_bind_entry, test_build_blob, DYLD_CHAINED_PTR_64};
        // Reuse the builder but bind an unknown symbol: strlen slot points at
        // "_no_such_symbol" so resolution fails cleanly.
        // Simplest: build the normal program, then rebuild the blob naming an
        // unimplemented symbol.
        const HEADER_SIZE: usize = 32;
        const SEG_CMD_SIZE: usize = 72;
        let _ = (HEADER_SIZE, SEG_CMD_SIZE, PAGE_SIZE); // silence unused in cfg

        // A tiny image: __PAGEZERO, __TEXT (just headers), __DATA with one
        // bind to an unknown symbol, LC_MAIN, LC_DYLD_CHAINED_FIXUPS.
        let text_vmaddr: u64 = 0x1_0000_0000;
        let data_vmaddr: u64 = 0x1_0000_4000;
        let ncmds: u32 = 5;
        let sizeofcmds = (72 * 3 + 24 + 16) as u32;
        let headers_len = 32 + sizeofcmds as usize;
        let data_fileoff = headers_len as u64;
        let blob_fileoff = data_fileoff + 16;
        let blob = test_build_blob(
            data_vmaddr - text_vmaddr,
            DYLD_CHAINED_PTR_64,
            0,
            &[("_no_such_symbol", 1)],
        );

        let mut b = Vec::new();
        b.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        b.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&MH_EXECUTE.to_le_bytes());
        b.extend_from_slice(&ncmds.to_le_bytes());
        b.extend_from_slice(&sizeofcmds.to_le_bytes());
        b.extend_from_slice(&MH_PIE.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        let mut seg =
            |name: &str, vmaddr: u64, vmsize: u64, fileoff: u64, filesize: u64, prot: i32| {
                b.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
                b.extend_from_slice(&72u32.to_le_bytes());
                let mut segname = [0u8; 16];
                segname[..name.len()].copy_from_slice(name.as_bytes());
                b.extend_from_slice(&segname);
                b.extend_from_slice(&vmaddr.to_le_bytes());
                b.extend_from_slice(&vmsize.to_le_bytes());
                b.extend_from_slice(&fileoff.to_le_bytes());
                b.extend_from_slice(&filesize.to_le_bytes());
                b.extend_from_slice(&prot.to_le_bytes());
                b.extend_from_slice(&prot.to_le_bytes());
                b.extend_from_slice(&0u32.to_le_bytes());
                b.extend_from_slice(&0u32.to_le_bytes());
            };
        seg("__PAGEZERO", 0, text_vmaddr, 0, 0, 0);
        seg("__TEXT", text_vmaddr, 0x4000, 0, headers_len as u64, 5);
        seg("__DATA", data_vmaddr, 0x4000, data_fileoff, 16, 3);
        b.extend_from_slice(&LC_MAIN.to_le_bytes());
        b.extend_from_slice(&24u32.to_le_bytes());
        b.extend_from_slice(&0x200u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&LC_DYLD_CHAINED_FIXUPS.to_le_bytes());
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&(blob_fileoff as u32).to_le_bytes());
        b.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        assert_eq!(b.len(), headers_len);
        b.extend_from_slice(&test_bind_entry(0, 0, 0).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&blob);

        assert!(matches!(
            run_executable(&b),
            Err(Run64Error::UnresolvedImports(_))
        ));
    }
}
