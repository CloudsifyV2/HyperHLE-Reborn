//! 64-bit (arm64) dynamic linking for the 64-bit foundation (Phase 4).
//!
//! This is the start of the 64-bit analogue of [`crate::dyld`]. Modern arm64
//! iOS binaries (iOS 13.4+ tooling) encode their rebases and binds as *chained
//! fixups* (`LC_DYLD_CHAINED_FIXUPS`) instead of the classic rebase/bind
//! opcodes or relocation tables the 32-bit loader handles. This module walks
//! that format: it applies rebases in place (adding the ASLR slide) and
//! collects the binds so a later step can resolve each imported symbol to a
//! host-function stub, once the 64-bit host-call dispatch exists.
//!
//! The on-disk format is defined by Apple's `<mach-o/fixup-chains.h>` and
//! walked by dyld in `dyld3::MachOLoaded::forEachFixupInAllChains`. We handle
//! the two pointer formats real non-arm64e iOS apps use, `DYLD_CHAINED_PTR_64`
//! and `DYLD_CHAINED_PTR_64_OFFSET`, and the three import formats; arm64e
//! (pointer authentication) is rejected for now, as it needs PAC handling.
//!
//! References:
//! - Apple `<mach-o/fixup-chains.h>` (`dyld_chained_fixups_header`,
//!   `dyld_chained_starts_in_image`, `dyld_chained_starts_in_segment`,
//!   `dyld_chained_ptr_64_rebase` / `_bind`, `dyld_chained_import*`).
//! - dyld `dyld3/MachOLoaded.cpp` (`forEachFixupInSegmentChain`,
//!   `fixupChain64`): rebase/bind decoding and the 4-byte `next` stride.

use crate::cpu64::{A64StopReason, Cpu64};
use crate::mem64::{Mem64, MemError, VAddr64};
use std::collections::HashMap;

/// Pointer format: arm64e, with pointer authentication (unsupported here).
pub const DYLD_CHAINED_PTR_ARM64E: u16 = 1;
/// Pointer format: plain 64-bit; a rebase target is a full unslid vmaddr.
pub const DYLD_CHAINED_PTR_64: u16 = 2;
/// Pointer format: 64-bit; a rebase target is an offset from the image base.
pub const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;

/// Import format: `lib_ordinal:8, weak_import:1, name_offset:23`.
const DYLD_CHAINED_IMPORT: u32 = 1;
/// Import format: the above plus a signed 32-bit addend.
const DYLD_CHAINED_IMPORT_ADDEND: u32 = 2;
/// Import format: `lib_ordinal:16, weak_import:1, reserved:15, name_offset:32`
/// plus a 64-bit addend.
const DYLD_CHAINED_IMPORT_ADDEND64: u32 = 3;

/// Page-start sentinel: this page has no fixups.
const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;

/// Why walking chained fixups failed.
#[derive(Debug)]
pub enum FixupError {
    /// The blob is shorter than a structure it must contain.
    Truncated,
    /// `fixups_version` is not 0.
    BadVersion(u32),
    /// Symbol strings are zlib-compressed (`symbols_format != 0`).
    CompressedSymbols,
    /// A pointer format this code does not implement.
    UnsupportedPointerFormat(u16),
    /// An import format this code does not implement.
    UnsupportedImportFormat(u32),
    /// A bind named an import ordinal past the end of the imports table.
    BadImportOrdinal(u32),
    /// A fixup pointed at guest memory that is not mapped.
    Mem(MemError),
    /// A chain did not terminate within the page (malformed `next`).
    ChainTooLong,
}

impl From<MemError> for FixupError {
    fn from(e: MemError) -> FixupError {
        FixupError::Mem(e)
    }
}

/// A collected bind: a guest location that must be set to the address of an
/// imported symbol (plus the addend), once symbol resolution exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainedBind {
    /// The slid guest address of the pointer to bind.
    pub address: VAddr64,
    /// The imported symbol's name.
    pub symbol: String,
    /// The library ordinal the symbol is expected from.
    pub lib_ordinal: u32,
    /// The addend to add to the resolved symbol address.
    pub addend: u64,
    /// Whether this is a weak import (may resolve to NULL).
    pub weak_import: bool,
}

/// One parsed entry of the imports table.
struct Import {
    name: String,
    lib_ordinal: u32,
    addend: u64,
    weak_import: bool,
}

fn read_u16_at(b: &[u8], off: usize) -> Result<u16, FixupError> {
    let bytes = b.get(off..off + 2).ok_or(FixupError::Truncated)?;
    Ok(u16::from_le_bytes(bytes.try_into().unwrap()))
}

fn read_u32_at(b: &[u8], off: usize) -> Result<u32, FixupError> {
    let bytes = b.get(off..off + 4).ok_or(FixupError::Truncated)?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

fn read_u64_at(b: &[u8], off: usize) -> Result<u64, FixupError> {
    let bytes = b.get(off..off + 8).ok_or(FixupError::Truncated)?;
    Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
}

/// Read a NUL-terminated string starting at `off` in `b`.
fn read_cstr_at(b: &[u8], off: usize) -> Result<String, FixupError> {
    let rest = b.get(off..).ok_or(FixupError::Truncated)?;
    let end = rest
        .iter()
        .position(|&c| c == 0)
        .ok_or(FixupError::Truncated)?;
    Ok(String::from_utf8_lossy(&rest[..end]).into_owned())
}

/// Parse the imports table into resolved names.
fn parse_imports(
    blob: &[u8],
    imports_offset: usize,
    imports_count: usize,
    imports_format: u32,
    symbols_offset: usize,
) -> Result<Vec<Import>, FixupError> {
    let mut imports = Vec::with_capacity(imports_count);
    for i in 0..imports_count {
        let (lib_ordinal, weak_import, name_offset, addend) = match imports_format {
            DYLD_CHAINED_IMPORT => {
                let v = read_u32_at(blob, imports_offset + i * 4)?;
                let lib_ordinal = v & 0xFF;
                let weak = (v >> 8) & 1 != 0;
                let name_offset = (v >> 9) & 0x7F_FFFF;
                (lib_ordinal, weak, name_offset, 0u64)
            }
            DYLD_CHAINED_IMPORT_ADDEND => {
                let v = read_u32_at(blob, imports_offset + i * 8)?;
                let addend = read_u32_at(blob, imports_offset + i * 8 + 4)? as i32;
                let lib_ordinal = v & 0xFF;
                let weak = (v >> 8) & 1 != 0;
                let name_offset = (v >> 9) & 0x7F_FFFF;
                // Sign-extend the signed 32-bit addend to 64 bits.
                (lib_ordinal, weak, name_offset, addend as i64 as u64)
            }
            DYLD_CHAINED_IMPORT_ADDEND64 => {
                let v = read_u64_at(blob, imports_offset + i * 16)?;
                let addend = read_u64_at(blob, imports_offset + i * 16 + 8)?;
                let lib_ordinal = (v & 0xFFFF) as u32;
                let weak = (v >> 16) & 1 != 0;
                let name_offset = ((v >> 32) & 0xFFFF_FFFF) as u32;
                (lib_ordinal, weak, name_offset, addend)
            }
            other => return Err(FixupError::UnsupportedImportFormat(other)),
        };
        let name = read_cstr_at(blob, symbols_offset + name_offset as usize)?;
        imports.push(Import {
            name,
            lib_ordinal,
            addend,
            weak_import,
        });
    }
    Ok(imports)
}

/// Walk `LC_DYLD_CHAINED_FIXUPS` data, applying rebases in `mem` and returning
/// the collected binds.
///
/// `blob` is the chained-fixups payload (from the load command's file range).
/// `image_base` is the slid runtime address of the image's first segment (its
/// mach header); `slide` is the ASLR slide applied to the image. For a bind,
/// the pointer in memory is cleared to zero as a placeholder — it is set to
/// the real address once symbol resolution exists; a guest that calls through
/// an unresolved bind then faults in the guarded null region rather than
/// jumping somewhere arbitrary.
pub fn apply_chained_fixups(
    blob: &[u8],
    mem: &mut Mem64,
    image_base: VAddr64,
    slide: u64,
) -> Result<Vec<ChainedBind>, FixupError> {
    // dyld_chained_fixups_header (7 x u32).
    let fixups_version = read_u32_at(blob, 0)?;
    if fixups_version != 0 {
        return Err(FixupError::BadVersion(fixups_version));
    }
    let starts_offset = read_u32_at(blob, 4)? as usize;
    let imports_offset = read_u32_at(blob, 8)? as usize;
    let symbols_offset = read_u32_at(blob, 12)? as usize;
    let imports_count = read_u32_at(blob, 16)? as usize;
    let imports_format = read_u32_at(blob, 20)?;
    let symbols_format = read_u32_at(blob, 24)?;
    if symbols_format != 0 {
        return Err(FixupError::CompressedSymbols);
    }

    let imports = parse_imports(
        blob,
        imports_offset,
        imports_count,
        imports_format,
        symbols_offset,
    )?;

    let mut binds = Vec::new();

    // dyld_chained_starts_in_image { seg_count: u32; seg_info_offset: [u32] }.
    let seg_count = read_u32_at(blob, starts_offset)? as usize;
    for seg in 0..seg_count {
        let seg_info_offset = read_u32_at(blob, starts_offset + 4 + seg * 4)? as usize;
        // 0 means this segment has no fixups.
        if seg_info_offset == 0 {
            continue;
        }
        walk_segment(
            blob,
            starts_offset + seg_info_offset,
            mem,
            image_base,
            slide,
            &imports,
            &mut binds,
        )?;
    }

    Ok(binds)
}

/// Walk every chain in one `dyld_chained_starts_in_segment`.
fn walk_segment(
    blob: &[u8],
    seg_off: usize,
    mem: &mut Mem64,
    image_base: VAddr64,
    slide: u64,
    imports: &[Import],
    binds: &mut Vec<ChainedBind>,
) -> Result<(), FixupError> {
    // dyld_chained_starts_in_segment:
    //   u32 size; u16 page_size; u16 pointer_format; u64 segment_offset;
    //   u32 max_valid_pointer; u16 page_count; u16 page_start[page_count];
    let page_size = read_u16_at(blob, seg_off + 4)? as u64;
    let pointer_format = read_u16_at(blob, seg_off + 6)?;
    let segment_offset = read_u64_at(blob, seg_off + 8)?;
    let page_count = read_u16_at(blob, seg_off + 20)? as usize;

    if pointer_format != DYLD_CHAINED_PTR_64 && pointer_format != DYLD_CHAINED_PTR_64_OFFSET {
        return Err(FixupError::UnsupportedPointerFormat(pointer_format));
    }

    let seg_base = image_base.wrapping_add(segment_offset);
    for page in 0..page_count {
        let page_start = read_u16_at(blob, seg_off + 22 + page * 2)?;
        if page_start == DYLD_CHAINED_PTR_START_NONE {
            continue;
        }
        let chain_start = seg_base
            .wrapping_add(page as u64 * page_size)
            .wrapping_add(page_start as u64);
        walk_chain(
            mem,
            chain_start,
            page_size,
            pointer_format,
            image_base,
            slide,
            imports,
            binds,
        )?;
    }
    Ok(())
}

/// Walk one chain of fixups starting at `chain_start`.
#[allow(clippy::too_many_arguments)]
fn walk_chain(
    mem: &mut Mem64,
    chain_start: VAddr64,
    page_size: u64,
    pointer_format: u16,
    image_base: VAddr64,
    slide: u64,
    imports: &[Import],
    binds: &mut Vec<ChainedBind>,
) -> Result<(), FixupError> {
    let mut loc = chain_start;
    // A chain cannot have more entries than fit in a page at the 4-byte
    // minimum stride; this also stops a malformed self-referential `next`.
    let max_steps = (page_size / 4) as usize + 1;
    for _ in 0..max_steps {
        let raw = mem.read_u64(loc)?;
        let bind = (raw >> 63) & 1 != 0;
        let next = ((raw >> 51) & 0xFFF) as u64;

        if bind {
            // dyld_chained_ptr_64_bind: ordinal:24, addend:8, reserved:7,
            // next:12, bind:1.
            let ordinal = (raw & 0x00FF_FFFF) as u32;
            let inline_addend = (raw >> 24) & 0xFF;
            let import = imports
                .get(ordinal as usize)
                .ok_or(FixupError::BadImportOrdinal(ordinal))?;
            binds.push(ChainedBind {
                address: loc,
                symbol: import.name.clone(),
                lib_ordinal: import.lib_ordinal,
                addend: import.addend.wrapping_add(inline_addend),
                weak_import: import.weak_import,
            });
            // Placeholder until symbol resolution writes the real address.
            mem.write_u64(loc, 0)?;
        } else {
            // dyld_chained_ptr_64_rebase: target:36, high8:8, reserved:7,
            // next:12, bind:1.
            let target = raw & 0x0F_FFFF_FFFF;
            let high8 = (raw >> 36) & 0xFF;
            let value = if pointer_format == DYLD_CHAINED_PTR_64_OFFSET {
                image_base.wrapping_add(target)
            } else {
                target.wrapping_add(slide)
            };
            // Restore any top-byte metadata the format carries.
            mem.write_u64(loc, value | (high8 << 56))?;
        }

        if next == 0 {
            return Ok(());
        }
        loc = loc.wrapping_add(next * 4);
    }
    Err(FixupError::ChainTooLong)
}

// ---------------------------------------------------------------------------
// Host-call dispatch
//
// This is the 64-bit analogue of `dyld.rs`'s host-function linking. Each
// imported symbol we implement in Rust is given a one-instruction guest stub
// (`SVC #n`). A bind's pointer slot is set to the stub's address, so when the
// guest calls through the import it traps with that SVC number; the run loop
// looks up the Rust function, invokes it (AArch64 ABI: integer/pointer
// arguments in X0-X7, result in X0), then returns to the caller by setting PC
// to the link register (X30). This keeps the mechanism tiny and is enough to
// run a real image's entry code that calls into libc; it is not yet the full
// framework surface.
// ---------------------------------------------------------------------------

/// What a host function asks the run loop to do when it returns.
pub enum HostResult {
    /// Return to the caller (PC <- X30) and keep running.
    Continue,
    /// Stop the program with this status code (e.g. from `exit`).
    Exit(i32),
}

/// A host implementation of an imported symbol. It reads arguments from and
/// writes results to `cpu` (per the AArch64 calling convention) and may touch
/// guest memory.
pub type HostFn64 = fn(&mut Cpu64, &mut Mem64) -> Result<HostResult, MemError>;

/// SVC number for the special routine that returns control to the host, used
/// as the initial link register so a returning `main` stops the run loop.
const SVC_RETURN_TO_HOST: u32 = 0;
/// Host-function SVC numbers start here; `SVC #(FUNCTIONS_BASE + i)` invokes
/// the i-th registered function.
const SVC_FUNCTIONS_BASE: u32 = 1;

/// Why [`run_until_exit`] stopped without a clean program exit.
#[derive(Debug)]
pub enum RunError {
    /// A guest memory access faulted at this address.
    Mem(MemError),
    /// The guest executed an undefined instruction at this address.
    UndefinedInstruction(VAddr64),
    /// The guest hit a breakpoint at this address.
    Breakpoint(VAddr64),
    /// The guest trapped with an SVC number that is not linked.
    StraySvc(u32),
    /// The CPU stopped without an SVC (e.g. ran out of instructions without
    /// reaching the return-to-host routine).
    DidNotExit,
}

impl From<MemError> for RunError {
    fn from(e: MemError) -> RunError {
        RunError::Mem(e)
    }
}

/// The 64-bit dynamic linker: owns the registered host functions and the guest
/// stub page their imports resolve to.
pub struct Dyld64 {
    host_functions: Vec<(&'static str, HostFn64)>,
    indices: HashMap<&'static str, usize>,
    /// Base of the guest stub page. Stub for function `i` is at
    /// `stub_base + 4 * (SVC_FUNCTIONS_BASE + i)`; the return-to-host routine
    /// is the `SVC #0` at `stub_base`.
    stub_base: VAddr64,
}

impl Dyld64 {
    /// Maximum number of host functions the single stub page can hold.
    const MAX_FUNCTIONS: usize = (crate::mem64::PAGE_SIZE as usize) / 4 - 1;

    /// Create a linker, allocating and initialising its stub page in `mem`.
    pub fn new(mem: &mut Mem64) -> Dyld64 {
        let stub_base = mem.alloc(crate::mem64::PAGE_SIZE);
        // The return-to-host routine: a returning `main` lands here.
        mem.write_u32(stub_base, encode_a64_svc(SVC_RETURN_TO_HOST))
            .expect("stub page is mapped");
        Dyld64 {
            host_functions: Vec::new(),
            indices: HashMap::new(),
            stub_base,
        }
    }

    /// Register a host implementation for an imported symbol, writing its stub.
    pub fn register(&mut self, mem: &mut Mem64, symbol: &'static str, f: HostFn64) {
        if self.indices.contains_key(symbol) {
            return;
        }
        let index = self.host_functions.len();
        assert!(index < Self::MAX_FUNCTIONS, "too many host functions");
        self.host_functions.push((symbol, f));
        self.indices.insert(symbol, index);
        let svc = SVC_FUNCTIONS_BASE + index as u32;
        mem.write_u32(self.stub_addr(index), encode_a64_svc(svc))
            .expect("stub page is mapped");
    }

    /// Register every host function in `table`.
    pub fn register_all(&mut self, mem: &mut Mem64, table: &[(&'static str, HostFn64)]) {
        for &(symbol, f) in table {
            self.register(mem, symbol, f);
        }
    }

    /// The guest address a returning `main` should be sent to: use it as the
    /// initial link register (X30) before running the entry point.
    pub fn return_to_host_addr(&self) -> VAddr64 {
        self.stub_base
    }

    fn stub_addr(&self, index: usize) -> VAddr64 {
        self.stub_base + 4 * (SVC_FUNCTIONS_BASE as u64 + index as u64)
    }

    /// Resolve chained-fixup binds by writing each implemented symbol's stub
    /// address into its pointer slot. Returns the names of binds left
    /// unresolved (no host implementation); their slots keep the null
    /// placeholder, so calling through one faults instead of misbehaving.
    pub fn resolve_binds(
        &self,
        mem: &mut Mem64,
        binds: &[ChainedBind],
    ) -> Result<Vec<String>, MemError> {
        let mut unresolved = Vec::new();
        for bind in binds {
            if let Some(&index) = self.indices.get(bind.symbol.as_str()) {
                mem.write_u64(bind.address, self.stub_addr(index))?;
            } else {
                unresolved.push(bind.symbol.clone());
            }
        }
        Ok(unresolved)
    }

    /// The host function for an SVC number, if it is a linked function.
    fn function_for_svc(&self, svc: u32) -> Option<HostFn64> {
        svc.checked_sub(SVC_FUNCTIONS_BASE)
            .and_then(|i| self.host_functions.get(i as usize))
            .map(|&(_, f)| f)
    }
}

impl Default for Dyld64 {
    fn default() -> Dyld64 {
        // A linker with no stub page; `new` is preferred when a `Mem64` exists.
        Dyld64 {
            host_functions: Vec::new(),
            indices: HashMap::new(),
            stub_base: 0,
        }
    }
}

/// `SVC #imm` (A64): `0xD4000001 | (imm << 5)`.
fn encode_a64_svc(imm: u32) -> u32 {
    0xD400_0001 | (imm << 5)
}

/// Run the guest from `cpu`'s current PC until it exits (a returning `main` or
/// an `exit`-style host call), dispatching host-function SVC traps along the
/// way. Returns the program's status code.
///
/// The caller must have set the entry PC and, for a C `main`, the initial link
/// register to [`Dyld64::return_to_host_addr`].
pub fn run_until_exit(cpu: &mut Cpu64, mem: &mut Mem64, dyld: &Dyld64) -> Result<i32, RunError> {
    // Generous per-slice budget; the loop re-enters after every host call.
    const TICKS: u64 = 100_000_000;
    loop {
        let (reason, _) = cpu.run(mem, TICKS);
        match reason {
            A64StopReason::Svc(SVC_RETURN_TO_HOST) => {
                // `main` returned; its status is in W0.
                return Ok(cpu.reg(0) as u32 as i32);
            }
            A64StopReason::Svc(svc) => {
                let f = dyld.function_for_svc(svc).ok_or(RunError::StraySvc(svc))?;
                match f(cpu, mem)? {
                    HostResult::Continue => {
                        // Return to the caller: PC <- X30 (the link register).
                        cpu.set_pc(cpu.reg(30));
                    }
                    HostResult::Exit(status) => return Ok(status),
                }
            }
            A64StopReason::MemoryAbort => {
                return Err(RunError::Mem(MemError::Unmapped(cpu.last_exception_pc())));
            }
            A64StopReason::UndefinedInstruction => {
                return Err(RunError::UndefinedInstruction(cpu.last_exception_pc()));
            }
            A64StopReason::Breakpoint => {
                return Err(RunError::Breakpoint(cpu.last_exception_pc()));
            }
            A64StopReason::DoneOrStep => return Err(RunError::DidNotExit),
        }
    }
}

/// Build a minimal chained-fixups blob describing one segment, one page, and
/// `imports` imported names (format `DYLD_CHAINED_IMPORT`). The segment sits
/// at `segment_offset` from the image base and uses `pointer_format`. Shared
/// by this module's tests and the loader's end-to-end test.
#[cfg(test)]
pub(crate) fn test_build_blob(
    segment_offset: u64,
    pointer_format: u16,
    page_start: u16,
    imports: &[(&str, u32)], // (name, lib_ordinal)
) -> Vec<u8> {
    // Layout: header(28) | starts_in_image(8) | starts_in_segment(24)
    //       | imports(4*n) | symbols.
    let starts_offset = 28usize;
    let seg_info_offset = 8usize; // within starts_in_image
    let seg_struct_off = starts_offset + seg_info_offset; // 36
    let seg_struct_size = 24usize;
    let imports_offset = seg_struct_off + seg_struct_size; // 60
    let symbols_offset = imports_offset + imports.len() * 4;

    let mut b = vec![0u8; symbols_offset];
    // Header.
    b[0..4].copy_from_slice(&0u32.to_le_bytes()); // version
    b[4..8].copy_from_slice(&(starts_offset as u32).to_le_bytes());
    b[8..12].copy_from_slice(&(imports_offset as u32).to_le_bytes());
    b[12..16].copy_from_slice(&(symbols_offset as u32).to_le_bytes());
    b[16..20].copy_from_slice(&(imports.len() as u32).to_le_bytes());
    b[20..24].copy_from_slice(&DYLD_CHAINED_IMPORT.to_le_bytes());
    b[24..28].copy_from_slice(&0u32.to_le_bytes()); // symbols_format

    // starts_in_image: seg_count then one seg_info_offset.
    b[starts_offset..starts_offset + 4].copy_from_slice(&1u32.to_le_bytes());
    b[starts_offset + 4..starts_offset + 8]
        .copy_from_slice(&(seg_info_offset as u32).to_le_bytes());

    // starts_in_segment.
    // Fields: size, page_size, pointer_format, segment_offset,
    // max_valid_pointer, page_count, page_start[0].
    let s = seg_struct_off;
    b[s..s + 4].copy_from_slice(&(seg_struct_size as u32).to_le_bytes());
    b[s + 4..s + 6].copy_from_slice(&0x4000u16.to_le_bytes()); // page_size
    b[s + 6..s + 8].copy_from_slice(&pointer_format.to_le_bytes());
    b[s + 8..s + 16].copy_from_slice(&segment_offset.to_le_bytes());
    b[s + 16..s + 20].copy_from_slice(&0u32.to_le_bytes()); // max_valid_pointer
    b[s + 20..s + 22].copy_from_slice(&1u16.to_le_bytes()); // page_count
    b[s + 22..s + 24].copy_from_slice(&page_start.to_le_bytes());

    // Imports + symbol strings.
    let mut name_cursor = 0u32;
    let mut names = Vec::new();
    for (i, (name, ord)) in imports.iter().enumerate() {
        let v = (ord & 0xFF) | (name_cursor << 9);
        b[imports_offset + i * 4..imports_offset + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        names.extend_from_slice(name.as_bytes());
        names.push(0);
        name_cursor += name.len() as u32 + 1;
    }
    b.extend_from_slice(&names);
    b
}

/// Pack a `dyld_chained_ptr_64_rebase` entry (for tests).
#[cfg(test)]
pub(crate) fn test_rebase_entry(target: u64, next: u64) -> u64 {
    (target & 0x0F_FFFF_FFFF) | (next << 51)
}

/// Pack a `dyld_chained_ptr_64_bind` entry (for tests).
#[cfg(test)]
pub(crate) fn test_bind_entry(ordinal: u32, addend: u64, next: u64) -> u64 {
    (ordinal as u64 & 0x00FF_FFFF) | ((addend & 0xFF) << 24) | (next << 51) | (1 << 63)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebase_and_bind_ptr64() {
        let image_base: VAddr64 = 0x1_0000_0000;
        let segment_offset = 0x8000u64;
        let seg_base = image_base + segment_offset;

        let mut mem = Mem64::new(1);
        mem.map(seg_base, 0x4000).unwrap();
        // Two-entry chain at page offset 0: rebase, then bind.
        mem.write_u64(seg_base, test_rebase_entry(0x1_0000_0100, 2))
            .unwrap();
        mem.write_u64(seg_base + 8, test_bind_entry(0, 0, 0))
            .unwrap();

        let blob = test_build_blob(segment_offset, DYLD_CHAINED_PTR_64, 0, &[("_malloc", 1)]);
        let binds = apply_chained_fixups(&blob, &mut mem, image_base, 0).unwrap();

        // Rebase: target + slide(0).
        assert_eq!(mem.read_u64(seg_base).unwrap(), 0x1_0000_0100);
        // Bind: recorded, memory cleared to the null placeholder.
        assert_eq!(binds.len(), 1);
        assert_eq!(binds[0].address, seg_base + 8);
        assert_eq!(binds[0].symbol, "_malloc");
        assert_eq!(binds[0].lib_ordinal, 1);
        assert_eq!(mem.read_u64(seg_base + 8).unwrap(), 0);
    }

    #[test]
    fn rebase_applies_slide() {
        let slide = 0x4000u64;
        let image_base: VAddr64 = 0x1_0000_0000 + slide;
        let segment_offset = 0x8000u64;
        let seg_base = image_base + segment_offset;

        let mut mem = Mem64::new(1);
        mem.map(seg_base, 0x4000).unwrap();
        mem.write_u64(seg_base, test_rebase_entry(0x1_0000_0100, 0))
            .unwrap();

        let blob = test_build_blob(segment_offset, DYLD_CHAINED_PTR_64, 0, &[]);
        apply_chained_fixups(&blob, &mut mem, image_base, slide).unwrap();

        assert_eq!(mem.read_u64(seg_base).unwrap(), 0x1_0000_0100 + slide);
    }

    #[test]
    fn rebase_offset_format_uses_image_base() {
        let image_base: VAddr64 = 0x1_0000_0000;
        let segment_offset = 0x8000u64;
        let seg_base = image_base + segment_offset;

        let mut mem = Mem64::new(1);
        mem.map(seg_base, 0x4000).unwrap();
        // In the OFFSET format the target is an offset from the image base.
        mem.write_u64(seg_base, test_rebase_entry(0x4100, 0))
            .unwrap();

        let blob = test_build_blob(segment_offset, DYLD_CHAINED_PTR_64_OFFSET, 0, &[]);
        apply_chained_fixups(&blob, &mut mem, image_base, 0).unwrap();

        assert_eq!(mem.read_u64(seg_base).unwrap(), image_base + 0x4100);
    }

    #[test]
    fn rejects_arm64e() {
        let mut mem = Mem64::new(1);
        mem.map(0x1_0000_8000, 0x4000).unwrap();
        let blob = test_build_blob(
            0x8000,
            DYLD_CHAINED_PTR_ARM64E,
            DYLD_CHAINED_PTR_START_NONE,
            &[],
        );
        assert!(matches!(
            apply_chained_fixups(&blob, &mut mem, 0x1_0000_0000, 0),
            Err(FixupError::UnsupportedPointerFormat(
                DYLD_CHAINED_PTR_ARM64E
            ))
        ));
    }

    #[test]
    fn empty_page_is_skipped() {
        let mut mem = Mem64::new(1);
        mem.map(0x1_0000_8000, 0x4000).unwrap();
        let blob = test_build_blob(
            0x8000,
            DYLD_CHAINED_PTR_64,
            DYLD_CHAINED_PTR_START_NONE,
            &[],
        );
        let binds = apply_chained_fixups(&blob, &mut mem, 0x1_0000_0000, 0).unwrap();
        assert!(binds.is_empty());
    }
}
