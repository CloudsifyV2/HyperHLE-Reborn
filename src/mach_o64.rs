//! Minimal 64-bit (arm64) Mach-O loader for the 64-bit foundation.
//!
//! This is Phase 3 of the 64-bit bring-up (see `docs/64-bit-roadmap.md`): it
//! parses an arm64 `MH_EXECUTE` Mach-O, maps its `LC_SEGMENT_64` segments into
//! a [`Mem64`] address space, and resolves the initial program counter from
//! `LC_MAIN` (new style) or an arm64 `LC_UNIXTHREAD` (old style). That is
//! enough for a real binary's entry code to start executing on [`Cpu64`].
//!
//! It deliberately does *not* yet perform dynamic linking, rebasing, chained
//! fixups, or dyld-shared-cache resolution; those are later phases. It reuses
//! the `mach_object` crate (as the 32-bit [`crate::mach_o`] loader does) rather
//! than hand-rolling a parser, so the two loaders stay consistent.
//!
//! References:
//! - Apple xnu `bsd/kern/mach_loader.c` (`load_segment`, `load_main`,
//!   `load_unixthread`): the kernel skips zero-`vmsize` segments and segments
//!   are mapped at `vmaddr` for `vmsize` bytes, filled from `fileoff` for
//!   `filesize` bytes with the remainder zeroed.
//! - Apple dyld `dyld/src/ImageLoaderMachO.cpp`: `LC_MAIN` `entryoff` is a
//!   file offset relative to the start of the mach header (i.e. the base of
//!   the `__TEXT` segment), while an `LC_UNIXTHREAD` PC is an absolute
//!   unslid virtual address.

use crate::dyld64::{self, ChainedBind, FixupError};
use crate::mem64::{Mem64, MemError, VAddr64};
use mach_object::{
    LcString, LoadCommand, MachCommand, OFile, ThreadState, CPU_TYPE_ARM64, MH_EXECUTE, MH_PIE,
};
use std::io::Cursor;
use std::ops::Range;

/// Upper bound on the total bytes a single image may map, as a guard against a
/// corrupt or hostile `vmsize` driving the host out of memory. `__PAGEZERO`
/// (and any other `initprot == 0` segment) is skipped before this is counted,
/// so its 4 GiB reservation does not apply here. One gibibyte is far larger
/// than any real iOS app image yet small enough to fail fast on garbage.
const MAX_TOTAL_MAPPED: u64 = 1 << 30;

/// Why loading an arm64 Mach-O failed.
#[derive(Debug)]
pub enum LoadError {
    /// The bytes could not be parsed as a Mach-O / fat file.
    Parse(&'static str),
    /// A fat binary contained no arm64 slice (it is 32-bit only, or another
    /// architecture).
    NoArm64Slice,
    /// The (thin) binary is not arm64.
    NotArm64,
    /// The binary is arm64 but not an executable (`MH_EXECUTE`).
    NotExecutable,
    /// A segment's file range runs past the end of the backing bytes.
    Truncated,
    /// The image asks to map more than [`MAX_TOTAL_MAPPED`] bytes.
    TooLarge(u64),
    /// No entry point could be found (`LC_MAIN` / `LC_UNIXTHREAD`).
    NoEntryPoint,
    /// Mapping or writing a segment into [`Mem64`] failed.
    Mem(MemError),
    /// Walking `LC_DYLD_CHAINED_FIXUPS` failed.
    Fixup(FixupError),
}

impl From<MemError> for LoadError {
    fn from(e: MemError) -> LoadError {
        LoadError::Mem(e)
    }
}

impl From<FixupError> for LoadError {
    fn from(e: FixupError) -> LoadError {
        LoadError::Fixup(e)
    }
}

/// The result of loading an arm64 Mach-O image into a [`Mem64`].
pub struct MachO64 {
    /// The slid virtual address at which execution should begin.
    pub entry_point: VAddr64,
    /// The ASLR slide that was applied to every mapped address.
    pub slide: u64,
    /// Whether the image is position-independent (`MH_PIE`).
    pub is_pie: bool,
    /// The slid address ranges that were mapped (excludes `__PAGEZERO` and
    /// other non-loaded segments).
    pub mapped_segments: Vec<Range<VAddr64>>,
    /// Names of the dynamic libraries the image links against, in load order.
    /// Recorded for later phases; no linking happens yet.
    pub dynamic_libraries: Vec<String>,
    /// The requested dynamic linker, if any (`LC_LOAD_DYLINKER`).
    pub dynamic_linker: Option<String>,
    /// Whether the image uses chained fixups (`LC_DYLD_CHAINED_FIXUPS`).
    pub has_chained_fixups: bool,
    /// Whether the image carries compressed dyld info (`LC_DYLD_INFO`).
    pub has_dyld_info: bool,
    /// Binds collected from chained fixups: locations awaiting an imported
    /// symbol's address. Empty until symbol resolution exists.
    pub binds: Vec<ChainedBind>,
}

/// Parse an arm64 Mach-O executable from `bytes` and map it into `into_mem`,
/// applying `slide` to every virtual address.
///
/// `bytes` is the whole file; for a fat binary the arm64 slice is selected and
/// re-parsed so that segment file offsets resolve within that slice. Only
/// segments with a non-zero initial protection and a non-zero `vmsize` are
/// mapped, which skips `__PAGEZERO`.
pub fn parse_and_load(
    bytes: &[u8],
    into_mem: &mut Mem64,
    slide: u64,
) -> Result<MachO64, LoadError> {
    let ofile =
        OFile::parse(&mut Cursor::new(bytes)).map_err(|_| LoadError::Parse("not a Mach-O file"))?;

    // Resolve to a thin arm64 image plus the bytes that image's file offsets
    // are relative to.
    let (header, commands, image_bytes): (_, _, &[u8]) = match ofile {
        OFile::MachFile { header, commands } => {
            if header.cputype != CPU_TYPE_ARM64 {
                return Err(LoadError::NotArm64);
            }
            (header, commands, bytes)
        }
        OFile::FatFile { files, .. } => {
            // Find the arm64 slice. `files` holds already-parsed sub-images,
            // but segment `fileoff`s are relative to the slice, so re-parse
            // the slice's own byte range.
            let mut found = None;
            for (arch, _) in &files {
                if arch.cputype == CPU_TYPE_ARM64 {
                    let off: usize = arch
                        .offset
                        .try_into()
                        .map_err(|_| LoadError::Parse("fat arch offset overflow"))?;
                    let size: usize = arch
                        .size
                        .try_into()
                        .map_err(|_| LoadError::Parse("fat arch size overflow"))?;
                    let end = off
                        .checked_add(size)
                        .ok_or(LoadError::Parse("fat arch range overflow"))?;
                    let sub = bytes.get(off..end).ok_or(LoadError::Truncated)?;
                    match OFile::parse(&mut Cursor::new(sub)) {
                        Ok(OFile::MachFile { header, commands }) => {
                            found = Some((header, commands, sub));
                            break;
                        }
                        _ => return Err(LoadError::Parse("bad arm64 slice in fat binary")),
                    }
                }
            }
            found.ok_or(LoadError::NoArm64Slice)?
        }
        OFile::ArFile { .. } | OFile::SymDef { .. } => {
            return Err(LoadError::Parse("archive, not an executable"));
        }
    };

    if header.filetype != MH_EXECUTE {
        return Err(LoadError::NotExecutable);
    }
    let is_pie = (header.flags & MH_PIE) != 0;

    let mut out = MachO64 {
        entry_point: 0,
        slide,
        is_pie,
        mapped_segments: Vec::new(),
        dynamic_libraries: Vec::new(),
        dynamic_linker: None,
        has_chained_fixups: false,
        has_dyld_info: false,
        binds: Vec::new(),
    };

    // `__TEXT`'s slid base; `LC_MAIN`'s `entryoff` is relative to it.
    let mut text_segment_base: Option<VAddr64> = None;
    // Deferred so it can be resolved after `__TEXT` is seen regardless of
    // load-command order.
    let mut lc_main_entryoff: Option<u64> = None;
    // Absolute (unslid) PC from an old-style `LC_UNIXTHREAD`.
    let mut unixthread_pc: Option<u64> = None;
    // The file range of the chained-fixups blob, applied after all segments
    // are mapped.
    let mut chained_fixups_range: Option<Range<usize>> = None;
    let mut total_mapped: u64 = 0;

    for MachCommand(command, _size) in commands {
        match command {
            LoadCommand::Segment64 {
                segname,
                vmaddr,
                vmsize,
                fileoff,
                filesize,
                initprot,
                ..
            } => {
                let vmaddr = vmaddr as u64;
                let vmsize = vmsize as u64;

                if segname == "__TEXT" {
                    text_segment_base = Some(vmaddr.wrapping_add(slide));
                }

                // `initprot == 0` is `__PAGEZERO` (and any other guard
                // segment): it reserves address space but is never mapped as
                // real pages. xnu also skips `vmsize == 0` segments.
                if initprot == 0 || vmsize == 0 {
                    continue;
                }

                total_mapped = total_mapped.saturating_add(vmsize);
                if total_mapped > MAX_TOTAL_MAPPED {
                    return Err(LoadError::TooLarge(total_mapped));
                }

                let base = vmaddr.wrapping_add(slide);
                into_mem.map(base, vmsize)?;

                if filesize > 0 {
                    // The file contributes `filesize` bytes; the rest of the
                    // segment stays zero (fresh pages are zeroed).
                    let filesize = filesize.min(vmsize as usize);
                    let end = fileoff.checked_add(filesize).ok_or(LoadError::Truncated)?;
                    let src = image_bytes.get(fileoff..end).ok_or(LoadError::Truncated)?;
                    into_mem.write_bytes(base, src)?;
                }

                out.mapped_segments.push(base..base + vmsize);
            }
            LoadCommand::EntryPoint { entryoff, .. } => {
                lc_main_entryoff = Some(entryoff);
            }
            LoadCommand::UnixThread { state, .. } => {
                if let ThreadState::Arm64 { __pc, .. } = state {
                    if unixthread_pc.is_none() {
                        unixthread_pc = Some(__pc);
                    }
                }
            }
            LoadCommand::LoadDyLib(dylib)
            | LoadCommand::LoadWeakDyLib(dylib)
            | LoadCommand::ReexportDyLib(dylib)
            | LoadCommand::LoadUpwardDylib(dylib)
            | LoadCommand::LazyLoadDylib(dylib) => {
                out.dynamic_libraries.push(String::from(&*dylib.name));
            }
            LoadCommand::LoadDyLinker(LcString(_, name)) => {
                out.dynamic_linker = Some(name);
            }
            LoadCommand::DyldChainedFixups(data) => {
                out.has_chained_fixups = true;
                let off = data.off as usize;
                let end = off
                    .checked_add(data.size as usize)
                    .ok_or(LoadError::Truncated)?;
                if end > image_bytes.len() {
                    return Err(LoadError::Truncated);
                }
                chained_fixups_range = Some(off..end);
            }
            LoadCommand::DyldInfo { .. } => {
                out.has_dyld_info = true;
            }
            _ => {}
        }
    }

    // Resolve the entry point. `LC_MAIN` wins when both are present (it is the
    // modern form); its `entryoff` is relative to the slid `__TEXT` base.
    out.entry_point = if let Some(entryoff) = lc_main_entryoff {
        let text_base = text_segment_base.ok_or(LoadError::NoEntryPoint)?;
        text_base.wrapping_add(entryoff)
    } else if let Some(pc) = unixthread_pc {
        pc.wrapping_add(slide)
    } else {
        return Err(LoadError::NoEntryPoint);
    };

    // Apply chained fixups now that every segment is mapped. The image base
    // dyld uses is the address of the mach header, i.e. the slid `__TEXT`
    // base; fall back to the lowest mapped segment if `__TEXT` was unnamed.
    if let Some(range) = chained_fixups_range {
        let image_base = text_segment_base
            .or_else(|| out.mapped_segments.iter().map(|r| r.start).min())
            .ok_or(LoadError::NoEntryPoint)?;
        let blob = &image_bytes[range];
        out.binds = dyld64::apply_chained_fixups(blob, into_mem, image_base, slide)?;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu64::{A64StopReason, Cpu64};

    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const LC_SEGMENT_64: u32 = 0x19;
    const LC_REQ_DYLD: u32 = 0x8000_0000;
    const LC_MAIN: u32 = 0x28 | LC_REQ_DYLD;

    /// Builder for a tiny arm64 `MH_EXECUTE` Mach-O with `__PAGEZERO`, a
    /// `__TEXT` segment that maps the whole file, and an `LC_MAIN` whose
    /// `entryoff` points at `code` placed immediately after the headers.
    fn build_arm64_macho(code: &[u8]) -> (Vec<u8>, u64) {
        const HEADER_SIZE: usize = 32;
        const SEG_CMD_SIZE: usize = 72; // LC_SEGMENT_64 with no sections
        const MAIN_CMD_SIZE: usize = 24;
        let ncmds: u32 = 3;
        let sizeofcmds = (SEG_CMD_SIZE * 2 + MAIN_CMD_SIZE) as u32;
        let headers_len = HEADER_SIZE + sizeofcmds as usize;
        let entryoff = headers_len as u64;
        let text_filesize = (headers_len + code.len()) as u64;
        let text_vmaddr: u64 = 0x1_0000_0000;

        let mut b = Vec::new();
        // mach_header_64
        b.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        b.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes()); // cpusubtype ARM64_ALL
        b.extend_from_slice(&MH_EXECUTE.to_le_bytes());
        b.extend_from_slice(&ncmds.to_le_bytes());
        b.extend_from_slice(&sizeofcmds.to_le_bytes());
        b.extend_from_slice(&MH_PIE.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // reserved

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
                b.extend_from_slice(&prot.to_le_bytes()); // maxprot
                b.extend_from_slice(&prot.to_le_bytes()); // initprot
                b.extend_from_slice(&0u32.to_le_bytes()); // nsects
                b.extend_from_slice(&0u32.to_le_bytes()); // flags
            };
        seg("__PAGEZERO", 0, text_vmaddr, 0, 0, 0);
        seg("__TEXT", text_vmaddr, 0x4000, 0, text_filesize, 5); // r-x

        // LC_MAIN
        b.extend_from_slice(&LC_MAIN.to_le_bytes());
        b.extend_from_slice(&(MAIN_CMD_SIZE as u32).to_le_bytes());
        b.extend_from_slice(&entryoff.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // stacksize

        assert_eq!(b.len(), headers_len);
        b.extend_from_slice(code);
        (b, text_vmaddr + entryoff)
    }

    #[test]
    fn loads_and_runs_entry_point() {
        // MOVZ X0, #42 ; SVC #0
        let movz = 0xD280_0000u32 | (42u32 << 5);
        let svc = 0xD400_0001u32;
        let mut code = Vec::new();
        code.extend_from_slice(&movz.to_le_bytes());
        code.extend_from_slice(&svc.to_le_bytes());

        let (bin, expected_entry) = build_arm64_macho(&code);

        let mut mem = Mem64::new(1);
        let image = parse_and_load(&bin, &mut mem, 0).unwrap();

        assert!(image.is_pie);
        assert_eq!(image.entry_point, expected_entry);
        assert_eq!(image.entry_point, 0x1_0000_0000 + 200);
        assert_eq!(image.mapped_segments.len(), 1); // __PAGEZERO skipped

        // The header magic should be readable at the __TEXT base.
        assert_eq!(mem.read_u32(0x1_0000_0000).unwrap(), MH_MAGIC_64);

        let mut cpu = Cpu64::new();
        cpu.set_pc(image.entry_point);
        let reason = cpu.run(&mut mem, 100).0;
        assert!(matches!(reason, A64StopReason::Svc(0)));
        assert_eq!(cpu.reg(0), 42);
    }

    #[test]
    fn applies_slide() {
        let ret = 0xD65F_03C0u32; // RET (harmless; we only check mapping)
        let (bin, unslid_entry) = build_arm64_macho(&ret.to_le_bytes());
        let slide = 0x4000u64;

        let mut mem = Mem64::new(1);
        let image = parse_and_load(&bin, &mut mem, slide).unwrap();

        assert_eq!(image.entry_point, unslid_entry + slide);
        assert_eq!(mem.read_u32(0x1_0000_0000 + slide).unwrap(), MH_MAGIC_64);
    }

    #[test]
    fn rejects_non_arm64() {
        // A thin 32-bit ARM header (MH_MAGIC, CPU_TYPE_ARM) must be refused.
        const MH_MAGIC: u32 = 0xfeed_face;
        const CPU_TYPE_ARM: i32 = 12;
        let mut b = Vec::new();
        b.extend_from_slice(&MH_MAGIC.to_le_bytes());
        b.extend_from_slice(&CPU_TYPE_ARM.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&MH_EXECUTE.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // ncmds
        b.extend_from_slice(&0u32.to_le_bytes()); // sizeofcmds
        b.extend_from_slice(&0u32.to_le_bytes()); // flags

        let mut mem = Mem64::new(1);
        assert!(matches!(
            parse_and_load(&b, &mut mem, 0),
            Err(LoadError::NotArm64)
        ));
    }

    #[test]
    fn rejects_oversized_image() {
        // A __TEXT whose vmsize exceeds the budget must fail fast.
        const HEADER_SIZE: usize = 32;
        const SEG_CMD_SIZE: usize = 72;
        let ncmds: u32 = 1;
        let sizeofcmds = SEG_CMD_SIZE as u32;

        let mut b = Vec::new();
        b.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        b.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&MH_EXECUTE.to_le_bytes());
        b.extend_from_slice(&ncmds.to_le_bytes());
        b.extend_from_slice(&sizeofcmds.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        let mut segname = [0u8; 16];
        segname[.."__TEXT".len()].copy_from_slice(b"__TEXT");
        b.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
        b.extend_from_slice(&(SEG_CMD_SIZE as u32).to_le_bytes());
        b.extend_from_slice(&segname);
        let big_vmsize = MAX_TOTAL_MAPPED + 0x4000; // over the budget
        b.extend_from_slice(&0x1_0000_0000u64.to_le_bytes()); // vmaddr
        b.extend_from_slice(&big_vmsize.to_le_bytes()); // vmsize
        b.extend_from_slice(&0u64.to_le_bytes()); // fileoff
        b.extend_from_slice(&0u64.to_le_bytes()); // filesize
        b.extend_from_slice(&5i32.to_le_bytes());
        b.extend_from_slice(&5i32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(b.len(), HEADER_SIZE + SEG_CMD_SIZE);

        let mut mem = Mem64::new(1);
        assert!(matches!(
            parse_and_load(&b, &mut mem, 0),
            Err(LoadError::TooLarge(_))
        ));
    }

    /// Build an arm64 executable with `__PAGEZERO`, `__TEXT`, a `__DATA`
    /// segment holding a two-entry fixup chain (rebase then bind), `LC_MAIN`,
    /// and `LC_DYLD_CHAINED_FIXUPS` pointing at a blob appended to the file.
    fn build_arm64_macho_with_fixups() -> Vec<u8> {
        use crate::dyld64::DYLD_CHAINED_PTR_64;
        use crate::dyld64::{test_bind_entry, test_build_blob, test_rebase_entry};

        const HEADER_SIZE: usize = 32;
        const SEG_CMD_SIZE: usize = 72;
        const MAIN_CMD_SIZE: usize = 24;
        const FIXUPS_CMD_SIZE: usize = 16; // LinkEditData
        const LC_DYLD_CHAINED_FIXUPS: u32 = 0x34 | LC_REQ_DYLD;

        let text_vmaddr: u64 = 0x1_0000_0000;
        let data_vmaddr: u64 = 0x1_0000_4000;
        let ncmds: u32 = 5;
        let sizeofcmds = (SEG_CMD_SIZE * 3 + MAIN_CMD_SIZE + FIXUPS_CMD_SIZE) as u32;
        let headers_len = HEADER_SIZE + sizeofcmds as usize;

        // __DATA holds the two raw fixup entries; the blob follows it.
        let data_fileoff = headers_len as u64;
        let data_filesize = 16u64;
        let blob_fileoff = data_fileoff + data_filesize;
        let blob = test_build_blob(
            data_vmaddr - text_vmaddr, // segment_offset from the image base
            DYLD_CHAINED_PTR_64,
            0,
            &[("_malloc", 1)],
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
        seg("__TEXT", text_vmaddr, 0x4000, 0, headers_len as u64, 5);
        seg(
            "__DATA",
            data_vmaddr,
            0x4000,
            data_fileoff,
            data_filesize,
            3,
        );

        // LC_MAIN (entry is never executed in this test).
        b.extend_from_slice(&LC_MAIN.to_le_bytes());
        b.extend_from_slice(&(MAIN_CMD_SIZE as u32).to_le_bytes());
        b.extend_from_slice(&0x200u64.to_le_bytes()); // entryoff
        b.extend_from_slice(&0u64.to_le_bytes());

        // LC_DYLD_CHAINED_FIXUPS (LinkEditData: dataoff, datasize).
        b.extend_from_slice(&LC_DYLD_CHAINED_FIXUPS.to_le_bytes());
        b.extend_from_slice(&(FIXUPS_CMD_SIZE as u32).to_le_bytes());
        b.extend_from_slice(&(blob_fileoff as u32).to_le_bytes());
        b.extend_from_slice(&(blob.len() as u32).to_le_bytes());

        assert_eq!(b.len(), headers_len);
        // __DATA contents: rebase to __TEXT base, then bind _malloc.
        b.extend_from_slice(&test_rebase_entry(text_vmaddr, 2).to_le_bytes());
        b.extend_from_slice(&test_bind_entry(0, 0, 0).to_le_bytes());
        b.extend_from_slice(&blob);
        b
    }

    #[test]
    fn applies_chained_fixups_end_to_end() {
        let bin = build_arm64_macho_with_fixups();
        let mut mem = Mem64::new(1);
        let image = parse_and_load(&bin, &mut mem, 0).unwrap();

        assert!(image.has_chained_fixups);
        // The rebase pointer now holds the slid __TEXT base.
        assert_eq!(mem.read_u64(0x1_0000_4000).unwrap(), 0x1_0000_0000);
        // The bind was collected and its slot cleared to the null placeholder.
        assert_eq!(image.binds.len(), 1);
        assert_eq!(image.binds[0].symbol, "_malloc");
        assert_eq!(image.binds[0].address, 0x1_0000_4008);
        assert_eq!(mem.read_u64(0x1_0000_4008).unwrap(), 0);
    }
}
