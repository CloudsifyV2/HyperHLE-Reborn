/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */
//! 64-bit guest address space.
//!
//! This is the memory the AArch64 (A64) CPU core ([crate::cpu64]) executes
//! against. iOS arm64 apps are loaded high in a 64-bit address space with a
//! random slide, so — unlike the 32-bit [crate::mem::Mem], which reserves one
//! contiguous host mapping of the whole 4 GiB space — the 64-bit space is
//! sparse: regions are mapped on demand (by the loader for Mach-O segments, by
//! [`Mem64::alloc`] for the heap/stack) and backed by host pages only where
//! the guest actually uses them.
//!
//! For now every guest access goes through the CPU's memory callbacks into the
//! methods here (see [crate::cpu64]). A dynarmic page-table / fastmem path,
//! like the one the 32-bit wrapper gained, is a later performance phase;
//! correctness comes first. See `docs/64-bit-roadmap.md`.

use crate::mem::{SafeRead, SafeWrite};

/// 64-bit guest virtual address.
pub type VAddr64 = u64;

/// Guest page size (4 KiB), matching the ARM64 translation granule iOS uses
/// for app binaries.
pub const PAGE_SIZE: u64 = 0x1000;
const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Why a [Mem64] access failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemError {
    /// The address (or part of a multi-byte access) is not mapped, or lies in
    /// the guarded null region at the bottom of the address space.
    Unmapped(VAddr64),
    /// The access runs past the end of the 64-bit address space.
    OutOfRange,
}

type Page = Box<[u8; PAGE_SIZE as usize]>;

/// A sparse 64-bit guest address space.
pub struct Mem64 {
    /// Backing storage, one host-allocated page per mapped guest page, keyed by
    /// page number (`addr >> 12`).
    pages: std::collections::BTreeMap<u64, Page>,
    /// Number of pages at the bottom of the address space that are permanently
    /// unmapped, so a guest NULL dereference faults instead of succeeding.
    null_pages: u64,
    /// Bump cursor for [`Mem64::alloc`].
    next_alloc: u64,
}

/// Default base for [`Mem64::alloc`]. An arm64 iOS executable maps its
/// `__TEXT` segment at 4 GiB (0x1_0000_0000) and the image plus its ASLR
/// slide can extend some way past that, so the bump allocator starts well
/// above the image at 64 GiB, clear of the low guarded pages, so its
/// allocations never collide with mapped segments. The loader owns the real
/// memory map; this is just where anonymous allocations begin.
const ALLOC_BASE: u64 = 0x10_0000_0000; // 64 GiB

impl Mem64 {
    /// Create an address space whose first `null_pages` pages are permanently
    /// unmapped (pass at least 1 so a NULL dereference faults).
    pub fn new(null_pages: u64) -> Mem64 {
        Mem64 {
            pages: std::collections::BTreeMap::new(),
            null_pages,
            next_alloc: ALLOC_BASE,
        }
    }

    fn page_is_guarded(&self, page: u64) -> bool {
        page < self.null_pages
    }

    /// Whether `addr` is in a mapped, non-guarded page.
    pub fn is_mapped(&self, addr: VAddr64) -> bool {
        let page = addr >> 12;
        !self.page_is_guarded(page) && self.pages.contains_key(&page)
    }

    /// Map `[addr, addr + size)` as zero-filled, readable/writable guest
    /// memory, rounding the range out to whole pages. Pages already mapped keep
    /// their contents. Fails if the range touches the guarded null region or
    /// runs past the end of the address space.
    pub fn map(&mut self, addr: VAddr64, size: u64) -> Result<(), MemError> {
        if size == 0 {
            return Ok(());
        }
        let start_page = addr >> 12;
        let end = addr.checked_add(size).ok_or(MemError::OutOfRange)?;
        // Last byte is at end - 1; round up to a whole page count.
        let end_page = (end - 1) >> 12;
        if self.page_is_guarded(start_page) {
            return Err(MemError::Unmapped(addr));
        }
        for page in start_page..=end_page {
            self.pages
                .entry(page)
                .or_insert_with(|| Box::new([0u8; PAGE_SIZE as usize]));
        }
        Ok(())
    }

    /// Allocate `size` bytes of fresh guest memory and return its address. The
    /// result is 16-byte aligned (the AArch64 stack/ABI alignment).
    pub fn alloc(&mut self, size: u64) -> VAddr64 {
        let size = size.max(1).next_multiple_of(16);
        let addr = self.next_alloc;
        self.map(addr, size).expect("alloc region is mappable");
        self.next_alloc = addr + size;
        addr
    }

    /// Copy `buf.len()` bytes starting at `addr` into `buf`.
    pub fn read_bytes(&self, addr: VAddr64, buf: &mut [u8]) -> Result<(), MemError> {
        let mut addr = addr;
        let mut rest = buf;
        while !rest.is_empty() {
            let page = addr >> 12;
            if self.page_is_guarded(page) {
                return Err(MemError::Unmapped(addr));
            }
            let page_data = self.pages.get(&page).ok_or(MemError::Unmapped(addr))?;
            let off = (addr & PAGE_MASK) as usize;
            let n = rest.len().min(PAGE_SIZE as usize - off);
            rest[..n].copy_from_slice(&page_data[off..off + n]);
            rest = &mut rest[n..];
            addr = addr.checked_add(n as u64).ok_or(MemError::OutOfRange)?;
        }
        Ok(())
    }

    /// Copy `buf` into guest memory starting at `addr`. Every page touched must
    /// already be mapped.
    pub fn write_bytes(&mut self, addr: VAddr64, buf: &[u8]) -> Result<(), MemError> {
        let mut addr = addr;
        let mut rest = buf;
        while !rest.is_empty() {
            let page = addr >> 12;
            if self.page_is_guarded(page) {
                return Err(MemError::Unmapped(addr));
            }
            let page_data = self.pages.get_mut(&page).ok_or(MemError::Unmapped(addr))?;
            let off = (addr & PAGE_MASK) as usize;
            let n = rest.len().min(PAGE_SIZE as usize - off);
            page_data[off..off + n].copy_from_slice(&rest[..n]);
            rest = &rest[n..];
            addr = addr.checked_add(n as u64).ok_or(MemError::OutOfRange)?;
        }
        Ok(())
    }

    pub fn read_u8(&self, addr: VAddr64) -> Result<u8, MemError> {
        let mut b = [0u8; 1];
        self.read_bytes(addr, &mut b)?;
        Ok(b[0])
    }
    pub fn read_u16(&self, addr: VAddr64) -> Result<u16, MemError> {
        let mut b = [0u8; 2];
        self.read_bytes(addr, &mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    pub fn read_u32(&self, addr: VAddr64) -> Result<u32, MemError> {
        let mut b = [0u8; 4];
        self.read_bytes(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    pub fn read_u64(&self, addr: VAddr64) -> Result<u64, MemError> {
        let mut b = [0u8; 8];
        self.read_bytes(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn write_u8(&mut self, addr: VAddr64, value: u8) -> Result<(), MemError> {
        self.write_bytes(addr, &value.to_le_bytes())
    }
    pub fn write_u16(&mut self, addr: VAddr64, value: u16) -> Result<(), MemError> {
        self.write_bytes(addr, &value.to_le_bytes())
    }
    pub fn write_u32(&mut self, addr: VAddr64, value: u32) -> Result<(), MemError> {
        self.write_bytes(addr, &value.to_le_bytes())
    }
    pub fn write_u64(&mut self, addr: VAddr64, value: u64) -> Result<(), MemError> {
        self.write_bytes(addr, &value.to_le_bytes())
    }

    /// Read a plain-old-data value of type `T` from `addr` (little-endian, the
    /// only byte order AArch64 iOS uses).
    pub fn read<T: SafeRead>(&self, addr: VAddr64) -> Result<T, MemError> {
        let mut value = std::mem::MaybeUninit::<T>::uninit();
        let size = std::mem::size_of::<T>();
        // SAFETY: T: SafeRead is a plain-old-data type, so any initialised byte
        // pattern of the right length is a valid value, and the buffer is
        // exactly size_of::<T>() bytes.
        let buf = unsafe { std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size) };
        self.read_bytes(addr, buf)?;
        Ok(unsafe { value.assume_init() })
    }

    /// Write a plain-old-data value of type `T` to `addr`.
    pub fn write<T: SafeWrite>(&mut self, addr: VAddr64, value: T) -> Result<(), MemError> {
        let size = std::mem::size_of::<T>();
        // SAFETY: &value is valid for size_of::<T>() bytes; T: SafeWrite marks
        // it as safe to expose its bytes to the guest.
        let buf = unsafe { std::slice::from_raw_parts((&value as *const T).cast::<u8>(), size) };
        self.write_bytes(addr, buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_and_round_trip() {
        let mut mem = Mem64::new(1);
        mem.map(0x4000, 0x1000).unwrap();
        mem.write_u32(0x4010, 0xDEAD_BEEF).unwrap();
        assert_eq!(mem.read_u32(0x4010).unwrap(), 0xDEAD_BEEF);
        mem.write_u64(0x4020, 0x0123_4567_89AB_CDEF).unwrap();
        assert_eq!(mem.read_u64(0x4020).unwrap(), 0x0123_4567_89AB_CDEF);
    }

    #[test]
    fn null_page_is_guarded() {
        let mut mem = Mem64::new(1);
        // Even after mapping would be attempted, page 0 stays unmapped.
        assert_eq!(mem.map(0, 0x1000), Err(MemError::Unmapped(0)));
        assert_eq!(mem.read_u8(0), Err(MemError::Unmapped(0)));
        assert!(!mem.is_mapped(0));
    }

    #[test]
    fn unmapped_access_fails() {
        let mem = Mem64::new(1);
        assert_eq!(mem.read_u32(0x8000), Err(MemError::Unmapped(0x8000)));
    }

    #[test]
    fn access_straddling_a_page_boundary() {
        let mut mem = Mem64::new(1);
        // Two contiguous pages.
        mem.map(0x2000, 0x2000).unwrap();
        // A u64 whose bytes span the 0x3000 page boundary.
        mem.write_u64(0x2FFC, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(mem.read_u64(0x2FFC).unwrap(), 0x1122_3344_5566_7788);
        // The halves really landed in the two different pages.
        assert_eq!(mem.read_u32(0x2FFC).unwrap(), 0x5566_7788);
        assert_eq!(mem.read_u32(0x3000).unwrap(), 0x1122_3344);
    }

    #[test]
    fn straddle_into_unmapped_page_fails() {
        let mut mem = Mem64::new(1);
        // Only one page mapped.
        mem.map(0x2000, 0x1000).unwrap();
        // The second half would land in the unmapped 0x3000 page.
        assert_eq!(mem.write_u64(0x2FFC, 0), Err(MemError::Unmapped(0x3000)));
    }

    #[test]
    fn alloc_is_aligned_and_usable() {
        let mut mem = Mem64::new(1);
        let a = mem.alloc(100);
        assert_eq!(a % 16, 0);
        mem.write_u32(a, 0xCAFEF00D).unwrap();
        assert_eq!(mem.read_u32(a).unwrap(), 0xCAFEF00D);
        let b = mem.alloc(1);
        assert!(b >= a + 112); // 100 rounded up to 112 (multiple of 16)
        assert_ne!(a, b);
    }
}
