#!/usr/bin/env python3
"""Generate a tiny arm64 Mach-O executable for testing the experimental
64-bit core, then run it with:  HyperHLE --run64 <output>

Two programs are available (see --mode):

  strlen  (default)  main() computes strlen(MESSAGE) and exit()s with that
                     value, calling both libc functions through the GOT, so
                     the process exit status equals the string length.
  write              main() write()s MESSAGE to stdout, then exit(0)s, so you
                     see the text printed.

Both are real arm64 Mach-O images (MH_EXECUTE, PIE) using chained fixups
(LC_DYLD_CHAINED_FIXUPS) for their imports, exercising the whole 64-bit path:
Mach-O load -> chained-fixup relocation and bind -> host-stub resolution ->
execution on the A64 core -> libc host calls -> exit. They import only the
small libc subset the runtime implements; they are not full iOS apps.
"""
import argparse
import struct

MESSAGE = b"Hello from arm64!\n"

TEXT = 0x1_0000_0000
DATA = 0x1_0000_4000


def movz(rd, imm16, hw):
    return 0xD2800000 | (hw << 21) | (imm16 << 5) | rd


def movk(rd, imm16, hw):
    return 0xF2800000 | (hw << 21) | (imm16 << 5) | rd


def ldr(rt, rn):
    return 0xF9400000 | (rn << 5) | rt


def blr(rn):
    return 0xD63F0000 | (rn << 5)


def load_u64(rd, v):
    return [
        movz(rd, v & 0xFFFF, 0),
        movk(rd, (v >> 16) & 0xFFFF, 1),
        movk(rd, (v >> 32) & 0xFFFF, 2),
        movk(rd, (v >> 48) & 0xFFFF, 3),
    ]


def bind_entry(ordinal, addend, nxt):
    return (ordinal & 0xFFFFFF) | ((addend & 0xFF) << 24) | (nxt << 51) | (1 << 63)


def build_blob(segment_offset, imports):
    """A chained-fixups blob: one segment, one page, these imported names."""
    starts_off, seg_info_off = 28, 8
    seg_struct_off = starts_off + seg_info_off
    seg_struct_size = 24
    imports_off = seg_struct_off + seg_struct_size
    symbols_off = imports_off + len(imports) * 4
    b = bytearray(symbols_off)
    # dyld_chained_fixups_header (import format 1, symbols uncompressed).
    struct.pack_into("<7I", b, 0, 0, starts_off, imports_off, symbols_off,
                     len(imports), 1, 0)
    # dyld_chained_starts_in_image.
    struct.pack_into("<2I", b, starts_off, 1, seg_info_off)
    # dyld_chained_starts_in_segment.
    s = seg_struct_off
    struct.pack_into("<I", b, s, seg_struct_size)
    struct.pack_into("<H", b, s + 4, 0x4000)   # page_size
    struct.pack_into("<H", b, s + 6, 2)        # DYLD_CHAINED_PTR_64
    struct.pack_into("<Q", b, s + 8, segment_offset)
    struct.pack_into("<I", b, s + 16, 0)       # max_valid_pointer
    struct.pack_into("<H", b, s + 20, 1)       # page_count
    struct.pack_into("<H", b, s + 22, 0)       # page_start[0]
    names, cursor = bytearray(), 0
    for i, (name, ordv) in enumerate(imports):
        struct.pack_into("<I", b, imports_off + i * 4,
                         (ordv & 0xFF) | (cursor << 9))
        names += name.encode() + b"\0"
        cursor += len(name) + 1
    return bytes(b) + bytes(names)


def assemble(mode):
    """Return (code_instrs_fn, imports) for the chosen program.

    code_instrs_fn(string_vmaddr, got) -> list[int] builds the instructions,
    given the resolved string address and a dict of GOT slot addresses.
    """
    if mode == "strlen":
        imports = [("_strlen", 1), ("_exit", 1)]

        def code(string_vmaddr, got):
            c = []
            c += load_u64(0, string_vmaddr)      # X0 = &string
            c += load_u64(16, got["_strlen"])
            c += [ldr(16, 16), blr(16)]          # X0 = strlen(X0)
            c += load_u64(16, got["_exit"])
            c += [ldr(16, 16), blr(16)]          # exit(X0)
            return c

        return code, imports

    imports = [("_write", 1), ("_exit", 1)]

    def code(string_vmaddr, got):
        c = []
        c += load_u64(0, 1)                      # fd = stdout
        c += load_u64(1, string_vmaddr)          # buf = &string
        c += load_u64(2, len(MESSAGE))           # count
        c += load_u64(16, got["_write"])
        c += [ldr(16, 16), blr(16)]              # write(1, buf, count)
        c += load_u64(0, 0)                      # status = 0
        c += load_u64(16, got["_exit"])
        c += [ldr(16, 16), blr(16)]              # exit(0)
        return c

    return code, imports


def build(mode):
    HEADER, SEG, MAIN, FIXUPS = 32, 72, 24, 16
    ncmds = 5
    sizeofcmds = SEG * 3 + MAIN + FIXUPS
    headers_len = HEADER + sizeofcmds
    entryoff = headers_len
    entry_vmaddr = TEXT + entryoff

    code_fn, imports = assemble(mode)
    got = {name: DATA + 8 * i for i, (name, _) in enumerate(imports)}

    # The instruction count is fixed per mode, so assemble once to measure the
    # code length, then again with the resolved string address after the code.
    code_len = len(code_fn(0, got)) * 4
    string_vmaddr = entry_vmaddr + code_len
    instrs = code_fn(string_vmaddr, got)
    assert len(instrs) * 4 == code_len
    code_bytes = b"".join(struct.pack("<I", i) for i in instrs)

    text_filesize = headers_len + len(code_bytes) + len(MESSAGE)
    data_fileoff = text_filesize
    data_filesize = 8 * len(imports)
    blob_fileoff = data_fileoff + data_filesize
    blob = build_blob(DATA - TEXT, imports)

    out = bytearray()
    out += struct.pack("<I i I I I I I I", 0xFEEDFACF, 0x0100000C, 0, 2,
                       ncmds, sizeofcmds, 0x00200000, 0)  # mach_header_64, MH_PIE

    def seg(name, vmaddr, vmsize, fileoff, filesize, prot):
        nm = name.encode()[:16].ljust(16, b"\0")
        return (struct.pack("<II", 0x19, SEG) + nm +
                struct.pack("<QQQQiiII", vmaddr, vmsize, fileoff, filesize,
                            prot, prot, 0, 0))

    out += seg("__PAGEZERO", 0, TEXT, 0, 0, 0)
    out += seg("__TEXT", TEXT, 0x4000, 0, text_filesize, 5)
    out += seg("__DATA", DATA, 0x4000, data_fileoff, data_filesize, 3)
    out += struct.pack("<IIQQ", 0x80000028, MAIN, entryoff, 0)             # LC_MAIN
    out += struct.pack("<IIII", 0x80000034, FIXUPS, blob_fileoff, len(blob))
    assert len(out) == headers_len, (len(out), headers_len)

    out += code_bytes
    out += MESSAGE
    # __DATA GOT slots: one bind per import, chained together.
    for i in range(len(imports)):
        nxt = 2 if i + 1 < len(imports) else 0
        out += struct.pack("<Q", bind_entry(i, 0, nxt))
    out += blob
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output", help="path to write the arm64 Mach-O to")
    ap.add_argument("--mode", choices=("strlen", "write"), default="strlen")
    args = ap.parse_args()
    data = build(args.mode)
    with open(args.output, "wb") as f:
        f.write(data)
    note = {
        "strlen": f"exit status will be strlen({MESSAGE!r}) = {len(MESSAGE)}",
        "write": f"prints {MESSAGE!r} and exits 0",
    }[args.mode]
    print(f"Wrote {args.output} ({len(data)} bytes). Run: HyperHLE --run64 {args.output}")
    print(f"  ({note})")


if __name__ == "__main__":
    main()
