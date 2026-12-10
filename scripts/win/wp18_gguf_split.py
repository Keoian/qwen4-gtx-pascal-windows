#!/usr/bin/env python3
# wp18_gguf_split.py - WP18: stream a Qwen4-35B-A3B GGUF (2 shards) into ONE new GGUF whose four
# fused tensor families are split into the separate tensors the pinned llama.cpp (3cf0325) knows.
#
# Why: the file was written by "the newer llama.cpp converter (Qwen4-35B-A3B, Dec 2026)" which fuses
# pairs of matrices that read the same input into one tensor, [a | b] by output rows. The newer
# llama.cpp's qwen4exp loader takes either form (its create_merged); the pinned 3cf0325 does not have
# it. The engine reads the file by splitting them itself at load time - engine/src/gguf.cpp:117-160
# split_merged_tensors() is the authoritative map this script follows:
#   attn_qkv_gate.weight     = [attn_qkv.weight     | attn_gate.weight]     nb = ssm.inner_size
#   ssm_beta_alpha.width     = [ssm_beta.width      | ssm_alpha.width]      nb = ne[1] / 2
#   hc_attn_down_inject.width= [hc_attn_down.width  | hc_attn_inject.width] nb = hyper_connection.count
#   hc_ffn_down_inject.width = [hc_ffn_down.width   | hc_ffn_inject.width]  nb = hyper_connection.count
# Whole rows only: every quant block stays as it is (the split is at row granularity of ne[1], and
# every fused tensor's ne[0] is a whole multiple of its block size).
#
# The original files are only read. The output is a single-file GGUF (no split.* keys, so llama.cpp
# looks for no siblings): header patched (n_tensors, n_kv), the KV section copied verbatim minus the
# split.* keys, the tensor-info section rewritten, tensor data streamed in 8 MiB chunks (no full
# tensor in RAM; per_layer_token_embd.weight alone is 10.7 GB).
#
# The MTP/nextn draft layer's tensors (blk.<block_count - nextn_predict_layers>.*, i.e. blk.40.*)
# are left out: the pinned loader's main-model loop stops at blk.39 (it never requests them), and
# done_getting_tensors refuses a file with tensors no create_tensor asked for. The reference runs
# plain greedy inference on the main model - the draft layer is not part of it. (The engine uses
# blk.40 + nextn.* for its MTP drafting; engine/src/model.hpp:45.)
#
# Usage: python wp18_gguf_split.py SHARD1.gguf OUT.gguf
import os
import re
import struct
import sys
import time

FUSED = [
    # (merged suffix, part a name, part b name, nb rule)
    ("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", "inner"),
    ("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", "half"),
    ("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", "hc"),
    ("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", "hc"),
]

# (ggml type id, bytes per block, values per block), from ggml/src/ggml-common.h's block structs
# (QK_K = 256, K_SCALE_SIZE = 12): every type the file carries has an exact size here, so the
# offset-gap validation below is exact for all of them. The fused tensors that get split are
# q5_K (13) and q8_0 (8).
BLOCK = {
    0: (4, 1),      # F32
    1: (2, 1),      # F16
    8: (34, 32),    # Q8_0:   d(2) + qs[32]
    12: (144, 256), # Q4_K:   dm(4) + scales[12] + qs[128]
    13: (176, 256), # Q5_K:   dm(4) + scales[12] + qs[128] + qh[32]
    14: (210, 256), # Q6_K:   ql[128] + qh[64] + scales[16] + d(2)
    18: (98, 256),  # IQ3_XXS: d(2) + qs[96]
    20: (18, 32),   # IQ4_NL:  d(2) + qs[16]
    21: (110, 256), # IQ3_S:   d(2) + qs[64] + qh[8] + signs[32] + scales[4]
    23: (136, 256), # IQ4_XS:  d(2) + scales_h(2) + scales_l[4] + qs[128]
    30: (2, 1),     # BF16
}

CHUNK = 8 << 20


def fail(msg):
    raise SystemExit("wp18_gguf_split: " + msg)


class Reader:
    """A GGUF file's header, KV pairs (verbatim byte ranges) and tensor-info entries."""

    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        self.f = open(path, "rb")
        self._read_header()
        self.kv = self._read_kv()
        self.tensors = self._read_tensor_info()

    def _read_header(self):
        self.f.seek(0)
        head = self.f.read(24)
        if head[:4] != b"GGUF":
            fail(self.path + ": not a GGUF")
        self.version, self.n_tensors, self.n_kv = struct.unpack("<IQQ", head[4:])
        if self.version != 3:
            fail(self.path + ": GGUF v%u (this converter reads/writes v3)" % self.version)

    def _skip(self, t):
        if t in (0, 1, 7):
            self.f.read(1)
        elif t in (2, 3):
            self.f.read(2)
        elif t in (4, 5, 6):
            self.f.read(4)
        elif t == 8:
            n, = struct.unpack("<Q", self.f.read(8))
            self.f.read(n)
        elif t == 9:
            et, = struct.unpack("<I", self.f.read(4))
            n, = struct.unpack("<Q", self.f.read(8))
            for _ in range(n):
                self._skip(et)
        elif t in (10, 11, 12):
            self.f.read(8)
        else:
            fail("unknown KV type %u at %x" % (t, self.f.tell()))

    def _read_string(self):
        n, = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8", "replace")

    def _read_kv(self):
        kv = []  # (key, start, end): the pair's verbatim byte range in the file
        for _ in range(self.n_kv):
            start = self.f.tell()
            key = self._read_string()
            t, = struct.unpack("<I", self.f.read(4))
            self._skip(t)
            kv.append((key, start, self.f.tell()))
        return kv

    def _read_tensor_info(self):
        ts = []
        for _ in range(self.n_tensors):
            name = self._read_string()
            nd, = struct.unpack("<I", self.f.read(4))
            dims = struct.unpack("<" + "q" * nd, self.f.read(8 * nd))
            t, = struct.unpack("<I", self.f.read(4))
            off, = struct.unpack("<Q", self.f.read(8))
            ts.append({"name": name, "nd": nd, "dims": dims, "type": t, "off": off})
        # the tensor offsets are relative to the data section's start (ggml/src/gguf.cpp:215,370:
        # "offset from start of `data`"), which the loader places at GGML_PAD(info_end, 32) - this
        # file carries no general.alignment key, so the default 32 (gguf.h:46) is what applies
        self.data_off = (self.f.tell() + 31) // 32 * 32
        if self.data_off > self.size:
            fail(self.path + ": the data section would start past EOF")
        return ts

    def kv_int(self, key):
        for k, start, _end in self.kv:
            if k != key:
                continue
            self.f.seek(start)
            self._read_string()
            t, = struct.unpack("<I", self.f.read(4))
            if t not in (4, 5):
                fail(key + ": unexpected KV type %u" % t)
            return struct.unpack("<I" if t == 4 else "<i", self.f.read(4))[0]
        fail(key + " not in the file's metadata")

    def nbytes(self, t):
        """Exact data size for the types in BLOCK; None when unknown (gap copy only)."""
        if t["type"] not in BLOCK:
            return None
        bb, bv = BLOCK[t["type"]]
        n = 1
        for d in t["dims"]:
            n *= d
        if n % bv:
            fail("%s: type %u with %u values is not a multiple of the %u-value block" % (t["name"], t["type"], n, bv))
        return n // bv * bb

    def close(self):
        self.f.close()


def find_shards(first):
    m = re.match(r"^(.*)-(\d{5})(-of-)(\d{5})(\.gguf)$", first)
    if not m:
        return [first]
    pre, n = m.group(1), int(m.group(4))
    return [pre + "-" + "%05d" % i + m.group(3) + m.group(4) + m.group(5) for i in range(1, n + 1)]


class Entry:
    """One output tensor: a copy of a source range, or a split's part a / part b."""

    __slots__ = ("src", "t", "name", "dims", "ttype", "src_off", "length", "off")

    def __init__(self, src, t, name, dims, src_off, length):
        self.src, self.t, self.name, self.dims, self.ttype = src, t, name, dims, t["type"]
        self.src_off, self.length = src_off, length
        self.off = 0


def main():
    if len(sys.argv) < 3:
        fail("usage: wp18_gguf_split.py SHARD1.gguf OUT.gguf")
    src, dst = sys.argv[1], sys.argv[2]
    shards = find_shards(os.path.abspath(src))
    readers = [Reader(s) for s in shards]
    r0 = readers[0]

    inner = r0.kv_int("qwen4exp.ssm.inner_size")
    hc_count = r0.kv_int("qwen4exp.hyper_connection.count")
    block_count = r0.kv_int("qwen4exp.block_count")
    nextn_layers = r0.kv_int("qwen4exp.nextn_predict_layers")
    mtp_prefix = "blk.%d." % (block_count - nextn_layers)
    print("metadata: ssm.inner_size = %d, hyper_connection.count = %d, block_count = %d, nextn = %d -> MTP layer %s* excluded"
          % (inner, hc_count, block_count, nextn_layers, mtp_prefix))

    # per-shard: which tensor is last in offset order (its size comes from the table, not a gap -
    # the file may end with space the loader never reads), and the offset gaps for the unknown types
    gaps = {}
    last_ids = set()
    for r in readers:
        ts = sorted(r.tensors, key=lambda t: t["off"])
        for i, t in enumerate(ts):
            if i + 1 < len(ts):
                gaps[id(t)] = ts[i + 1]["off"] - t["off"]
            else:
                last_ids.add(id(t))
                gaps[id(t)] = r.size - r.data_off - t["off"]

    # classify + validate every tensor, build the output entry list in source order
    entries = []
    names_seen = set()
    n_merged = 0
    n_mtp = 0
    for r in readers:
        for t in r.tensors:
            nm = t["name"]
            if nm.startswith(mtp_prefix):
                n_mtp += 1   # the MTP draft layer: the reference never runs it (see the header)
                continue
            hit = None
            if nm.startswith("blk."):
                for merged, a, b, rule in FUSED:
                    if nm.endswith(merged):
                        hit = (merged, a, b, rule)
                        break
            if hit is None:
                exact = r.nbytes(t)
                if id(t) not in last_ids:
                    gap = gaps[id(t)]
                    if exact is not None and not (exact <= gap < exact + 64):
                        fail("%s: type-table size %u disagrees with its offset gap %u" % (nm, exact, gap))
                ln = exact if exact is not None else gaps[id(t)]
                if ln <= 0:
                    fail("%s: empty data span" % nm)
                if nm in names_seen:
                    fail("%s: duplicated tensor name" % nm)
                names_seen.add(nm)
                entries.append(Entry(r, t, nm, list(t["dims"]), t["off"], ln))
                continue
            merged, a, b, rule = hit
            ne = list(t["dims"])
            if len(ne) != 2:
                fail("%s: a fused tensor must be a matrix (nd=%d)" % (nm, len(ne)))
            nb = inner if rule == "inner" else (ne[1] // 2 if rule == "half" else hc_count)
            if nb <= 0 or nb >= ne[1]:
                fail("%s: cannot split %u rows into (x, %d)" % (nm, ne[1], nb))
            exact = r.nbytes(t)
            if exact is None:
                fail("%s: fused tensor of unknown-size type %u - cannot split it safely" % (nm, t["type"]))
            rb = exact // ne[1]
            if rb * ne[1] != exact:
                fail("%s: %u bytes do not divide into %u rows" % (nm, exact, ne[1]))
            if exact > gaps[id(t)]:
                fail("%s: type-table size %u exceeds its offset gap %u" % (nm, exact, gaps[id(t)]))
            pre = nm[: -len(merged)]
            na, nbn = pre + a, pre + b
            for nn in (na, nbn):
                if nn in names_seen:
                    fail("%s: the split part %s is already in the file" % (nm, nn))
            names_seen.add(na)
            names_seen.add(nbn)
            da, db = list(ne), list(ne)
            da[1] = ne[1] - nb
            db[1] = nb
            entries.append(Entry(r, t, na, da, t["off"], (ne[1] - nb) * rb))
            entries.append(Entry(r, t, nbn, db, t["off"] + (ne[1] - nb) * rb, nb * rb))
            n_merged += 1
    print("entries: %d output tensors from %d source tensors (%d fused split in two, %d MTP-layer tensors left out)"
          % (len(entries), sum(len(r.tensors) for r in readers) - n_mtp, n_merged, n_mtp))

    # the KV section: verbatim, minus split.*
    kv_blob = bytearray()
    n_kv_out = 0
    for key, start, end in r0.kv:
        if key.startswith("split."):
            continue
        r0.f.seek(start)
        kv_blob += r0.f.read(end - start)
        n_kv_out += 1

    # layout: header(24) + KV + tensor-info + (pad to 32) + data. The info section's length is
    # offset-independent (every field is fixed-size), so the data start is known before offsets.
    info_len = 0
    for e in entries:
        info_len += 8 + len(e.name.encode("utf-8")) + 4 + 8 * len(e.dims) + 4 + 8
    info_start = 24 + len(kv_blob)
    data_start = (info_start + info_len + 31) // 32 * 32

    cur = data_start
    for e in entries:
        e.off = cur
        cur = (cur + e.length + 31) // 32 * 32
    total = cur

    # write header + KV + info, then stream the data
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    out = open(dst, "wb")
    t0 = time.time()
    out.write(b"GGUF")
    out.write(struct.pack("<I", r0.version))
    out.write(struct.pack("<Q", len(entries)))
    out.write(struct.pack("<Q", n_kv_out))
    out.write(bytes(kv_blob))

    def w_str(s):
        b = s.encode("utf-8")
        out.write(struct.pack("<Q", len(b)))
        out.write(b)

    for e in entries:
        w_str(e.name)
        out.write(struct.pack("<I", len(e.dims)))
        out.write(struct.pack("<" + "q" * len(e.dims), *e.dims))
        out.write(struct.pack("<I", e.ttype))
        out.write(struct.pack("<Q", e.off - data_start))   # offsets are relative to the data section
    out.write(b"\x00" * (data_start - out.tell()))
    assert out.tell() == data_start

    copied = 0
    last_pct = -1
    for i, e in enumerate(entries):
        if out.tell() != e.off:
            out.seek(e.off)   # forward seeks zero-fill the pad
        r = e.src
        r.f.seek(r.data_off + e.src_off)
        left = e.length
        while left > 0:
            buf = r.f.read(min(CHUNK, left))
            if not buf:
                fail("%s: source ran short (%d of %d bytes)" % (e.name, e.length - left, e.length))
            out.write(buf)
            left -= len(buf)
        copied += e.length
        pct = (i + 1) * 100 // len(entries)
        if pct // 5 != last_pct // 5:
            last_pct = pct
            print("  %3d%%  %s  (%.1f GiB copied, %.0f s)" % (pct, e.name, copied / 2**30, time.time() - t0))
            sys.stdout.flush()
    out.close()
    for r in readers:
        r.close()
    print("wrote %s: %d tensors, %.2f GiB in %.0f s" % (dst, len(entries), copied / 2**30, time.time() - t0))

    # self-check: re-parse the output, verify names/counts/spans, spot-check one split part
    chk = Reader(dst)
    if len(chk.tensors) != len(entries):
        fail("self-check: the output has %d tensors, expected %d" % (len(chk.tensors), len(entries)))
    seen = set()
    for t in chk.tensors:
        if t["name"] in seen:
            fail("self-check: duplicate name %s" % t["name"])
        seen.add(t["name"])
        if chk.data_off + t["off"] + 1 > chk.size:
            fail("self-check: %s offset beyond EOF" % t["name"])
    for key, _s, _e in chk.kv:
        if key.startswith("split."):
            fail("self-check: a split.* key survived")
    if "blk.0.hc_attn_down.weight" not in seen or "blk.0.hc_attn_inject.weight" not in seen:
        fail("self-check: the hc split parts are missing")
    # spot-check: the first hc part's bytes must equal the source file's first rows of the fused one
    src_t = None
    for r in readers:
        for t in r.tensors:
            if t["name"] == "blk.0.hc_attn_down_inject.weight":
                src_t = (r, t)
                break
        if src_t:
            break
    if src_t:
        r, t = src_t
        exact = r.nbytes(t)
        rb = exact // t["dims"][1]
        want_off = t["off"]
        with open(r.path, "rb") as sf:
            sf.seek(r.data_off + want_off)
            want = sf.read((t["dims"][1] - hc_count) * rb)
        with open(dst, "rb") as df:
            df.seek(chk.data_off + next(t2["off"] for t2 in chk.tensors if t2["name"] == "blk.0.hc_attn_down.weight"))
            have = df.read(len(want))
        if have != want:
            fail("self-check: blk.0.hc_attn_down.weight's bytes differ from the source's rows")
        print("self-check: blk.0.hc_attn_down.weight matches the source's first %d rows" % (t["dims"][1] - hc_count))
    chk.close()
    print("self-check: ok")


if __name__ == "__main__":
    main()