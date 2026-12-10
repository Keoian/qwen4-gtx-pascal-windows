#!/usr/bin/env python3
# wp20_make_inputs.py - WP20: the fabricated inputs for the window-vs-prefill differential.
# run_logits needs a .lgr whose embedded prompt matches and whose continuation labels the steps;
# for a STEP-0 (and step-1+) comparison across feed shapes the continuation's content is irrelevant
# (it is fed identically to both shapes), so a minimal .lgr with the prompt + ns dummy steps works.
# Writes, under logs/wp20-run/inputs/:
#   ms<K>.bin / tr<K>.bin   - the first K tokens of math_solve / translate (ref-bin format)
#   ms<K>.fake.lgr / ...    - LGR1, the truncated prompt, ns=16 steps, tok=0, lse=0, top-64 zeros
# Usage: python wp20_make_inputs.py WP18RUNDIR OUTDIR
import os
import struct
import sys


def read_ref_bin(path):
    with open(path, "rb") as f:
        b = f.read()
    nl, = struct.unpack_from("<I", b, 0)
    assert nl == 6 and b[4:10] == b"tokens"
    nd, = struct.unpack_from("<I", b, 10)
    assert nd == 1
    ne, = struct.unpack_from("<q", b, 14)
    ids = []
    for i in range(ne):
        x, = struct.unpack_from("<f", b, 22 + 4 * i)
        ids.append(int(x))
    assert len(ids) == ne and 22 + 4 * ne == len(b)
    return ids


def write_ref_bin(path, ids):
    b = struct.pack("<I", 6) + b"tokens" + struct.pack("<I", 1) + struct.pack("<q", len(ids))
    for t in ids:
        b += struct.pack("<f", float(t))
    with open(path, "wb") as f:
        f.write(b)


def write_fake_lgr(path, prompt, ns=16):
    b = b"LGR1" + struct.pack("<I", 64) + struct.pack("<i", len(prompt))
    for t in prompt:
        b += struct.pack("<i", t)
    b += struct.pack("<i", ns)
    for _ in range(ns):
        b += struct.pack("<i", 0)          # tok (the fed continuation token: 0)
        b += struct.pack("<f", 0.0)        # lse
        for k in range(64):
            b += struct.pack("<i", k)      # id (placeholder; unused by the differential)
            b += struct.pack("<f", 0.0)    # logit
    with open(path, "wb") as f:
        f.write(b)


def main():
    run18, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for stem, src in (("ms", "math_solve"), ("tr", "translate")):
        ids = read_ref_bin(os.path.join(run18, "prompts", src + ".bin"))
        for k in (16, 17, 20):
            trunc = ids[:k]
            write_ref_bin(os.path.join(out, "%s%d.bin" % (stem, k)), trunc)
            write_fake_lgr(os.path.join(out, "%s%d.fake.lgr" % (stem, k)), trunc)
            print("%s%d: %d tokens (full %d)" % (stem, k, k, len(ids)))


if __name__ == "__main__":
    main()