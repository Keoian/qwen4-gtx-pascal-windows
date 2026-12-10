#!/usr/bin/env python3
# wp20_lgr_steps.py - WP20: per-step localization of the greedy collapse.
# Reads the reference .lgr dumps (llama.cpp CPU fp32) and a config's driver .lgr dumps and
# prints, per prompt per step: ref top-1, engine top-1, agree?, KL (wp18 formula), ref/engine
# LSE and top-1 logit. The question: is step 0 (pure prefill + first window) already diverged
# (=> prefill/embedding/rope/gdn-prompt bug), or does KL grow with steps (=> decode-state bug)?
# Usage: python wp20_lgr_steps.py RUNDIR [--config c0_default] [--prompts a,b] [--max-steps 8]
import argparse
import math
import os
import struct
import sys

K = 64


def load_lgr(path):
    with open(path, "rb") as f:
        b = f.read()
    if b[0:4] != b"LGR1":
        raise SystemExit(path + ": not an LGR1 file")
    o = 4
    k, np_ = struct.unpack_from("<II", b, o)
    o += 8
    prompt = list(struct.unpack_from("<%di" % np_, b, o))
    o += 4 * np_
    ns, = struct.unpack_from("<i", b, o)
    o += 4
    steps = []
    for _ in range(ns):
        tok, lse = struct.unpack_from("<if", b, o)
        o += 8
        ids = []
        vals = []
        for _ in range(k):
            t, v = struct.unpack_from("<if", b, o)
            o += 8
            ids.append(t)
            vals.append(v)
        steps.append({"tok": tok, "lse": lse, "id": ids, "v": vals})
    return {"k": k, "prompt": prompt, "steps": steps}


def kl_union(a, b):
    def logit(s, t):
        for j in range(len(s["id"])):
            if s["id"][j] == t:
                return s["v"][j]
        return s["v"][-1]
    u = sorted(set(a["id"]) | set(b["id"]))
    kl = 0.0
    for t in u:
        p = math.exp(logit(a, t) - a["lse"])
        q = math.exp(logit(b, t) - b["lse"])
        if p > 0 and q > 0:
            kl += p * math.log(p / q)
    return max(kl, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--config", default="c0_default")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--max-steps", type=int, default=8)
    args = ap.parse_args()
    rundir = args.rundir
    refdir = os.path.join(rundir, "ref")
    cfgdir = os.path.join(rundir, "cfg-" + args.config)
    prompts = []
    with open(os.path.join(rundir, "manifest.txt")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line.split()[0])
    if args.prompts:
        prompts = [p for p in prompts if p in args.prompts.split(",")]
    for p in prompts:
        rp = os.path.join(refdir, p + ".lgr")
        lp = os.path.join(cfgdir, p + ".drv.lgr")
        if not (os.path.exists(rp) and os.path.exists(lp)):
            print("%s: missing dump" % p)
            continue
        ref = load_lgr(rp)
        oth = load_lgr(lp)
        assert ref["prompt"] == oth["prompt"], "prompt mismatch"
        n = min(len(ref["steps"]), len(oth["steps"]), args.max_steps)
        print("== %s (prompt %d tokens, %d steps; showing %d)" % (p, len(ref["prompt"]), len(ref["steps"]), n))
        print("  step | ref top1 (logit,lse) | eng top1 (logit,lse) | agree | KL     | dlse(eng-ref) | dtop1logit")
        for i in range(n):
            a, b = ref["steps"][i], oth["steps"][i]
            ag = "Y" if a["id"][0] == b["id"][0] else "N"
            # engine logit for ref's top-1 token, for scale comparison
            def lg(s, t):
                for j in range(len(s["id"])):
                    if s["id"][j] == t:
                        return s["v"][j]
                return None
            blg = lg(b, a["id"][0])
            print("  %4d | %5d (%8.3f,%9.3f) | %5d (%8.3f,%9.3f) | %s | %6.3f | %8.3f | %s" % (
                i, a["id"][0], a["v"][0], a["lse"], b["id"][0], b["v"][0], b["lse"], ag,
                kl_union(a, b), b["lse"] - a["lse"],
                ("%8.3f" % (blg - a["v"][0])) if blg is not None else "   oov"))
        # top-5 id lists side by side for step 0 and last shown step
        for i in (0, n - 1):
            if i < 0 or i >= n:
                continue
            a, b = ref["steps"][i], oth["steps"][i]
            print("  step %d top-8: ref %s" % (i, " ".join("%d:%.2f" % (t, v) for t, v in zip(a["id"][:8], a["v"][:8]))))
            print("           eng %s" % (" ".join("%d:%.2f" % (t, v) for t, v in zip(b["id"][:8], b["v"][:8]))))


if __name__ == "__main__":
    main()