#!/usr/bin/env python3
# wp18_analyze.py - WP18: the quality gate's measures. Reads the reference .lgr dumps (llama.cpp
# CPU fp32) and each engine config's driver dumps, and writes the per-config tables:
#   - teacher-forced vs the reference, per prompt: top-1 agreement, first-agreeing run,
#     KL mean/median/p99/max over the union of both top-64s (a token outside a side's top-K gets
#     its K-th logit - fnx_run.cpp's lgr_compare formula, reproduced exactly), top-10 overlap,
#     max logit error over the union support
#   - greedy runs: length, first divergence vs the reference's greedy, agreeing-token count
# Usage: python wp18_analyze.py RUNDIR [--configs c0_default,c1_pff32,...]
#   RUNDIR holds ref/ (the reference) and one subdir per config (<name>.drv.lgr / .drv.greedy),
#   plus manifest.txt and cont/ (the continuations), all as the sweep wrote them.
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
            t, v = struct.unpack_from("<if", b, o)   # the pairs are interleaved (id, logit)
            o += 8
            ids.append(t)
            vals.append(v)
        steps.append({"tok": tok, "lse": lse, "id": ids, "v": vals})
    if o != len(b):
        print("note: %s has %d trailing bytes" % (path, len(b) - o), file=sys.stderr)
    return {"k": k, "prompt": prompt, "steps": steps}


def load_ids(path):
    with open(path) as f:
        return [int(x) for x in f.read().split()]


def compare(ref, oth):
    """fnx_run.cpp's lgr_compare measures, plus the max logit error the task asks for."""
    assert ref["prompt"] == oth["prompt"], "different prompts"
    n = min(len(ref["steps"]), len(oth["steps"]))
    agree = run = 0
    open_run = True
    kls = []
    maxerr = 0.0
    ov = 0
    for i in range(n):
        a, b = ref["steps"][i], oth["steps"][i]
        if a["tok"] != b["tok"]:
            raise SystemExit("step %d: different continuation tokens" % i)
        if a["id"][0] == b["id"][0]:
            agree += 1
            run += open_run
        else:
            open_run = False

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
        kls.append(max(kl, 0.0))
        for t in u:
            e = abs(logit(a, t) - logit(b, t))
            if e > maxerr:
                maxerr = e
        o10 = 0
        for x in range(10):
            for y in range(10):
                o10 += a["id"][x] == b["id"][y]
        ov += o10
    sk = sorted(kls)
    return {
        "agree": agree, "n": n, "run": run,
        "top1_pct": 100.0 * agree / n,
        "kl_mean": sum(kls) / n, "kl_med": sk[n // 2], "kl_p99": sk[min(n - 1, int(0.99 * n))], "kl_max": sk[-1],
        "maxerr": maxerr, "top10": ov / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--configs", default="")
    ap.add_argument("--focus", default="warmup_degen", help="prompt for the per-position flip detail")
    args = ap.parse_args()
    rundir = args.rundir
    refdir = os.path.join(rundir, "ref")
    prompts = []
    with open(os.path.join(rundir, "manifest.txt")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line.split()[0])
    configs = [c for c in args.configs.split(",") if c]
    if not configs:
        configs = sorted(d for d in os.listdir(rundir) if d.startswith("cfg-"))
        configs = [c[4:] for c in configs]

    # the reference's greedy per prompt
    ref_greedy = {}
    for p in prompts:
        gp = os.path.join(refdir, p + ".greedy")
        if os.path.exists(gp):
            ref_greedy[p] = load_ids(gp)

    out_lines = []

    def emit(s=""):
        out_lines.append(s)
        print(s)

    emit("# WP18 quality gate - engine configs vs the llama.cpp CPU fp32 reference")
    emit()
    emit("Reference greedy lengths: " + ", ".join("%s=%d" % (p, len(ref_greedy.get(p, []))) for p in prompts))
    emit()

    for cfg in configs:
        cfgdir = os.path.join(rundir, "cfg-" + cfg)
        if not os.path.isdir(cfgdir):
            emit("## config %s: NO DIRECTORY - skipped" % cfg)
            emit()
            continue
        emit("## config %s" % cfg)
        emit()
        emit("| prompt | steps | top-1 vs ref | first run | KL mean | KL p99 | KL max | max logit err | top-10 | greedy len | greedy first div | greedy agree |")
        emit("|---|---|---|---|---|---|---|---|---|---|---|---|")
        tot = {"agree": 0, "n": 0, "kl": [], "top10": [], "maxerr": 0.0}
        flips = []
        for p in prompts:
            lp = os.path.join(cfgdir, p + ".drv.lgr")
            rp = os.path.join(refdir, p + ".lgr")
            if not (os.path.exists(lp) and os.path.exists(rp)):
                continue
            c = compare(load_lgr(rp), load_lgr(lp))
            tot["agree"] += c["agree"]
            tot["n"] += c["n"]
            tot["kl"].append(c["kl_mean"])
            tot["top10"].append(c["top10"])
            tot["maxerr"] = max(tot["maxerr"], c["maxerr"])
            gp = os.path.join(cfgdir, p + ".drv.greedy")
            glen = gdiv = gagree = "-"
            if os.path.exists(gp) and p in ref_greedy:
                g = load_ids(gp)
                r = ref_greedy[p]
                glen = len(g)
                m = min(len(g), len(r))
                d = next((i for i in range(m) if g[i] != r[i]), None)
                gdiv = "-" if d is None else "%d (%s vs %s)" % (d, g[d], r[d])
                gagree = sum(1 for i in range(m) if g[i] == r[i])
                if d is not None:
                    flips.append((p, d, g[d], r[d]))
            emit("| %s | %d | %.2f%% (%d/%d) | %d | %.2e | %.2e | %.2e | %.3f | %.2f | %s | %s | %s |" % (
                p, c["n"], c["top1_pct"], c["agree"], c["n"], c["run"], c["kl_mean"], c["kl_p99"], c["kl_max"],
                c["maxerr"], c["top10"], glen, gdiv, gagree))
        emit()
        emit("Aggregate over %d prompts: top-1 %.2f%% (%d/%d), KL mean of means %.2e, max logit err %.3f, top-10 mean %.2f" % (
            len(tot["kl"]), 100.0 * tot["agree"] / max(1, tot["n"]), tot["agree"], tot["n"],
            sum(tot["kl"]) / max(1, len(tot["kl"])), tot["maxerr"], sum(tot["top10"]) / max(1, len(tot["top10"]))))
        emit()
        if flips:
            emit("Greedy first divergences vs the reference (prompt, position, config token, reference token):")
            for f in flips:
                emit("  %s @ %d: %d vs %d" % f)
            emit()
        else:
            emit("Greedy: no divergence from the reference on any prompt.")
            emit()

    # ---- the deltas vs the default config: what do the FP32 flags change at logit level?
    # (engine-config vs engine-config, teacher-forced on the same continuation - the parity
    # question WP13/16/17 asked about bench tokens, now on real prompts and at logit level)
    base = 'c0_default' if 'c0_default' in configs else configs[0]
    emit("## Deltas vs %s (teacher-forced, same continuation)" % base)
    emit()
    emit("| prompt | " + " | ".join("%s top-1 / KL mean / greedy first-div" % c for c in configs if c != base) + " |")
    emit("|---|" + "---|" * (len(configs) - 1))
    base_greedy = {}
    for p in prompts:
        bp = os.path.join(rundir, "cfg-" + base, p + ".drv.greedy")
        if os.path.exists(bp):
            base_greedy[p] = load_ids(bp)
    for p in prompts:
        blp = os.path.join(rundir, "cfg-" + base, p + ".drv.lgr")
        if not os.path.exists(blp):
            continue
        base_lgr = load_lgr(blp)
        cells = []
        for c in configs:
            if c == base:
                continue
            lp = os.path.join(rundir, "cfg-" + c, p + ".drv.lgr")
            if not os.path.exists(lp):
                cells.append("-")
                continue
            cc = compare(base_lgr, load_lgr(lp))
            gdiv = "-"
            gp = os.path.join(rundir, "cfg-" + c, p + ".drv.greedy")
            if os.path.exists(gp) and p in base_greedy:
                g, b = load_ids(gp), base_greedy[p]
                m = min(len(g), len(b))
                d = next((i for i in range(m) if g[i] != b[i]), None)
                gdiv = "-" if d is None else str(d)
            cells.append("%.1f%% / %.1e / %s" % (cc["top1_pct"], cc["kl_mean"], gdiv))
        emit("| %s | %s |" % (p, " | ".join(cells)))
    emit()

    # ---- the flip detail: where the teacher-forced top-1 disagrees, how close was the race?
    # A flip at a near-tie (small top1-top2 gap) is fp16/fp32 noise deciding a coin toss; a flip
    # at a wide gap would be a real divergence. Per prompt: the reference's gap at every position,
    # and per config whether it agrees there and its own gap.
    emit("## Flip detail - reference top1-top2 gap vs per-config agreement (teacher-forced steps)")
    emit()
    focus = args.focus
    gap_stats = {"agree": [], "disagree": []}
    per_pos = {}
    for cfg in configs:
        cfgdir = os.path.join(rundir, "cfg-" + cfg)
        rp = os.path.join(refdir, focus + ".lgr")
        lp = os.path.join(cfgdir, focus + ".drv.lgr")
        if not (os.path.exists(rp) and os.path.exists(lp)):
            continue
        ref = load_lgr(rp)
        oth = load_lgr(lp)
        n = min(len(ref["steps"]), len(oth["steps"]))
        for i in range(n):
            a, b = ref["steps"][i], oth["steps"][i]
            gap_ref = a["v"][0] - a["v"][1]
            gap_cfg = b["v"][0] - b["v"][1]
            agree = a["id"][0] == b["id"][0]
            per_pos.setdefault(i, {"ref_tok": a["id"][0], "gap_ref": gap_ref})[cfg] = (agree, gap_cfg, b["id"][0])
            gap_stats["agree" if agree else "disagree"].append(gap_ref)
    if per_pos:
        emit("Prompt %s: reference gap statistics at disagreement vs agreement positions:" % focus)
        for k in ("agree", "disagree"):
            v = gap_stats[k]
            if v:
                emit("  %-9s n=%3d  mean gap %.3f  median %.3f  min %.3f" % (k, len(v), sum(v) / len(v), sorted(v)[len(v) // 2], min(v)))
        emit()
        emit("| step | ref top-1 | ref gap | " + " | ".join("%s agree / gap / top-1" % c for c in configs) + " |")
        emit("|---|---|---|" + "---|" * len(configs))
        for i in sorted(per_pos):
            row = per_pos[i]
            cells = []
            for c in configs:
                if c in row:
                    ag, gp, tk = row[c]
                    cells.append("%s / %.3f / %d" % ("Y" if ag else "N", gp, tk))
                else:
                    cells.append("-")
            emit("| %d | %d | %.3f | %s |" % (i, row["ref_tok"], row["gap_ref"], " | ".join(cells)))
        emit()
    else:
        emit("No config/reference .lgr pair found for the focus prompt - flip detail skipped.")
        emit()

    dst = os.path.join(rundir, "analysis.md")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")
    print("wrote", dst)


if __name__ == "__main__":
    main()