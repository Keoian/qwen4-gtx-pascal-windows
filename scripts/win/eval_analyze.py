#!/usr/bin/env python3
# eval_analyze.py - WP21: the eval gate's measures and verdict. Reads the cached llama.cpp CPU
# reference (scripts/win/eval_ref) and one engine run's driver dumps (<name>.drv.lgr /
# <name>.drv.greedy), and writes:
#   - analysis.md      per-prompt + aggregate tables: teacher-forced top-1 agreement, first
#                      disagreement step, KL mean/med/p99/max (the fnx_run.cpp lgr_compare formula,
#                      reproduced exactly), max logit err, top-10 overlap; greedy length / first
#                      divergence / agreeing tokens vs the reference's greedy
#   - side-by-side.txt the human-readable text: prompt, reference continuation, engine continuation,
#                      around the first divergence (the decode is the repo's own tokenizer, eval_tok)
#   - verdict.txt      one machine-readable line; exit 0 only when every prompt ran AND the
#                      aggregate teacher-forced top-1 is >= --min-top1 (default 90.0)
#
# Usage: python eval_analyze.py --ref REFDIR --eng ENGDIR --text-prompts DIR --text-eng DIR
#            [--out OUTDIR] [--min-top1 90.0] [--tag NAME] [--manifest REFDIR/manifest.txt]
# The gate (scripts/win/eval_gate.ps1) calls this; run it by hand to re-judge an existing run.
import argparse
import csv
import math
import os
import struct
import sys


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
        ids, vals = [], []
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
        return [int(x) for x in f.read().replace(",", "\n").split()]


def read_text(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def compare(ref, oth):
    """fnx_run.cpp's lgr_compare measures (wp18_analyze.py's compare, verbatim formula) + the
    first teacher-forced disagreement step."""
    assert ref["prompt"] == oth["prompt"], "different prompts"
    n = min(len(ref["steps"]), len(oth["steps"]))
    if n == 0:
        raise SystemExit("no steps to compare")
    agree = run = 0
    open_run = True
    first_dis = None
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
            if first_dis is None:
                first_dis = (i, a["id"][0], b["id"][0])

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
        "agree": agree, "n": n, "run": run, "first_dis": first_dis,
        "top1_pct": 100.0 * agree / n,
        "kl_mean": sum(kls) / n, "kl_med": sk[n // 2], "kl_p99": sk[min(n - 1, int(0.99 * n))], "kl_max": sk[-1],
        "maxerr": maxerr, "top10": ov / n,
    }


def first_diff_char(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else None


def esc(s, lim=360):
    if s is None:
        return "(missing)"
    return s[:lim].replace("\n", "\\n").replace("\r", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="the eval_ref cache directory")
    ap.add_argument("--eng", required=True, help="the engine run's driver output dir (*.drv.lgr, *.drv.greedy)")
    ap.add_argument("--text-prompts", required=True, help="decoded prompt texts (<name>.text)")
    ap.add_argument("--text-eng", required=True, help="decoded engine greedy texts (<name>.text)")
    ap.add_argument("--out", default=None, help="output directory (default: alongside --eng)")
    ap.add_argument("--min-top1", type=float, default=90.0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--ctx", type=int, default=240, help="characters of context around a divergence")
    args = ap.parse_args()

    out = args.out or args.eng
    os.makedirs(out, exist_ok=True)
    manifest = args.manifest or os.path.join(args.ref, "prompt_manifest.txt")
    prompts = []
    with open(manifest) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line.split()[0])
    if not prompts:
        raise SystemExit("manifest %s holds no prompts" % manifest)

    md = []
    sbs = []

    def emit_md(s=""):
        md.append(s)

    def emit_sbs(s=""):
        sbs.append(s)

    emit_md("# Eval gate %s - engine vs the cached llama.cpp CPU fp32 reference" % args.tag)
    emit_md()
    emit_md("Reference: `scripts/win/eval_ref` (llama.cpp 3cf0325, CPU fp32, qwen35 vocab override). "
            "Engine: this run's `*.drv.lgr` / `*.drv.greedy` (split_fnx_run objects, WP18-proven).")
    emit_md()
    emit_md("Teacher-forced along the reference's own greedy continuation; threshold: aggregate top-1 >= %.1f%%." % args.min_top1)
    emit_md()
    emit_md("| prompt | steps | top-1 vs ref | first disagree step | KL mean | KL p99 | KL max | max logit err | top-10 | greedy len | greedy first div | greedy agree |")
    emit_md("|---|---|---|---|---|---|---|---|---|---|---|---|")

    emit_sbs("# Eval gate %s - side by side (reference = llama.cpp CPU fp32, engine = this run)" % args.tag)
    emit_sbs()

    rows = []
    tot_agree = tot_n = 0
    kl_means = []
    maxerr_all = 0.0
    top10s = []
    missing = []
    for p in prompts:
        rp = os.path.join(args.ref, "ref", p + ".lgr")
        lp = os.path.join(args.eng, p + ".drv.lgr")
        gp = os.path.join(args.eng, p + ".drv.greedy")
        rgp = os.path.join(args.ref, "ref", p + ".greedy")
        if not (os.path.exists(rp) and os.path.exists(lp) and os.path.exists(gp)):
            missing.append(p)
            emit_md("| %s | - | MISSING (%s) | - | - | - | - | - | - | - | - | - |" % (p, "no .drv.lgr" if not os.path.exists(lp) else "no .drv.greedy"))
            continue
        ref = load_lgr(rp)
        c = compare(ref, load_lgr(lp))
        tot_agree += c["agree"]
        tot_n += c["n"]
        kl_means.append(c["kl_mean"])
        maxerr_all = max(maxerr_all, c["maxerr"])
        top10s.append(c["top10"])
        fd = c["first_dis"]
        fd_s = "-" if fd is None else "step %d (ref %d vs eng %d)" % fd

        # the greedy runs
        g = load_ids(gp)
        r = load_ids(rgp) if os.path.exists(rgp) else []
        m = min(len(g), len(r))
        gdiv = next((i for i in range(m) if g[i] != r[i]), None)
        gagree = sum(1 for i in range(m) if g[i] == r[i])
        gdiv_s = "none in %d" % m if gdiv is None else "%d (eng %d vs ref %d)" % (gdiv, g[gdiv], r[gdiv])

        rows.append({
            "prompt": p, "steps": c["n"], "top1_pct": round(c["top1_pct"], 2),
            "first_disagree": "" if fd is None else fd[0], "kl_mean": c["kl_mean"],
            "greedy_len": len(g), "greedy_first_div": "" if gdiv is None else gdiv,
        })

        emit_md("| %s | %d | %.2f%% (%d/%d) | %s | %.2e | %.2e | %.2e | %.3f | %.2f | %d | %s | %d |" % (
            p, c["n"], c["top1_pct"], c["agree"], c["n"], fd_s, c["kl_mean"], c["kl_p99"], c["kl_max"],
            c["maxerr"], c["top10"], len(g), gdiv_s, gagree))

        # the human-readable side-by-side
        pt = read_text(os.path.join(args.text_prompts, p + ".text"))
        rt = read_text(os.path.join(args.ref, "ref", p + ".text"))
        et = read_text(os.path.join(args.text_eng, p + ".text"))
        emit_sbs("## %s" % p)
        emit_sbs("PROMPT: %s" % esc(pt))
        emit_sbs("REF:    %s" % esc(rt))
        emit_sbs("ENG:    %s" % esc(et))
        emit_sbs("teacher-forced first disagreement: %s" % ("none - the engine matches the reference's top-1 at every step" if fd is None else "step %d (ref top-1 %d, engine top-1 %d)" % fd))
        if gdiv is None:
            emit_sbs("greedy: identical to the reference for %d tokens" % m)
        else:
            d = first_diff_char(rt or "", et or "")
            emit_sbs("greedy first divergence: token %d (engine %d, ref %d)" % (gdiv, g[gdiv], r[gdiv]))
            if d is not None:
                lo = max(0, d - args.ctx // 2)
                emit_sbs("  REF @%d: ...%s" % (lo, esc((rt or "")[lo:d + args.ctx])))
                emit_sbs("  ENG @%d: ...%s" % (lo, esc((et or "")[lo:d + args.ctx])))
        emit_sbs()

    agg = 100.0 * tot_agree / max(1, tot_n)
    emit_md()
    emit_md("## Aggregate over %d/%d prompts: top-1 %.2f%% (%d/%d steps), KL mean of means %.3e, max logit err %.3f, top-10 mean %.2f" % (
        len(prompts) - len(missing), len(prompts), agg, tot_agree, tot_n,
        sum(kl_means) / max(1, len(kl_means)), maxerr_all, sum(top10s) / max(1, len(top10s))))
    emit_md()
    verdict = "PASS" if (agg >= args.min_top1 and not missing) else "FAIL"
    why = []
    if missing:
        why.append("missing engine output for: " + ",".join(missing))
    if agg < args.min_top1:
        why.append("aggregate top-1 %.2f%% < %.1f%%" % (agg, args.min_top1))
    emit_md("**Verdict: %s**%s" % (verdict, (" - " + "; ".join(why)) if why else ""))
    emit_md()

    with open(os.path.join(out, "analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "side-by-side.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sbs) + "\n")
    with open(os.path.join(out, "results.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "steps", "top1_pct", "first_disagree", "kl_mean", "greedy_len", "greedy_first_div"])
        w.writeheader()
        w.writerows(rows)
    vline = ("verdict=%s tag=%s prompts=%d/%d steps=%d top1=%.2f%% min=%.1f%% kl_mean_of_means=%.3e" % (
        verdict, args.tag, len(prompts) - len(missing), len(prompts), tot_n, agg, args.min_top1,
        sum(kl_means) / max(1, len(kl_means))))
    if why:
        vline += " why=" + "; ".join(why).replace(" ", "_")
    with open(os.path.join(out, "verdict.txt"), "w", encoding="utf-8") as f:
        f.write(vline + "\n")
    print(vline)
    print("wrote", os.path.join(out, "analysis.md"))
    print("wrote", os.path.join(out, "side-by-side.txt"))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())