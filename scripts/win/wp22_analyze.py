#!/usr/bin/env python
r"""wp22_analyze.py - WP22: assemble the re-gate tables from logs/wp22-run.

Parses, per config (default, rows_f32, f32_g4, f32_g8, pf, full, full_ot1, full_skip8):
  - gate-<cfg>/verdict.txt   + results.csv   (teacher-forced top-1 / KL vs the fp32 reference)
  - benchtext-<cfg>-r{1,2}/STATUS           (real-text read/write tok/s + draft acceptance)
  - bench-<cfg>-r{1,2}.log                  (synthetic continuity: default + full only)
and prints the ranked table + per-knob quality verdicts as markdown. Also records every
run's binary sha256(16) found in the STATUS files (the WP must show one constant binary).

Usage: python scripts\win\wp22_analyze.py [--run DIR] [--out FILE]
"""
import argparse
import csv
import os
import re
import sys

CONFIGS = ["default", "rows_f32", "f32_g4", "f32_g8", "pf", "full", "full_ot1", "full_skip8"]
ENVSETS = {
    "default": "(none)",
    "rows_f32": "FNX_ROWS_F32=1",
    "f32_g4": "FNX_ROWS_F32=1;FNX_ROWS_GU_G=4",
    "f32_g8": "FNX_ROWS_F32=1;FNX_ROWS_GU_G=8",
    "pf": "FNX_PF_F32=1;FNX_PF_JOBV=4",
    "full": "FNX_ROWS_F32=1;FNX_ROWS_GU_G=4;FNX_PF_F32=1;FNX_PF_JOBV=4",
    "full_ot1": "full + FNX_OVER_T1=1",
    "full_skip8": "full + FNX_DRAFT_SKIP=8",
}
HASH16 = re.compile(r"sha256\(16\)=([0-9A-Fa-f]{16})")


def read(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def parse_verdict(run, cfg):
    txt = read(os.path.join(run, f"gate-{cfg}", "verdict.txt"))
    if txt is None:
        return None
    v = {"raw": txt.strip()}
    m = re.search(r"verdict=(\w+)", txt)
    v["verdict"] = m.group(1) if m else "?"
    m = re.search(r"top1=([\d.]+)%", txt)
    v["top1"] = float(m.group(1)) if m else None
    m = re.search(r"kl_mean_of_means=([\d.eE+-]+)", txt)
    v["kl"] = float(m.group(1)) if m else None
    m = re.search(r"steps=(\d+)", txt)
    v["steps"] = int(m.group(1)) if m else None
    return v


def parse_results_csv(run, cfg):
    path = os.path.join(run, f"gate-{cfg}", "results.csv")
    txt = read(path)
    if txt is None:
        return None
    rows = list(csv.DictReader(txt.splitlines()))
    out = {"n": len(rows), "exact": 0, "first_divs": [], "min_top1": None, "min_prompt": None}
    for r in rows:
        fd_s = (r.get("greedy_first_div") or "").strip()
        gl = int(r["greedy_len"])
        if fd_s == "":
            out["exact"] += 1          # no divergence in the whole run
        else:
            out["first_divs"].append(int(fd_s))
        t = float(r["top1_pct"])
        if out["min_top1"] is None or t < out["min_top1"]:
            out["min_top1"], out["min_prompt"] = t, r["prompt"]
    return out


DONE = re.compile(
    r"DONE gen=(\d+) prompt=(\d+) tok in ([\d,]+) ms = ([\d.]+) tok/s reading"
    r" \| \d+ tok in ([\d,]+) ms = ([\d.]+) tok/s writing"
    r" \| finish=(\w+)"
    r" \| drafts (\d+)/(\d+) = ([\d.]+)% accepted"
)
# bench.ps1's stdout section carries the RAW protocol line:
# DONE <gen> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_acc> <drafts_off> <reused>
RAWDONE = re.compile(r"^DONE (\d+) (\d+) ([\d.]+) ([\d.]+) (\w+) (\d+) (\d+) (\d+)\s*$", re.M)


def parse_benchtext(run, cfg, rep):
    txt = read(os.path.join(run, f"benchtext-{cfg}-r{rep}", "STATUS"))
    if txt is None:
        return None
    out = {"hashes": HASH16.findall(txt)}
    dones = DONE.findall(txt)
    # the real request is the second DONE (first = warm-up)
    if len(dones) >= 2:
        g = dones[-1]
        out.update(
            gen=int(g[0]), ptok=int(g[1]), read=float(g[3]), write=float(g[5]),
            finish=g[6], dacc=int(g[7]), doff=int(g[8]), acc=float(g[9]),
        )
    else:
        out["note"] = f"{len(dones)} DONE lines"
    return out


def parse_bench_log(run, cfg, rep):
    txt = read(os.path.join(run, f"bench-{cfg}-r{rep}.log"))
    if txt is None:
        return None
    out = {}
    # bench.ps1 prints the warm-up request first, the real 512-id bench second -> take the LAST
    ms = re.findall(r"prompt: (\d+) tokens in ([\d,]+) ms = ([\d.]+) tok/s reading", txt)
    if ms:
        out["read"] = float(ms[-1][2])
        out["ptok"] = int(ms[-1][0])
    ms = re.findall(r"writing: (\d+) tokens in ([\d,]+) ms = ([\d.]+) tok/s", txt)
    if ms:
        out["write"] = float(ms[-1][2])
        out["gen"] = int(ms[-1][0])
    ms = RAWDONE.findall(txt)
    if ms:
        g = ms[-1]  # the real bench request (the warm-up's DONE comes first)
        out.update(dacc=int(g[5]), doff=int(g[6]),
                   acc=(100.0 * int(g[5]) / int(g[6])) if int(g[6]) else 0.0)
    return out or None


def fmt(v, nd=1, dash="--"):
    return dash if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=r"C:\git\ai\orchestration\logs\wp22-run")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = args.run
    lines = []

    def emit(s=""):
        lines.append(s)

    gates = {c: parse_verdict(run, c) for c in CONFIGS}
    csvs = {c: parse_results_csv(run, c) for c in CONFIGS}
    bts = {(c, r): parse_benchtext(run, c, r) for c in CONFIGS for r in (1, 2)}
    bs = {(c, r): parse_bench_log(run, c, r) for c in ("default", "full") for r in (1, 2)}

    base_top1 = gates["default"]["top1"] if gates.get("default") else None
    base_kl = gates["default"]["kl"] if gates.get("default") else None
    bt_write = {}
    for c in CONFIGS:
        vals = [bts[(c, r)]["write"] for r in (1, 2) if bts[(c, r)] and "write" in bts[(c, r)]]
        if vals:
            bt_write[c] = sum(vals) / len(vals)
    base_write = bt_write.get("default")

    emit("# WP22 re-gate table (fixed binary, WP21 tools)")
    emit()
    emit("## Quality gate (eval_gate.ps1: teacher-forced vs the llama.cpp CPU fp32 reference, 21 prompts)")
    emit()
    emit("| config | env | verdict | top-1 % | dTop1 vs default | KL mean | prompts exact (greedy) | mean first-div (diverged) | min prompt top-1 |")
    emit("|---|---|---|---|---|---|---|---|---|")
    for c in CONFIGS:
        g, cs = gates.get(c), csvs.get(c)
        if not g:
            emit(f"| {c} | `{ENVSETS[c]}` | MISSING | -- | -- | -- | -- | -- | -- |")
            continue
        d1 = f"{g['top1'] - base_top1:+.2f}" if (base_top1 is not None and g["top1"] is not None) else "--"
        exact = f"{cs['exact']}/{cs['n']}" if cs else "--"
        mfd = f"{sum(cs['first_divs']) / len(cs['first_divs']):.1f}" if (cs and cs["first_divs"]) else ("all exact" if cs else "--")
        mn = f"{cs['min_top1']:.2f}% ({cs['min_prompt']})" if cs else "--"
        emit(f"| {c} | `{ENVSETS[c]}` | {g['verdict']} | {fmt(g['top1'], 2)} | {d1} | {fmt(g['kl'], 3)} | {exact} | {mfd} | {mn} |")
    emit()
    emit("## Real-text bench (bench_text.ps1, long_med 390-tok prompt + 128 gen, x2 runs)")
    emit()
    emit("| config | read r1/r2 | write r1/r2 | mean write | dWrite vs default | drafts r1 | drafts r2 | finish r1/r2 |")
    emit("|---|---|---|---|---|---|---|---|")
    for c in CONFIGS:
        cells = [bts[(c, r)] for r in (1, 2)]
        if all(b is None for b in cells):
            emit(f"| {c} | MISSING | MISSING | -- | -- | -- | -- | -- |")
            continue

        def da(b):
            return f"{b['dacc']}/{b['doff']} ({fmt(b['acc'])}%)" if b and "acc" in b else "--"

        rd = "/".join(fmt(b["read"]) if b and "read" in b else "--" for b in cells)
        wr = "/".join(fmt(b["write"]) if b and "write" in b else "--" for b in cells)
        mw = fmt(bt_write.get(c))
        dw = f"{bt_write[c] - base_write:+.1f}" if (c in bt_write and base_write) else "--"
        fin = "/".join(b["finish"] if b and "finish" in b else "--" for b in cells)
        emit(f"| {c} | {rd} | {wr} | {mw} | {dw} | {da(cells[0])} | {da(cells[1])} | {fin} |")
    emit()
    emit("## Continuity (bench.ps1, synthetic 512-id path; vs WP4 34.4/11.9, WP16b ~270/24-26, WP19 25.5, WP20 260.1/44.3)")
    emit()
    emit("| config | read r1/r2 | write r1/r2 | drafts r1/r2 |")
    emit("|---|---|---|---|")
    for c in ("default", "full"):
        rd = "/".join(fmt(bs[(c, r)]["read"]) if bs[(c, r)] and "read" in bs[(c, r)] else "--" for r in (1, 2))
        wr = "/".join(fmt(bs[(c, r)]["write"]) if bs[(c, r)] and "write" in bs[(c, r)] else "--" for r in (1, 2))
        da = "/".join(
            f"{bs[(c, r)]['dacc']}/{bs[(c, r)]['doff']} ({fmt(bs[(c, r)]['acc'])}%)"
            if bs[(c, r)] and "acc" in bs[(c, r)] else "--" for r in (1, 2)
        )
        emit(f"| {c} | {rd} | {wr} | {da} |")
    emit()
    emit("## Ranking (by mean real-text write tok/s)")
    emit()
    ranked = sorted(bt_write.items(), key=lambda kv: -kv[1])
    for i, (c, w) in enumerate(ranked, 1):
        g = gates.get(c)
        q = f"{g['verdict']} top1={fmt(g['top1'], 2)}%" if g else "gate missing"
        emit(f"{i}. **{c}** — write {w:.1f} tok/s ({ENVSETS[c]}) — {q}")
    emit()
    emit("## Binary identity (sha256(16) recorded in every STATUS; gates contribute their serve-binary line)")
    hashes = {}
    for c in CONFIGS:
        gv = read(os.path.join(run, f"gate-{c}", "STATUS"))
        if gv:
            m = re.search(r"serve binary.*?sha256\(16\)=([0-9A-Fa-f]{16})", gv)
            if m:
                hashes.setdefault(m.group(1), []).append(f"gate-{c}")
        for r in (1, 2):
            bt = read(os.path.join(run, f"benchtext-{c}-r{r}", "STATUS"))
            if bt:
                m = re.search(r"sha256\(16\)=([0-9A-Fa-f]{16})", bt)
                if m:
                    hashes.setdefault(m.group(1), []).append(f"benchtext-{c}-r{r}")
    for h, where in sorted(hashes.items(), key=lambda kv: -len(kv[1])):
        emit(f"- `{h}` x{len(where)}" + (f" (e.g. {', '.join(where[:4])})" if where else ""))
    out = "\n".join(lines)
    print(out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out + "\n")
        print(f"\n[wrote {args.out}]", file=sys.stderr)


if __name__ == "__main__":
    main()