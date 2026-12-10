#!/usr/bin/env python3
# wp18_sbs.py - WP18: the greedy continuations side by side where they diverge. For every prompt
# and config, prints the reference's and the config's detokenized greedy continuations around the
# first token difference (the rendered .text files come from wp18_render.ps1 -> wp18_refllama
# detok). Usage: python wp18_sbs.py RUNDIR [--prompts a,b,c] [--configs c0_default,...]
import argparse
import os

def read(p):
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--configs", default="c0_default,c1_pff32,c3_rowsf32_g4,c4_all")
    ap.add_argument("--ctx", type=int, default=240, help="characters of context around the divergence")
    args = ap.parse_args()
    run = args.rundir
    prompts = [p for p in args.prompts.split(",") if p]
    if not prompts:
        prompts = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(run, "ref")) if f.endswith(".text"))
    configs = [c for c in args.configs.split(",") if c]
    render = os.path.join(os.environ.get("TEMP", "."), "opencode", "wp18", "render")

    out = []
    def emit(s=""):
        out.append(s)
        print(s)

    emit("# Greedy continuations side by side (reference = llama.cpp CPU fp32)")
    emit()
    for p in prompts:
        rt = read(os.path.join(run, "ref", p + ".text"))
        if rt is None:
            continue
        emit("## %s" % p)
        emit("REF: %s" % rt.replace("\n", "\\n")[:400])
        for c in configs:
            ct = read(os.path.join(render, "%s__%s.text" % (c, p)))
            if ct is None:
                continue
            # first differing character position (the texts are detokenizations; a token change
            # shows up as a character difference at or after the first divergent token)
            n = min(len(rt), len(ct))
            d = next((i for i in range(n) if rt[i] != ct[i]), None)
            if d is None and len(rt) == len(ct):
                emit("  %-16s IDENTICAL to the reference (%d chars)" % (c, len(ct)))
                continue
            if d is None:
                d = n
            lo = max(0, d - args.ctx // 2)
            emit("  %-16s diverges at char %d:" % (c, d))
            emit("    REF: ...%s" % rt[lo:d + args.ctx].replace("\n", "\\n"))
            emit("    CFG: ...%s" % ct[lo:d + args.ctx].replace("\n", "\\n"))
        emit()

    dst = os.path.join(run, "side-by-side.md")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", dst)

if __name__ == "__main__":
    main()