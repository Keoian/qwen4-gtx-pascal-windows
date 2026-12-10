#!/usr/bin/env python3
# wp20_cmp.py - WP20: the collapse comparison tools.
#
#   python wp20_cmp.py lgr   REF.lgr ENG.lgr [--steps N]     per-step top-1/KL/LSE (wp18's formulae)
#   python wp20_cmp.py dumps REF.refdump ENG.dumpbin          per (window, stage, layer) tensor compare
#
# Unified dumpbin format (wp20_dump_drv's engine side and wp20_refdump's reference side), little
# endian, tagged records:
#   tag=1: i32 tag, i32 window, i32 token, i32 pos_before, i32 pos_after, i32 first_gen
#   tag=2: i32 tag, i32 window, i32 layer, i32 T, i32 n, i32 n_dims, i32 ne0..ne3,
#          u32 name_len, char name[], f32 data[T*n]
# The engine's tensors are T rows x n floats, row-major. The reference's token dim is last, so each
# token is one contiguous block of n = total/T floats. Window 0 of the engine (T=1, the prompt's last
# token) compares against the LAST row of the reference's window 0 (the whole-prompt batch); windows
# >=1 are 1 row each on both sides.
#
# Engine stage -> reference name (qwen4exp.cpp's cb() names; logs/wp20-rootcause.md's table):
#   R0            -> model.input_embed (also hc_init)
#   hc_mixed (l)  -> hc_mixed-l          (1st occurrence: the attn-side mix)
#   ffn_mixed (l) -> hc_mixed-l#2        (2nd occurrence: the ffn-side mix)
#   mixer_out (l) -> linear_attn_out-l (GDN layers) / attn_output-l (attn layers, (l+1)%4==0)
#   ffn_out (l)   -> ffn_out-l
#   R_pending (l) -> l_last-l
#   inj_ffn (l)   -> hc_inject-l#2       (the ffn-side inject; the attn side is hc_inject-l)
#   result_norm   -> result_norm
# Usage: the compare prints per pair: cosine, max|d|, RMS(d), RMS(ref), rel = RMS(d)/RMS(ref), and
# flags the first pair beyond --tol (default 0.05) or below --cos (default 0.999).
import argparse
import math
import re
import struct
import sys

SUFFIX = re.compile(r"-(\d+)(#\d+)?$")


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


def cmd_lgr(ref_p, eng_p, steps):
    ref, eng = load_lgr(ref_p), load_lgr(eng_p)
    if ref["prompt"] != eng["prompt"]:
        print("WARNING: different prompts (%d vs %d tokens)" % (len(ref["prompt"]), len(eng["prompt"])))
    n = min(len(ref["steps"]), len(eng["steps"]), steps)
    print("step | ref top1 | eng top1 | agree | KL     | dlse")
    for i in range(n):
        a, b = ref["steps"][i], eng["steps"][i]
        ag = "Y" if a["id"][0] == b["id"][0] else "N"
        print("%4d | %8d | %8d | %s | %6.3f | %7.3f" % (i, a["id"][0], b["id"][0], ag, kl_union(a, b), b["lse"] - a["lse"]))


def load_dump(path):
    with open(path, "rb") as f:
        b = f.read()
    o = 0
    windows = {}
    order = []
    while o + 4 <= len(b):
        (tag,) = struct.unpack_from("<i", b, o)
        o += 4
        if tag == 1:
            window, token, pb, pa, fg = struct.unpack_from("<iiiii", b, o)
            o += 20
            if window in windows:          # the engine's pf0 pass writes the header AFTER the window
                windows[window]["hdr"] = {"token": token, "pos_before": pb, "pos_after": pa, "first_gen": fg}
            else:
                windows[window] = {"hdr": {"token": token, "pos_before": pb, "pos_after": pa, "first_gen": fg},
                                   "tensors": []}
                order.append(window)
        elif tag == 2:
            window, layer, T, n, nd = struct.unpack_from("<iiiii", b, o)
            o += 20
            ne = struct.unpack_from("<iiii", b, o)
            o += 16
            (nl,) = struct.unpack_from("<I", b, o)
            o += 4
            name = b[o:o + nl].decode()
            o += nl
            cnt = T * n
            data = struct.unpack_from("<%df" % cnt, b, o)
            o += 4 * cnt
            if window not in windows:
                windows[window] = {"hdr": {}, "tensors": []}
                order.append(window)
            windows[window]["tensors"].append({"name": name, "layer": layer, "T": T, "n": n,
                                               "nd": nd, "ne": ne, "data": data})
        else:
            raise SystemExit("%s: bad tag %d at offset %d" % (path, tag, o - 4))
    return [(w, windows[w]) for w in sorted(windows)]


def ref_key(t):
    """(base_name, layer, occurrence) of a reference tensor name like 'hc_mixed-5#2'."""
    m = SUFFIX.search(t["name"])
    if not m:
        return (t["name"], -1, 1)
    base = t["name"][:m.start()]
    layer = int(m.group(1))
    occ = int(m.group(2)[1:]) if m.group(2) else 1
    return (base, layer, occ)


def stats(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return None
    dot = na = nb = 0.0
    mx = 0.0
    for i in range(n):
        x, y = a[i], b[i]
        dot += x * y
        na += x * x
        nb += y * y
        d = abs(x - y)
        if d > mx:
            mx = d
    rms_d = math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(n)) / n)
    rms_a = math.sqrt(na / n)
    rms_b = math.sqrt(nb / n)
    cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else 0.0
    rel = rms_d / rms_b if rms_b > 0 else 0.0
    return {"cos": cos, "max": mx, "rms_d": rms_d, "rms_a": rms_a, "rms_b": rms_b, "rel": rel, "n": n}


def ref_candidates(eng_name, layer):
    """The reference names an engine stage maps onto (tried in order)."""
    if eng_name == "R0":
        return [("model.input_embed", -1, 1), ("hc_init", -1, 1)]
    if eng_name == "hc_mixed":
        return [("hc_mixed", layer, 1)]
    if eng_name == "ffn_mixed":
        return [("hc_mixed", layer, 2)]
    if eng_name == "mixer_out":
        if (layer + 1) % 4 == 0:
            return [("attn_output", layer, 1), ("linear_attn_out", layer, 1)]
        return [("linear_attn_out", layer, 1), ("attn_output", layer, 1)]
    if eng_name == "ffn_out":
        return [("ffn_out", layer, 1)]
    if eng_name == "R_pending":
        return [("l_last", layer, 1)]
    if eng_name == "inj_ffn":
        return [("hc_inject", layer, 2), ("hc_inject", layer, 1)]
    if eng_name == "result_norm":
        return [("result_norm", -1, 1)]
    return None


def cmd_dumps(ref_p, eng_p, tol, cosmin, window_filter):
    ref_w = dict(load_dump(ref_p))
    eng_w = dict(load_dump(eng_p))
    print("ref windows: %s" % {w: ref_w[w]["hdr"] for w in ref_w})
    print("eng windows: %s" % {w: eng_w[w]["hdr"] for w in eng_w})
    # index the reference tensors by (window, base, layer, occ)
    ridx = {}
    for w, win in ref_w.items():
        for t in win["tensors"]:
            base, layer, occ = ref_key(t)
            ridx[(w, base, layer, occ)] = t
    first_bad = None
    for w in sorted(set(ref_w) & set(eng_w)):
        if window_filter is not None and w not in window_filter:
            continue
        print("== window %d (ref %s | eng %s)" % (w, ref_w[w]["hdr"], eng_w[w]["hdr"]))
        for t in eng_w[w]["tensors"]:
            cands = ref_candidates(t["name"], t["layer"])
            if not cands:
                continue
            rt = None
            for c in cands:
                rt = ridx.get((w,) + c)
                if rt is not None:
                    break
            if rt is None:
                print("  %-11s layer %3d: NO REFERENCE MATCH (tried %s)" % (t["name"], t["layer"], cands))
                continue
            # row alignment: engine row 0 vs the reference's LAST row when the engine's window 0 is
            # the prompt's last token and the reference's window 0 is the whole batch
            rT, eT = rt["T"], t["T"]
            rows = []
            if rT > 1 and eT == 1:
                rows = [(0, rT - 1)]
            elif rT == eT:
                rows = [(i, i) for i in range(eT)]
            else:
                rows = [(0, 0)]
            for ei, ri in rows:
                eb = t["data"][ei * t["n"]:(ei + 1) * t["n"]]
                rb = rt["data"][ri * rt["n"]:(ri + 1) * rt["n"]]
                s = stats(rb, eb)   # a = reference, b = engine
                if s is None:
                    continue
                flag = ""
                if s["rel"] > tol or s["cos"] < cosmin:
                    flag = "  <<< DIVERGED"
                    if first_bad is None:
                        first_bad = (w, t["name"], t["layer"], rt["name"])
                print("  %-11s layer %3d n=%6d (ref ne=%s T=%d) cos=%.6f rel=%.4f max=%.4f rms_a=%.4f rms_b=%.4f%s" % (
                    t["name"], t["layer"], s["n"], list(rt["ne"]), rT, s["cos"], s["rel"], s["max"],
                    s["rms_a"], s["rms_b"], flag))
    if first_bad:
        print("FIRST DIVERGENCE beyond tolerance: window %d, engine %s layer %d (ref %s)" % first_bad)
    else:
        print("no divergence beyond tolerance on the matched tensors")


CANON = {   # engine stage name -> (canonical base, family occurrence)
    "R0": ("model.input_embed", 0),
    "hc_mixed": ("hc_mixed", 0),        # the attn-side mix = the family's 1st per layer
    "ffn_mixed": ("hc_mixed", 1),       # the ffn-side mix = the family's 2nd per layer
    "mixer_out": ("mixer_out", 0),      # matched against linear_attn_out / attn_output below
    "ffn_out": ("ffn_out", 0),
    "R_pending": ("l_last", 0),         # CAVEAT: the engine's R dump fires before the lazy ffn injection
    "inj_ffn": ("hc_inject", 1),        # the ffn-side inject = the family's 2nd per layer
    "result_norm": ("result_norm", 0),
}
MIXER_BASES = ("linear_attn_out", "attn_output")   # mixer_out's reference names, tried in order
REF_FAMILIES = set(CANON.values() and [v[0] for v in CANON.values()]) | set(MIXER_BASES) | \
    {"model.input_embed", "hc_init", "result_norm"}
GGML_VARIANT = " (reshaped)"


def parse_ref_name(name):
    """(base, layer) of a reference tensor name: strip my '#N' suffix, ggml's ' (reshaped)',
    then the '-<layer>' suffix. Returns None for non-reference names."""
    n = name
    if n.endswith(GGML_VARIANT):
        return None                       # the reshaped view: not a stage tensor
    if n.endswith(")") and "(" in n:      # e.g. "... (reshaped)" after stripping
        return None
    m = re.search(r"#\d+$", n)
    if m:
        n = n[:m.start()]
    m = SUFFIX.search(n)
    if not m:
        return (n, -1)
    return (n[:m.start()], int(m.group(1)))


def is_ref_dump(dumps):
    """A reference dump's tensors carry qwen4exp's '-<layer>[#N]' names; the engine's never do."""
    pat = re.compile(r"-\d+(#\d+)?$")
    for w in dumps:
        for t in dumps[w]["tensors"]:
            if pat.search(t["name"]):
                return True
    return False


def ref_index(dumps, pos):
    """The reference rows at `pos`: {(base, layer, family_occ): [floats]}, family_occ in list order."""
    for w in sorted(dumps):
        h = dumps[w]["hdr"]
        if not h or "pos_before" not in h:
            continue
        if h["pos_before"] <= pos < h.get("pos_after", h["pos_before"] + 1):
            r = pos - h["pos_before"]
            seen = {}
            out = {}
            for t in dumps[w]["tensors"]:
                p = parse_ref_name(t["name"])
                if p is None or t["T"] <= r:
                    continue
                base, layer = p
                k = (base, layer)
                occ = seen.get(k, 0)
                seen[k] = occ + 1
                out[(base, layer, occ)] = t["data"][r * t["n"]:(r + 1) * t["n"]]
            return w, h, out
    return None, None, {}


def eng_index(dumps, pos):
    """The engine rows at `pos`: {(name, layer): [floats]}."""
    for w in sorted(dumps):
        h = dumps[w]["hdr"]
        if not h or "pos_before" not in h:
            continue
        if h["pos_before"] <= pos < h.get("pos_after", h["pos_before"] + 1):
            r = pos - h["pos_before"]
            out = {}
            for t in dumps[w]["tensors"]:
                if t["T"] > r:
                    out[(t["name"], t["layer"])] = t["data"][r * t["n"]:(r + 1) * t["n"]]
            return w, h, out
    return None, None, {}


def cmd_posdump(a_p, b_p, pos, tol, cosmin):
    """Any two dumps (engine-engine or engine-reference): the rows at position `pos`, per stage."""
    A = dict(load_dump(a_p))
    B = dict(load_dump(b_p))
    a_ref, b_ref = is_ref_dump(A), is_ref_dump(B)
    if a_ref:
        wa, ha, ra = ref_index(A, pos)
    else:
        wa, ha, ra = eng_index(A, pos)
    if b_ref:
        wb, hb, rb = ref_index(B, pos)
    else:
        wb, hb, rb = eng_index(B, pos)
    print("A: %s%s window %s %s" % (a_p, " [ref]" if a_ref else " [eng]", wa, ha))
    print("B: %s%s window %s %s" % (b_p, " [ref]" if b_ref else " [eng]", wb, hb))

    def keys_for(side, name, layer):
        """The match keys of an engine stage on the reference side (or itself engine-side)."""
        if not (side == "ref"):
            return [(name, layer)]
        c = CANON.get(name)
        if c is None:
            return []
        base, occ = c
        if base == "mixer_out":
            return [(mb, layer, 0) for mb in MIXER_BASES]
        return [(base, layer, occ)]

    rows = []
    eng_side = "a" if not a_ref else "b"
    if eng_side == "a":
        stages = sorted(ra.keys(), key=lambda k: (k[1], k[0]))
        other = rb
    else:
        stages = sorted(rb.keys(), key=lambda k: (k[1], k[0]))
        other = ra
    first_bad = None
    for stage in stages:
        if not a_ref and not b_ref:
            vb = other.get(stage)
            if vb is None:
                continue
            rows.append((stage[1], stage[0], stats(ra[stage], vb), "eng-eng"))
        else:
            ename, elayer = stage
            if ename not in CANON:
                continue
            ev = (ra if eng_side == "a" else rb)[stage]
            best = None
            for ck in keys_for("ref", ename, elayer):
                ov = other.get(ck)
                if ov is None:
                    continue
                s = stats(ov, ev)   # a = reference, b = engine
                if best is None or s["cos"] > best[1]["cos"]:
                    best = (ck, s)
            if best is None:
                continue
            rows.append((elayer, ename, best[1], best[0][0] + ("#%d" % best[0][2] if best[0][2] else "")))
    for layer, name, s, note in sorted(rows, key=lambda r: (r[0], r[1])):
        flag = ""
        if s["rel"] > tol or s["cos"] < cosmin:
            flag = "  <<< DIVERGED"
            if first_bad is None:
                first_bad = (name, layer)
        print("  %-11s layer %3d n=%6d cos=%.6f rel=%.4f max=%.4f rms_ref/1st=%.4f rms_eng/2nd=%.4f  (%s)%s" % (
            name, layer, s["n"], s["cos"], s["rel"], s["max"], s["rms_a"], s["rms_b"], note, flag))
    if first_bad:
        print("FIRST DIVERGENCE beyond tolerance at position %d: %s layer %d" % (pos, first_bad[0], first_bad[1]))
    else:
        print("no divergence beyond tolerance at position %d" % pos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["lgr", "dumps", "posdump"])
    ap.add_argument("ref")
    ap.add_argument("eng")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--cos", type=float, default=0.999)
    ap.add_argument("--pos", type=int, default=-1, help="posdump: the position whose rows to compare")
    ap.add_argument("--windows", default="", help="comma-separated window indices to compare")
    args = ap.parse_args()
    wf = None
    if args.windows:
        wf = set(int(x) for x in args.windows.split(","))
    if args.what == "lgr":
        cmd_lgr(args.ref, args.eng, args.steps)
    elif args.what == "posdump":
        if args.pos < 0:
            raise SystemExit("posdump needs --pos")
        cmd_posdump(args.ref, args.eng, args.pos, args.tol, args.cos)
    else:
        cmd_dumps(args.ref, args.eng, args.tol, args.cos, wf)


if __name__ == "__main__":
    main()