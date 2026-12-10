# wp18_probe_gguf.py - WP18: dump a GGUF's tensor info (for debugging the converter's size table)
import importlib.util
import sys

src = open(r"C:\git\ai\Scream-1070\scripts\win\wp18_gguf_split.py").read()
src = src.split('if __name__ == "__main__":')[0]
m = {}
exec(compile(src, "wgs", "exec"), m)

path = sys.argv[1] if len(sys.argv) > 1 else r"C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf"
r = m["Reader"](path)
print("n_tensors", len(r.tensors), "size", r.size)
print("--- first 12 in info order ---")
for t in r.tensors[:12]:
    print(" ", t["name"], t["dims"], "type", t["type"], "off", t["off"])
print("--- offset-sorted, around token_embd/output ---")
ts = sorted(r.tensors, key=lambda t: t["off"])
for i, t in enumerate(ts):
    if "token_embd" in t["name"] or t["name"] == "output.weight":
        for j in range(max(0, i - 2), min(len(ts), i + 3)):
            tt = ts[j]
            gap = ts[j + 1]["off"] - tt["off"] if j + 1 < len(ts) else r.size - tt["off"]
            print(" ", "->" if j == i else "  ", tt["name"], tt["dims"], "type", tt["type"], "off", tt["off"], "gap", gap)
        print()
print("--- type census with implied bytes/value from gaps ---")
from collections import defaultdict
agg = defaultdict(lambda: [0, 0, 0])  # type -> [count, values, gap]
for i, tt in enumerate(ts):
    gap = ts[i + 1]["off"] - tt["off"] if i + 1 < len(ts) else r.size - tt["off"]
    n = 1
    for d in tt["dims"]:
        n *= d
    a = agg[tt["type"]]
    a[0] += 1
    a[1] += n
    a[2] += gap
for ty in sorted(agg):
    c, n, g = agg[ty]
    print("  type %2d: %4d tensors, %12d values, %12d gap bytes -> %.5f B/value" % (ty, c, n, g, g / n if n else 0))
r.close()