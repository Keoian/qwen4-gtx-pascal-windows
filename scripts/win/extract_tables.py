# extract GGML_TABLE blocks from ggml-common.h and emit engine-style inline table functions
import re, sys

src = open(r'C:\git\ai\Scream-1070\third_party\llama.cpp\ggml\src\ggml-common.h').read()

def table(name):
    m = re.search(r'GGML_TABLE_BEGIN\(\s*(uint\d+_t)\s*,\s*' + name + r'\s*,\s*(\d+)\s*\)\s*(.*?)\s*GGML_TABLE_END\(\)', src, re.S)
    if not m:
        sys.exit(f"table {name} not found")
    ty, size, body = m.group(1), int(m.group(2)), m.group(3)
    vals = [v.strip() for v in body.replace('\n', ' ').split(',') if v.strip()]
    assert len(vals) == size, f"{name}: {len(vals)} values, expected {size}"
    return ty, size, vals

def emit(name, comment):
    ty, size, vals = table(name)
    per = 8 if ty == 'uint8_t' else 4
    print(f"// {comment}")
    print(f"inline const {ty}* {name}() {{")
    print(f"    static const {ty} t[{size}] = {{")
    for i in range(0, size, per):
        print("        " + ", ".join(vals[i:i+per]) + ("," if i + per < size else ""))
    print("    };")
    print("    return t;")
    print("}")
    print()

emit('iq3xxs_grid', 'IQ3_XXS\'s grid (ggml-common.h iq3xxs_grid): 4 magnitudes a row, one byte each')
emit('ksigns_iq2xs', 'ggml-common.h ksigns_iq2xs: IQ3_XXS\'s 128 sign bytes (a 7-bit field of the block\'s 32-bit scale-and-sign words picks one)')
emit('kmask_iq2xs', 'ggml-common.h kmask_iq2xs: the sign byte\'s bit for value j')