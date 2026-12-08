# list a GGUF's tensor types (esp. the routed experts) — reads the header only
import struct, sys, collections

SCALAR = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}

path = sys.argv[1]
with open(path, 'rb') as f:
    magic = f.read(4)
    assert magic == b'GGUF', magic
    version, = struct.unpack('<I', f.read(4))
    n_tensors, = struct.unpack('<Q', f.read(8))
    n_kv, = struct.unpack('<Q', f.read(8))
    print(f"version={version} tensors={n_tensors} kv={n_kv}")

    def read_string():
        n, = struct.unpack('<Q', f.read(8))
        return f.read(n).decode('utf-8', 'replace')

    def skip_value(vt):
        if vt == 8:
            read_string()
        elif vt == 9:
            et, = struct.unpack('<I', f.read(4))
            n, = struct.unpack('<Q', f.read(8))
            for _ in range(n):
                skip_value(et)
        else:
            f.read(SCALAR[vt])

    for _ in range(n_kv):
        read_string()
        vt, = struct.unpack('<I', f.read(4))
        skip_value(vt)

    types = collections.Counter()
    exp = collections.Counter()
    for i in range(n_tensors):
        name = read_string()
        nd, = struct.unpack('<I', f.read(4))
        f.read(8 * nd)
        ttype, = struct.unpack('<I', f.read(4))
        f.read(8)
        types[ttype] += 1
        if 'exps.weight' in name:
            exp[ttype] += 1
    print("tensor type ids:", dict(sorted(types.items())))
    print("expert tensor type ids:", dict(sorted(exp.items())))