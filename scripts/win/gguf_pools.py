# the engine's expert size pools for a UD file: per layer, (gate|up bytes per expert, down bytes per expert)
import struct, sys, collections

BLOCK = {8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 18: (256, 98), 20: (32, 18), 21: (256, 110), 23: (256, 136)}  # type -> (block, bytes per block)

path = sys.argv[1]
with open(path, 'rb') as f:
    assert f.read(4) == b'GGUF'
    version, = struct.unpack('<I', f.read(4))
    n_tensors, = struct.unpack('<Q', f.read(8))
    n_kv, = struct.unpack('<Q', f.read(8))

    def read_string():
        n, = struct.unpack('<Q', f.read(8))
        return f.read(n).decode('utf-8', 'replace')

    SCALAR = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}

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

    tensors = []
    for i in range(n_tensors):
        name = read_string()
        nd, = struct.unpack('<I', f.read(4))
        dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
        ttype, = struct.unpack('<I', f.read(4))
        off, = struct.unpack('<Q', f.read(8))
        tensors.append((name, dims, ttype, off))

# expert tensors: blk.<l>.ffn_{gate,up,down}_exps.weight ; values = prod(dims); bytes = values/256*BLOCK[type]
per_layer = collections.defaultdict(dict)
for name, dims, ttype, off in tensors:
    if '.ffn_' not in name or 'exps.weight' not in name:
        continue
    vals = 1
    for d in dims:
        vals *= d
    blk, bb = BLOCK.get(ttype, (256, 0))
    nb = vals // blk * bb
    l = int(name.split('.')[1])
    part = name.split('.ffn_')[1].split('_exps')[0]
    per_layer[l][part] = (ttype, nb, dims)

pools = collections.Counter()
for l in sorted(per_layer):
    d = per_layer[l]
    if 'gate' not in d or 'up' not in d or 'down' not in d:
        print(f"layer {l}: incomplete {sorted(d)}")
        continue
    gu = (d['gate'][1] + d['up'][1])
    dn = d['down'][1]
    pools[(gu, dn)] += 1
    if l < 3 or l > 38:
        print(f"layer {l}: gate T{d['gate'][0]} {d['gate'][1]}B, up T{d['up'][0]} {d['up'][1]}B, down T{d['down'][0]} {d['down'][1]}B -> pool ({gu}, {dn})")

print(f"\ndistinct (gu,dn) pools: {len(pools)}")
for (gu, dn), cnt in pools.most_common():
    print(f"  gu={gu/1e6:.2f}MB dn={dn/1e6:.2f}MB per expert, {cnt} layer(s), slot ~{(gu+dn)/1048576:.2f} MiB, floor 320 slots = {320*(gu+dn)/1048576:.0f} MiB")
tot = sum(320 * (gu + dn) for (gu, dn) in pools)
print(f"floor total if every pool keeps 320 slots: {tot/2**30:.2f} GiB")