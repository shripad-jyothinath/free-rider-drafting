"""Build w/zmanifest.bin (binary tensor directory over the int8 shards) and w/sketch4.bin
(int4 group-64 sketch of the tied 262k x 2048 embedding, packed 2 codes/byte + fp16 scales).

Manifest layout (little endian):
  u32 magic 'ZMAN', u32 version, u32 nfiles, u32 nrec, i32 NL,NH,NKV,HD,NE,RD,V, i32 D
  nfiles * char[64] file names (relative to w/)
  nrec * record:
    char[96] name
    u32 has_q, u32 qfile, u64 qoff, u64 qbytes, u32 qndim, u32 qshape[4]
    u32 has_s, u32 sfile, u64 soff, u64 sbytes, u32 sndim, u32 sshape[3]
    u32 has_raw, u32 rfile, u64 roff, u64 rbytes, u32 rndim, u32 rshape[4], u32 rdtype
"""
import json, os, struct, sys
import numpy as np
import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(HERE, "w")
cfg = json.load(open(os.path.join(W, "config.json")))
idx = json.load(open(os.path.join(W, "index.json")))
files = sorted(set(idx.values()))

DT = {"F32": 0, "BF16": 1, "I8": 2, "F16": 3}
recs = {}
for fi, fn in enumerate(files):
    with open(os.path.join(W, fn), "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen)); d0 = 8 + hlen
    for kn, ent in hdr.items():
        if kn == "__metadata__": continue
        o, e = ent["data_offsets"]; n = e - o
        if kn.endswith(".q"):
            recs.setdefault(kn[:-2], {})["q"] = (fi, d0 + o, n, ent["shape"])
        elif kn.endswith(".s"):
            recs.setdefault(kn[:-2], {})["s"] = (fi, d0 + o, n, ent["shape"])
        else:
            recs.setdefault(kn, {})["raw"] = (fi, d0 + o, n, ent["shape"], DT[ent["dtype"]])

def pad(b, n): return b[:n].ljust(n, b"\0")
def shp(s, n):
    a = list(s)[:n] + [0] * (n - len(s)); return struct.pack("<%dI" % n, *a)

out = bytearray()
out += struct.pack("<4sIIIiiiiiiii", b"ZMAN", 1, len(files), len(recs),
                   cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"],
                   cfg["num_experts"], 64, cfg["vocab_size"], cfg["hidden_size"])
for fn in files:
    out += pad(fn.encode(), 64)
for name in sorted(recs):
    r = recs[name]
    out += pad(name.encode(), 96)
    q = r.get("q"); s = r.get("s"); w = r.get("raw")
    if q:
        fi, off, nb, sh = q
        out += struct.pack("<IIQQI", 1, fi, off, nb, len(sh)) + shp(sh, 4)
    else:
        out += struct.pack("<IIQQI", 0, 0, 0, 0, 0) + shp([], 4)
    if s:
        fi, off, nb, sh = s
        out += struct.pack("<IIQQI", 1, fi, off, nb, len(sh)) + shp(sh, 3)
    else:
        out += struct.pack("<IIQQI", 0, 0, 0, 0, 0) + shp([], 3)
    if w:
        fi, off, nb, sh, dt = w
        out += struct.pack("<IIQQII", 1, fi, off, nb, len(sh), dt) + shp(sh, 4)
    else:
        out += struct.pack("<IIQQII", 0, 0, 0, 0, 0, 0) + shp([], 4)
open(os.path.join(W, "zmanifest.bin"), "wb").write(out)
print(f"manifest: {len(recs)} tensors, {len(files)} files, {len(out)} bytes")

# ---- int4 group-64 sketch of the tied head, quantized from the int8-dequantized embedding
# (the exact setup measured by zhead.py: sketch of Eq*Es, exact rescoring of int8 rows) ----
G = 64
if not os.path.exists(os.path.join(W, "sketch4g64.bin")):
    from safetensors import safe_open as _so
    fn = idx["model.embed_tokens.weight"]
    with _so(os.path.join(W, fn), "pt") as f:
        Eq = f.get_tensor("model.embed_tokens.weight.q")
        Es = f.get_tensor("model.embed_tokens.weight.s")
    V, D = Eq.shape; assert D % G == 0 and G % 2 == 0
    ng = D // G
    packed = np.empty((V, D // 2), dtype=np.uint8)
    scales = np.empty((V, ng), dtype=np.float16)
    for a in range(0, V, 4096):
        b = min(a + 4096, V)
        x = (Eq[a:b].float() * Es[a:b, None].float()).view(b - a, ng, G)
        s = (x.abs().amax(-1) / 7).clamp(min=1e-4).half()
        q = (x / s.float().unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
        nib = (q & 0xF).to(torch.uint8).numpy().reshape(b - a, ng, 2, G // 2)
        # split-half packing: byte j low nibble = w[j], high nibble = w[j+32] inside each 64-group,
        # so a 32-byte load yields w[0..31] (low nibbles) and w[32..63] (high nibbles) contiguously
        lo = nib[:, :, 0, :]; hi = nib[:, :, 1, :]
        packed[a:b] = (lo.astype(np.uint16) | (hi.astype(np.uint16) << 4)).astype(np.uint8).reshape(b - a, D // 2)
        scales[a:b] = s.numpy().astype(np.float16)
        if a % 65536 == 0: print(f"  sketch {a}/{V}", flush=True)
    with open(os.path.join(W, "sketch4g64.bin"), "wb") as f:
        for a in range(V):
            f.write(packed[a].tobytes()); f.write(scales[a].tobytes())
    print(f"sketch4g64: {V} rows, {V * (D // 2 + ng * 2) / 1e9:.3f} GB")
else:
    print("sketch4g64 exists")
