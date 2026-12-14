"""Trace-driven memory replay: for every configuration's logged passes, stream exactly the weight bytes those passes read
(dense + the union of loaded experts per layer + head sketch [+ drafting head]) with no arithmetic, on this machine's DRAM.
This is the decode time of an idealised bandwidth-bound device running the same access trace.
    python replay.py   -> results/replay.json  {tag: {tokens, passes, bytes, seconds}}"""
import ctypes as C, glob, json, os, sys, time, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
W = os.environ.get("ZAYA_W", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "w"))
lib = C.CDLL(os.path.join(ROOT, "engine", "libzkr.so"))
lib.zk_create.restype = C.c_void_p; lib.zk_create.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int]
lib.zk_draft_init.argtypes = [C.c_void_p, C.c_char_p]
lib.zk_replay.restype = C.c_double
lib.zk_replay.argtypes = [C.c_void_p, C.c_int, np.ctypeslib.ndpointer(np.uint16, flags="C"), C.c_int, C.POINTER(C.c_double)]
z = lib.zk_create(W.encode(), 512, int(os.environ.get("NT", 8)), 0); lib.zk_draft_init(z, os.path.join(ROOT, "results", "hot_clean.bin").encode())
def masks_of(recs, ar):
    M = []
    for x in recs:
        if ar: continue
        ev = np.array(x["ev"]); ec = np.array(x["eca"]) if x.get("eca") else np.zeros((40, 0), int)
        allr = np.concatenate([ev, ec], 1); m = np.zeros(40, np.uint16)
        for l in range(40):
            for e in set(allr[l].tolist()) - {16}: m[l] |= 1 << e
        M.append(m)
    return np.array(M, np.uint16)
out = {}
SPEC = {}                                   # AR trace = the experts of the committed tokens (verify rows that were accepted)
for f in sorted(glob.glob(os.path.join(ROOT, "results", "run_*.jsonl"))):
    tag = os.path.basename(f)[4:-6]
    if tag.startswith("calib"): continue
    rs = [json.loads(l) for l in open(f)]
    if rs[0].get("ar"): continue
    M = np.concatenate([masks_of(r["recs"], False) for r in rs]); ntok = sum(len(r["tokens"]) for r in rs)
    lib.zk_replay(z, min(20, len(M)), np.ascontiguousarray(M[:20]), 1, None)          # warm-up
    b = C.c_double(0); best = 1e30
    for rep in range(3): best = min(best, lib.zk_replay(z, len(M), np.ascontiguousarray(M), 1, C.byref(b)))
    out[tag] = dict(tokens=ntok, passes=len(M), bytes=b.value, seconds=best)
    if tag == "st_m1b0_nd7": SPEC = rs
    print(f"{tag:16s} {ntok} tok {len(M)} passes {b.value/ntok/1e6:7.1f} MB/tok  replay {ntok/best:6.1f} tok/s  {b.value/best/1e9:.1f} GB/s", flush=True)
# AR: one pass per committed token, loading that token's own expert in each layer (taken from accepted verify rows)
M = []
for r in SPEC:
    for x in r["recs"]:
        ev = np.array(x["ev"])
        for j in range(x["A"] + 1):
            m = np.zeros(40, np.uint16)
            for l in range(40):
                if ev[l, j] != 16: m[l] |= 1 << int(ev[l, j])
            M.append(m)
M = np.array(M, np.uint16); b = C.c_double(0); best = 1e30
for rep in range(3): best = min(best, lib.zk_replay(z, len(M), np.ascontiguousarray(M), 2, C.byref(b)))
out["ar"] = dict(tokens=len(M), passes=len(M), bytes=b.value, seconds=best)
print(f"{'ar':16s} {len(M)} tok {b.value/len(M)/1e6:7.1f} MB/tok  replay {len(M)/best:6.1f} tok/s  {b.value/best/1e9:.1f} GB/s")
json.dump(out, open(os.path.join(ROOT, "results", "replay.json"), "w"), indent=1)
