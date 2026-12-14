"""Exact per-pass weight-byte accounting for the ZAYA int8 engine (zk.c / zkr.c), from the shard headers.
Bytes are counted as the engine stores and streams them: int8 matrices + fp32 per-row scales; router and convs fp32;
262k head as the int4-g64 sketch (+64 exact int8 rescoring rows per head row, negligible) ; drafting head = hot rows.
    python bytes.py  -> results/bytes.json"""
import json, os, struct, sys
W = os.environ.get("ZAYA_W", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "w"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "bytes.json")
idx = json.load(open(os.path.join(W, "index.json")))
hdr = {}
for fn in sorted(set(idx.values())):
    with open(os.path.join(W, fn), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); h.pop("__metadata__", None); hdr.update(h)
ESZ = {"I8": 1, "F32": 4, "BF16": 2, "F16": 2}
def nb(name):
    tot = 0
    for suf in ("", ".q", ".s"):
        if name + suf in hdr:
            h = hdr[name + suf]; n = 1
            for d in h["shape"]: n *= d
            # engine streams router / conv / norms in fp32 even when stored bf16
            tot += n * (ESZ[h["dtype"]] if h["dtype"] in ("I8", "F32") else 4)
    return tot
L0 = "model.layers.0."
expert_all = nb(L0 + "mlp.experts.gate_up_proj") + nb(L0 + "mlp.experts.down_proj")
per_expert = expert_all / 16
attn = sum(nb(L0 + "self_attn." + k) for k in ["qkv_proj.q_proj.weight", "qkv_proj.k_proj.weight", "qkv_proj.v_proj_current.weight",
                                                "qkv_proj.v_proj_delayed.weight", "o_proj.weight", "qkv_proj.conv_qk_grouped.weight",
                                                "qkv_proj.conv_qk_depthwise.weight"])
router = sum(nb(L0 + "mlp.gate." + k) for k in ["down_proj.weight", "router_mlp.fc1.weight", "router_mlp.fc2.weight", "router_mlp.out_proj.weight"])
sketch = os.path.getsize(os.path.join(W, "sketch4g64.bin"))
nhot = struct.unpack("<i", open(os.path.join(os.path.dirname(OUT), "hot_clean.bin"), "rb").read(4))[0]
draft_head = nhot * 2048 + nhot * 4
res = dict(per_expert_per_layer=per_expert, layers=40, attn_per_layer=attn, router_per_layer=router,
           dense_per_pass=40 * (attn + router), head_sketch_per_pass=sketch, draft_head_per_pass=draft_head, nhot=nhot,
           kv_bytes_per_position=40 * 2 * 2 * 128 * 1 + 40 * 2 * 2 * 4)   # int8 K,V for 2 kv heads + fp32 scales
res["ar_token_bytes_if_expert"] = res["dense_per_pass"] + sketch + 40 * per_expert
for k, v in res.items(): print(f"{k:28s} {v/1e6 if isinstance(v,(int,float)) and v>1e5 else v:>12.3f}" + (" MB" if isinstance(v,(int,float)) and v>1e5 else ""))
os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w"), indent=1)
