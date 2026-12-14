"""Stream Zyphra/ZAYA1.5-8B-Diffusion from Hugging Face shard by shard and store it as int8 (weight-only, symmetric,
one fp32 scale per output row) without ever holding the 17.7 GB bf16 checkpoint on disk.

Quantized to int8 (name -> name.q int8 + name.s fp32 [rows]):  expert gate_up/down (per expert, per row), q/k/v/o
projections, embed_tokens (= tied LM head), diffusion_output_layer, diffusion_markov_head.
Everything else (norms, router, convolutions, residual scales, biases) is kept bit-exact in its original dtype.
The bf16 embedding is also kept (w/emb_bf16.safetensors) so the effect of the int8 head can be measured.
Output: w/q-000NN.safetensors + w/index.json. Re-running skips finished shards."""
import os, json, time, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
R = "Zyphra/ZAYA1.5-8B-Diffusion"; HERE = os.path.dirname(os.path.abspath(__file__))
DL, W = os.path.join(HERE, "dl"), os.path.join(HERE, "w")
QUANT = ("experts.gate_up_proj", "experts.down_proj", "q_proj.weight", "k_proj.weight", "v_proj_current.weight",
         "v_proj_delayed.weight", "o_proj.weight", "embed_tokens.weight", "diffusion_output_layer.weight",
         "diffusion_markov_head.w1", "diffusion_markov_head.w2")

def q8(w):                                    # [..., rows, cols] -> int8 codes, fp32 scale per row
    w = w.float(); s = w.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
    return torch.round(w / s.unsqueeze(-1)).clamp(-127, 127).to(torch.int8), s

idx = json.load(open(os.path.join(W, "model.safetensors.index.json")))["weight_map"]
shards = sorted(set(idx.values()))
out_index = json.load(open(os.path.join(W, "index.json"))) if os.path.exists(os.path.join(W, "index.json")) else {}
t0 = time.time(); err = {}
from concurrent.futures import ThreadPoolExecutor
dstof = lambda sh: os.path.join(W, "q-" + (sh.split("-")[1] if sh.startswith("model-") else sh.split(".")[0]) + ".safetensors")
todo = [sh for sh in shards if not os.path.exists(dstof(sh))]
pool = ThreadPoolExecutor(int(os.environ.get("PAR", 4))); fut = {}
def prefetch(k):                                   # keep at most PAR downloads (bf16 shards) ahead on disk
    for sh in todo[k:k + int(os.environ.get("PAR", 4))]:
        if sh not in fut: fut[sh] = pool.submit(hf_hub_download, R, sh, local_dir=DL)
for i, sh in enumerate(todo):
    dst = dstof(sh)
    prefetch(i); p = fut.pop(sh).result()
    sd = load_file(p); out = {}
    for n, t in sd.items():
        if any(n.endswith(k) for k in QUANT):
            q, s = q8(t); out[n + ".q"] = q; out[n + ".s"] = s
            deq = q.float() * s.unsqueeze(-1); err[n] = ((deq - t.float()).norm() / t.float().norm()).item()
            if n.endswith("embed_tokens.weight"): save_file({"w": t.contiguous()}, os.path.join(W, "emb_bf16.safetensors"))
        else:
            out[n] = t.contiguous()
        out_index[n] = os.path.basename(dst)
    save_file(out, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    os.remove(p)
    json.dump(out_index, open(os.path.join(W, "index.json"), "w"))
    print(f"[{i+1}/{len(todo)}] {sh}: {len(sd)} tensors, {time.time()-t0:.0f}s elapsed", flush=True)
if err:
    e = sorted(err.values()); print(f"int8 relative weight error: median {e[len(e)//2]:.4f}, max {e[-1]:.4f} ({len(e)} tensors)")
print("done")
