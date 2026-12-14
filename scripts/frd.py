"""Free-rider drafting experiments on ZAYA1.5-8B-Diffusion (single-forward self-speculative decoding, int8 CPU engine).

One pass = [anchor + m drafts] (verify rows, causal, exact) + NMASK mask rows (the canvas, draft-only).
Canvas routing (zk_setlock): 0 natural, 1 free-rider (only experts the verify rows already load), 2 budgeted free-rider
(+B experts by canvas vote). Verify rows are never touched, so the output is the same in every configuration.
Draft count per pass: --policy static (m = ND) or dink (byte-optimal m from draft margins, renewal-reward / Dinkelbach).

    python frd.py --mode 1 --nd 7 --n 8 --maxnew 160 --tag m1_nd7
    python frd.py --ar 1 --tag ar          (plain step-by-step greedy from the same library: exactness + AR speed)
writes results/run_<tag>.jsonl: one line per prompt with tokens and per-pass records."""
import argparse, ctypes as C, glob, json, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
W = os.environ.get("ZAYA_W", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "w"))
HF = os.path.expanduser("~/.cache/huggingface/hub")
ap = argparse.ArgumentParser()
ap.add_argument("--mode", type=int, default=1); ap.add_argument("--B", type=int, default=0)
ap.add_argument("--nd", type=int, default=7); ap.add_argument("--nmask", type=int, default=16)
ap.add_argument("--n", type=int, default=8); ap.add_argument("--offset", type=int, default=0)
ap.add_argument("--maxnew", type=int, default=160); ap.add_argument("--tasks", default="gsm8k,humaneval,wiki")
ap.add_argument("--tag", required=True); ap.add_argument("--nt", type=int, default=8); ap.add_argument("--elog", type=int, default=1)
ap.add_argument("--policy", default="static"); ap.add_argument("--calib", default=os.path.join(ROOT, "results", "calib.json"))
ap.add_argument("--ar", type=int, default=0)
a = ap.parse_args()

lib = C.CDLL(os.path.join(ROOT, "engine", "libzkr.so"))
lib.zk_create.restype = C.c_void_p; lib.zk_create.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int]
lib.zk_reset.argtypes = [C.c_void_p]; lib.zk_n.argtypes = [C.c_void_p]; lib.zk_n.restype = C.c_int
lib.zk_step.argtypes = [C.c_void_p, C.c_int]; lib.zk_step.restype = C.c_int
IP = np.ctypeslib.ndpointer(np.int32, flags="C"); UP = np.ctypeslib.ndpointer(np.uint8, flags="C")
FP = np.ctypeslib.ndpointer(np.float32, flags="C"); BP = np.ctypeslib.ndpointer(np.int8, flags="C")
lib.zk_pass.argtypes = [C.c_void_p, C.c_int, IP, IP, IP, UP, UP, FP]; lib.zk_pass.restype = C.c_int
lib.zk_commit.argtypes = [C.c_void_p, C.c_int]; lib.zk_heads.argtypes = [C.c_void_p, C.c_int, FP, IP]
lib.zk_draft_init.argtypes = [C.c_void_p, C.c_char_p]; lib.zk_draft_init.restype = C.c_int
lib.zk_draft.argtypes = [C.c_void_p, C.c_int, FP, C.c_int, IP]; lib.zk_dmargin.argtypes = [FP, C.c_int]
lib.zk_setlock.argtypes = [C.c_int, C.c_int]; lib.zk_elog.argtypes = [BP, BP]
D = 2048; MASK = 4; NL = 40; MAXT = 32; EOS = {1, 106}

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(W)
def chat(q): return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, return_dict=True)["input_ids"]
def prompts():
    out = []; o, n = a.offset, a.n
    for task in a.tasks.split(","):
        if task == "gsm8k":
            df = pd.read_parquet(glob.glob(f"{HF}/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet")[0]).iloc[o:o + n]
            out += [("gsm8k", o + i, chat(q + "\nSolve this step by step. End with a line of the form 'The answer is N'.")) for i, q in enumerate(df.question)]
        elif task == "humaneval":
            df = pd.read_parquet(glob.glob(f"{HF}/datasets--openai--openai_humaneval/snapshots/*/openai_humaneval/test-*.parquet")[0]).iloc[o:o + n]
            out += [("humaneval", o + i, chat("Complete this Python function. Reply with the full function in a single ```python code block.\n\n```python\n" + p + "```")) for i, p in enumerate(df.prompt)]
        elif task == "wiki":   # summarisation of WikiText-2 test paragraphs (long natural-language inputs)
            fs = sorted(glob.glob(f"{HF}/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test-*.parquet"))
            txt = [t.strip() for t in pd.read_parquet(fs[0]).text if len(t.split()) > 120 and not t.strip().startswith("=")][o:o + n]
            out += [("wiki", o + i, chat("Summarize the following paragraph in three sentences.\n\n" + t)) for i, t in enumerate(txt)]
    return out

BY = json.load(open(os.path.join(ROOT, "results", "bytes.json")))
EB = BY["per_expert_per_layer"]; C0 = BY["dense_per_pass"] + BY["head_sketch_per_pass"] + BY["draft_head_per_pass"]

class Policy:
    """Byte-optimal number of drafts per pass. Each pass is a renewal cycle, so long-run tokens/byte = E[tokens]/E[bytes]
    (renewal-reward theorem); Dinkelbach: maximise E[tokens(m)] - lam * E[bytes(m)] with lam = running tokens/byte.
    q(margin): P(draft j accepted | drafts < j accepted), a calibration table from held-out prompts.
    U(r): expected experts per layer for r verify rows plus this mode's canvas extra, from the same calibration logs."""
    def __init__(self, path, key):
        c = json.load(open(path)); self.edges = np.array(c["edges"]); self.q = np.array(c["q"][key]); self.U = np.array(c["U"][key])
        self.tok = 0.0; self.byt = 0.0
    def choose(self, margins):
        lam = self.tok / self.byt if self.byt > 0 else 1.0 / 1.1e9
        qs = self.q[np.clip(np.searchsorted(self.edges, margins) , 0, len(self.q) - 1)]
        best, bm, surv, et = -1e30, 0, 1.0, 1.0
        for m in range(0, len(margins) + 1):
            if m > 0: surv *= qs[m - 1]; et += surv
            r = m + 1; U = self.U[min(r, len(self.U) - 1)]
            v = et - lam * (C0 + EB * NL * U)
            if v > best: best, bm = v, m
        return bm
    def update(self, ntok, nbytes): self.tok += ntok; self.byt += nbytes

class Engine:
    def __init__(self, cap=4096, nt=8):
        t = time.time(); self.z = lib.zk_create(W.encode(), cap, nt, 0)
        lib.zk_draft_init(self.z, os.path.join(ROOT, "results", "hot_clean.bin").encode()); self.H = np.zeros((MAXT, D), np.float32)
        self.ea = np.zeros((NL, MAXT), np.int8); self.en = np.zeros((NL, MAXT), np.int8)
        print(f"engine ready {time.time()-t:.1f}s", file=sys.stderr, flush=True)
    def run(self, ids, pos, par, allow, lock):
        T = len(ids)
        r = lib.zk_pass(self.z, T, np.asarray(ids, np.int32), np.asarray(pos, np.int32), np.asarray(par, np.int32),
                        np.ascontiguousarray(allow, np.uint8).reshape(-1), np.asarray(lock, np.uint8), self.H)
        assert r == 0, r
        return self.H[:T]
    def heads(self, h):
        o = np.zeros(len(h), np.int32); lib.zk_heads(self.z, len(h), np.ascontiguousarray(h, np.float32), o); return o.tolist()
    def prefill(self, ids, chunk=32):
        lib.zk_reset(self.z)
        for s in range(0, len(ids) - 1, chunk):
            blk = ids[s:min(s + chunk, len(ids) - 1)]; T = len(blk); n = lib.zk_n(self.z)
            self.run(blk, range(n, n + T), range(-1, T - 1), np.tril(np.ones((T, T), np.uint8)), [0] * T)
            lib.zk_commit(self.z, T)
    def ar(self, prompt, n_new):
        lib.zk_reset(self.z); nxt = None
        for t in prompt: nxt = lib.zk_step(self.z, t)
        out = []; t0 = time.perf_counter()
        while len(out) < n_new:
            out.append(nxt)
            if nxt in EOS: break
            nxt = lib.zk_step(self.z, nxt)
        return out, [dict(tdec=round(time.perf_counter() - t0, 4))]
    def generate(self, prompt, n_new, pol=None):
        lib.zk_setlock(0, 0); self.prefill(prompt); lib.zk_setlock(a.mode, a.B)
        anchor = prompt[-1]; drafts = []; margins = []; out = []; recs = []
        while len(out) < n_new:
            nd_avail = len(drafts)
            if pol is not None: drafts = drafts[:pol.choose(margins)]
            nv = 1 + len(drafts); n = lib.zk_n(self.z); T = nv + a.nmask
            ids = [anchor] + drafts + [MASK] * a.nmask
            pos = list(range(n, n + nv)) + list(range(n + 1, n + 1 + a.nmask))
            par = list(range(-1, nv - 1)) + [0] + list(range(nv, nv + a.nmask - 1))
            allow = np.zeros((T, T), np.uint8); allow[:nv, :nv] = np.tril(np.ones((nv, nv), np.uint8))
            allow[nv:, 0] = 1; allow[nv:, nv:] = 1
            t0 = time.perf_counter(); h = self.run(ids, pos, par, allow, [0] * nv + [1] * a.nmask); t1 = time.perf_counter()
            lib.zk_elog(self.ea, self.en)
            pred = self.heads(h[:nv]); t2 = time.perf_counter()
            A = 0
            while A < len(drafts) and drafts[A] == pred[A]: A += 1
            new = drafts[:A] + [pred[A]]
            lib.zk_commit(self.z, A + 1); out += new; anchor = new[-1]
            j0 = A + 1; k = min(a.nd, a.nmask - j0); used_mg = margins[:len(drafts)]
            if k > 0:
                d = np.zeros(k, np.int32); lib.zk_draft(self.z, k, np.ascontiguousarray(h[nv + j0:nv + j0 + k]), anchor, d); drafts = d.tolist()
                mg = np.zeros(k, np.float32); lib.zk_dmargin(mg, k); margins = mg.tolist()
            else: drafts, margins = [], []
            t3 = time.perf_counter()
            ea, en = self.ea[:, :T], self.en[:, :T]
            def U(x): return [int(len(set(r.tolist()) - {16})) for r in x]
            rec = dict(nv=nv, navail=nd_avail, A=A, n=n, tp=round(t1 - t0, 4), th=round(t2 - t1, 4), td=round(t3 - t2, 4),
                       Uv=U(ea[:, :nv]), Ua=U(ea), Un=U(en), Uacc=U(ea[:, :A + 1]), mg=[round(x, 3) for x in used_mg])
            if a.elog: rec["ev"] = ea[:, :nv].astype(int).tolist(); rec["eca"] = ea[:, nv:].astype(int).tolist()
            recs.append(rec)
            if pol is not None: pol.update(len(new), C0 + EB * sum(rec["Ua"]))
            if EOS & set(new): break
        return out, recs

e = Engine(cap=int(os.environ.get("CAP", 4096)), nt=a.nt)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
path = os.path.join(ROOT, "results", f"run_{a.tag}.jsonl")
done = set()
if os.path.exists(path):
    for line in open(path): r = json.loads(line); done.add((r["task"], r["i"]))
key = f"m{a.mode}b{a.B}"
with open(path, "a") as f:
    for task, i, p in prompts():
        if (task, i) in done: continue
        pol = Policy(a.calib, key) if a.policy == "dink" else None
        t = time.time(); o, recs = e.ar(p, a.maxnew) if a.ar else e.generate(p, a.maxnew, pol); dt = time.time() - t
        cut = next((j for j, x in enumerate(o) if x in EOS), None); o = o[:cut + 1] if cut is not None else o[:a.maxnew]
        r = dict(task=task, i=i, mode=a.mode, B=a.B, nd=a.nd, nmask=a.nmask, policy=a.policy, ar=a.ar, nprompt=len(p),
                 tokens=o, sec=dt, passes=len(recs), recs=recs)
        f.write(json.dumps(r) + "\n"); f.flush()
        if a.ar: print(f"{a.tag} {task}[{i}] {len(o)} tok, decode {len(o)/recs[0]['tdec']:.1f} tok/s", flush=True); continue
        tp = sum(x["tp"] + x["th"] + x["td"] for x in recs)
        print(f"{a.tag} {task}[{i}] {len(o)} tok {len(recs)} passes {len(o)/len(recs):.2f} tok/pass  {tp/len(recs)*1e3:.0f} ms/pass  "
              f"Ua {np.mean([sum(x['Ua']) for x in recs])/40:.2f} Uv {np.mean([sum(x['Uv']) for x in recs])/40:.2f} exp/layer", flush=True)
