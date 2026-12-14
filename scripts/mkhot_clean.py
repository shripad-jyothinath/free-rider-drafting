"""Drafting vocabulary (hot set) from TRAINING splits only, disjoint from every evaluation prompt:
GSM8K train (questions + solutions), WikiText-2 train, and the Python sources of this repository's engine/scripts.
Verification always uses the full 262k head, so the hot set can only change acceptance, never the output.
    python mkhot_clean.py  -> results/hot_clean.bin  (int32 count, then token ids)"""
import glob, os, struct, collections, pandas as pd
from transformers import AutoTokenizer
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); HF = os.path.expanduser("~/.cache/huggingface/hub")
W = os.environ.get("ZAYA_W", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "w")); NHOT = int(os.environ.get("NHOT", 24576))
tok = AutoTokenizer.from_pretrained(W); c = collections.Counter()
g = pd.read_parquet(glob.glob(f"{HF}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet")[0])
wk = pd.read_parquet(glob.glob(f"{HF}/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/train-*.parquet")[0])
texts = list(g.question) + list(g.answer) + [t for t in wk.text if t.strip()]
texts += [open(f).read() for f in glob.glob(os.path.join(ROOT, "**", "*.py"), recursive=True)]
for t in texts: c.update(tok(t, add_special_tokens=False)["input_ids"])
msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
c.update({i: 10**9 for i in tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True)["input_ids"]})
c.update({i: 10**9 for i in range(0, 256)})
ids = [i for i, _ in c.most_common(NHOT)]
print(f"{len(c)} distinct tokens in corpus; hot set {len(ids)}")
with open(os.path.join(ROOT, "results", "hot_clean.bin"), "wb") as f: f.write(struct.pack("<i", len(ids))); f.write(struct.pack(f"<{len(ids)}i", *ids))
