"""Tables, figures and headline numbers for the paper from results/run_*.jsonl (+ replay.json, calib.json).
    python analyze.py            -> results/summary.json, paper/tables/*.tex, paper/figs/*.pdf"""
import glob, json, os, re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results"); TAB = os.path.join(ROOT, "paper", "tables"); FIG = os.path.join(ROOT, "paper", "figs")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
BY = json.load(open(os.path.join(RES, "bytes.json")))
EB = BY["per_expert_per_layer"]; DENSE = BY["dense_per_pass"]; SK = BY["head_sketch_per_pass"]; DH = BY["draft_head_per_pass"]
C0 = DENSE + SK + DH; C0AR = DENSE + SK; KVP = BY["kv_bytes_per_position"]   # KV cache read once per pass (all rows share it)
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
MODE = {"m0b0": "natural canvas", "m1b0": "free-rider (FR)", "m2b1": "FR + 1 expert", "m2b2": "FR + 2 experts"}
COL = {"m0b0": "#7f7f7f", "m1b0": "#1f77b4", "m2b1": "#2ca02c", "m2b2": "#9467bd"}

def load(tag): return [json.loads(l) for l in open(os.path.join(RES, f"run_{tag}.jsonl"))]
tags = sorted(os.path.basename(f)[4:-6] for f in glob.glob(os.path.join(RES, "run_*.jsonl")))
runs = {t: load(t) for t in tags if not t.startswith(("calib", "smoke"))}

def per_prompt(r):
    """per-prompt sums: tokens, passes, model bytes, wall seconds (decode only), expert-layer loads (verify/all)"""
    R = r["recs"]; nt = len(r["tokens"])
    if r.get("ar"): return dict(tok=nt, passes=nt, sec=R[0]["tdec"], bytes=np.nan)
    ua = sum(sum(x["Ua"]) for x in R); uv = sum(sum(x["Uv"]) for x in R)
    kv = KVP * sum(x["n"] + x["nv"] for x in R)
    return dict(tok=nt, passes=len(R), sec=sum(x["tp"] + x["th"] + x["td"] for x in R), bytes=C0 * len(R) + EB * ua + kv, kv=kv,
                ua=ua, uv=uv, uacc=sum(sum(x["Uacc"]) for x in R), nv=sum(x["nv"] for x in R),
                acc=sum(x["A"] for x in R), drafts=sum(x["nv"] - 1 for x in R))
def ratio_ci(pp, num, den, f=1.0, B=2000):
    n = np.array([p[num] for p in pp], float); d = np.array([p[den] for p in pp], float)
    est = f * n.sum() / d.sum(); idx = rng.integers(0, len(pp), (B, len(pp)))
    bs = f * n[idx].sum(1) / d[idx].sum(1); return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

# AR byte trace: each committed token loads its own expert per layer (from accepted verify rows of one spec run)
ref_tag = "st_m1b0_nd7" if len(runs.get("st_m1b0_nd7", [])) == 24 else max((t for t in runs if t != "ar"), key=lambda t: len(runs[t]))
ar_pp = []
for r in runs[ref_tag]:
    loads = 0; nt = 0
    for x in r["recs"]:
        k = min(x["A"] + 1, len(r["tokens"]) - nt)              # the last pass may commit past the token budget
        ev = np.array(x["ev"]); loads += int((ev[:, :k] != 16).sum()); nt += k
    kv = KVP * sum(r["nprompt"] + j for j in range(nt))
    ar_pp.append(dict(tok=nt, bytes=C0AR * nt + EB * loads + kv, loads=loads, kv=kv, task=r["task"]))
AR_MB = ratio_ci(ar_pp, "bytes", "tok", 1e-6)
skip_frac = 1 - sum(p["loads"] for p in ar_pp) / (40 * sum(p["tok"] for p in ar_pp))

# ---- losslessness: every configuration must emit the same tokens for the same prompt
key = lambda r: (r["task"], r["i"])
base = {key(r): r["tokens"] for r in runs[ref_tag]}
mism = {t: sum(r["tokens"] != base[key(r)] for r in rs if key(r) in base) for t, rs in runs.items() if not t.startswith("ar")}
compared = {t: sum(key(r) in base for r in rs) for t, rs in runs.items() if not t.startswith("ar")}
ar_match = None
if "ar" in runs:
    eq = [r["tokens"] == base[key(r)] for r in runs["ar"] if key(r) in base]
    div = [next((j for j, (a, b) in enumerate(zip(r["tokens"], base[key(r)])) if a != b), None) for r in runs["ar"] if key(r) in base]
    ar_match = dict(identical=int(sum(eq)), total=len(eq), first_divergence=[d for d in div if d is not None])

# ---- main table
rows = []
for t, rs in runs.items():
    pp = [per_prompt(r) for r in rs]
    if t == "ar":
        rows.append(dict(tag=t, mode="ar", nd=0, policy="ar", tpp=(1, 1, 1), mb=AR_MB, cpu=ratio_ci(pp, "tok", "sec"), ua=np.nan, uv=np.nan, ndr=0, accr=np.nan)); continue
    m = re.match(r"(st|dink)_(m\db\d)(?:_nd(\d))?", t)
    rows.append(dict(tag=t, mode=m.group(2), policy=m.group(1), nd=int(m.group(3) or 7),
                     tpp=ratio_ci(pp, "tok", "passes"), mb=ratio_ci(pp, "bytes", "tok", 1e-6), cpu=ratio_ci(pp, "tok", "sec"),
                     ua=sum(p["ua"] for p in pp) / sum(p["passes"] for p in pp) / 40, uv=sum(p["uv"] for p in pp) / sum(p["passes"] for p in pp) / 40,
                     ndr=sum(p["drafts"] for p in pp) / sum(p["passes"] for p in pp), accr=sum(p["acc"] for p in pp) / max(1, sum(p["drafts"] for p in pp)),
                     task_mb={tk: ratio_ci([per_prompt(r) for r in rs if r["task"] == tk], "bytes", "tok", 1e-6)[0] for tk in ("gsm8k", "humaneval", "wiki")}))
REP = json.load(open(os.path.join(RES, "replay.json"))) if os.path.exists(os.path.join(RES, "replay.json")) else {}
for r in rows:
    rp = REP.get(r["tag"]); r["replay"] = rp["tokens"] / rp["seconds"] if rp else np.nan
    r["rel"] = r["mb"][0] / AR_MB[0] - 1

order = lambda r: ({"ar": 0, "st": 1, "dink": 2}[r["policy"]], list(MODE).index(r["mode"]) if r["mode"] in MODE else -1, r["nd"])
rows.sort(key=order)
def f(x, d=2): return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
     r"Canvas routing & Drafts $m$ & Tok/pass & Experts/layer & MB/token [95\% CI] & vs.\ AR & Replay tok/s & CPU tok/s \\", r"\midrule"]
for r in rows:
    name = "-- (AR decoding)" if r["policy"] == "ar" else MODE[r["mode"]]
    md = "1 token" if r["policy"] == "ar" else (f"adaptive ($\\le${r['nd']}, avg {r['ndr']:.1f})" if r["policy"] == "dink" else str(r["nd"]))
    rel = "--" if r["policy"] == "ar" else f"{100 * r['rel']:+.1f}\\%".replace("-", "$-$")
    L.append(f"{name} & {md} & {f(r['tpp'][0])} & {f(r['ua'])} & {r['mb'][0]:.0f} [{r['mb'][1]:.0f}, {r['mb'][2]:.0f}] & "
             f"{rel} & {f(r['replay'],1)} & {f(r['cpu'][0],1)} \\\\")
    if r["policy"] == "ar" or (r["policy"] == "st" and r is not rows[-1] and rows[rows.index(r) + 1]["mode"] != r["mode"]): L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "main.tex"), "w").write("\n".join(L) + "\n")

# ---- figure 1: bytes per token vs number of drafts
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for mk in MODE:
    rr = sorted([r for r in rows if r["mode"] == mk and r["policy"] == "st"], key=lambda r: r["nd"])
    if not rr: continue
    ax.errorbar([r["nd"] for r in rr], [r["mb"][0] for r in rr], yerr=[[r["mb"][0] - r["mb"][1] for r in rr], [r["mb"][2] - r["mb"][0] for r in rr]],
                marker="o", ms=3, lw=1, capsize=2, color=COL[mk], label=MODE[mk])
    dk = [r for r in rows if r["mode"] == mk and r["policy"] == "dink"]
    for r in dk: ax.plot([r["ndr"]], [r["mb"][0]], marker="*", ms=8, color=COL[mk], ls="none")
ax.axhline(AR_MB[0], color="k", ls="--", lw=0.8); ax.text(7.05, AR_MB[0], "AR", va="center", fontsize=7)
ax.set_xlabel("drafts verified per pass $m$ (stars: adaptive policy, at its mean $m$)"); ax.set_ylabel("weight MB read per token")
ax.legend(fontsize=6.5, loc="upper left"); fig.savefig(os.path.join(FIG, "bytes_vs_m.pdf")); plt.close(fig)

# ---- figure 2: union growth of verify-row experts vs r, against independent-uniform routing
cal = json.load(open(os.path.join(RES, "calib.json"))) if os.path.exists(os.path.join(RES, "calib.json")) else None
uv_r = []
for r in runs[ref_tag]:
    for x in r["recs"]:
        ev = np.array(x["ev"])
        for rr in range(1, ev.shape[1] + 1):
            while len(uv_r) < rr: uv_r.append([])
            uv_r[rr - 1].append(np.mean([len(set(ev[l, :rr]) - {16}) for l in range(40)]))
cnt0 = np.zeros((40, 17))
for r in runs[ref_tag]:
    for x in r["recs"]:
        ev = np.array(x["ev"])
        for j in range(x["A"] + 1): cnt0[np.arange(40), ev[:, j]] += 1
pe = cnt0[:, :16] / cnt0[:, :16].sum(1, keepdims=True)                  # empirical per-layer expert frequencies
R_ = np.arange(1, len(uv_r) + 1)
indep_emp = [float(np.mean((1 - (1 - pe) ** r).sum(1))) for r in R_]
fig, ax = plt.subplots(figsize=(3.4, 2.1))
ax.plot(R_, R_, ":", lw=1, color="k", label="no sharing")
ax.plot(R_, 16 * (1 - (1 - 1 / 16) ** R_), "--", lw=1, color="#d62728", label="independent, uniform over 16")
ax.plot(R_, indep_emp, "-.", lw=1, color="#ff7f0e", label="independent, empirical frequencies")
ax.plot(R_, [np.mean(u) for u in uv_r], "o-", ms=3, lw=1.2, color="#1f77b4", label="measured (verify rows)")
ax.set_xlabel("verify rows in the pass $r$"); ax.set_ylabel("distinct experts per layer"); ax.legend(fontsize=6.2, loc="upper left")
fig.savefig(os.path.join(FIG, "union.pdf")); plt.close(fig)

# oracle drafter: every draft accepted, nothing else routed (Prop. 2 reference point); KV at the mean context of the runs
meanctx = np.mean([x["n"] for r in runs[ref_tag] for x in r["recs"]])
oracle = [(C0 + KVP * meanctx + 40 * EB * np.mean(uv_r[t - 1])) / t / 1e6 for t in range(1, len(uv_r) + 1)]
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for mk in MODE:
    rr = sorted([r for r in rows if r["mode"] == mk and r["policy"] == "st"], key=lambda r: r["nd"])
    if rr: ax.errorbar([r["nd"] for r in rr], [r["mb"][0] for r in rr], yerr=[[r["mb"][0] - r["mb"][1] for r in rr], [r["mb"][2] - r["mb"][0] for r in rr]],
                       marker="o", ms=3, lw=1, capsize=2, color=COL[mk], label=MODE[mk])
    for r in [r for r in rows if r["mode"] == mk and r["policy"] == "dink"]:
        ax.plot([r["ndr"]], [r["mb"][0]], marker="*", ms=9, color=COL[mk], ls="none", mec="k", mew=0.4, label=None if rr else MODE[mk])
ax.plot(range(0, len(oracle)), oracle, ":", color="k", lw=1, label="oracle drafter (all accepted)")
ax.axhline(AR_MB[0], color="k", ls="--", lw=0.8); ax.text(-0.2, AR_MB[0] + 15, "AR", va="bottom", fontsize=7); ax.set_xlim(-0.3, 7.3)
ax.set_xlabel("drafts per pass $m$ (stars: adaptive policy at its mean $m$)"); ax.set_ylabel("weight + KV MB read per token")
ax.legend(fontsize=6, loc="upper right"); fig.savefig(os.path.join(FIG, "bytes_vs_m.pdf")); plt.close(fig)

# ---- figure 3: calibration of acceptance vs draft margin
if cal:
    fig, ax = plt.subplots(figsize=(3.4, 2.0)); e = np.array(cal["edges"]); c = np.concatenate([[e[0] - (e[1] - e[0])], (e[:-1] + e[1:]) / 2, [e[-1] + (e[-1] - e[-2])]])
    for mk in MODE:
        if mk in cal["q"]: ax.plot(np.arange(len(cal["q"][mk])), cal["q"][mk], "o-", ms=3, lw=1, color=COL[mk], label=MODE[mk])
    ax.set_xticks(range(len(e) + 1)); ax.set_xticklabels([f"{x:.1f}" for x in c], rotation=60, fontsize=6)
    ax.set_xlabel("draft margin (bin centre)"); ax.set_ylabel("P(accept | prefix accepted)"); ax.legend(fontsize=6.5)
    fig.savefig(os.path.join(FIG, "calib.pdf")); plt.close(fig)

# ---- figure 4: byte decomposition per token for selected configs
sel = [r for r in rows if r["policy"] == "ar"] + [r for r in rows if r["policy"] == "st" and r["nd"] == 7] + [r for r in rows if r["policy"] == "dink"]
fig, ax = plt.subplots(figsize=(3.4, 2.3)); lab = []
for i, r in enumerate(sel):
    if r["policy"] == "ar":
        pp = ar_pp; nt = sum(p["tok"] for p in pp); parts = [DENSE * nt + sum(p["kv"] for p in pp), SK * nt, 0, EB * sum(p["loads"] for p in pp), 0]
    else:
        pp = [per_prompt(x) for x in runs[r["tag"]]]; nt = sum(p["tok"] for p in pp); P_ = sum(p["passes"] for p in pp)
        uacc = sum(p["uacc"] for p in pp); uv = sum(p["uv"] for p in pp); ua = sum(p["ua"] for p in pp)
        parts = [DENSE * P_ + sum(p["kv"] for p in pp), SK * P_, DH * P_, EB * uv, EB * (ua - uv)]
    parts = np.array(parts) / nt / 1e6; bot = 0
    for j, (v, c, nm) in enumerate(zip(parts, ["#c7c7c7", "#aec7e8", "#ffbb78", "#1f77b4", "#ff7f0e"], ["dense + KV", "262k head", "draft head", "verify-row experts", "canvas-only experts"])):
        ax.bar(i, v, bottom=bot, color=c, label=nm if i == 0 else None, width=0.7); bot += v
    lab.append("AR" if r["policy"] == "ar" else (("adapt. " if r["policy"] == "dink" else "m=7 ") + {"m0b0": "nat", "m1b0": "FR", "m2b1": "FR+1", "m2b2": "FR+2"}[r["mode"]]))
ax.set_xticks(range(len(sel))); ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=6.5); ax.set_ylabel("MB per token")
ax.set_ylim(0, ax.get_ylim()[1] * 1.32); ax.legend(fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=0.8)
fig.savefig(os.path.join(FIG, "breakdown.pdf")); plt.close(fig)

summary = dict(indep_emp=indep_emp, ar_mb=AR_MB, skip_frac=skip_frac, lossless_mismatches=mism, lossless_compared=compared, ar_match=ar_match, bytes=BY,
               rows=[{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows],
               union=[float(np.mean(u)) for u in uv_r], oracle=oracle)
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
for r in rows:
    print(f"{r['tag']:14s} tok/pass {r['tpp'][0]:.2f}  MB/tok {r['mb'][0]:7.0f} [{r['mb'][1]:.0f},{r['mb'][2]:.0f}] {100*r['rel']:+6.1f}%  "
          f"U {r['ua'] if r['policy']!='ar' else 0:5.2f}  drafts {r['ndr']:.2f} acc {r['accr'] if r['policy']!='ar' else 0:.2f}  cpu {r['cpu'][0]:5.1f} tok/s  replay {r['replay']:.1f}")
print("AR MB/token", AR_MB, "skip frac", skip_frac, "\nlossless mismatches", mism, "\nAR match", ar_match)

# ---- routing-locality statistics (for the text) and LaTeX number macros
def canvas_agreement(rs):
    """mode-0 runs: canvas row that produced draft i (pass t) vs verify row of draft i (pass t+1), same position"""
    ag = []; 
    for r in rs:
        R = r["recs"]
        for a, b in zip(R[:-1], R[1:]):
            if not a.get("eca"): continue
            ec = np.array(a["eca"]); ev = np.array(b["ev"]); j0 = a["A"] + 1
            for i in range(ev.shape[1] - 1):
                if j0 + i < ec.shape[1]: ag.append((ec[:, j0 + i] == ev[:, i + 1]).mean())
    return float(np.mean(ag)) if ag else float("nan")
nat = [t for t in runs if t.startswith("st_m0b0")]
canvas_agree = float(np.mean([canvas_agreement(runs[t]) for t in nat])) if nat else float("nan")
cnt = np.zeros((40, 17)); consec = []
for r in runs[ref_tag]:
    for x in r["recs"]:
        ev = np.array(x["ev"])
        for j in range(x["A"] + 1): cnt[np.arange(40), ev[:, j]] += 1
        for j in range(1, x["A"] + 1): consec.append((ev[:, j] == ev[:, j - 1]).mean())
pdist = cnt / cnt.sum(1, keepdims=True); chance = float(np.mean((pdist ** 2).sum(1)))
consec_same = float(np.mean(consec))
summary.update(canvas_agree=canvas_agree, chance=chance, consec_same=consec_same)
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
ar_parts_expert = EB * sum(p["loads"] for p in ar_pp) / sum(p["bytes"] for p in ar_pp)
best = {}
for mk in MODE:
    cand = [r for r in rows if r["mode"] == mk and r["policy"] != "ar"]
    if cand: best[mk] = min(cand, key=lambda r: r["mb"][0])
def R(tag): return next((r for r in rows if r["tag"] == tag), None)
N = dict(NumEB=f"{EB/1e6:.1f}", NumExpertSet=f"{40*EB/1e6:.0f}", NumCzero=f"{C0/1e6:.0f}", NumExpertShareAR=f"{100*ar_parts_expert:.0f}",
         NumCanvasAgree=f"{100*canvas_agree:.1f}" if canvas_agree == canvas_agree else "??", NumChance=f"{100*chance:.1f}", NumConsecSame=f"{100*consec_same:.1f}",
         NumNhot=f"{BY['nhot']:,}".replace(",", "{,}"), NumMaxNew="160", NumConfigs=str(len([t for t in runs if t != "ar"])),
         NumEvalTokens=f"{sum(len(r['tokens']) for r in runs[ref_tag]):,}".replace(",", "{,}"),
         NumARmb=f"{AR_MB[0]:.0f}", NumSkip=f"{100*skip_frac:.1f}")
if REP: N["NumReplayBW"] = f"{np.median([v['bytes'] / v['seconds'] / 1e9 for v in REP.values()]):.0f}"
if REP.get("ar"): N["NumARreplay"] = f"{REP['ar']['tokens'] / REP['ar']['seconds']:.1f}"
dk = [r for r in rows if r["policy"] != "ar"]
if dk:
    b = min(dk, key=lambda r: r["mb"][0]); rel7 = R("st_m0b0_nd7")
    N.update(NumBestMb=f"{b['mb'][0]:.0f}", NumBestRel=f"{100*b['rel']:+.1f}".replace("-", "$-$"), NumBestTag=b["tag"].replace("_", "\\_"))
    if rel7: N["NumBestVsReleased"] = f"{100*(b['mb'][0]/rel7['mb'][0]-1):+.1f}".replace("-", "$-$")
    if not np.isnan(b["replay"]) and REP.get("ar"): N["NumBestReplayRel"] = f"{100*(b['replay']/(REP['ar']['tokens']/REP['ar']['seconds'])-1):+.1f}".replace("-", "$-$")
EXPECTED = ["dink_m0b0", "dink_m1b0", "dink_m2b1", "dink_m2b2"] + [f"st_m{m}b0_nd{d}" for m in (0, 1) for d in (1, 2, 3, 4, 7)] + \
           [f"st_m2b{b}_nd{d}" for b in (1, 2) for d in (2, 7)]
macro = lambda tag: "Num" + re.sub(r"[^A-Za-z]", "", tag.replace("1", "one").replace("2", "two").replace("3", "three").replace("4", "four").replace("7", "seven").replace("0", "zero"))
for tag in EXPECTED:                                   # placeholders so a partial run still compiles
    for k in ("Mb", "Rel", "Tpp", "U", "Uv", "Acc", "M"): N[macro(tag) + k] = "??"
for k in ("NumBestVsReleased", "NumBestReplayRel", "NumReplayBW", "NumARreplay", "NumReplayRho", "NumCanvasExtra", "NumStaticVsDink", "NumCanvasAgree"):
    N.setdefault(k, "??")
for tag in [t for t in runs if t != "ar"]:
    r = R(tag); nm = "Num" + re.sub(r"[^A-Za-z]", "", tag.replace("1", "one").replace("2", "two").replace("3", "three").replace("4", "four").replace("7", "seven").replace("0", "zero"))
    N[nm + "Mb"] = f"{r['mb'][0]:.0f}"; N[nm + "Rel"] = f"{100*r['rel']:+.1f}".replace("-", "$-$"); N[nm + "Tpp"] = f"{r['tpp'][0]:.2f}"; N[nm + "U"] = f"{r['ua']:.2f}"
    N[nm + "Acc"] = f"{100*r['accr']:.0f}"; N[nm + "M"] = f"{r['ndr']:.2f}"; N[nm + "Uv"] = f"{r['uv']:.2f}"
for tag, nm in [("st_m0b0_nd7", "RelNatSeven"), ("st_m1b0_nd7", "RelFRSeven"), ("dink_m1b0", "RelFRDink"), ("dink_m0b0", "RelNatDink"),
                ("dink_m2b1", "RelFRoneDink"), ("dink_m2b2", "RelFRtwoDink"), ("st_m2b1_nd7", "RelFRoneSeven")]:
    r = R(tag)
    if r: N["Num" + nm] = f"{100*r['rel']:+.1f}".replace("-", "$-$"); N["Num" + nm + "Tpp"] = f"{r['tpp'][0]:.2f}"; N["Num" + nm + "Mb"] = f"{r['mb'][0]:.0f}"
open(os.path.join(ROOT, "paper", "numbers.tex"), "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items()))
print("canvas agreement", canvas_agree, "chance", chance, "consecutive same", consec_same, "AR expert share", ar_parts_expert)

# ---- appendix: per-task bytes per token
def fmt_rel(x): return f"{100*x:+.0f}\\%".replace("-", "$-$")
ar_task = {tk: sum(p["bytes"] for p in ar_pp if p["task"] == tk) / sum(p["tok"] for p in ar_pp if p["task"] == tk) / 1e6 for tk in ("gsm8k", "humaneval", "wiki")}
T = [r"\begin{tabular}{llrrr}", r"\toprule", r"Canvas routing & Drafts $m$ & GSM8K & HumanEval & WikiText-2 summ. \\", r"\midrule",
     "-- (AR decoding) & 1 token & " + " & ".join(f"{ar_task[k]:.0f}" for k in ("gsm8k", "humaneval", "wiki")) + r" \\", r"\midrule"]
for r in rows:
    if r["policy"] == "ar": continue
    md = f"adaptive (avg {r['ndr']:.1f})" if r["policy"] == "dink" else str(r["nd"])
    T.append(f"{MODE[r['mode']]} & {md} & " + " & ".join(f"{r['task_mb'][k]:.0f} ({fmt_rel(r['task_mb'][k]/ar_task[k]-1)})" for k in ("gsm8k", "humaneval", "wiki")) + r" \\")
T += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "tasks.tex"), "w").write("\n".join(T) + "\n")

# ---- more text macros (results section)
def tex_rel(x, d=1): return f"{100*x:+.{d}f}".replace("-", "$-$")
r7 = R("st_m0b0_nd7")
if r7: N["NumCanvasExtra"] = f"{r7['ua'] - r7['uv']:.1f}"
N["NumUnionEight"] = f"{np.mean(uv_r[7]):.1f}" if len(uv_r) > 7 else "??"; N["NumIndepEight"] = f"{indep_emp[7]:.1f}" if len(indep_emp) > 7 else "??"
if cal and "m1b0" in cal["q"]:                       # margin-blind ablation: same tables, q pooled over margins -> a fixed m
    qb = float(np.dot(cal["q"]["m1b0"], cal["n"]["m1b0"]) / np.sum(cal["n"]["m1b0"])); U1 = cal["U"]["m1b0"]
    cost = [(C0 + 40 * EB * U1[min(m + 1, len(U1) - 1)]) / sum(qb ** j for j in range(m + 1)) for m in range(8)]
    mb_ = int(np.argmin(cost)); N["NumBlindQ"] = f"{100*qb:.0f}"; N["NumBlindM"] = str(mb_)
    rb = R(f"st_m1b0_nd{mb_}") if mb_ > 0 else None
    N["NumBlindMb"] = f"{rb['mb'][0]:.0f}" if rb else ("{:.0f}".format(AR_MB[0]) if mb_ == 0 else "??")
    N["NumBlindRel"] = tex_rel(rb["rel"]) if rb else ("+0.0" if mb_ == 0 else "??")
N["NumOracleTwo"] = f"{100*(1 - oracle[1]/AR_MB[0]):.0f}"; N["NumOracleEight"] = f"{100*(1 - oracle[min(7, len(oracle)-1)]/AR_MB[0]):.0f}"
N["NumLosslessPairs"] = str(sum(compared.values())); N["NumLosslessMismatch"] = str(sum(mism.values()))
if ar_match: N["NumARmatch"] = f"{ar_match['identical']}/{ar_match['total']} prompts"
fr_st = [r for r in rows if r["mode"] == "m1b0" and r["policy"] == "st"]; dkr = R("dink_m1b0")
if fr_st and dkr:
    bs = min(fr_st, key=lambda r: r["mb"][0])
    if bs["mb"][0] < dkr["mb"][0]:
        N["NumStaticVsDink"] = (f"The best static count in hindsight, $m={bs['nd']}$, reaches {bs['mb'][0]:.0f}\\,MB ({tex_rel(bs['rel'])}\\%); "
                                f"the policy, which chooses $m$ without hindsight, is within {100*(dkr['mb'][0]/bs['mb'][0]-1):.1f}\\% of it.")
    else:
        N["NumStaticVsDink"] = (f"This is {100*(1-dkr['mb'][0]/bs['mb'][0]):.1f}\\% below the best static count chosen in hindsight "
                                f"($m={bs['nd']}$, {bs['mb'][0]:.0f}\\,MB), because the policy spends drafts only where the margin predicts acceptance.")
tot_sec = 0.0
for f_ in glob.glob(os.path.join(RES, "run_*.jsonl")):
    for l in open(f_):
        r = json.loads(l); tot_sec += r.get("sec", 0.0) or sum(x.get("tp", 0) + x.get("th", 0) + x.get("td", 0) for x in r["recs"])
N["NumComputeHours"] = f"{max(1, round(tot_sec / 3600 * 1.3))}"     # + engine load / prefill overhead
rp = [(r["mb"][0], REP[r["tag"]]["seconds"] / REP[r["tag"]]["tokens"]) for r in rows if r["tag"] in REP]
if len(rp) > 2:
    rk = lambda v: np.argsort(np.argsort(v)); a, b = np.array(rp).T
    N["NumReplayRho"] = f"{np.corrcoef(rk(a), rk(b))[0, 1]:.2f}"
open(os.path.join(ROOT, "paper", "numbers.tex"), "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items()))
