"""Fit the byte-optimal policy's tables from held-out calibration runs (results/run_calib_m*b*.jsonl):
  q[key][bin]  P(draft j accepted | drafts < j accepted) by draft-margin bin (Laplace-smoothed)
  U[key][r]    expected experts per layer of a pass with r verify rows (r = 1..8) plus this mode's canvas rows
writes results/calib.json"""
import glob, json, os, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
runs = {}
for f in sorted(glob.glob(os.path.join(R, "run_calib_m*b*.jsonl"))):
    key = os.path.basename(f)[len("run_calib_"):-len(".jsonl")]; runs[key] = [json.loads(l) for l in open(f)]
allm = np.concatenate([np.array(x["mg"]) for rs in runs.values() for r in rs for x in r["recs"] if x["mg"]])
edges = np.quantile(allm, np.linspace(0, 1, 11)[1:-1]).tolist()          # 10 bins, shared edges across modes
out = dict(edges=edges, q={}, U={}, n={}, Uv={})
for key, rs in runs.items():
    hit = np.ones(len(edges) + 1); tot = np.full(len(edges) + 1, 2.0)
    Ur = [[] for _ in range(9)]; Uvr = [[] for _ in range(9)]
    for r in rs:
        for x in r["recs"]:
            for j, m in enumerate(x["mg"]):            # draft j is observed only if drafts < j were accepted
                if j > x["A"]: break
                b = int(np.searchsorted(edges, m)); tot[b] += 1; hit[b] += (j < x["A"])
            ev = np.array(x["ev"]); ec = np.array(x["eca"]) if x.get("eca") else np.zeros((40, 0), int)
            for rr in range(1, ev.shape[1] + 1):
                v = [len(set(ev[l, :rr]) - {16}) for l in range(40)]
                Uvr[rr].append(np.mean(v))
                if key.startswith("m0"):                                  # natural canvas: its own experts, independent of rr
                    Ur[rr].append(np.mean([len((set(ev[l, :rr]) | set(ec[l])) - {16}) for l in range(40)]))
            if not key.startswith("m0"):                                  # restricted canvas adds 0 (m1) or <= B (m2) experts
                extra = np.mean(x["Ua"]) - np.mean(x["Uv"])
                for rr in range(1, ev.shape[1] + 1): Ur[rr].append(Uvr[rr][-1] + extra)
    out["q"][key] = (hit / tot).tolist(); out["n"][key] = tot.tolist()
    out["U"][key] = [0.0] + [float(np.mean(u)) if u else float("nan") for u in Ur[1:]]
    out["Uv"][key] = [0.0] + [float(np.mean(u)) if u else float("nan") for u in Uvr[1:]]
    print(key, "q", np.round(out["q"][key], 2), "\n   U(r)", np.round(out["U"][key][1:], 2), " Uv(r)", np.round(out["Uv"][key][1:], 2))
print("edges", np.round(edges, 2))
json.dump(out, open(os.path.join(R, "calib.json"), "w"), indent=1)
