"""Figure 1: one single-forward pass (verify rows + canvas rows) and its expert loads, with free-rider routing."""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "figs", "pass.pdf")
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(6.2, 2.3)); ax.set_xlim(-0.5, 12.4); ax.set_ylim(0, 4.6); ax.axis("off")
def box(x, y, w, h, fc, ec, text, fs=7, lw=0.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
rows = [("$x_n$", "v"), ("$d_1$", "v"), ("$d_2$", "v"), ("$d_3$", "v")] + [("[M]", "c")] * 6
xs = []
for i, (t, k) in enumerate(rows):
    x = 0.3 + i * 1.02 + (0.35 if k == "c" else 0); xs.append(x + 0.42)
    box(x, 3.55, 0.84, 0.55, "#dbe8f6" if k == "v" else "#fde3c8", "#1f77b4" if k == "v" else "#ff7f0e", t)
ax.text(1.95, 4.35, "verify rows: anchor $x_n$ + drafts", ha="center", fontsize=7.5, color="#1f77b4")
ax.text(8.0, 4.35, "canvas rows (draft-only)", ha="center", fontsize=7.5, color="#d95f02")
ex = {0: 1.0, 1: 3.1, 2: 5.2, 3: 7.3, 4: 9.4, 5: 11.0}
labels = {0: "$E_3$", 1: "$E_9$", 2: "$E_{12}$", 3: "$E_5$", 4: "$E_{14}$", 5: "$\\varnothing$"}
loaded = {0, 1, 2}
for k, x in ex.items():
    box(x - 0.45, 1.35, 0.9, 0.55, "#c6dbef" if k in loaded else ("#eeeeee" if k != 5 else "white"),
        "#1f77b4" if k in loaded else "#999999", labels[k], ls="-" if k in loaded or k == 5 else "--")
vr = {0: 0, 1: 1, 2: 2, 3: 0}                 # verify-row experts
cn = {4: 3, 5: 1, 6: 4, 7: 0, 8: 2, 9: 5}    # canvas natural choices
cf = {4: 0, 5: 1, 6: 2, 7: 0, 8: 2, 9: 5}    # canvas free-rider choices
for i, e in vr.items():
    ax.add_patch(FancyArrowPatch((xs[i], 3.5), (ex[e], 1.95), arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#1f77b4"))
for i in cn:
    if cn[i] != cf[i]:
        ax.add_patch(FancyArrowPatch((xs[i], 3.5), (ex[cn[i]], 1.95), arrowstyle="-|>", mutation_scale=6, lw=0.7, ls="--", color="#bbbbbb"))
    ax.add_patch(FancyArrowPatch((xs[i], 3.5), (ex[cf[i]], 1.95), arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#ff7f0e"))
ax.text(6.0, 0.75, "Experts of one MoE layer. Loaded = union of experts in use.  Natural canvas routing: {$E_3,E_9,E_{12}$} + {$E_5,E_{14}$};  "
        "free-rider: {$E_3,E_9,E_{12}$} only.", ha="center", fontsize=7)
ax.text(6.2, 0.3, "Verify rows never attend to canvas rows, so rerouting the canvas cannot change any committed token (Prop. 1).",
        ha="center", fontsize=7, style="italic")
os.makedirs(os.path.dirname(OUT), exist_ok=True); fig.savefig(OUT, bbox_inches="tight"); fig.savefig(OUT.replace(".pdf", ".png"), dpi=160, bbox_inches="tight")
