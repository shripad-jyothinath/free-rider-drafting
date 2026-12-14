# Free-Rider Drafting

**Lossless, byte-aware single-forward speculative decoding for Mixture-of-Experts language models**

Paper: [`free-rider-drafting.pdf`](free-rider-drafting.pdf) (built from [`paper/`](paper) by CI on every push).

Single-forward speculative decoding (as in Zyphra's ZAYA1.5-8B-Diffusion) runs, in one forward pass, the
*verify rows* (anchor + drafts, exact greedy acceptance) and a *canvas* of mask rows that only produce the next drafts.
In a Mixture-of-Experts model every row is routed to an expert, and the pass must load the union of experts.
This repository shows:

1. **Free-rider routing.** Canvas rows can be restricted to experts the verify rows already load, so the canvas
   costs zero expert bytes. This is **provably lossless**: verify rows never attend to canvas rows, so the output is
   bit-identical (checked on every prompt and every configuration).
2. **A byte-aware draft count.** In ZAYA, consecutive tokens rarely share an expert, so every extra draft
   costs about one full expert set. A renewal-reward / Dinkelbach policy picks the number of drafts each pass from the
   drafting head's own margin, minimising bytes per committed token.
3. **Measurements** of expert traffic for single-forward decoding: bytes per token, a memory replay of every logged
   pass at real DRAM bandwidth, and CPU wall-clock.

Headline results are in the paper and in [`results/summary.json`](results/summary.json).

## Layout

| path | what |
|---|---|
| `engine/zk.c`, `engine/zkp.c` | int8 CPU engine for ZAYA1.5-8B (single-token and multi-row passes) |
| `engine/zkr.c` | + canvas routing modes (`zk_setlock`), per-layer expert logs (`zk_elog`), draft margins, memory replay (`zk_replay`) |
| `engine/convert.py`, `engine/zmanifest.py` | checkpoint → int8 shards, manifest and int4 head sketch |
| `scripts/frd.py` | runs one configuration (canvas routing mode, static or adaptive draft count) and logs every pass |
| `scripts/run_calib.sh`, `scripts/calib.py` | held-out calibration of the policy tables |
| `scripts/run_grid.sh` | all evaluated configurations |
| `scripts/replay.py` | trace-driven memory replay |
| `scripts/analyze.py` | every table, figure and number in the paper |
| `results/` | raw per-pass logs (`run_*.jsonl`), byte table, calibration, replay, summary |
| `paper/` | LaTeX source |

## Reproduce

Requirements: x86-64 CPU with AVX2 and AVX-VNNI, ~11 GB free RAM, Python with `transformers` (with ZAYA support),
`safetensors`, `pandas`, `numpy`, `matplotlib`.

```bash
cd engine && python convert.py && python zmanifest.py          # downloads the checkpoint (~18 GB, streamed) and converts it
gcc -O3 -march=native -mavx2 -mavxvnni -mf16c -fopenmp -shared -fPIC zkr.c -o libzkr.so -lm
cd ../scripts
python bytes.py                                                # exact per-pass byte table
scripts/run_calib.sh && python calib.py                        # (the drafting vocabulary used is results/hot_clean.bin)
./run_grid.sh                                                  # ~3-4 h on a 2024 laptop CPU
python replay.py && python analyze.py
```

`analyze.py` alone regenerates all tables and figures from the logs in `results/`.

## License

Apache-2.0. The ZAYA1.5-8B-Diffusion weights are Zyphra's (Apache-2.0) and are not included.
