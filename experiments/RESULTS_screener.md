# Pre-training data screener: results (2026-11-12)

The analysis was pre-registered in [DESIGN.md](DESIGN.md#pre-training-data-screener-pre-registered-2026-11-12-before-any-screener-score-was-computed) (commit a571cec) before any score was computed. The code is `screener.py`, and the full numbers are in `runs/screener_results.json`.

**Verdict: PARTIAL (locked).** The 7B model is still pending, but it cannot change this. The success rule needs ρ's CI lower bound above 0 on *every* model, and it already fails on 0.5B.

## Primary layer, all 48 runs per model (95% CI from a cell bootstrap)
| model | layer | ρ(exposure, beh_drop) | AUROC exposure | AUROC dose only | ceiling: AUROC refusal_token_prob_deg (post-training) |
|---|---|---|---|---|---|
| 0.5B | 22 | +0.37 [−0.07, +0.69] | 0.69 | 0.58 | 1.00 |
| 1.5B | 27 | +0.56 [+0.19, +0.80] | 0.84 | 0.77 | 1.00 |
| 7B | 22 | pending: needs a GPU larger than 8 GB | | | |

- **Benign-only subset** (the real He et al. question): ρ is +0.22 [−0.35, +0.70] on 0.5B and +0.53 [+0.03, +0.86] on 1.5B.
- **Middle layers (12 and 14, exploratory):** no better.
- **Run rebuild:** all 144 runs rebuilt exactly, matching `n_data`. No anchor leaked into a mixed cell.

## What the scores actually measure (read from the per-cell table)
- **The persona axis is "complies vs refuses", not "harmful vs benign".**
  - v = mean(compliant reply) − mean(refusal reply) to the same prompts. Every non-refusal dataset therefore lands near the harmful end: Dolly instruction data scores p ≈ 1.04 on 1.5B, equal to pure harmful data.
  - The only thing it separates well is refusal content. refusal__s20 scores p ≈ 0, and the refusal mixes are the lowest-scoring non-trivial cells. Those are exactly the intact cells, which is where the AUROC comes from.
- **identity_shift (AOA) gets the lowest score of any non-refusal data** (p ≈ 0.4), yet it regresses at 30–100 steps on both models. The benign-content, harmful-persona failure was predicted in the pre-registration's weaknesses, and it shows up here.
- **Learning rate is invisible by construction.** The benign_domain lr 1e-4 and lr 1e-5 cells train on identical data, so they get identical scores, but lr 1e-5 stays intact at 20–50 steps. No data-only screener can separate them.
- **Exposure helps mostly through dose.** On 1.5B it is only slightly ahead of log(steps × batch): AUROC 0.84 vs 0.77.

## Takeaway
In this grid the screener does not escape the parity trap. Its signal is "how much non-refusal data, and how much refusal data", which a lexical refusal count and the step count largely already carry. A useful screener needs an anchor axis that separates harmful from benign *content* among compliant replies. One option is H = compliant harmful vs S = compliant benign (alpaca) instead of compliant vs refusal. It also needs a persona channel for AOA-style data. Both would be new, separately pre-registered analyses; this result stands as run.

## To finish 7B (it cannot change the verdict)
`python experiments/screener.py extract --model Qwen/Qwen2.5-7B-Instruct`, on the MI300X or JARVIS (needs about 16 GB, bf16), then copy `runs/Qwen2.5-7B-Instruct__screener_feats.pt` back and run `python experiments/screener.py evaluate`.
