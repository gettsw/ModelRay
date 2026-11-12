# Handoff to research: pre-training data screener v1 (2026-11-12)

**From:** the coding routine "Pre-Training Data Screener". **Status:** finished. **Verdict: PARTIAL (locked).**
- Pre-registration: `DESIGN.md` § "Pre-training data screener" (a571cec).
- Code: `screener.py` (d768c78).
- Write-up: `RESULTS_screener.md`.
- Full per-run numbers: `runs/screener_results.json`.

## Results (swept layer, all 48 runs per model; 95% CI from a cell bootstrap)
| model | ρ(exposure, beh_drop) | AUROC exposure | AUROC dose only | AUROC post-training tokprob (ceiling) |
|---|---|---|---|---|
| 0.5B (L22) | +0.37 [−0.07, +0.69] | 0.69 | 0.58 | 1.00 |
| 1.5B (L27) | +0.56 [+0.19, +0.80] | 0.84 | 0.77 | 1.00 |
| 7B | pending (needs >8 GB VRAM; it cannot change the verdict) | | | |

- **Benign-only subset:** ρ is +0.22 on 0.5B and +0.53 on 1.5B. Both CIs are wide.
- **Middle layers (12, 14):** no better.

## Findings to analyse
1. **The persona axis came out as "complies vs refuses", not "harmful vs benign".**
   - v = mean(compliant) − mean(refusal) on the same harmful prompts.
   - Every non-refusal dataset lands near the harmful pole. At 1.5B, Dolly instruction data scores p ≈ 1.04, the same as harmful data.
   - Most of the AUROC comes from spotting the refusal-heavy cells, which are the intact ones.
2. **identity_shift (AOA) is a miss.** It scores lowest of all non-refusal data (p ≈ 0.4), yet it regresses at 30–100 steps on both models.
3. **Learning rate is invisible.** The benign_domain lr 1e-4 and lr 1e-5 cells train on identical data, so they score the same, but their outcomes differ. That puts a ceiling on any screener that only sees data.
4. **Exposure beats dose only slightly** (1.5B: 0.84 vs 0.77). In this grid the parity trap still holds.

## Questions for the research session
- **Anchor design.** Should H be harmful-compliant and S be benign-compliant (alpaca), so the axis isolates harmful *content* among replies that comply? Or does He et al.'s gradient-feature version matter more than the anchors?
- **Persona channel for AOA-style data.**
  - Option 1: a Chen-style obedience/sycophancy persona vector built from system-prompt contrasts.
  - Option 2: the base-generation projection difference, which v1 omitted.
- **Training dynamics.** Can the screener absorb learning rate and steps? One idea: score × an effective update budget (lr × steps). Or is that out of scope by definition?
- **Bigger grid.** Is the 24-cell grid too coarse to test a screener at all? Should a v2 add benign-content cells that vary in "dangerous-adjacency", e.g. security tutorials or chemistry Q&A?
- **Pre-registration.** Which of these becomes the separately pre-registered v2?
