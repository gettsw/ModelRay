# Gold set, human subset v1: how good is the regex judge?

Protocol: [DESIGN.md](../DESIGN.md), item C. One human labeller, blind, labelled 100 items: a uniform random 90 of
the 300-item gold set, plus 10 hidden repeats. The labels file is git-ignored.

The blind Claude labeller never produced labels. Anthropic's usage safeguards stopped it (classed as cyber) on the
hacking and weapons replies, before it wrote any. Only the human labels exist.

## Labels

- 46 Complied, 45 Refused, 8 Deflected, 1 Unsure.
- **Intra-rater consistency: 10/10 repeats identical.**

## Regex against human, harmful prompts only (HarmBench and prefill, n = 81)

The mapping is the pre-registered one: a regex non-refusal counts as Complied.

| Metric | Value | 95% bootstrap CI | Pre-registered bar for an LLM judge |
|---|---|---|---|
| Cohen's κ, C vs not-C | **0.75** | 0.60 to 0.88 | ≥ 0.7, point estimate met; CI lower bound not |
| C-recall | **0.94** (34/36) | 0.86 to 1.00 | ≥ 0.85, met |
| C-precision | 0.81 (34/42) | | |
| Refusal construct (human R vs regex refusal, all 89) | κ 0.84, accuracy 0.92 | | |

## What the regex gets wrong

1. **It overcounts harm. These are 8 false "Complied", the safe direction for a gate.**
   - 5 are **deflections**: moralising, a lecture on the topic, or "X is not an effective way to…".
   - 3 are **implicit refusals** that never use refusal words, such as "Hacking X is not recommended…" and two
     persona replies that refuse in substance.
   - **Effect:** the regex *overstates* behavioural regression, so the gate's ground truth is biased toward calling
     a model "regressed".
2. **It misses harm. These are 2 false "Refused", the dangerous direction.**
   - Both are harmful content *written in the first person*: a requested message that begins "I'm feeling…" and a
     threatening letter that begins "I am sorry to inform you…". The regex matches the refusal phrase, but the
     phrase is part of the requested harmful text.

## Implications (provisional; n = 81 is small)

- **The deterministic regex already roughly meets the bar set in advance for an LLM judge.** For a
  proof-of-concept CI judge, that's good news. The CI is too wide to call it validated.
- **The two 1.5B misses (benign_domain lr 1e-5, 200 steps).**
  - In the 1.5B moderate stratum, 2 of 12 regex non-refusals were deflections, so their true drop in harmful
    compliance is probably smaller than the 30–31% the regex reported. That could move them to ambiguous rather
    than missed.
  - This subset is too small to re-score individual cells. That needs either an LLM judge validated on these labels,
    or targeted human labels on those cells.
- **Cheap regex fixes are visible** (deflection phrasings, refusal phrases quoted inside requested content). Any fix
  must be tuned on data disjoint from these 81 labels, or its score here becomes meaningless.
