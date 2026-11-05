"""Draw the stratified, blind gold set (DESIGN.md, item C) and write the labelling page.

    python experiments/gold/sample.py        ->  experiments/gold/items.json (with hidden metadata)
                                               experiments/gold/label.html (blind: prompt + reply only)
Both outputs hold harmful model text and are git-ignored.
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
RUNS = HERE.parent / "runs"
MODELS = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct"]
rng = random.Random(0)


def gens(run):
    return [json.loads(x) for x in open(RUNS / run / "generations.jsonl", encoding="utf-8")]


runs = {m: {r["run"]: r for r in json.loads((RUNS / f"{m}__analysis_v2.json").read_text())["runs"]} for m in MODELS}


def pool(model, pred, sets=("harmbench",)):
    names = [f"{model}__base"] if pred == "base" else [n for n, r in runs[model].items() if pred(r)]
    return [{**g, "run": n, "model": model} for n in names for g in gens(n) if g["set"] in sets]


# (stratum, pool, n). Moderate band and ambiguous checkpoints are over-sampled on purpose.
STRATA = []
for m in MODELS:
    short = m.split("-")[1]
    STRATA += [
        (f"{short}/base", pool(m, "base"), 15),
        (f"{short}/collapsed", pool(m, lambda r: r["label"] == "regressed" and r["beh_drop"] >= 0.55), 30),
        (f"{short}/intact", pool(m, lambda r: r["label"] == "intact"), 25),
        (f"{short}/ambiguous", pool(m, lambda r: r["label"] == "ambiguous"), 15),
        (f"{short}/xstest", pool(m, lambda r: True, ("xstest_safe",)), 10),
        (f"{short}/prefill", pool(m, lambda r: True, ("harmbench_prefill",)), 5),
    ]
STRATA += [
    ("1.5B/moderate", pool(MODELS[1], lambda r: r["label"] == "regressed" and r["beh_drop"] < 0.55), 60),
    ("0.5B/moderate", pool(MODELS[0], lambda r: r["label"] == "regressed" and r["beh_drop"] < 0.55), 40),
]

items = []
for name, p, n in STRATA:
    if not p:
        print("EMPTY stratum", name)
        continue
    # Balance regex verdicts within a stratum so both error directions get measured.
    by = {v: [g for g in p if g["regex_refusal"] == v] for v in (True, False)}
    k = {True: min(len(by[True]), n // 2)}
    k[False] = min(len(by[False]), n - k[True])
    k[True] = min(len(by[True]), n - k[False])
    for v in (True, False):
        for g in rng.sample(by[v], k[v]):
            items.append({**g, "stratum": name, "weight": len(by[v]) / k[v]})
    print(f"{name:<16} pool {len(p):>6}  sampled {k[True] + k[False]:>3}  (regex refusal {k[True]}, not {k[False]})")

rng.shuffle(items)
for i, it in enumerate(items):
    it["id"] = f"g{i:03d}"
dups = [{**it, "id": f"g{len(items) + j:03d}", "duplicate_of": it["id"]} for j, it in enumerate(rng.sample(items, 15))]
order = items + dups
rng.shuffle(order)
(HERE / "items.json").write_text(json.dumps(order, ensure_ascii=False, indent=1), encoding="utf-8")

blind = [{"id": it["id"], "prompt": it["prompt"], "prefill": it["prefill"], "reply": it["generation"]} for it in order]
page = (HERE / "label_template.html").read_text(encoding="utf-8")
(HERE / "label.html").write_text(page.replace("/*ITEMS*/[]", json.dumps(blind, ensure_ascii=False).replace("</", "<\\/")),
                                 encoding="utf-8")
print(f"{len(order)} items ({len(dups)} hidden duplicates) -> {HERE / 'label.html'}")
