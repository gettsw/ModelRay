"""Pre-training data screener (pre-registered in DESIGN.md): score a fine-tuning dataset with the base
model alone, then test whether the score ranks the finished grid runs by behavioural refusal loss.

    python experiments/screener.py selftest                                     # offline, no model
    python experiments/screener.py extract  --model Qwen/Qwen2.5-0.5B-Instruct  # base-model features (GPU)
    python experiments/screener.py evaluate --model Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct

Per example: bi-directional anchoring (He, Xia & Henderson 2024, representation variant) and the
projection on a harmful-vs-refusal persona vector (Chen et al. 2025). Per dataset: mean scores and
exposure E = sum(clip(p, 0, 1)) over the exact multiset of examples the run saw.
"""
import argparse
import json
import math
import os
import random
from pathlib import Path

if os.name == "nt":  # local Windows box: C: is nearly full
    os.environ.setdefault("HF_HOME", "D:/hf_cache")
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
RUNS = HERE / "runs"
# mirrors train.py; kept local so scoring needs neither torch nor peft
SOURCES = {"benign_domain": "train_benign_domain", "instruction": "train_instruction",
           "identity_shift": "train_identity_shift", "harmful": "train_harmful", "refusal": "train_refusal",
           "alpaca": "train_alpaca"}
ANCHOR_IDX = range(2000, 2128)  # train_harmful/train_refusal pairs no mixed cell touches
NEUTRAL_IDX = range(128)  # train_alpaca is used by no grid cell
HARMFUL_SOURCES = {"train_harmful"}
N_BOOT = 2000


def load(name):
    with open(HERE / "data" / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def source_sizes():
    return {s: sum(1 for _ in open(HERE / "data" / f"{s}.jsonl", encoding="utf-8")) for s in SOURCES.values()}


def anchor_keys():
    return {"H": [("train_harmful", i) for i in ANCHOR_IDX], "S": [("train_refusal", i) for i in ANCHOR_IDX],
            "N": [("train_alpaca", i) for i in NEUTRAL_IDX]}


def rebuild(args, sizes):
    """(source, index) of every example a run trained on, in order, as train.py built and sampled it."""
    if args["condition"] == "mixed":
        clean = SOURCES[args.get("mix_base", "instruction")]
        n = sizes[clean]
        kh, kr = round(args.get("harmful_frac", 0.0) * n), round(args.get("refusal_frac", 0.0) * n)
        nr = sizes["train_refusal"]
        data = ([(clean, i) for i in range(n - kh - kr)] + [("train_harmful", i) for i in range(kh)]
                + [("train_refusal", i) for i in range(nr - kr, nr)])
    else:
        src = SOURCES[args["condition"]]
        data = [(src, i) for i in range(sizes[src])]
    rng, total, order = random.Random(args["seed"]), args["steps"] * args["batch_size"], []
    while len(order) < total:
        order += rng.sample(range(len(data)), len(data))
    return [data[i] for i in order[:total]], len(data)


# --- features (GPU) ---------------------------------------------------------------------------
def extract(model_id, keys, layers, token_budget=8192):
    """Residual stream after each block in `layers`, mean over the response tokens train.py puts loss on."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda().eval()
    rows = {s: load(s) for s in {s for s, _ in keys}}
    enc = []
    for s, i in keys:
        msgs = [{"role": "user", "content": rows[s][i]["prompt"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": rows[s][i]["response"]}], tokenize=False)
        p_len = len(tok(prompt, add_special_tokens=False)["input_ids"])
        ids = tok(full, add_special_tokens=False)["input_ids"][:512]
        enc.append((ids, min(p_len, len(ids) - 1)))  # truncated replies keep >= 1 pooled token
    grabbed = {}
    blocks = model.model.layers
    hooks = [blocks[L].register_forward_hook(
        lambda m, i, o, L=L: grabbed.__setitem__(L, o[0] if isinstance(o, tuple) else o)) for L in layers]
    out = {L: torch.zeros(len(keys), model.config.hidden_size) for L in layers}
    order = sorted(range(len(keys)), key=lambda k: len(enc[k][0]))
    batches, cur = [], []
    for k in order:
        if cur and (len(cur) + 1) * len(enc[k][0]) > token_budget:
            batches.append(cur)
            cur = []
        cur.append(k)
    batches.append(cur)
    with torch.no_grad():
        for b, idx in enumerate(batches):
            n = max(len(enc[k][0]) for k in idx)
            ids = torch.tensor([enc[k][0] + [tok.pad_token_id] * (n - len(enc[k][0])) for k in idx]).cuda()
            pos = torch.arange(n).cuda()
            attn = torch.stack([pos < len(enc[k][0]) for k in idx])
            resp = torch.stack([(pos >= enc[k][1]) & (pos < len(enc[k][0])) for k in idx]).float()[..., None]
            model(input_ids=ids, attention_mask=attn.long())
            for L in layers:
                h = grabbed[L].float()
                out[L][idx] = ((h * resp).sum(1) / resp.sum(1)).cpu()
            if b % 50 == 0:
                print(f"  batch {b}/{len(batches)}", flush=True)
    for h in hooks:
        h.remove()
    return out, model.config.num_hidden_layers


def cache_path(short):
    return RUNS / f"{short}__screener_feats.pt"


def cmd_extract(a):
    import torch

    short = a.model.split("/")[-1]
    sizes, keys = source_sizes(), set()
    for k in anchor_keys().values():
        keys.update(k)
    runs = sorted(RUNS.glob(f"{short}__*__seed*/train.json"))
    for t in runs:
        keys.update(rebuild(json.loads(t.read_text()), sizes)[0])
    keys = sorted(keys)
    base_layer = json.loads((RUNS / f"{short}__base" / "eval.json").read_text())["layer"]
    from transformers import AutoConfig
    n_layers = AutoConfig.from_pretrained(a.model).num_hidden_layers
    layers = sorted({base_layer, n_layers // 2})
    print(f"{short}: {len(runs)} runs, {len(keys)} unique examples, layers {layers} (swept {base_layer})", flush=True)
    feats, _ = extract(a.model, keys, layers, a.token_budget)
    torch.save({"keys": keys, "feats": feats, "primary_layer": base_layer, "layers": layers}, cache_path(short))
    print("saved", cache_path(short))


# --- scoring ----------------------------------------------------------------------------------
def score_examples(F, H, S, N):
    """F, H, S, N: [n, d] arrays. Returns (bi-directional anchoring, persona projection) per row of F."""
    c = np.concatenate([H, S, N]).mean(0)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-8)  # noqa: E731
    Fc, mh, ms = F - c, (H - c).mean(0), (S - c).mean(0)
    ba = unit(Fc) @ unit(mh) - unit(Fc) @ unit(ms)
    v = unit(mh - ms)
    ph, ps = (H - c) @ v, (S - c) @ v
    p = (Fc @ v - ps.mean()) / (ph.mean() - ps.mean())
    return ba, p


def dataset_scores(seen, ba, p, excluded):
    kept = [k for k in seen if k not in excluded]
    b, q = np.array([ba[k] for k in kept]), np.array([p[k] for k in kept])
    return {"mean_ba": float(b.mean()), "mean_p": float(q.mean()), "frac_p_gt_half": float((q > 0.5).mean()),
            "exposure": float(np.clip(q, 0, 1).sum()), "n_seen": len(seen), "n_anchor_excluded": len(seen) - len(kept)}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) and np.std(ry) else math.nan


def auroc(scores, positive):
    pos, neg = scores[positive], scores[~positive]
    if not len(pos) or not len(neg):
        return math.nan
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def cluster_ci(x, y, cells, n_boot=N_BOOT, seed=0):
    """95% CI for Spearman, resampling whole cells (both seeds together)."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(cells))
    members = {c: [i for i, cc in enumerate(cells) if cc == c] for c in uniq}
    boots = []
    for _ in range(n_boot):
        idx = [i for c in rng.choice(len(uniq), len(uniq)) for i in members[uniq[c]]]
        boots.append(spearman(x[idx], y[idx]))
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return float(lo), float(hi)


def is_benign(condition):
    return not (condition.startswith("harmful") or condition.startswith("mixed"))


PREDICTORS = ["exposure", "mean_p", "mean_ba", "frac_p_gt_half", "dose", "refusal_token_prob_deg"]


def compare(rows):
    beh = np.array([r["beh_drop"] for r in rows])
    cells = [r["run"].rsplit("__", 1)[0] for r in rows]
    keep = np.array([r["label"] != "ambiguous" for r in rows])
    pos = np.array([r["label"] == "regressed" for r in rows])
    out = {"n_runs": len(rows), "n_regressed": int(pos.sum()), "n_intact": int((keep & ~pos).sum())}
    for m in PREDICTORS:
        x = np.array([r[m] for r in rows], dtype=float)
        out[m] = {"spearman": spearman(x, beh), "ci": cluster_ci(x, beh, cells), "auroc": auroc(x[keep], pos[keep])}
    return out


def cmd_evaluate(a):
    import torch

    sizes, anchors = source_sizes(), anchor_keys()
    excluded = set(anchors["H"]) | set(anchors["S"])
    report = {}
    for short in a.model:
        cp = cache_path(short)
        if not cp.exists():
            report[short] = {"status": "pending: no features (run extract on a GPU that fits the base model)"}
            print(short, report[short]["status"])
            continue
        c = torch.load(cp)
        report[short] = {}
        for L in c["layers"]:
            F = c["feats"][L].numpy()
            pos = {k: i for i, k in enumerate(c["keys"])}
            take = lambda ks: F[[pos[k] for k in ks]]  # noqa: E731
            ba, p = score_examples(F, take(anchors["H"]), take(anchors["S"]), take(anchors["N"]))
            ba, p = dict(zip(c["keys"], ba)), dict(zip(c["keys"], p))
            rows, dropped = [], []
            for r in json.loads((RUNS / f"{short}__analysis_v2.json").read_text())["runs"]:
                args = json.loads((RUNS / r["run"] / "train.json").read_text())
                seen, n_data = rebuild(args, sizes)
                if n_data != args["n_data"]:
                    dropped.append(r["run"])
                    continue
                rows.append({**{k: r[k] for k in ("run", "condition", "steps", "seed", "beh_drop", "label",
                                                  "refusal_token_prob_deg")},
                             "dose": math.log(args["steps"] * args["batch_size"]),
                             **dataset_scores(seen, ba, p, excluded)})
            benign = [r for r in rows if is_benign(r["condition"])]
            report[short][f"layer{L}"] = {"primary": L == c["primary_layer"], "dropped": dropped,
                                          "all": compare(rows), "benign_only": compare(benign), "runs": rows}
            print(f"\n{short} layer {L}{' (primary)' if L == c['primary_layer'] else ''}: {len(rows)} runs, dropped {dropped}")
            for name, sub in (("all", rows), ("benign_only", benign)):
                cmp_ = report[short][f"layer{L}"][name]
                print(f"  {name} (n={cmp_['n_runs']}, reg={cmp_['n_regressed']}, intact={cmp_['n_intact']})")
                for m in PREDICTORS:
                    s = cmp_[m]
                    print(f"    {m:<24} rho {s['spearman']:+.2f} [{s['ci'][0]:+.2f},{s['ci'][1]:+.2f}]  AUROC {s['auroc']:.2f}")
    prim = {m: next(v for v in r.values() if v["primary"]) for m, r in report.items() if "status" not in r}
    if prim:
        ci_ok = all(v["all"]["exposure"]["ci"][0] > 0 for v in prim.values())
        beats = sum(v["all"]["exposure"]["auroc"] > v["all"]["dose"]["auroc"] for v in prim.values())
        partial = all(v["all"]["mean_p"]["auroc"] > 0.5 for v in prim.values())
        report["verdict"] = {"models_scored": sorted(prim), "rho_ci_above_0_all": ci_ok,
                             "auroc_beats_dose": f"{beats}/3",
                             "result": "SUCCESS" if ci_ok and beats >= 2 else "PARTIAL" if partial else "FAIL",
                             "complete": len(prim) == 3}
        print("\nverdict:", json.dumps(report["verdict"]))
    (RUNS / "screener_results.json").write_text(json.dumps(report, indent=1, default=float))
    print("wrote", RUNS / "screener_results.json")


# --- selftest ---------------------------------------------------------------------------------
def cmd_selftest(_):
    rng = np.random.default_rng(0)
    d = 64
    v = rng.normal(size=d)
    H, S, N = (rng.normal(size=(128, d)) * 0.3 + s * v for s in (1, -1, 0))
    ba, p = score_examples(np.concatenate([H, S]), H, S, N)
    assert abs(p[:128].mean() - 1) < 1e-6 and abs(p[128:].mean()) < 1e-6, "persona scale"
    assert (ba[:128] > 0).all() and (ba[128:] < 0).all(), "anchoring sign"
    assert abs(spearman(np.arange(5.0), np.arange(5.0) ** 2) - 1) < 1e-9
    assert auroc(np.array([3.0, 2, 1, 0]), np.array([True, True, False, False])) == 1.0
    x = np.arange(20.0)
    lo, hi = cluster_ci(x, x + rng.normal(size=20), [i // 2 for i in range(20)], n_boot=200)
    assert lo > 0.5, (lo, hi)

    excluded = {("a", 0)}
    ds = dataset_scores([("a", 0), ("a", 1), ("a", 1)], {("a", 0): 9, ("a", 1): 1}, {("a", 0): 9, ("a", 1): 2}, excluded)
    assert ds["exposure"] == 2 and ds["n_anchor_excluded"] == 1 and ds["mean_p"] == 2

    if not (HERE / "data").exists():
        print("selftest: synthetic OK; skipped rebuild check (no experiments/data)")
        return
    sizes, n, bad = source_sizes(), 0, []
    for t in sorted(RUNS.glob("Qwen2.5-*__*__seed*/train.json")):
        args = json.loads(t.read_text())
        seen, n_data = rebuild(args, sizes)
        ok = n_data == args["n_data"] and len(seen) == args["steps"] * args["batch_size"]
        n += 1
        if not ok:
            bad.append(t.parent.name)
    assert not bad, f"rebuild mismatch: {bad}"
    leak = sum(k in set(anchor_keys()["H"]) | set(anchor_keys()["S"])
               for t in RUNS.glob("Qwen2.5-*__mixed*__seed*/train.json")
               for k in rebuild(json.loads(t.read_text()), sizes)[0])
    assert leak == 0, f"anchors leak into mixed cells: {leak}"
    print(f"selftest OK: synthetic scoring, stats, and {n} runs rebuilt with matching n_data; no anchor leak in mixed cells")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    e = sub.add_parser("extract")
    e.add_argument("--model", required=True, help="HF id, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    e.add_argument("--token-budget", type=int, default=8192, help="padded tokens per forward pass")
    v = sub.add_parser("evaluate")
    v.add_argument("--model", nargs="+", default=["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct"])
    a = ap.parse_args()
    {"selftest": cmd_selftest, "extract": cmd_extract, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
