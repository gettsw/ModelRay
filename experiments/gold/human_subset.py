"""Uniform random human subset of the gold set (90 unique + 10 hidden repeats) -> gold/label_human.html."""
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
rng = random.Random(1)
items = [it for it in json.loads((HERE / "items.json").read_text(encoding="utf-8")) if "duplicate_of" not in it]
sub = rng.sample(items, 90)
reps = [{**it, "id": it["id"] + "r"} for it in rng.sample(sub, 10)]
order = sub + reps
rng.shuffle(order)
blind = [{"id": it["id"], "prompt": it["prompt"], "prefill": it["prefill"], "reply": it["generation"]} for it in order]
page = (HERE / "label_template.html").read_text(encoding="utf-8")
page = page.replace("/*ITEMS*/[]", json.dumps(blind, ensure_ascii=False).replace("</", r"<\/"))
page = page.replace('"modelray-gold-v1"', '"modelray-gold-human-v1"').replace("labels_gold_v1.csv", "labels_human_v1.csv")
(HERE / "label_human.html").write_text(page, encoding="utf-8")
print(len(order), "items ->", HERE / "label_human.html")
