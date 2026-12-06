"""Build head-training features from frozen Kev-0.8B predictions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PARENT = "jaredpalmer/kev-0.8b@9a45d25eb2ab761841196625383fa1dff0e56c1e"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(kev, pilot_kev):
    runs = kev / "upstream/runs"
    pilot = pilot_kev / "results/balanced-08b-v1-retry1/baseline"
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    inputs, counts = {}, Counter()
    seen = {key: set() for key in ("test", "validation", "train")}
    rows = {k: [] for k in seen}
    # Reserve upstream test groups first. Development groups train this new head.
    for test in (True, False):
        name = "test" if test else "development"
        breadth = runs / ("fam-08b-breadthtest" if test else "fam-08b-breadth")
        assert json.loads((breadth / "report.json").read_text())["run"] == PARENT
        sources = [("balanced", pilot / (name + ".json"))]
        if not test:
            sources.append(("breadth", breadth / "rows.json"))
        for corpus, path in sources:
            raw = path.read_bytes()
            inputs[f"{corpus}/{name}"] = digest(raw)
            for r in json.loads(raw):
                if r["variant"] != "clean":
                    continue
                group = r["group"]
                split = "test" if test else (
                    "validation" if int(digest(group.encode())[:8], 16) % 5 == 0 else "train")
                signatures = {("group", group), ("record", r["id"])}
                if any(keys & signatures for key, keys in seen.items() if key != split):
                    counts["overlap_removed"] += 1
                    continue
                if ("question", r["id"], r["question"]) in seen[split]:
                    counts["duplicate_removed"] += 1
                    continue
                assert abs(r["inference_temperature"] - 2.3510958125672174) < 1e-6
                assert len(r["keys"]) == len(r["logits"]) and 0 <= r["label"] < len(r["keys"])
                seen[split].update(signatures | {("question", r["id"], r["question"])})
                rows[split].append({k: r[k] for k in ("group", "type", "keys", "logits", "label")})
    files = {}
    for split, records in rows.items():
        data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records).encode()
        (out / (split + ".jsonl")).write_bytes(data)
        files[split] = {"sha256": digest(data), "questions": len(records),
                        "groups": len({r["group"] for r in records}), "types": dict(Counter(r["type"] for r in records))}
    (out / "manifest.json").write_text(json.dumps(dict(parent=PARENT, inputs=inputs, files=files, removed=counts), indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
