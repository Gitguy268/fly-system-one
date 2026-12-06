"""Fit only the circuit interfaces and cell parameters on cached parent logits."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F
from fly_head import FlyHead, ROOT, features

SEED = 817
EPOCHS = 36
BATCH = 64


def load(split):
    path = ROOT / "data" / (split + ".jsonl")
    data = path.read_bytes()
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if hashlib.sha256(data).hexdigest() != manifest["files"][split]["sha256"]:
        raise ValueError(f"{split} checksum mismatch")
    result = []
    for line in data.splitlines():
        row = json.loads(line)
        z = torch.tensor(row["logits"])
        x = features(row["type"], row["keys"], z)
        result.append((x, z, row["label"], row["type"]))
    return result


def pack(records):
    sizes = [len(z) for _, z, _, _ in records]
    mask = torch.arange(max(sizes))[None, :] < torch.tensor(sizes)[:, None]
    x = torch.cat([r[0] for r in records])
    base = torch.cat([r[1] for r in records])
    labels = torch.tensor([r[2] for r in records])
    return x, base, mask, labels


def logits(model, batch):
    x, base, mask, _ = batch
    score = base if model is None else model(x, base)
    return base.new_full(mask.shape, -torch.inf).masked_scatter(mask, score)


@torch.no_grad()
def measure(model, records, temperature=1.):
    losses, hits, briers = [], [], []
    for i in range(0, len(records), BATCH):
        batch = pack(records[i:i+BATCH])
        z = logits(model, batch) / temperature
        y = batch[-1]
        losses.extend(F.cross_entropy(z, y, reduction="none").tolist())
        hits.extend((z.argmax(1) == y).tolist())
        briers.extend((z.softmax(1) - F.one_hot(y, z.size(1))).square().sum(1).tolist())
    n = len(records)
    return dict(n=n, accuracy=sum(hits)/n, nll=sum(losses)/n, brier=sum(briers)/n)


def fit(out, origin):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = random.Random(SEED)
    train, val = load("train"), load("validation")
    model = FlyHead()
    opt = torch.optim.AdamW(model.parameters(), lr=0.012, weight_decay=0.004)
    best = None
    loss_min = float("inf")
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(train)
        for i in range(0, len(train), BATCH):
            batch = pack(train[i:i+BATCH])
            loss = F.cross_entropy(logits(model, batch), batch[-1])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        loss_val = measure(model, val)["nll"]
        if loss_val < loss_min:
            best = copy.deepcopy(model.state_dict())
            loss_min, chosen = loss_val, epoch
        if epoch % 6 == 0:
            print(f"epoch {epoch}/{EPOCHS}, validation NLL {loss_val:.4f}", flush=True)
    model.load_state_dict(best)
    # Choose the scalar calibration on validation only, then evaluate test once.
    temperatures = [x / 20 for x in range(12, 35)]
    temperature = min(temperatures, key=lambda t: measure(model, val, t)["nll"])
    base_temperature = min(temperatures, key=lambda t: measure(None, val, t)["nll"])
    test = load("test")
    def metrics(rows):
        return {"fly_kev": measure(model, rows, temperature), "kev": measure(None, rows),
                "temperature_only_kev": measure(None, rows, base_temperature)}
    report = dict(origin=origin, seed=SEED, epochs=EPOCHS, selected_epoch=chosen,
                  train_questions=len(train), parameters=sum(p.numel() for p in model.parameters()),
                  temperature=temperature, baseline_fitted_temperature=base_temperature,
                  validation=metrics(val), test=metrics(test), test_by_type={
                      k: metrics([r for r in test if r[3] == k]) for k in ("choice", "noul", "score")},
                  torch_version=str(torch.__version__), circuit_sha256=hashlib.sha256((ROOT/"circuit.json").read_bytes()).hexdigest(),
                  data_manifest_sha256=hashlib.sha256((ROOT/"data/manifest.json").read_bytes()).hexdigest())
    # Publish a complete run directory atomically.
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        torch.save(dict(state=best, temperature=temperature, circuit_sha256=report["circuit_sha256"]), stage / "head.pt")
        report["checkpoint_sha256"] = hashlib.sha256((stage / "head.pt").read_bytes()).hexdigest()
        (stage / "metrics.json").write_text(json.dumps(report, indent=2))
        os.rename(stage, out)
    print(json.dumps(report["test"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT/"runs/local")
    fit(parser.parse_args().out, "local-cpu")
