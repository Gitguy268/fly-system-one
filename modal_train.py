"""Private on-demand CPU training. Only frozen scores and circuit/trainer files go to Modal."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("fly-kev-system-one")
volume = modal.Volume.from_name("fly-kev-system-one-runs", create_if_missing=True)
FILES = ("fly_head.py", "train.py", "circuit.json", "data/manifest.json",
         "data/train.jsonl", "data/validation.jsonl", "data/test.jsonl")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.8.0", index_url="https://download.pytorch.org/whl/cpu")
for filename in FILES:
    image = image.add_local_file(ROOT / filename, "/opt/fly/" + filename)


def fingerprint(root):
    digest = hashlib.sha256()
    for name in FILES:
        digest.update((root / name).read_bytes())
    # Include the runner and environment recipe in the identity supplied by the caller.
    return digest.hexdigest()


@app.function(image=image, cpu=2, memory=4096, timeout=1200, max_containers=1,
              volumes={"/results": volume}, retries=0)
def train_remote(input_hash: str, run_key: str):
    import sys
    root = Path("/opt/fly")
    if fingerprint(root) != input_hash:
        raise ValueError("Worker input fingerprint mismatch")
    sys.path.insert(0, str(root))
    from train import fit
    directory = Path("/results") / run_key
    volume.reload()
    if not directory.exists():
        fit(directory, "modal-cpu")
        volume.commit()
    return (directory / "head.pt").read_bytes(), (directory / "metrics.json").read_bytes()


@app.local_entrypoint()
def main():
    key = fingerprint(ROOT)
    runner = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    run_key = "v1-" + key[:16] + "-" + runner[:12]
    dst = ROOT / "runs" / ("modal-" + run_key)
    dst.parent.mkdir(exist_ok=True)
    if dst.exists():
        report = json.loads((dst/"metrics.json").read_bytes())
        if hashlib.sha256((dst/"head.pt").read_bytes()).hexdigest() != report["checkpoint_sha256"]:
            raise ValueError(f"Existing checkpoint at {dst} failed verification")
        print(f"Verified completed run {dst}")
        return
    checkpoint, metrics = train_remote.remote(key, run_key)
    report = json.loads(metrics)
    if report["origin"] != "modal-cpu" or hashlib.sha256(checkpoint).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("Remote result verification failed")
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        (stage/"head.pt").write_bytes(checkpoint)
        (stage/"metrics.json").write_bytes(metrics)
        os.rename(stage, dst)
    print(f"Downloaded {dst}\n{json.dumps(report['test'], indent=2)}")
