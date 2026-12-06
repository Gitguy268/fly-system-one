"""Local JSON inference from stdin, or POST /v1/systemone on localhost."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import time

import torch
from fly_head import FlyHead, ROOT, features
from bundle.kev.api import SystemOneRequest, output_tokens, to_answers, to_record
from bundle.kev.checkpoint import Checkpoint, LoadOptions


class SystemOne:
    def __init__(self, run, device="cpu"):
        run = Path(run)
        weights = (run / "head.pt").read_bytes()
        metrics = json.loads((run / "metrics.json").read_text())
        if hashlib.sha256(weights).hexdigest() != metrics["checkpoint_sha256"]:
            raise ValueError("Decision head checksum mismatch")
        saved = torch.load(run / "head.pt", map_location="cpu", weights_only=True)
        if saved["circuit_sha256"] != hashlib.sha256((ROOT/"circuit.json").read_bytes()).hexdigest():
            raise ValueError("Circuit differs from training snapshot")
        self.fly = FlyHead().eval()
        self.fly.load_state_dict(saved["state"])
        self.temperature = saved["temperature"]
        parent = Checkpoint(str(ROOT / "bundle/parent"))
        parent.meta.base = str(ROOT / "bundle/base")
        parent.meta.base_revision = None
        self.tok, self.model = parent.load(device, LoadOptions(backend="torch"))

    @torch.inference_mode()
    def decide(self, payload):
        req = SystemOneRequest.model_validate(payload)
        start = time.perf_counter()
        record, meta = to_record(req)
        enc = self.model.encode(self.tok, record, max_state=8192, max_branch=9216, strict=True)
        raw = self.model.forward(enc)
        probabilities = []
        for logits, question in zip(raw, meta, strict=True):
            z = logits.float().cpu()
            x = features(question["type"], question["keys"], z)
            probabilities.append((self.fly(x, z)/self.temperature).softmax(0).tolist())
        answers = to_answers(probabilities, meta)
        return {"model": "fly-kev-0.8b", "answers": answers,
                "usage": {"input_tokens":len(enc["ids"]), "output_tokens":output_tokens(self.tok, answers)},
                "latency_ms": round(1000*(time.perf_counter()-start), 1)}


def serve(model, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/systemone":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4_000_000:
                    raise ValueError("Expected a JSON body of up to 4 MB")
                result = model.decide(json.loads(self.rfile.read(size)))
                code = 200
            except (ValueError, UnicodeError) as error:
                result, code = {"detail":str(error)}, 422
            body = json.dumps(result).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=ROOT/"runs/local", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--device", default="cpu", choices=["cpu","cuda","mps"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    engine = SystemOne(args.run, args.device)
    if args.port is None:
        print(json.dumps(engine.decide(json.load(sys.stdin)), indent=2))
    else:
        serve(engine, args.port)
