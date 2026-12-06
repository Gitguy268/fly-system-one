"""Per-option residual decision head on the FlySweeper / Fly Dino circuit."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
LEXICAL = 32


@lru_cache(maxsize=4096)
def lexical(key):
    counts = [0.0] * LEXICAL
    for word in re.findall(r"[^\W_]+", key.casefold()):
        h = hashlib.blake2s(word.encode(), digest_size=4).digest()
        counts[int.from_bytes(h[:2], "big") % LEXICAL] += 1 if h[2] & 1 else -1
    norm = max(1.0, math.sqrt(sum(x * x for x in counts)))
    return [x / norm for x in counts]


def features(kind, keys, logits):
    """Only fields available at inference enter this transform."""
    z = torch.as_tensor(logits, dtype=torch.float32)
    k = len(keys)
    if z.shape != (k,) or not 1 <= k <= 255 or not torch.isfinite(z).all():
        raise ValueError("Invalid option logits")
    p = z.softmax(0)
    words = torch.tensor([lexical(key) for key in keys])
    context = words.mean(0).expand_as(words)
    level = torch.zeros_like(z) if kind == "choice" else torch.linspace(-1., 1., k)
    common = z.new_tensor([math.log(k), p.max(), -(p * p.clamp_min(1e-12).log()).sum(),
                           kind == "choice", kind == "noul", kind == "score"]).expand(k, -1)
    return torch.cat(((z-z.mean())[:, None], (z-z.max())[:, None], p[:, None],
                      level[:, None], common, words, context), dim=1)


class FlyHead(nn.Module):
    def __init__(self):
        super().__init__()
        graph = json.loads((ROOT / "circuit.json").read_text())
        nodes = graph["nodes"]
        self.register_buffer("inputs", torch.tensor([i for i, n in enumerate(nodes) if n["role"] == "input"]))
        self.register_buffer("outputs", torch.tensor(graph["outputs"]))
        weight = torch.zeros(len(nodes), len(nodes))
        for src, dst, contacts in graph["edges"]:
            weight[src, dst] += nodes[src]["sign"] * contacts
        weight /= weight.abs().sum(0).clamp_min(1)
        if weight[self.inputs].abs().sum() == 0 or weight[:, self.outputs].abs().sum() == 0:
            raise ValueError("Disconnected circuit interface")
        # Dense kernels are inexpensive at 80 cells; zero entries stay frozen.
        self.register_buffer("exc", weight.clamp_min(0))
        self.register_buffer("inh", (-weight).clamp_min(0))
        self.sensory = nn.Linear(10 + 2 * LEXICAL, len(self.inputs))
        self.leak_logit = nn.Parameter(torch.zeros(len(nodes)))
        self.bias = nn.Parameter(torch.zeros(len(nodes)))
        self.motor = nn.Linear(len(self.outputs), 1, bias=False)
        nn.init.zeros_(self.motor.weight)

    def forward(self, x, base):
        drive = x.new_zeros(len(x), len(self.bias))
        drive[:, self.inputs] = self.sensory(x)
        rate = torch.zeros_like(drive)
        leak = self.leak_logit.sigmoid()
        for _ in range(5):
            excited = drive + self.bias + 3 * (rate @ self.exc)
            target = torch.sigmoid(excited) / (1 + 2 * (rate @ self.inh))
            rate = rate + leak * (target - rate)
        return base + self.motor(rate[:, self.outputs]).squeeze(-1)
