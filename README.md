<div align="center">

# Fly Kev System One

Kev-0.8B decisions adjusted by a learned 80-cell fruit-fly circuit.

[![CI](https://github.com/Gitguy268/fly-system-one/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/fly-system-one/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/Fly-Kev-System-One)

</div>

This bundle runs a frozen Kev-0.8B encoder and pointer head, followed by a learned 80-cell fruit-fly circuit that adjusts each option's score. It accepts a shared text or structured state and independently answers multiple-choice, yes/no (`noul`) and ordinal rating questions. The trained head, tokenizer, base weights and Kev adapter are included.

## Weights

The trained weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/Fly-Kev-System-One), with [GGUF](https://huggingface.co/Lucasgitguy-co/Fly-Kev-System-One-GGUF) and [MLX](https://huggingface.co/Lucasgitguy-co/Fly-Kev-System-One-MLX) versions. To put them where the code expects them, run this from the project folder (`pip install huggingface_hub` gives you `hf`):

```sh
hf download Lucasgitguy-co/Fly-Kev-System-One --include "runs/*" --local-dir .
hf download jaredpalmer/kev-0.8b --revision 9a45d25eb2ab761841196625383fa1dff0e56c1e --local-dir bundle/parent
hf download Qwen/Qwen3.5-0.8B-Base --revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 --local-dir bundle/base
```

## Try it

On this Mac, from the project directory:

```sh
~/.venvs/turbo-kev-train/bin/python decide.py < example.json
```

For a local HTTP server, run the following in one terminal and send the example from another:

```sh
~/.venvs/turbo-kev-train/bin/python decide.py --port 8009
curl -sS http://127.0.0.1:8009/v1/systemone -H 'Content-Type: application/json' --data-binary @example.json
```

Use Python 3.12 and `python -m pip install -r requirements.txt` in a fresh environment. Inference defaults to CPU. The model outputs a distribution for choices, the probability of true for yes/no, and the expected zero-based level for a rating. The local checkpoint is selected by default. Pass `--run runs/modal-v1-...` with the actual directory printed by the Modal launcher to select the cloud-trained head.

## Train on Modal

```sh
modal run modal_train.py
```

This runs a single Modal CPU function. The job fits 2,576 parameters from cached Kev output scores. It requests two CPU cores and 4 GiB memory with a 20-minute function timeout. Image construction and storage are separate. A GPU is unnecessary for this stage. Only the trainer, circuit and compact decision records are mounted into the training image. Model weights stay local. The completed head and metrics persist on the Modal volume `fly-kev-system-one-runs`. Keeping Terminal open lets the entry point download them into `runs/`. Reissuing the same command retrieves an already completed run. The local and Modal checkpoints have distinct directories.

To reproduce the local fit, use `python train.py --out runs/reproduction` in the inference environment. To rebuild the cached-score corpus, use `python prepare.py KEV_IMPROVED_DIR KEV_IMPROVED_DIR` with a checkout of [kev-improved](https://github.com/Gitguy268/kev-improved). Input hashes, split sizes and the parent revision are in `data/manifest.json`.

## Model and evidence

- The frozen Qwen3.5-0.8B base and Kev adapter read the request and produce a score for every allowable answer. The new head receives those scores, distribution statistics, question type, ordinal level where applicable, and hashed words from option keys. No target, benchmark family or group identifier is an input.
- A learned projection stimulates 32 circuit inputs. Five leaky rate updates use normalized excitatory contacts, divisive inhibition, learned cell biases and leak rates. A projection from 16 output cells adds a residual to the Kev score. The circuit has 80 nodes and 1,296 listed directed edges. A source sign of zero contributes no current. The graph stays fixed during fitting. This is a graded rate approximation, and the language capability comes from Kev.
- The optimizer used 3,506 question labels from two prior development panels. All questions sharing a recorded group or record ID were kept apart across splits. The validation set has 855 questions and selects epoch and temperature. The reserved balanced pilot test has 1,302 questions across 833 groups. Independence is defined with respect to the new head's training data. The parent model's original training coverage is a separate consideration.
- Local CPU results on that test set are **77.27%** top-option accuracy and **0.3100** multiclass Brier score. The identical frozen inputs gave **73.12%** and **0.3497** for Kev, or **73.12%** and **0.3487** with validation-fitted temperature alone. Ordered ratings use top-level accuracy for this comparison. The panel includes 1,182 choice, 80 yes/no and 40 rating questions. These are question-weighted results. They do not measure an advantage over a similarly sized learned head using different wiring. See `runs/local/metrics.json` for the breakdown and hashes.

## Source lineage

- Circuit data come from FlySweeper's JSON snapshot. Its conversion script credits Fly Dino, whose circuit derives from the FlyEM MaleCNS v1.0 reconstruction by HHMI Janelia, Google Research and collaborators, distributed under CC BY 4.0. This bundle reserializes the JSON and transforms contact counts into signed, destination-normalized matrices. The file's edge endpoints index the node list. The original skeleton IDs remain in the node records. [FlySweeper circuit](https://github.com/Kaos599/fly-brain-minesweeper/blob/main/data/malecns_circuit.json) · [Fly Dino](https://github.com/cobanov/flyjump) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- The per-cell dynamics draw on the fitted rate model and gfly's divisive inhibition experiments. The Shiu leaky integrate-and-fire simulation and its sparse snnTorch implementation informed the treatment of leak and signed recurrent wiring. The bundled implementation uses PyTorch rate updates and dense kernels on this small graph. [Fruit-fly brain research](https://github.com/AbijahKaj/fruit-fly-brain-research) · [gfly](https://github.com/SimonSaysGiveMeSmile/gfly) · [Shiu model](https://github.com/philshiu/Drosophila_brain_model) · [snnTorch port](https://github.com/Neuromorphicism/fly-brain-snntorch)
- The Awesome Fly catalogue provided project and provenance context. [Awesome Fly](https://github.com/cobanov/awesome-fly)
- The Kev runtime files come from revision `556167b5b151152cb4101629e25d883e9ead5094`. Its Apache 2.0 license is bundled. The Kev adapter revision is `9a45d25eb2ab761841196625383fa1dff0e56c1e`; the Qwen base is `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Both models are released under Apache 2.0. [Kev code](https://github.com/jaredpalmer/kev) · [Kev weights](https://huggingface.co/jaredpalmer/kev-0.8b) · [Qwen weights](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)
