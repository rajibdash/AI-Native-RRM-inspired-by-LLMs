# AI-Native RRM research prototype

A small, runnable CPU reference implementation exploring a shared, autoregressive Transformer for radio resource management. It uses synthetic traffic and a deterministic teacher scheduler; it does **not** reproduce the performance figures or training scale in the original draft.

> **Research prototype only.** This is not production-ready, has no hard real-time guarantee, and is not a complete 3GPP NR implementation. It does not claim training on real 1 km-cell data or throughput gains. Synthetic results measure imitation of the included teacher, not scheduler optimality or real-radio performance.

## A Quick start

Python 3.10+ is required. Installation downloads PyTorch but no pretrained weights, external LLM service, API key, or GPU is needed.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6'
python -m pip install -e '.[test]'
python -m ai_native_rrm demo --slots 4 --seed 7
python -m ai_native_rrm data --episodes 2 --slots 3 --output /tmp/rrm.jsonl
python -m ai_native_rrm train --config configs/smoke.json
python -m ai_native_rrm evaluate --checkpoint artifacts/smoke.pt --episodes 2 --slots 3
python -m ai_native_rrm learned-demo --checkpoint artifacts/smoke.pt --slots 4
pytest
```

The baseline demo is deterministic for a fixed seed and does not need a model. Training defaults to a small CPU run; use the saved checkpoint for learned inference. The optional console command `ai-native-rrm` provides the same interface as `python -m ai_native_rrm`.

## What is implemented?

- Typed cell/UE observations, bounded deterministic token vocabulary, serialized numeric tokens, and a context window that preserves initial configuration and the live observation.
- A shared encoder-decoder Transformer with task tokens, causal decoder masking, padding masks, teacher-forced synthetic imitation training, held-out episode seeds, and safe checkpoint loading.
- One composed slot action for PDCCH, PDSCH, PUSCH, and PUCCH; fixed action grammar; whole-slot validation; deterministic baseline fallback.
- Seeded queue/channel simulation, data generation, CPU training, checkpoint reload, baseline and learned demos, and closed-loop synthetic evaluation.

Example action tokens have a fixed field order:

```text
PDCCH UE0 AGG4 CCE0 PDSCH UE0 PRB0 LEN4 MCS9 SYM14
PUSCH UE1 PRB0 LEN4 MCS7 SYM14 PUCCH UE2 PRB23 <EOS>
```

`NOOP` in a task's UE field means that task has no allocation. The trained decoder predicts the entire sequence autoregressively: in particular, PDCCH's CCE aggregation and start follow the selected UE token. Every learned sequence is parsed and checked as a composed plan before application. Invalid or infeasible output is rejected and replaced by the deterministic baseline; an untrained model is never presented as learned and defaults to that same baseline.

## Scope and simplifications

- At most 8 stable UEs, one grant per task per slot, DL and UL PRBs each bounded to 128, CCE pool bounded to 64, MCS 0–15, and 14 or fewer symbols.
- NR FDD is the default; configurable NR TDD patterns use `DL`, `UL`, and `BOTH`. DL and UL PRBs are independent pools; PUSCH and PUCCH share the UL pool.
- PDCCH aggregation is limited to 1/2/4/8/16 CCEs with aligned starts, and a PDSCH grant requires a matching PDCCH UE. This is not a complete CORESET, search-space, or PHY model.
- Synthetic service capacity is `PRBs × symbols × (MCS + 1) × 10` bytes. It is only a toy queue model.
- `PRACH` is an extension point, not an implemented or learned task. The original README's example data volumes and accuracy values remain unverified background, not results of this repository.

See [architecture](docs/architecture.md), [extension guide](docs/extending.md), and the [original draft with PDF-derived design flows and source notes](docs/original-draft.md).

## Project layout

```text
src/ai_native_rrm/   schemas, bounded tokenizer/context, model, policy, simulator, CLI
tests/               unit and end-to-end tests
configs/smoke.json   small reproducible CPU training example
docs/                architecture, extension guidance, preserved original draft
.github/workflows/   minimal-permission test workflow
```
