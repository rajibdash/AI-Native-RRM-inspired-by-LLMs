# Architecture and action contract

The code keeps the original draft's input → bounded context → preprocessing → Transformer → decoded action → validation → execution flow, while making each boundary explicit.

| Draft pipeline stage | Implementation |
| --- | --- |
| Initial configuration and live external inputs | `schemas.py` (`CellConfig`, `UEConfig`, `Observation`) |
| Bounded history/context | `context.py` (`context_records`, `build_context`) |
| Rule-based preprocessing and vocabulary mapping | `tokenizer.py`; the vocabulary is fixed before model construction |
| Shared task-conditioned encoder-decoder | `model.py` (`SharedTransformer`) |
| Structured task output and parsing | `context.py` (`action_tokens`, `parse_action`), `registry.py` |
| Joint validation and safe fallback | `constraints.py`, `agent.py` |
| Slot execution and feedback | `simulator.py` |
| Synthetic teacher training and evaluation | `training.py`, `cli.py` |

## Context and bounded tokenization

The vocabulary has reserved PAD/BOS/EOS/UNK IDs, task and field markers, and a finite inventory for supported UEs, CCEs, PRBs, MCS, symbols, and digit chunks. It is deterministic and never grows during model use. UE tokens are assigned from lexicographically sorted configured UE IDs, so the same configuration maps IDs consistently.

The context starts with initial cell configuration and the current live observation. Recent applied decisions are whole history records with their slot indices encoded as offsets from the current slot; older records are dropped first when the configured token limit is reached. If configuration plus the current observation do not fit, context construction raises a descriptive `ValueError` instead of discarding live state. The default limit (256) is a prototype setting, not a claim about a 1000-token production context.

Integer encoding uses least-significant two-digit chunks and accepts signed values through ±999,999,999. Float encoding rounds decimal representations half-up to six decimal places, then emits sign, integer chunks, and three two-digit fractional groups; integer magnitude must be below 1,000,000 and NaN/Infinity are rejected. Slot values are encoded as offsets from the current slot. Inputs outside these bounds fail explicitly; the model's smaller action vocabulary restricts output values further.

## Decisions and validation

Every slot is one `Decision` with a PDCCH, PDSCH, PUSCH, and PUCCH field, each optionally empty. At most one grant per task is supported. The generated action is a finite-vocabulary sequence in fixed order:

```text
PDCCH UE AGGREGATION CCE_START
PDSCH UE PRB_START PRB_COUNT MCS SYMBOLS
PUSCH UE PRB_START PRB_COUNT MCS SYMBOLS
PUCCH UE PRB
EOS
```

No-op tasks use `NOOP` in every field. PDCCH's UE is generated before aggregation and CCE start, so those stages condition on prior autoregressive output. Parsing rejects malformed grammar and unknown UE indices. Validation checks task eligibility, duplex direction, buffer/control presence, PDCCH/PDSCH coupling, CCE levels/alignment/range, MCS/symbol/PRB bounds, and collisions. DL and UL are independent simplified pools; PUSCH and PUCCH share UL PRBs. No raw model output is applied.

The reference baseline prioritizes configured UE priority and queue size, grants up to four PRBs, chooses an aligned CCE allocation, and leaves a PUCCH resource only when available. If a model output is malformed or infeasible, the agent applies this baseline and reports fallback status/reason. An empty or ineligible slot is a valid no-op. These are simplified research constraints—not complete NR CORESET/search-space/PHY compliance.

## Simulator and reported results

`SyntheticCell` uses seeded arrivals, bounded queue lengths, random synthetic CQI/power headroom, and the explicit byte-capacity proxy in the README. Training data are teacher labels from independent training episodes; validation and closed-loop evaluation use disjoint episode seed ranges. Teacher-forced token accuracy and learned closed-loop feasibility/fallback/service metrics describe imitation in this toy environment only. No README-background accuracy or data-size claim is a result of this implementation.
