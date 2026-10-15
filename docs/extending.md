# Extending the prototype

## Add a task

`TaskRegistry` documents the task names and output fields. A new task should have a typed grant schema and a finite vocabulary representation, then be added to the fixed action grammar in `context.py`. Update strict parsing, task eligibility, joint resource accounting in `constraints.py`, the reference policy, synthetic teacher labels, and end-to-end tests together. Extend the shared model's training targets and inference path so the new output is genuinely learned; a heuristic-only handler must not be described as a learned task. Keep vocabulary construction deterministic and checkpoint-versioned.

If the task consumes an existing pool, reserve it in the same composed-plan ledger (as PUSCH and PUCCH currently do for UL PRBs). A new resource pool must be explicit in `CellConfig`, validation, simulator application, and documentation. Reject invalid model actions and retain the safe baseline/no-op behavior.

## Add a policy or adapter

`UnifiedAgent` accepts the shared model and vocabulary; a custom policy can implement the same whole-slot contract and return a `Decision` for validation. A future real scheduler adapter should translate only validated decisions, reconcile actual applied outcomes before recording history, and define its timing/failure behavior outside this non-real-time simulator. Do not directly apply unparsed model text.

## Roadmap (not implemented)

- PRACH initial-access scheduling, with its own eligibility, contention/resource contract, and tests.
- More realistic channel, HARQ, control-region, and PHY abstractions.
- Optional distinct UL and DL policy agents. They would need a shared coordinator/ledger to prevent conflicts in shared control and UL resources.
- Alternative simulators or trace-backed adapters, with train/validation/test separation by independent episodes or source traces.

The current simulator and all reported metrics are synthetic; these extension ideas are not claims of standards compliance or operational performance.

