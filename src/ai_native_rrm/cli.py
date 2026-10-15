from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .agent import UnifiedAgent
from .context import action_tokens
from .simulator import default_config, run_episode
from .training import evaluate_closed_loop, load_checkpoint, train_checkpoint, write_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai-native-rrm")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run deterministic safe baseline simulation")
    demo.add_argument("--slots", type=int, default=8)
    demo.add_argument("--seed", type=int, default=7)
    data = subparsers.add_parser("data", help="write synthetic baseline-labeled JSONL")
    data.add_argument("--episodes", type=int, default=2)
    data.add_argument("--slots", type=int, default=6)
    data.add_argument("--output", default="data/tiny.jsonl")
    train = subparsers.add_parser("train", help="train a small CPU shared Transformer")
    train.add_argument("--episodes", type=int, default=8)
    train.add_argument("--slots", type=int, default=6)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--output", default="artifacts/rrm.pt")
    evaluate = subparsers.add_parser("evaluate", help="run held-out closed-loop synthetic evaluation")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--episodes", type=int, default=4)
    evaluate.add_argument("--slots", type=int, default=6)
    learned = subparsers.add_parser("learned-demo", help="load a checkpoint and run the learned policy")
    learned.add_argument("--checkpoint", required=True)
    learned.add_argument("--slots", type=int, default=8)
    learned.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "demo":
        config = default_config()
        agent = UnifiedAgent(config)
        results = run_episode(config, agent, args.seed, args.slots)
        for result in results:
            print(json.dumps({"slot": result.observation.slot,
                              "action": action_tokens(result.decision, config),
                              "dl_bytes": result.dl_served_bytes, "ul_bytes": result.ul_served_bytes}))
        return 0
    if args.command == "data":
        count = write_jsonl(args.output, args.episodes, args.slots)
        print(json.dumps({"output": args.output, "examples": count}))
        return 0
    if args.command == "train":
        print(json.dumps(train_checkpoint(args.output, args.episodes, args.slots, args.epochs, args.seed)))
        return 0
    model, vocabulary, _ = load_checkpoint(args.checkpoint)
    if args.command == "evaluate":
        print(json.dumps(evaluate_closed_loop(model, vocabulary, args.episodes, args.slots), indent=2))
    else:
        config = default_config()
        results = run_episode(config, UnifiedAgent(config, model, vocabulary), args.seed, args.slots)
        print(json.dumps({"slots": len(results), "policy": "learned-with-safe-fallback",
                          "dl_bytes_served": sum(r.dl_served_bytes for r in results),
                          "ul_bytes_served": sum(r.ul_served_bytes for r in results)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

