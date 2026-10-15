from __future__ import annotations

import argparse
import json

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
    train.add_argument("--episodes", type=int)
    train.add_argument("--slots", type=int)
    train.add_argument("--epochs", type=int)
    train.add_argument("--seed", type=int)
    train.add_argument("--output")
    train.add_argument("--config", help="JSON file with episodes, slots, epochs, seed, and output defaults")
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
        if args.slots < 1:
            parser.error("--slots must be positive")
        config = default_config()
        agent = UnifiedAgent(config)
        results = run_episode(config, agent, args.seed, args.slots)
        for result in results:
            print(json.dumps({"slot": result.observation.slot,
                              "action": action_tokens(result.decision, config),
                              "dl_bytes": result.dl_served_bytes, "ul_bytes": result.ul_served_bytes}))
        return 0
    if args.command == "data":
        if args.episodes < 1 or args.slots < 1:
            parser.error("--episodes and --slots must be positive")
        count = write_jsonl(args.output, args.episodes, args.slots)
        print(json.dumps({"output": args.output, "examples": count}))
        return 0
    if args.command == "train":
        options = {}
        if args.config:
            with open(args.config, encoding="utf-8") as source:
                options = json.load(source)
            if not isinstance(options, dict):
                parser.error("training config must be a JSON object")
            unknown = set(options) - {"episodes", "slots", "epochs", "seed", "output"}
            if unknown:
                parser.error(f"unknown training config keys: {', '.join(sorted(unknown))}")
        defaults = {"episodes": 8, "slots": 6, "epochs": 8, "seed": 7, "output": "artifacts/rrm.pt"}
        merged = {**defaults, **options}
        merged.update({name: getattr(args, name) for name in defaults if getattr(args, name) is not None})
        try:
            print(json.dumps(train_checkpoint(
                merged["output"], merged["episodes"], merged["slots"], merged["epochs"], merged["seed"],
            )))
        except (ValueError, TypeError) as error:
            parser.error(str(error))
        return 0
    model, vocabulary, checkpoint = load_checkpoint(args.checkpoint)
    if args.command == "evaluate":
        if args.episodes < 1 or args.slots < 1:
            parser.error("--episodes and --slots must be positive")
        print(json.dumps(evaluate_closed_loop(model, vocabulary, args.episodes, args.slots,
                                              checkpoint_config=checkpoint["prototype_config"]), indent=2))
    else:
        if args.slots < 1:
            parser.error("--slots must be positive")
        config = default_config()
        results = run_episode(config, UnifiedAgent(
            config, model, vocabulary, trained=True, checkpoint_config=checkpoint["prototype_config"]),
            args.seed, args.slots)
        print(json.dumps({"slots": len(results), "policy": "learned-with-safe-fallback",
                          "dl_bytes_served": sum(r.dl_served_bytes for r in results),
                          "ul_bytes_served": sum(r.ul_served_bytes for r in results)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
