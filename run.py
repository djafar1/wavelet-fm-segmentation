"""One explicit entry point; help and validation do not require model weights."""
import argparse
import json
from pathlib import Path

from config import load_config, merge_config, validate_config


def parser():
    result = argparse.ArgumentParser(description="Local-checkpoint 2D biomedical segmentation")
    commands = result.add_subparsers(dest="command", required=True)
    for command in ("train", "benchmark", "validate"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", required=True)
        sub.add_argument("--paths", help="External YAML with local paths and overrides")
        for name in ("method", "backbone", "adapter", "detail-encoder", "fusion", "checkpoint", "device"):
            sub.add_argument(f"--{name}")
        sub.add_argument("--fusion-placement", choices=("coarse", "fine"))
        sub.add_argument("--detail-execution", choices=("full", "prefix"))
        sub.add_argument("--detail-level", type=int)
        sub.add_argument("--wavelet-lf", choices=("ll", "rgb"))
        sub.add_argument("--refinement", choices=("none", "local", "add", "concat", "hf_query", "lf_query"))
        sub.add_argument("--refinement-gain", type=float)
        sub.add_argument("--hf-gain", type=float)
        sub.add_argument("--gate-bias", type=float)
        sub.add_argument("--seed", type=int)
        sub.add_argument("--output", help="External run directory")
        if command == "train":
            sub.add_argument("--resume", help="last.pt or best.pt from this run")
    for command in ("evaluate", "predict"):
        sub = commands.add_parser(command)
        sub.add_argument("--run", required=True)
        sub.add_argument("--checkpoint", choices=("best", "last"), default="best")
        sub.add_argument("--paths", help="Relocated data paths; experimental settings remain fixed")
        sub.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Inference execution device")
        if command == "evaluate":
            sub.add_argument("--split", default="test")
        else:
            sub.add_argument("--input", required=True)
            sub.add_argument("--output", required=True)
    sub = commands.add_parser("summarize")
    sub.add_argument("--runs", required=True, nargs="+")
    sub.add_argument("--output", required=True)
    return result


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    try:
        if args.command in {"train", "benchmark", "validate"}:
            config = load_config(args.config, args.paths)
            overrides = {name: getattr(args, name) for name in (
                "method", "backbone", "adapter", "detail_encoder", "fusion", "checkpoint",
                "fusion_placement", "hf_gain", "gate_bias", "detail_execution", "detail_level",
                "wavelet_lf") if getattr(args, name) is not None}
            refinement = {name: value for name, value in (("kind", args.refinement), ("gain", args.refinement_gain))
                          if value is not None}
            if refinement:
                overrides["refinement"] = refinement
            training = {name: getattr(args, name) for name in ("seed", "device") if getattr(args, name) is not None}
            if training:
                overrides["training"] = training
            if args.output:
                overrides["output"] = {"root": args.output}
            config = merge_config(config, overrides)
            validate_config(config)
            if args.command == "validate":
                print(json.dumps(config, indent=2))
                return 0
            from engine import benchmark, train
            result = train(config, resume=args.resume) if args.command == "train" else benchmark(config)
        elif args.command == "evaluate":
            from engine import evaluate
            result = evaluate(args.run, args.split, args.checkpoint, paths=args.paths, device_override=args.device)
        elif args.command == "predict":
            from engine import predict
            predict(args.run, args.input, args.output, args.checkpoint, paths=args.paths, device_override=args.device)
            result = Path(args.output)
        else:
            from report import summarize
            result = summarize(args.runs, args.output)
        print(str(result) if isinstance(result, Path) else json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, FloatingPointError) as error:
        argument_parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
