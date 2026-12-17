"""Command line interface: python -m llm_eval.cli <command>."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support both `python -m llm_eval.cli` and direct execution `python llm_eval/cli.py`
# (the latter is how IDEs such as PyCharm run a script file).
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from llm_eval.dataset import load_dataset, load_predictions
    from llm_eval.metrics import REGISTRY
    from llm_eval.providers import EchoProvider, HttpProvider
    from llm_eval.report import print_summary, write_html, write_json
    from llm_eval.runner import EvalRunner
else:
    from .dataset import load_dataset, load_predictions
    from .metrics import REGISTRY
    from .providers import EchoProvider, HttpProvider
    from .report import print_summary, write_html, write_json
    from .runner import EvalRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval", description="Evaluate LLM / RAG applications offline or online"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an evaluation")
    run.add_argument("--dataset", required=True, help="path to JSONL test set")
    run.add_argument("--predictions", help="path to JSONL predictions (offline replay)")
    run.add_argument("--metrics", default="token_f1,faithfulness,latency",
                     help="comma separated metric names")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--retries", type=int, default=0)
    run.add_argument("--base-url", help="OpenAI-compatible API base URL (live mode)")
    run.add_argument("--model", help="model name (live mode)")
    run.add_argument("--api-key", help="API key (live mode)")
    run.add_argument("--out-dir", default="reports")
    run.add_argument("--fail-under", type=float, default=0.0,
                     help="exit with code 1 if pass rate is below this value")

    sub.add_parser("metrics", help="list built-in metrics")
    return parser


def _make_metrics(spec: str):
    metrics = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, params = item.partition(":")
        if name not in REGISTRY:
            raise ValueError(f"Unknown metric '{name}'. Available: {', '.join(REGISTRY)}")
        kwargs = {}
        for pair in filter(None, params.split(";")):
            key, _, value = pair.partition("=")
            kwargs[key.replace("-", "_")] = (
                float(value) if value.replace(".", "", 1).isdigit() else value
            )
        metrics.append(REGISTRY[name](**kwargs))
    return metrics


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "metrics":
        for name, cls in REGISTRY.items():
            print(f"{name:<22} {cls.__doc__ or ''}".split("\n")[0])
        return 0

    try:
        cases = load_dataset(args.dataset)
        metrics = _make_metrics(args.metrics)

        if args.predictions:
            predictions = load_predictions(args.predictions)
            runner = EvalRunner(metrics, workers=args.workers, retries=args.retries)
            report = runner.run(cases, predictions)
        elif args.base_url and args.model:
            provider = HttpProvider(args.base_url, args.model, args.api_key)
            runner = EvalRunner(metrics, provider, args.workers, args.retries)
            report = runner.run(cases)
        else:
            print("No predictions or --base-url/--model given; using offline EchoProvider demo.",
                  file=sys.stderr)
            runner = EvalRunner(metrics, EchoProvider(), args.workers, args.retries)
            report = runner.run(cases)

        out = Path(args.out_dir)
        print_summary(report)
        print(f"JSON : {write_json(report, out / 'report.json')}")
        print(f"HTML : {write_html(report, out / 'report.html')}")
        return 1 if report.pass_rate < args.fail_under else 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
