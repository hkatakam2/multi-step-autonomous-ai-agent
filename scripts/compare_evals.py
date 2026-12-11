"""CLI script comparing Baseline vs. Improved tau2-bench evaluation artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.metrics import EvalSummary, render_comparison_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Baseline vs. Improved eval_results JSON files."
    )
    parser.add_argument(
        "--baseline",
        required=True,
        help="Path to baseline results.json (e.g. eval_results/baseline/results.json).",
    )
    parser.add_argument(
        "--improved",
        required=True,
        help="Path to improved results.json (e.g. eval_results/improved/results.json).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path to write the Markdown comparison table.",
    )
    return parser.parse_args()


def _load_summary(path: str | Path) -> EvalSummary:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    summary_data = payload["summary"] if "summary" in payload else payload
    return EvalSummary.model_validate(summary_data)


def main() -> None:
    args = parse_args()
    baseline = _load_summary(args.baseline)
    improved = _load_summary(args.improved)
    report = render_comparison_markdown(baseline, improved)
    print(report)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Wrote comparison report to {out_path}")


if __name__ == "__main__":
    main()
