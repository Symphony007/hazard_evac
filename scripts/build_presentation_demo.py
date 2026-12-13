#!/usr/bin/env python
"""Generate the college-presentation HTML viewer from outputs/demo/evacuation_map_benchmark.html."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.viz.presentation import build_presentation_html  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate simplified college-presentation evacuation HTML from benchmark HTML."
    )
    parser.add_argument(
        "--src",
        default="outputs/demo/evacuation_map_benchmark.html",
        help="Existing benchmark HTML file (left completely unchanged).",
    )
    parser.add_argument(
        "--out",
        default="outputs/demo/evacuation_demo_presentation.html",
        help="Output presentation HTML path.",
    )
    parser.add_argument("--open", action="store_true", help="Open output in browser.")
    args = parser.parse_args()

    out_path, summary = build_presentation_html(
        benchmark_html_path=PROJECT_ROOT / args.src,
        out_path=PROJECT_ROOT / args.out,
    )
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[presentation] Wrote {out_path} ({size_mb:.2f} MB) | stop_time_s={summary['stop_time_s']}")
    for name in ("static", "coordinated_online"):
        s = summary[name]
        print(
            f"  [{name:<18}] got_out={s['pct_safe']:.1f}% ({s['n_safe']}/{s['n_total']}) | "
            f"did_not={s['pct_did_not']:.1f}% ({s['n_did_not']}: {s['n_no_route']} no_route + "
            f"{s['n_trapped_en_route']} trapped_en_route) | avg_wait={s['mean_wait_s']:.1f}s"
        )

    if args.open:
        webbrowser.open(out_path.resolve().as_uri())


if __name__ == "__main__":
    main()
