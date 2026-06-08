"""CLI: python -m trace_summary <file.jsonl>"""
from __future__ import annotations

import sys
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from . import TraceSummaryError, __version__, summarize_file

    parser = argparse.ArgumentParser(
        prog="trace-summary",
        description="Summarize a JSONL agent trace.",
    )
    parser.add_argument("path", help="Path to the JSONL trace file")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument(
        "--color",
        dest="color",
        action="store_true",
        default=None,
        help="Force ANSI colored output.",
    )
    color_group.add_argument(
        "--no-color",
        dest="color",
        action="store_false",
        help="Disable ANSI colored output.",
    )
    args = parser.parse_args(argv)

    try:
        summary = summarize_file(args.path)
    except TraceSummaryError as e:
        print(f"trace-summary: {e}", file=sys.stderr)
        return 1

    # Auto-detect color from the terminal when neither flag is given.
    color = args.color
    if color is None:
        color = sys.stdout.isatty()

    print(summary.render(color=color))
    return 0


if __name__ == "__main__":
    sys.exit(main())
