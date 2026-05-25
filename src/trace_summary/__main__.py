"""CLI: python -m trace_summary <file.jsonl>"""
from __future__ import annotations
import sys

def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="trace-summary", description="Summarize a JSONL agent trace.")
    parser.add_argument("path", help="Path to the JSONL trace file")
    args = parser.parse_args(argv)
    from . import TraceSummaryError, summarize_file
    try:
        summary = summarize_file(args.path)
    except TraceSummaryError as e:
        print(f"trace-summary: {e}", file=sys.stderr)
        sys.exit(1)
    print(summary.render())

if __name__ == "__main__":
    main()
