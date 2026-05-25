"""trace-summary: compact human-readable summary of a JSONL agent trace.

Public API:
    summarize_trace(events, *, tool_kinds=None) -> TraceSummary
    summarize_file(path, *, tool_kinds=None) -> TraceSummary
    TraceSummary    — event_count, error_count, cost, tokens, duration, etc.
    TraceSummaryError — base exception
"""

from .core import (
    TraceSummary,
    TraceSummaryError,
    summarize_file,
    summarize_trace,
)

__all__ = [
    "summarize_trace",
    "summarize_file",
    "TraceSummary",
    "TraceSummaryError",
]
__version__ = "0.1.0"
