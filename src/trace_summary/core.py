"""Summarize a JSONL agent trace into a compact human-readable report."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class TraceSummaryError(Exception):
    """Raised on unrecoverable summary failures."""


# ANSI escape codes used by ``TraceSummary.render(color=True)``.
_RESET = "\033[0m"
_BOLD = "\033[1m"
_CYAN = "\033[36m"
_RED = "\033[31m"


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _load_jsonl(source: str | Path) -> list[dict[str, Any]]:
    p = Path(source)
    if not p.exists():
        raise TraceSummaryError(f"file not found: {p}")
    events: list[dict[str, Any]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise TraceSummaryError(f"{p}:{lineno}: invalid JSON: {e}") from e
    return events


# ---------------------------------------------------------------------------
# Field extraction helpers
# ---------------------------------------------------------------------------

def _cost(event: dict[str, Any]) -> float:
    for key in ("cost_usd", "cost", "price_usd", "usd"):
        val = event.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return 0.0


def _timestamp(event: dict[str, Any]) -> float | None:
    for key in ("timestamp", "ts", "time", "created_at", "at"):
        val = event.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return None


def _tool_name(event: dict[str, Any]) -> str | None:
    # Common patterns for tool call events
    for key in ("tool", "tool_name", "name", "step"):
        val = event.get(key)
        if val is not None:
            return str(val)
    return None


def _has_error(event: dict[str, Any]) -> bool:
    for key in ("error", "err", "exception"):
        val = event.get(key)
        if val:
            return True
    return False


def _kind(event: dict[str, Any]) -> str:
    for key in ("kind", "type", "event_type"):
        val = event.get(key)
        if val is not None:
            return str(val)
    return "unknown"


def _tokens_in(event: dict[str, Any]) -> int:
    for key in ("tokens_in", "input_tokens", "prompt_tokens"):
        val = event.get(key)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    return 0


def _tokens_out(event: dict[str, Any]) -> int:
    for key in ("tokens_out", "output_tokens", "completion_tokens"):
        val = event.get(key)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    return 0


# ---------------------------------------------------------------------------
# Summary dataclass
# ---------------------------------------------------------------------------

@dataclass
class TraceSummary:
    """Summary of a JSONL agent trace.

    Attributes:
        event_count: total number of events.
        error_count: events with a non-empty error field.
        total_cost_usd: sum of cost_usd / cost / price_usd across events.
        total_tokens_in: sum of tokens_in / input_tokens / prompt_tokens.
        total_tokens_out: sum of tokens_out / output_tokens / completion_tokens.
        first_ts: earliest timestamp, or None.
        last_ts: latest timestamp, or None.
        duration_seconds: last_ts - first_ts, or None.
        tool_counts: dict mapping tool names to call counts.
        kind_counts: dict mapping event kinds to counts.
        lanes: set of distinct lane values.
    """

    event_count: int = 0
    error_count: int = 0
    total_cost_usd: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    first_ts: float | None = None
    last_ts: float | None = None
    duration_seconds: float | None = None
    tool_counts: dict[str, int] = field(default_factory=dict)
    kind_counts: dict[str, int] = field(default_factory=dict)
    lanes: set[str] = field(default_factory=set)

    @property
    def total_tokens(self) -> int:
        return self.total_tokens_in + self.total_tokens_out

    def render(self, *, color: bool = False) -> str:
        """Return a human-readable multiline summary string.

        Args:
            color: when ``True``, wrap labels and values in ANSI escape codes
                so the report stands out in a terminal. The error count is
                rendered in red when there are any errors. When ``False``
                (the default) the output is plain text with no escape codes.

        Returns:
            A multiline string. Only rows with meaningful data are included:
            cost/tokens/duration/lanes/etc. are omitted when empty.
        """
        # ANSI helpers. When color is disabled every wrapper is the identity
        # function, so the plain-text output is byte-for-byte unchanged.
        if color:
            def label(text: str) -> str:
                return f"{_BOLD}{_CYAN}{text}{_RESET}"

            def red(text: str) -> str:
                return f"{_RED}{text}{_RESET}"
        else:
            def label(text: str) -> str:
                return text

            def red(text: str) -> str:
                return text

        lines: list[str] = []
        lines.append(f"{label('Events:')}        {self.event_count}")
        err = str(self.error_count)
        lines.append(f"{label('Errors:')}        {red(err) if self.error_count else err}")
        if self.total_cost_usd != 0:
            lines.append(f"{label('Cost:')}          ${self.total_cost_usd:.4f}")
        if self.total_tokens > 0:
            lines.append(
                f"{label('Tokens:')}        {self.total_tokens:,}"
                f" (in={self.total_tokens_in:,} out={self.total_tokens_out:,})"
            )
        if self.duration_seconds is not None:
            lines.append(f"{label('Duration:')}      {self.duration_seconds:.1f}s")
        if self.lanes:
            lines.append(f"{label('Lanes:')}         {', '.join(sorted(self.lanes))}")
        if self.kind_counts:
            kinds_str = ", ".join(
                f"{k}={v}" for k, v in sorted(self.kind_counts.items(), key=lambda x: -x[1])
            )
            lines.append(f"{label('Event kinds:')}   {kinds_str}")
        if self.tool_counts:
            tools_str = ", ".join(
                f"{k}×{v}" for k, v in sorted(self.tool_counts.items(), key=lambda x: -x[1])
            )
            lines.append(f"{label('Tool calls:')}    {tools_str}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def summarize_trace(
    events: list[dict[str, Any]],
    *,
    tool_kinds: set[str] | None = None,
) -> TraceSummary:
    """Summarize a list of JSONL events.

    Args:
        events: list of event dicts.
        tool_kinds: if provided, only count events whose ``kind`` field is in
            this set as tool calls. Default: count events with a tool/name field.

    Returns:
        TraceSummary with aggregated fields.
    """
    summary = TraceSummary()
    timestamps: list[float] = []

    for event in events:
        summary.event_count += 1

        if _has_error(event):
            summary.error_count += 1

        summary.total_cost_usd += _cost(event)
        summary.total_tokens_in += _tokens_in(event)
        summary.total_tokens_out += _tokens_out(event)

        ts = _timestamp(event)
        if ts is not None:
            timestamps.append(ts)

        # Kind counts
        kind = _kind(event)
        summary.kind_counts[kind] = summary.kind_counts.get(kind, 0) + 1

        # Tool counts
        if tool_kinds is None or kind in tool_kinds:
            tool = _tool_name(event)
            if tool and tool != kind:  # avoid double-counting kind=name
                summary.tool_counts[tool] = summary.tool_counts.get(tool, 0) + 1

        # Lane
        lane = event.get("lane")
        if lane is not None:
            summary.lanes.add(str(lane))

    if timestamps:
        summary.first_ts = min(timestamps)
        summary.last_ts = max(timestamps)
        summary.duration_seconds = summary.last_ts - summary.first_ts

    return summary


def summarize_file(
    path: str | Path,
    *,
    tool_kinds: set[str] | None = None,
) -> TraceSummary:
    """Load a JSONL file and return its TraceSummary."""
    events = _load_jsonl(path)
    return summarize_trace(events, tool_kinds=tool_kinds)
