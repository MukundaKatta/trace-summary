"""Tests for trace-summary."""

import json
import sys
import os
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from trace_summary import (
    TraceSummary,
    TraceSummaryError,
    summarize_file,
    summarize_trace,
)


def make_events(*dicts):
    return list(dicts)


# ---------------------------------------------------------------------------
# event_count
# ---------------------------------------------------------------------------

def test_event_count_empty():
    s = summarize_trace([])
    assert s.event_count == 0


def test_event_count_single():
    s = summarize_trace([{"kind": "llm_call"}])
    assert s.event_count == 1


def test_event_count_multiple():
    events = [{"kind": "a"}, {"kind": "b"}, {"kind": "c"}]
    s = summarize_trace(events)
    assert s.event_count == 3


# ---------------------------------------------------------------------------
# error_count
# ---------------------------------------------------------------------------

def test_error_count_none():
    s = summarize_trace([{"kind": "llm_call"}, {"kind": "tool_call"}])
    assert s.error_count == 0


def test_error_count_with_errors():
    events = [
        {"kind": "tool_call", "error": "timeout"},
        {"kind": "tool_call"},
        {"kind": "tool_call", "error": "not found"},
    ]
    s = summarize_trace(events)
    assert s.error_count == 2


def test_error_empty_string_not_counted():
    events = [{"kind": "a", "error": ""}]
    s = summarize_trace(events)
    assert s.error_count == 0


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------

def test_total_cost_zero():
    s = summarize_trace([{"kind": "a"}])
    assert s.total_cost_usd == 0.0


def test_total_cost_cost_usd():
    events = [{"cost_usd": 0.01}, {"cost_usd": 0.02}]
    s = summarize_trace(events)
    assert s.total_cost_usd == pytest.approx(0.03)


def test_total_cost_fallback_keys():
    events = [{"cost": 0.005}, {"price_usd": 0.003}, {"usd": 0.002}]
    s = summarize_trace(events)
    assert s.total_cost_usd == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# tokens
# ---------------------------------------------------------------------------

def test_tokens_zero():
    s = summarize_trace([{"kind": "a"}])
    assert s.total_tokens_in == 0
    assert s.total_tokens_out == 0
    assert s.total_tokens == 0


def test_tokens_in_multiple_keys():
    events = [
        {"tokens_in": 100},
        {"input_tokens": 50},
        {"prompt_tokens": 25},
    ]
    s = summarize_trace(events)
    assert s.total_tokens_in == 175


def test_tokens_out_multiple_keys():
    events = [
        {"tokens_out": 80},
        {"output_tokens": 40},
        {"completion_tokens": 20},
    ]
    s = summarize_trace(events)
    assert s.total_tokens_out == 140


def test_total_tokens_sum():
    events = [{"tokens_in": 100, "tokens_out": 50}]
    s = summarize_trace(events)
    assert s.total_tokens == 150


# ---------------------------------------------------------------------------
# timestamps / duration
# ---------------------------------------------------------------------------

def test_duration_none_when_no_timestamps():
    s = summarize_trace([{"kind": "a"}])
    assert s.first_ts is None
    assert s.last_ts is None
    assert s.duration_seconds is None


def test_duration_single_event():
    s = summarize_trace([{"timestamp": 1000.0}])
    assert s.first_ts == 1000.0
    assert s.last_ts == 1000.0
    assert s.duration_seconds == 0.0


def test_duration_multiple():
    events = [
        {"timestamp": 1000.0},
        {"ts": 1050.0},
        {"time": 1100.0},
    ]
    s = summarize_trace(events)
    assert s.first_ts == 1000.0
    assert s.last_ts == 1100.0
    assert s.duration_seconds == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# kind_counts
# ---------------------------------------------------------------------------

def test_kind_counts():
    events = [
        {"kind": "llm_call"},
        {"kind": "tool_call"},
        {"kind": "llm_call"},
        {"type": "llm_call"},
    ]
    s = summarize_trace(events)
    assert s.kind_counts["llm_call"] == 3
    assert s.kind_counts["tool_call"] == 1


def test_kind_counts_unknown():
    events = [{"other_field": "x"}]
    s = summarize_trace(events)
    assert s.kind_counts.get("unknown", 0) == 1


# ---------------------------------------------------------------------------
# tool_counts
# ---------------------------------------------------------------------------

def test_tool_counts_name_field():
    events = [
        {"kind": "tool_call", "name": "web_search"},
        {"kind": "tool_call", "name": "web_search"},
        {"kind": "tool_call", "name": "read_file"},
    ]
    s = summarize_trace(events)
    assert s.tool_counts["web_search"] == 2
    assert s.tool_counts["read_file"] == 1


def test_tool_counts_tool_field():
    events = [{"kind": "tool_call", "tool": "calculator"}]
    s = summarize_trace(events)
    assert s.tool_counts["calculator"] == 1


def test_tool_counts_empty_when_no_tools():
    events = [{"kind": "llm_call"}]
    s = summarize_trace(events)
    # No tool name field
    assert "llm_call" not in s.tool_counts


# ---------------------------------------------------------------------------
# lanes
# ---------------------------------------------------------------------------

def test_lanes_collected():
    events = [
        {"lane": "worker-1"},
        {"lane": "worker-2"},
        {"lane": "worker-1"},
    ]
    s = summarize_trace(events)
    assert s.lanes == {"worker-1", "worker-2"}


def test_lanes_empty_when_none():
    s = summarize_trace([{"kind": "a"}])
    assert s.lanes == set()


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

def test_render_contains_event_count():
    s = summarize_trace([{"kind": "a"}])
    assert "1" in s.render()


def test_render_contains_error_count():
    s = summarize_trace([{"error": "boom"}])
    assert "1" in s.render()


def test_render_contains_cost_when_nonzero():
    s = summarize_trace([{"cost_usd": 0.05}])
    assert "0.05" in s.render()


def test_render_no_cost_when_zero():
    s = summarize_trace([{"kind": "a"}])
    assert "Cost" not in s.render()


def test_str_delegates_to_render():
    s = summarize_trace([{"kind": "a"}])
    assert str(s) == s.render()


# ---------------------------------------------------------------------------
# summarize_file
# ---------------------------------------------------------------------------

def test_summarize_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps({"kind": "llm_call", "cost_usd": 0.01}) + "\n")
        f.write(json.dumps({"kind": "tool_call", "name": "search"}) + "\n")
        path = f.name
    try:
        s = summarize_file(path)
        assert s.event_count == 2
        assert s.total_cost_usd == pytest.approx(0.01)
    finally:
        Path(path).unlink(missing_ok=True)


def test_summarize_file_missing_raises():
    with pytest.raises(TraceSummaryError, match="not found"):
        summarize_file("/tmp/__no_such_trace__.jsonl")


def test_summarize_file_invalid_json_raises():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write("not json\n")
        path = f.name
    try:
        with pytest.raises(TraceSummaryError, match="invalid JSON"):
            summarize_file(path)
    finally:
        Path(path).unlink(missing_ok=True)
