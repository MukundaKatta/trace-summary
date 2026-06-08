"""Tests for trace-summary.

These tests use only the Python standard library (``unittest``) so they run
without any third-party test dependencies. Run them with::

    python3 -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Make the in-tree ``src`` layout importable without an editable install.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from trace_summary import (  # noqa: E402
    TraceSummary,
    TraceSummaryError,
    summarize_file,
    summarize_trace,
)


class EventCountTests(unittest.TestCase):
    def test_event_count_empty(self):
        self.assertEqual(summarize_trace([]).event_count, 0)

    def test_event_count_single(self):
        self.assertEqual(summarize_trace([{"kind": "llm_call"}]).event_count, 1)

    def test_event_count_multiple(self):
        events = [{"kind": "a"}, {"kind": "b"}, {"kind": "c"}]
        self.assertEqual(summarize_trace(events).event_count, 3)


class ErrorCountTests(unittest.TestCase):
    def test_error_count_none(self):
        s = summarize_trace([{"kind": "llm_call"}, {"kind": "tool_call"}])
        self.assertEqual(s.error_count, 0)

    def test_error_count_with_errors(self):
        events = [
            {"kind": "tool_call", "error": "timeout"},
            {"kind": "tool_call"},
            {"kind": "tool_call", "error": "not found"},
        ]
        self.assertEqual(summarize_trace(events).error_count, 2)

    def test_error_empty_string_not_counted(self):
        self.assertEqual(summarize_trace([{"kind": "a", "error": ""}]).error_count, 0)

    def test_error_fallback_keys(self):
        events = [{"err": "boom"}, {"exception": "kaboom"}]
        self.assertEqual(summarize_trace(events).error_count, 2)


class CostTests(unittest.TestCase):
    def test_total_cost_zero(self):
        self.assertEqual(summarize_trace([{"kind": "a"}]).total_cost_usd, 0.0)

    def test_total_cost_cost_usd(self):
        events = [{"cost_usd": 0.01}, {"cost_usd": 0.02}]
        self.assertAlmostEqual(summarize_trace(events).total_cost_usd, 0.03)

    def test_total_cost_fallback_keys(self):
        events = [{"cost": 0.005}, {"price_usd": 0.003}, {"usd": 0.002}]
        self.assertAlmostEqual(summarize_trace(events).total_cost_usd, 0.01)

    def test_cost_non_numeric_ignored(self):
        # A garbage value should be ignored, not crash, and the next key tried.
        s = summarize_trace([{"cost_usd": "oops", "cost": 0.5}])
        self.assertAlmostEqual(s.total_cost_usd, 0.5)


class TokenTests(unittest.TestCase):
    def test_tokens_zero(self):
        s = summarize_trace([{"kind": "a"}])
        self.assertEqual(s.total_tokens_in, 0)
        self.assertEqual(s.total_tokens_out, 0)
        self.assertEqual(s.total_tokens, 0)

    def test_tokens_in_multiple_keys(self):
        events = [{"tokens_in": 100}, {"input_tokens": 50}, {"prompt_tokens": 25}]
        self.assertEqual(summarize_trace(events).total_tokens_in, 175)

    def test_tokens_out_multiple_keys(self):
        events = [{"tokens_out": 80}, {"output_tokens": 40}, {"completion_tokens": 20}]
        self.assertEqual(summarize_trace(events).total_tokens_out, 140)

    def test_total_tokens_sum(self):
        s = summarize_trace([{"tokens_in": 100, "tokens_out": 50}])
        self.assertEqual(s.total_tokens, 150)


class DurationTests(unittest.TestCase):
    def test_duration_none_when_no_timestamps(self):
        s = summarize_trace([{"kind": "a"}])
        self.assertIsNone(s.first_ts)
        self.assertIsNone(s.last_ts)
        self.assertIsNone(s.duration_seconds)

    def test_duration_single_event(self):
        s = summarize_trace([{"timestamp": 1000.0}])
        self.assertEqual(s.first_ts, 1000.0)
        self.assertEqual(s.last_ts, 1000.0)
        self.assertEqual(s.duration_seconds, 0.0)

    def test_duration_multiple(self):
        events = [{"timestamp": 1000.0}, {"ts": 1050.0}, {"time": 1100.0}]
        s = summarize_trace(events)
        self.assertEqual(s.first_ts, 1000.0)
        self.assertEqual(s.last_ts, 1100.0)
        self.assertAlmostEqual(s.duration_seconds, 100.0)

    def test_duration_out_of_order(self):
        # Events need not be sorted; min/max still produce the right span.
        events = [{"ts": 1100.0}, {"ts": 1000.0}, {"ts": 1050.0}]
        s = summarize_trace(events)
        self.assertEqual(s.first_ts, 1000.0)
        self.assertEqual(s.last_ts, 1100.0)
        self.assertAlmostEqual(s.duration_seconds, 100.0)


class KindCountTests(unittest.TestCase):
    def test_kind_counts(self):
        events = [
            {"kind": "llm_call"},
            {"kind": "tool_call"},
            {"kind": "llm_call"},
            {"type": "llm_call"},
        ]
        s = summarize_trace(events)
        self.assertEqual(s.kind_counts["llm_call"], 3)
        self.assertEqual(s.kind_counts["tool_call"], 1)

    def test_kind_counts_unknown(self):
        s = summarize_trace([{"other_field": "x"}])
        self.assertEqual(s.kind_counts.get("unknown", 0), 1)


class ToolCountTests(unittest.TestCase):
    def test_tool_counts_name_field(self):
        events = [
            {"kind": "tool_call", "name": "web_search"},
            {"kind": "tool_call", "name": "web_search"},
            {"kind": "tool_call", "name": "read_file"},
        ]
        s = summarize_trace(events)
        self.assertEqual(s.tool_counts["web_search"], 2)
        self.assertEqual(s.tool_counts["read_file"], 1)

    def test_tool_counts_tool_field(self):
        s = summarize_trace([{"kind": "tool_call", "tool": "calculator"}])
        self.assertEqual(s.tool_counts["calculator"], 1)

    def test_tool_counts_empty_when_no_tools(self):
        s = summarize_trace([{"kind": "llm_call"}])
        self.assertNotIn("llm_call", s.tool_counts)

    def test_tool_kinds_filter(self):
        # Only events whose kind is in tool_kinds should be counted as tools.
        events = [
            {"kind": "tool_call", "tool": "search"},
            {"kind": "llm_call", "tool": "search"},  # filtered out
        ]
        s = summarize_trace(events, tool_kinds={"tool_call"})
        self.assertEqual(s.tool_counts.get("search"), 1)


class LaneTests(unittest.TestCase):
    def test_lanes_collected(self):
        events = [{"lane": "worker-1"}, {"lane": "worker-2"}, {"lane": "worker-1"}]
        self.assertEqual(summarize_trace(events).lanes, {"worker-1", "worker-2"})

    def test_lanes_empty_when_none(self):
        self.assertEqual(summarize_trace([{"kind": "a"}]).lanes, set())


class RenderTests(unittest.TestCase):
    def test_render_contains_event_count(self):
        self.assertIn("1", summarize_trace([{"kind": "a"}]).render())

    def test_render_contains_error_count(self):
        self.assertIn("1", summarize_trace([{"error": "boom"}]).render())

    def test_render_contains_cost_when_nonzero(self):
        self.assertIn("0.05", summarize_trace([{"cost_usd": 0.05}]).render())

    def test_render_no_cost_when_zero(self):
        self.assertNotIn("Cost", summarize_trace([{"kind": "a"}]).render())

    def test_str_delegates_to_render(self):
        s = summarize_trace([{"kind": "a"}])
        self.assertEqual(str(s), s.render())

    def test_render_plain_has_no_ansi(self):
        s = summarize_trace([{"kind": "a", "error": "boom", "cost_usd": 0.05}])
        out = s.render(color=False)
        self.assertNotIn("\033[", out)

    def test_render_color_adds_ansi(self):
        s = summarize_trace([{"kind": "a", "cost_usd": 0.05}])
        out = s.render(color=True)
        self.assertIn("\033[", out)
        # Stripping the escape codes should yield the plain output.
        self.assertIn("Events:", out)

    def test_render_color_marks_errors_red(self):
        s = summarize_trace([{"error": "boom"}])
        out = s.render(color=True)
        # Red escape only appears when there are errors.
        self.assertIn("\033[31m", out)

    def test_render_color_no_red_without_errors(self):
        s = summarize_trace([{"kind": "a"}])
        out = s.render(color=True)
        self.assertNotIn("\033[31m", out)


class SummarizeFileTests(unittest.TestCase):
    def test_summarize_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"kind": "llm_call", "cost_usd": 0.01}) + "\n")
            f.write(json.dumps({"kind": "tool_call", "name": "search"}) + "\n")
            path = f.name
        try:
            s = summarize_file(path)
            self.assertEqual(s.event_count, 2)
            self.assertAlmostEqual(s.total_cost_usd, 0.01)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_summarize_file_skips_blank_lines(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"kind": "a"}) + "\n")
            f.write("\n")
            f.write("   \n")
            f.write(json.dumps({"kind": "b"}) + "\n")
            path = f.name
        try:
            self.assertEqual(summarize_file(path).event_count, 2)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_summarize_file_missing_raises(self):
        with self.assertRaisesRegex(TraceSummaryError, "not found"):
            summarize_file("/tmp/__no_such_trace__.jsonl")

    def test_summarize_file_invalid_json_raises(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write("not json\n")
            path = f.name
        try:
            with self.assertRaisesRegex(TraceSummaryError, "invalid JSON"):
                summarize_file(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_summarize_file_accepts_path_object(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"kind": "a"}) + "\n")
            path = Path(f.name)
        try:
            self.assertEqual(summarize_file(path).event_count, 1)
        finally:
            path.unlink(missing_ok=True)


class CliTests(unittest.TestCase):
    def _run(self, argv):
        import contextlib
        import io

        from trace_summary.__main__ import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_summarizes_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"kind": "llm_call", "cost_usd": 0.02}) + "\n")
            path = f.name
        try:
            code, out, _ = self._run([path, "--no-color"])
            self.assertEqual(code, 0)
            self.assertIn("Events:", out)
            self.assertIn("0.0200", out)
            self.assertNotIn("\033[", out)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_cli_force_color(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"kind": "a"}) + "\n")
            path = f.name
        try:
            code, out, _ = self._run([path, "--color"])
            self.assertEqual(code, 0)
            self.assertIn("\033[", out)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_cli_missing_file_returns_1(self):
        code, _, err = self._run(["/tmp/__no_such_trace__.jsonl", "--no-color"])
        self.assertEqual(code, 1)
        self.assertIn("not found", err)


if __name__ == "__main__":
    unittest.main()
