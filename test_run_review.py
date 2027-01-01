"""Check memory budgets, one-pass checkpoints and private offline reports."""

import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import analyze
from run_review import render_html

HEADER = (analyze.HEADER + "\n").encode()
GOOD = b"base\t1.002000\t11.000000\tkeep\tbaseline\n"
MISS = b"drop\t0.6\t13\tdiscard\tignored\n"
FAIL = b"zero\t0\t0\tcrash\tnothing measured\n"
FAST = b"high\t0.880000\t12.000001\tkeep\thigh memory\n"
FIT = b"low\t0.910000\t12.000000\tkeep\tfits exactly\n"


def review(data, limit=12.0, at=None, attempts=None, top=5):
    return analyze.summarize(
        analyze.records(io.BytesIO(data)), top, attempts, trajectory=analyze.Trajectory(limit, at)
    )


class ReviewTests(unittest.TestCase):
    def test_keep_ranking_limit_does_not_censor_the_log(self):
        source = HEADER + GOOD + FAST + MISS + FAIL + FIT + FIT
        a = review(source)
        self.assertEqual(a["best_kept"]["commit"], "high")
        self.assertEqual(a["peak_memory"]["memory_gb"], 13)
        trajectory = a.pop("trajectory")
        self.assertEqual(a, analyze.summarize(analyze.records(io.BytesIO(source))))
        self.assertEqual(trajectory["best"]["commit"], "low")
        self.assertEqual(trajectory["first_reached"], 5)
        self.assertEqual(trajectory["eligible_keeps"], 3)
        self.assertEqual([p["attempts"] for p in trajectory["checkpoints"]], [1, 2, 4, 6])

    def test_milestones_are_exact_and_crashes_consume_attempts(self):
        log = HEADER + FAIL + b"partial\n" + HEADER + GOOD + FAST + FIT + b"late\n"
        run = review(log, at=(1, 2, 3, 8), attempts=4, top=0)
        self.assertEqual(run["repeated_headers"], 1)
        self.assertEqual(run["skipped"], 1)
        self.assertEqual(run["top_hits"], [])
        curve = run["trajectory"]
        self.assertEqual(curve["unreached"], [8])
        self.assertEqual([p["best_bpb"] for p in curve["checkpoints"]], [None, 1.002, 1.002, 0.91])
        self.assertEqual([p["best_line"] for p in curve["checkpoints"]], [None, 5, 5, 7])
        self.assertEqual([p["crashes"] for p in curve["checkpoints"]], [1, 1, 1, 1])
        self.assertEqual(curve["checkpoints"][-1]["peak_gb"], 12.000001)

    def test_one_pass_matches_fresh_prefix_scans(self):
        randomizer = random.Random(22)
        raw = HEADER + b"".join(randomizer.choices([GOOD, MISS, FAST, FAIL, FIT, HEADER, b"?\n"], k=530))
        checkpoints = [1, 3, 8, 25, 50, 100, 140, 250]
        run = review(raw, None, at=checkpoints)
        for point in run["trajectory"]["checkpoints"]:
            prefix = analyze.summarize(
                analyze.records(io.BytesIO(raw)), attempts=point["attempts"]
            )
            self.assertEqual(point["crashes"], prefix["counts"]["crash"])
            best = prefix["best_kept"]
            self.assertEqual(point["best_line"], best and best["line"])
            self.assertEqual(point["best_bpb"], best and best["val_bpb"])
            peak = prefix["peak_memory"]
            self.assertEqual(point["peak_gb"], peak and peak["memory_gb"])

    def test_zero_attempts_or_no_eligible_keeps(self):
        for data in [HEADER, HEADER + MISS + FAIL, HEADER + FAST]:
            report = review(data)
            self.assertIsNone(report["trajectory"]["best"])
            self.assertIsNone(report["trajectory"]["first_reached"])
            self.assertIn("No eligible keep", render_html(report))
            self.assertNotIn("<svg", render_html(report))
        self.assertIn("No valid attempts", render_html(review(HEADER)))

    def test_budget_can_reverse_the_raw_result_without_rounding_loss(self):
        a = review(HEADER + GOOD + FIT)
        b = review(HEADER + GOOD + FAST)
        diff = analyze.compare(a, b)
        self.assertEqual(diff["bpb_saved"], 0.03)
        self.assertEqual(diff["eligible_bpb_saved"], -0.092)
        self.assertEqual(diff["extra_peak_gb"], 0.000001)
        self.assertIsNone(analyze.compare(a, review(HEADER + FAIL))["eligible_bpb_saved"])
        with self.assertRaisesRegex(ValueError, "limits differ"):
            analyze.compare(a, review(HEADER + GOOD, limit=10))

    def test_output_is_inert_and_does_not_expose_skipped_content(self):
        data = HEADER + GOOD + b"<X>\t0.98\t7\tkeep\t</style><img src=one> & \"quote\"\nprivate\n"
        html = render_html(review(data))
        self.assertIn("&lt;X&gt;", html)
        self.assertIn("&lt;/style&gt;&lt;img", html)
        self.assertNotIn("<img", html)
        self.assertNotIn("<script", html)
        self.assertNotIn("private", html)
        self.assertIn("skipped", html)
        self.assertIn("default-src 'none'", html)

    def test_stopping_does_not_overread_and_snapshots_are_numeric(self):
        def lines():
            yield 1, HEADER
            for i in range(1, 101):
                yield i + 1, GOOD
            raise AssertionError("reader went past attempt budget")

        curve = analyze.summarize(lines(), 0, 100, trajectory=analyze.Trajectory())["trajectory"]
        self.assertEqual(len(curve["checkpoints"]), 8)
        self.assertTrue(all(isinstance(value, (int, float)) for p in curve["checkpoints"] for value in p.values()))

    def test_normalized_labels_and_per_line_bom(self):
        bom = b"\xef\xbb\xbf"
        run = review(bom + HEADER + bom + GOOD + "a\u2003b\t0.99\t5\tkeep\tx\n".encode())
        self.assertEqual(run["experiments"], 1)
        self.assertEqual(run["skip_reasons"], {"invalid_label": 1})

    def test_unequal_runs_keep_unmeasured_checkpoints_distinct(self):
        ref = review(HEADER + GOOD + FIT + FAIL)
        current = review(HEADER + GOOD + FIT + FAIL + FAST)
        diff = analyze.compare(ref, current)
        html = render_html({"comparison": diff, "reference": ref, "current": current}, 8)
        self.assertEqual(html.count("No checkpoint"), 2)
        self.assertIn("Attempt counts differ", html)
        self.assertIn("Reference ended before", html)
        self.assertIn("Current ended before", html)


class ReportCommandTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", str(Path(analyze.__file__)), "-", *args],
            input=HEADER + GOOD + FAST + FIT + b"incomplete\n", capture_output=True, timeout=10,
        )

    def test_option_errors_do_not_emit_partial_files(self):
        for flags in [
            ["--at", "0"], ["--at", "1,"], ["--at", "-2"], ["--at", ",".join(["4"]*33)],
            ["--memory-gb", "nan"], ["--memory-gb", "0"], ["--memory-gb", "42.0000008"],
            ["--json", "--html"],
        ]:
            res = self.run_cli(*flags)
            self.assertEqual(res.returncode, 2)
            self.assertFalse(res.stdout)
            self.assertNotIn(b"Traceback", res.stderr)

    def test_checkpoints_in_text_and_json(self):
        flags = ("--at", "5,1,1,2", "--memory-gb", "12", "--strict")
        text = self.run_cli(*flags)
        self.assertEqual(text.returncode, 1)
        self.assertIn(b"Attempt 2 | 1.002000 BPB", text.stdout)
        result = self.run_cli(*flags, "--json")
        self.assertEqual(result.returncode, 1)
        data = json.loads(result.stdout)["trajectory"]
        self.assertEqual(data["unreached"], [5])
        self.assertEqual(data["best"]["commit"], "low")
        self.assertEqual([row["attempts"] for row in data["checkpoints"]], [1, 2, 3])

    def test_two_inputs_and_strict_html_are_reproducible(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "not-for-export.tsv"
            path.write_bytes(HEADER + GOOD + FIT + MISS)
            flags = ("--compare-to", str(path), "--strict", "--html", "--memory-gb", "12")
            result = self.run_cli(*flags)
            self.assertEqual(result.returncode, 1)
            self.assertNotIn(b"not-for-export", result.stdout)
            self.assertTrue(result.stdout.startswith(b"<!doctype html>"))
            self.assertEqual(result.stdout, self.run_cli(*flags).stdout)


if __name__ == "__main__":
    unittest.main()
