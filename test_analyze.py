"""Offline checks for the results.tsv reader and reports."""

import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

import analyze

HEADER = b"commit\tval_bpb\tmemory_gb\tstatus\tdescription\n"
BASE = b"a1b2c3d\t0.997900\t44.0\tkeep\tbaseline\n"
CRASH = b"d4e5f6g\t0.000000\t0.0\tcrash\tdouble model width (OOM)\n"
DISCARD = b"c3d4e5f\t0.900000\t50.0\tdiscard\ttoo complicated\n"


def report(data, top=5):
    return analyze.summarize(analyze.records(io.BytesIO(data)), top)


class MetricsTests(unittest.TestCase):
    def test_program_example(self):
        result = report(
            HEADER
            + BASE
            + b"b2c3d4e\t0.993200\t44.2\tkeep\tincrease LR to 0.04\n"
            + b"c3d4e5f\t1.005000\t44.0\tdiscard\tswitch to GeLU activation\n"
            + CRASH
        )
        self.assertEqual(result["experiments"], 4)
        self.assertEqual(result["counts"], {"keep": 2, "discard": 1, "crash": 1})
        self.assertEqual(result["keep_rate"], 2 / 3)
        self.assertEqual(result["best_kept"]["commit"], "b2c3d4e")
        self.assertEqual(result["improvement_bpb"], 0.0047)
        self.assertAlmostEqual(result["improvement_percent"], 100 * 0.0047 / 0.9979)
        self.assertEqual(result["top_hits"][0]["delta_bpb"], 0.0047)
        self.assertEqual(result["skipped"], 0)

    def test_resume_preserves_order_retries_and_previous_keep(self):
        bom = b"\xef\xbb\xbf"
        data = (
            bom
            + HEADER
            + CRASH
            + BASE
            + DISCARD
            + b"\n"
            + bom
            + HEADER
            + b"a1b2c3d\t1.000000\t42\t KEEP \tsimpler, smaller\n"
            + CRASH
            + b"e1e2e3e\t0.997900\t42\tkeep\tretry"
        )
        result = report(data.replace(b"\n", b"\r\n"))
        self.assertEqual(result["repeated_headers"], 1)
        self.assertEqual(result["experiments"], 6)
        self.assertEqual(result["baseline"]["line"], 3)
        self.assertEqual(result["best_kept"]["line"], 3)
        self.assertEqual(result["latest_kept"]["line"], 9)
        self.assertEqual(result["peak_memory"]["line"], 4)
        self.assertEqual(result["improvement_bpb"], 0)
        hits = result["top_hits"]
        self.assertEqual([h["delta_bpb"] for h in hits], [0.0021, -0.0021])
        self.assertEqual([h["previous_kept_line"] for h in hits], [7, 3])
        self.assertEqual(hits[1]["description"], "simpler, smaller")

    def test_no_decisions_or_no_keeps(self):
        for data in [HEADER, HEADER + CRASH, HEADER + b"partial"]:
            result = report(data)
            for key in ("baseline", "best_kept", "peak_memory", "keep_rate", "improvement_percent"):
                self.assertIsNone(result[key])
            self.assertIn("Keep rate: n/a", analyze.render(result))
        result = report(HEADER + CRASH + DISCARD)
        self.assertEqual(result["baseline"]["line"], 3)
        self.assertEqual(result["keep_rate"], 0)
        self.assertIsNone(result["improvement_bpb"])
        self.assertEqual(result["top_hits"], [])
        self.assertLess(report(HEADER + DISCARD + BASE)["improvement_bpb"], 0)

    def test_equal_improvements_across_one_bpb_prefer_earliest(self):
        rows = b"".join(
            b"x\t" + value + b"\t42\tkeep\ttie\n" for value in (b"1.1", b"1", b"0.9", b"0.8")
        )
        self.assertEqual([h["line"] for h in report(HEADER + rows, 2)["top_hits"]], [3, 4])
        self.assertEqual(report(HEADER + rows, 0)["top_hits"], [])

    def test_heap_matches_full_stable_sort(self):
        rng = random.Random(2026)
        rows = []
        kept = []
        for line in range(2, 1002):
            status = rng.choice(["keep", "discard", "crash"])
            score = 0 if status == "crash" else rng.randrange(975000, 975010)
            if status == "keep":
                kept.append((line, score))
            rows.append(f"x\t{score / 1e6:.6f}\t{44 if score else 0}\t{status}\ttest\n".encode())
        data = HEADER + b"".join(rows)
        deltas = [(prev - curr, line) for (_, prev), (line, curr) in pairwise(kept)]
        expected = sorted(deltas, key=lambda pair: -pair[0])
        for k in (1, 5, analyze.MAX_TOP):
            result = report(data, k)
            self.assertEqual(result["experiments"], len(rows))
            self.assertEqual(result["best_kept"]["line"], min(kept, key=lambda pair: pair[1])[0])
            self.assertEqual(
                [(h["delta_bpb"], h["line"]) for h in result["top_hits"]],
                [(delta / 1e6, line) for delta, line in expected[:k]],
            )


class ReaderTests(unittest.TestCase):
    def test_missing_or_wrong_header_fails_closed(self):
        for data in [b"", b"\n", BASE, HEADER.replace(b"\t", b","), b"\xff\n" + HEADER]:
            with self.assertRaisesRegex(ValueError, "header"):
                report(data)

    def test_corruption_cannot_change_metrics_or_swallow_next_row(self):
        bad = [
            BASE.replace(b"keep", b"pending"),
            CRASH.replace(b"0.0\tcrash", b"4.0\tcrash"),
            BASE.replace(b"44.0", b"-4"),
            BASE.replace(b"baseline", b""),
            BASE.replace(b"baseline", b"\xff"),
            BASE.replace(b"baseline", b"\x1b[2J"),
            BASE.replace(b"baseline", b"extra\tcolumn"),
            BASE.replace(b"44.0", b"0"),
        ]
        bad.extend(
            BASE.replace(b"0.997900", value)
            for value in (b"0", b"NaN", b"inf", b"-1", b"1e99", b"0.0000001")
        )
        result = report(HEADER + b"".join(bad) + BASE + b"deadbee\t0.1")
        self.assertEqual(result["experiments"], 1)
        self.assertEqual(result["best_kept"]["line"], len(bad) + 2)
        self.assertEqual(result["skipped"], len(bad) + 1)
        self.assertEqual(result["skip_reasons"]["column_count"], 2)
        self.assertEqual(len(result["skip_examples"]), analyze.MAX_EXAMPLES)
        self.assertEqual(result["skip_examples"][0], {"line": 2, "reason": "invalid_status"})

    def test_byte_limit_and_oversized_tail(self):
        class Guarded(io.BytesIO):
            def readline(self, size=-1):
                if not 0 < size <= analyze.MAX_LINE + 1:
                    raise AssertionError("unbounded read")
                return super().readline(size)

            def read(self, *args):
                raise AssertionError("use bounded readline")

        exact = BASE[:-1] + b"x" * (analyze.MAX_LINE - len(BASE)) + b"\n"
        stream = Guarded(
            HEADER
            + exact
            + b"x"
            + exact
            + b"x" * 2_000_000
            + b"\n"
            + CRASH
            + b"x" * (analyze.MAX_LINE + 1)
        )
        result = analyze.summarize(analyze.records(stream))
        self.assertEqual(result["experiments"], 2)
        self.assertEqual(result["counts"]["crash"], 1)
        self.assertEqual(result["skip_reasons"], {"oversized": 3})
        self.assertEqual([e["line"] for e in result["skip_examples"]], [3, 4, 6])


class CompareTests(unittest.TestCase):
    def test_attempt_limit_does_not_read_the_next_line(self):
        def rows():
            yield from analyze.records(io.BytesIO(HEADER + BASE + HEADER + b"broken\n" + CRASH))
            self.fail("read beyond the two requested attempts")

        run = analyze.summarize(rows(), attempts=2)
        self.assertEqual(run["experiments"], 2)
        self.assertEqual(run["counts"]["crash"], 1)
        self.assertEqual(run["skipped"], 1)
        self.assertEqual(run["repeated_headers"], 1)

    def test_measurements_keep_their_direction_and_precision(self):
        earlier = report(HEADER + BASE + DISCARD)
        now = report(HEADER + BASE + b"x\t0.997899\t44.1\tkeep\ttune\n")
        result = analyze.compare(earlier, now)
        self.assertEqual(result["bpb_saved"], 0.000001)
        self.assertEqual(result["extra_peak_gb"], -5.9)
        self.assertEqual(result["extra_crashes"], 0)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(analyze.compare(now, earlier)["bpb_saved"], -0.000001)

    def test_no_kept_run_and_different_histories(self):
        earlier = report(HEADER + DISCARD)
        now = report(HEADER + BASE + CRASH)
        result = analyze.compare(earlier, now)
        self.assertIsNone(result["bpb_saved"])
        self.assertEqual(result["extra_crashes"], 1)
        self.assertEqual(result["warnings"], ["different_attempt_counts", "different_baselines"])
        crashed = analyze.compare(report(HEADER + CRASH), earlier)
        self.assertIsNone(crashed["extra_peak_gb"])
        self.assertIn("missing_baseline", crashed["warnings"])


class CommandTests(unittest.TestCase):
    def run_cli(self, data, *args):
        return subprocess.run(
            [sys.executable, "-B", analyze.__file__, *args, "-"],
            input=data,
            check=False,
            capture_output=True,
            timeout=10,
        )

    def test_json_reproducible_and_strict_still_emits_report(self):
        data = HEADER + BASE.replace(b"baseline", "π, trial".encode()) + b"partial"
        normal = self.run_cli(data, "--json")
        strict = self.run_cli(data, "--json", "--strict")
        self.assertEqual(normal.returncode, 0)
        self.assertEqual(strict.returncode, 1)
        self.assertEqual(normal.stdout, strict.stdout)
        self.assertEqual(json.loads(normal.stdout), report(data))
        self.assertNotIn(str(Path.cwd()), normal.stdout.decode())

    def test_compare_caps_each_input_and_keeps_strict_status(self):
        with tempfile.TemporaryDirectory() as folder:
            prior = Path(folder, "prior run.tsv")
            prior.write_bytes(HEADER + b"incomplete\n" + BASE + CRASH + BASE)
            args = ("--compare-to", str(prior), "--attempts", "2", "--strict", "--top", "0")
            data = HEADER + BASE + DISCARD + b"ignored\n"
            result = self.run_cli(data, *args, "--json")
            self.assertEqual(result.returncode, 1)
            combined = json.loads(result.stdout)
            self.assertEqual(combined["reference"]["experiments"], 2)
            self.assertEqual(combined["current"]["experiments"], 2)
            self.assertEqual(combined["current"]["skipped"], 0)
            self.assertEqual(combined["comparison"]["warnings"], ["skipped_rows"])
            self.assertEqual(combined["comparison"]["extra_crashes"], -1)
            self.assertNotIn(folder, result.stdout.decode())
            text = self.run_cli(data, *args)
            self.assertIn(b"BPB saved: +0.000000", text.stdout)
            self.assertIn(b"Extra peak memory: +6.000000 GB", text.stdout)
            self.assertIn(b"skipped rows", text.stdout)
            partial = self.run_cli(HEADER + CRASH, *args)
            self.assertIn(b"BPB saved: n/a", partial.stdout)
            self.assertIn(b"Extra peak memory: n/a", partial.stdout)

    def test_reference_can_arrive_from_stdin(self):
        with tempfile.TemporaryDirectory() as folder:
            current = Path(folder, "today.tsv")
            current.write_bytes(HEADER + BASE + DISCARD)
            result = self.run_cli(HEADER + BASE + CRASH, str(current), "--json", "--compare-to")
            self.assertEqual(result.returncode, 0)
            parsed = json.loads(result.stdout)
            self.assertEqual(parsed["current"], report(HEADER + BASE + DISCARD))
            self.assertEqual(parsed["reference"], report(HEADER + BASE + CRASH))
            self.assertEqual(parsed["comparison"]["extra_crashes"], -1)
            invalid = self.run_cli(b"wrong header\n", str(current), "--compare-to")
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse(invalid.stdout)

    def test_invalid_comparisons_have_no_partial_output(self):
        for args in [("--compare-to", "-"), ("--attempts", "0"), ("--attempts", "-5")]:
            result = self.run_cli(HEADER + BASE, *args)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertNotIn(b"Traceback", result.stderr)

    def test_text_and_invalid_input(self):
        result = self.run_cli(HEADER + BASE + CRASH, "--strict")
        self.assertEqual(result.returncode, 0)
        self.assertIn(b"Keep rate: 1/1 (100.0%)", result.stdout)
        for data, args in [(BASE, []), (HEADER, ["--top", "-1"]), (HEADER, ["--top", "51"])]:
            result = self.run_cli(data, *args)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertNotIn(b"Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
