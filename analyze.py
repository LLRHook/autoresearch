"""Summarize or compare results.tsv logs in one bounded pass per file."""

import argparse
import heapq
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import BinaryIO

HEADER = "commit\tval_bpb\tmemory_gb\tstatus\tdescription"
MAX_LINE = 16 * 1024  # bytes including the line ending
MAX_EXAMPLES = 5
MAX_TOP = 50
MAX_CHECKPOINTS = 32
MICRO = 1_000_000
CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f]")
SPACE = re.compile(r"\s")
DECIMAL = re.compile(r"[0-9]{1,8}(?:\.[0-9]{1,6})?")


def records(stream: BinaryIO):
    """Yield physical lines. Drain oversized records without loading the tail."""
    number = 0
    while chunk := stream.readline(MAX_LINE + 1):
        number += 1
        if len(chunk) > MAX_LINE:
            while chunk and not chunk.endswith(b"\n"):
                chunk = stream.readline(MAX_LINE + 1)
            yield number, None
        else:
            yield number, chunk


@dataclass(frozen=True, slots=True)
class Experiment:
    line: int
    commit: str
    score: int  # millionths of a bit per byte, as printed by train.py
    memory_gb: float
    status: str
    description: str

    def report(self):
        return {
            "line": self.line,
            "commit": self.commit,
            "val_bpb": self.score / MICRO,
            "memory_gb": self.memory_gb,
            "status": self.status,
            "description": self.description,
        }


def parse_row(number: int, text: str) -> Experiment:
    if CONTROL.search(text):
        raise ValueError("control_character")
    fields = text.split("\t")
    if len(fields) != 5:
        raise ValueError("column_count")
    commit, bpb, memory, status, description = (field.strip() for field in fields)
    if not commit or not description or SPACE.search(commit):
        raise ValueError("invalid_label")
    status = status.lower()
    if status not in ("keep", "discard", "crash"):
        raise ValueError("invalid_status")
    # Fixed precision makes equal deltas tie exactly, even across powers of two.
    if not DECIMAL.fullmatch(bpb):
        raise ValueError("invalid_val_bpb")
    whole, _, fraction = bpb.partition(".")
    score = int(whole) * MICRO + int(fraction.ljust(6, "0"))
    if not DECIMAL.fullmatch(memory):
        raise ValueError("invalid_memory_gb")
    gb = float(memory)
    if status == "crash":
        if score or gb:
            raise ValueError("nonzero_crash")
    elif not score or not gb:
        raise ValueError("zero_measurement")
    return Experiment(number, commit, score, gb, status, description)


def decode_line(raw: bytes | None) -> str:
    if raw is None:
        raise ValueError("oversized")
    try:
        return raw.decode("utf-8").removeprefix("\ufeff").removesuffix("\n").removesuffix("\r")
    except UnicodeDecodeError:
        raise ValueError("invalid_utf8") from None


def numeric_checkpoints(raw: str) -> tuple[int, ...]:
    fields = raw.split(",")
    if len(fields) > MAX_CHECKPOINTS or any(not re.fullmatch(r"[0-9]{1,12}", v) for v in fields):
        raise argparse.ArgumentTypeError("use up to 32 comma-separated attempt counts")
    points = tuple(sorted(set(map(int, fields))))
    if points[0] < 1:
        raise argparse.ArgumentTypeError("checkpoints start at one attempt")
    return points


def memory_limit(raw: str) -> float:
    if not DECIMAL.fullmatch(raw) or float(raw) == 0:
        raise argparse.ArgumentTypeError("memory limit must be positive with at most six decimal places")
    return float(raw)


class Trajectory:
    """Small numeric snapshots. Keep one additional row, regardless of log length."""

    def __init__(self, limit_gb=None, checkpoints=None):
        self.limit_gb = limit_gb
        self.checkpoints = set(checkpoints or (1 << i for i in range(MAX_CHECKPOINTS)))
        self.custom = checkpoints or ()
        self.points = []
        self.eligible = 0
        self.best = None
        self.attempt = None

    def record(self, row, count, crashes, peak):
        if row.status == "keep" and (self.limit_gb is None or row.memory_gb <= self.limit_gb):
            self.eligible += 1
            if self.best is None or row.score < self.best.score:
                self.best, self.attempt = row, count
        if count in self.checkpoints:
            self.snapshot(count, crashes, peak)

    def snapshot(self, count, crashes, peak):
        self.points.append({
            "attempts": count,
            "best_bpb": self.best.score / MICRO if self.best else None,
            "best_line": self.best.line if self.best else None,
            "crashes": crashes,
            "peak_gb": peak.memory_gb if peak else None,
        })

    def finish(self, count, crashes, peak):
        if count and count not in self.checkpoints:
            self.snapshot(count, crashes, peak)
        return {
            "memory_limit_gb": self.limit_gb,
            "eligible_keeps": self.eligible,
            "best": self.best.report() if self.best else None,
            "first_reached": self.attempt,
            "checkpoints": self.points,
            "unreached": [n for n in self.custom if n > count],
        }


def summarize(lines, top: int = 5, attempts: int | None = None, *, trajectory=None) -> dict:
    """Compute notebook metrics in log order, retaining only the top K deltas."""
    if not 0 <= top <= MAX_TOP:
        raise ValueError(f"top must be between 0 and {MAX_TOP}")
    if attempts is not None and attempts <= 0:
        raise ValueError("attempts must be positive")
    counts = {"keep": 0, "discard": 0, "crash": 0}
    errors = Counter()
    examples = []
    count = headers = 0
    baseline = best = latest = peak = None
    hits = []

    for number, raw in lines:
        try:
            text = decode_line(raw)
            if not text.strip(" "):
                continue
            if text == HEADER:
                headers += 1
                continue
            if not headers:
                raise ValueError("missing_header")
            row = parse_row(number, text)
        except ValueError as exc:
            if not headers:
                raise ValueError(f"line {number}: expected header {HEADER!r}") from None
            reason = str(exc)
            errors[reason] += 1
            if len(examples) < MAX_EXAMPLES:
                examples.append({"line": number, "reason": reason})
            continue

        count += 1
        counts[row.status] += 1
        if row.status != "crash":
            if baseline is None:
                baseline = row
            if peak is None or row.memory_gb > peak.memory_gb:
                peak = row
        if row.status == "keep":
            if best is None or row.score < best.score:
                best = row
            if latest is not None and top:
                # At equal delta the later line is evicted first.
                hit = (latest.score - row.score, -number, row, latest.line)
                if len(hits) < top:
                    heapq.heappush(hits, hit)
                else:
                    heapq.heappushpop(hits, hit)
            latest = row
        if trajectory is not None:
            trajectory.record(row, count, counts["crash"], peak)
        # Crashes cost an attempt. Blank, malformed and repeated header lines do not.
        if attempts is not None and count == attempts:
            break

    if not headers:
        raise ValueError("missing results.tsv header")
    decided = counts["keep"] + counts["discard"]
    gain = baseline.score - best.score if best else None
    report = {
        "experiments": count,
        "counts": counts,
        "decided": decided,
        "keep_rate": counts["keep"] / decided if decided else None,
        "baseline": baseline.report() if baseline else None,
        "best_kept": best.report() if best else None,
        "latest_kept": latest.report() if latest else None,
        "peak_memory": peak.report() if peak else None,
        "improvement_bpb": gain / MICRO if best else None,
        "improvement_percent": 100 * gain / baseline.score if best else None,
        "top_hits": [
            dict(row.report(), delta_bpb=delta / MICRO, previous_kept_line=previous)
            for delta, _, row, previous in sorted(hits, reverse=True)
        ],
        "repeated_headers": headers - 1,
        "skipped": sum(errors.values()),
        "skip_reasons": dict(errors),
        "skip_examples": examples,
    }
    if trajectory is not None:
        report["trajectory"] = trajectory.finish(count, counts["crash"], peak)
    return report


def render(report: dict) -> str:
    counts = report["counts"]
    lines = [
        (
            f"{report['experiments']} experiments | {counts['keep']} kept | "
            f"{counts['discard']} discarded | {counts['crash']} crashed"
        ),
        f"Keep rate: {counts['keep']}/{report['decided']} ({report['keep_rate']:.1%})"
        if report["decided"]
        else "Keep rate: n/a",
    ]

    def describe(row):
        return (
            f"line {row['line']}  {row['commit']}  {row['val_bpb']:.6f} BPB  "
            f"{row['memory_gb']} GB  {row['description']}"
        )

    for key, label in (
        ("baseline", "Baseline"),
        ("best_kept", "Best kept"),
        ("latest_kept", "Latest kept"),
        ("peak_memory", "Peak memory"),
    ):
        row = report[key]
        lines.append(f"{label}: " + (describe(row) if row else "n/a"))
    if report["best_kept"]:
        lines.append(
            f"Baseline to best: {report['improvement_bpb']:+.6f} BPB "
            f"({report['improvement_percent']:+.2f}%)"
        )
    if "trajectory" in report:
        review = report["trajectory"]
        limit = review["memory_limit_gb"]
        scope = f"at or below {limit} GB" if limit is not None else "without a memory limit"
        row = review["best"]
        lines.append(f"Best kept {scope} | " + (describe(row) if row else "n/a"))
        for point in review["checkpoints"]:
            score = point["best_bpb"]
            label = "n/a" if score is None else f"{score:.6f} BPB"
            lines.append(f"Attempt {point['attempts']} | {label} | {point['crashes']} crashed")
        if review["unreached"]:
            lines.append("Unreached attempts | " + ", ".join(map(str, review["unreached"])))
    if report["top_hits"]:
        lines.append("Top changes vs previous keep (positive is better):")
        for hit in report["top_hits"]:
            lines.append(f"  {hit['delta_bpb']:+.6f}  {describe(hit)}")
    lines.append(f"Repeated headers: {report['repeated_headers']} | Skipped: {report['skipped']}")
    if report["skipped"]:
        lines.append(
            "  " + ", ".join(f"{key}={n}" for key, n in sorted(report["skip_reasons"].items()))
        )
    for example in report["skip_examples"]:
        lines.append(f"  line {example['line']}: {example['reason']}")
    return "\n".join(lines)


def compare(reference: dict, current: dict) -> dict:
    """Report measured differences without assuming equal hardware or training time."""
    warnings = []
    if reference["experiments"] != current["experiments"]:
        warnings.append("different_attempt_counts")
    before, after = reference["baseline"], current["baseline"]
    if not before or not after:
        warnings.append("missing_baseline")
    elif (before["commit"], before["val_bpb"]) != (after["commit"], after["val_bpb"]):
        warnings.append("different_baselines")
    if reference["skipped"] or current["skipped"]:
        warnings.append("skipped_rows")

    def change(key, field, sign=1):
        old, new = reference[key], current[key]
        if old is None or new is None:
            return None
        # Both inputs are limited to six decimals. Avoid float noise on close runs.
        return sign * (round(new[field] * MICRO) - round(old[field] * MICRO)) / MICRO

    result = {
        "bpb_saved": change("best_kept", "val_bpb", -1),
        "extra_peak_gb": change("peak_memory", "memory_gb"),
        "extra_crashes": current["counts"]["crash"] - reference["counts"]["crash"],
        "warnings": warnings,
    }
    if "trajectory" in reference and "trajectory" in current:
        ref, run = reference["trajectory"], current["trajectory"]
        if ref["memory_limit_gb"] != run["memory_limit_gb"]:
            raise ValueError("memory limits differ")
        if ref["best"] is not None and run["best"] is not None:
            result["eligible_bpb_saved"] = (
                round(ref["best"]["val_bpb"] * MICRO) - round(run["best"]["val_bpb"] * MICRO)
            ) / MICRO
        else:
            result["eligible_bpb_saved"] = None
    return result


def render_comparison(report: dict) -> str:
    diff = report["comparison"]

    def signed(value, unit=""):
        return "n/a" if value is None else f"{value:+.6f}{unit}"

    lines = [
        "Current compared with reference",
        f"BPB saved: {signed(diff['bpb_saved'])} (lower best kept score saves bits)",
        f"Extra peak memory: {signed(diff['extra_peak_gb'], ' GB')}",
        f"Extra crashes: {diff['extra_crashes']:+d}",
    ]
    if "eligible_bpb_saved" in diff:
        lines.append(f"BPB saved among eligible keeps | {signed(diff['eligible_bpb_saved'])}")
    for warning in diff["warnings"]:
        lines.append(f"Warning: {warning.replace('_', ' ')}")
    lines.extend(
        [
            "Check that hardware, data and time budgets match before drawing conclusions.",
            "",
            "Reference",
            render(report["reference"]),
            "",
            "Current",
            render(report["current"]),
        ]
    )
    return "\n".join(lines)


def read_run(path: str, top: int, attempts: int | None, trajectory=None) -> dict:
    if path == "-":
        return summarize(records(sys.stdin.buffer), top, attempts, trajectory=trajectory)
    with open(path, "rb") as stream:
        return summarize(records(stream), top, attempts, trajectory=trajectory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="results.tsv", help="results.tsv or - for stdin")
    parser.add_argument(
        "--top", type=int, default=5, help=f"number of changes to show (0-{MAX_TOP})"
    )
    parser.add_argument("--compare-to", metavar="REFERENCE", help="independent reference TSV or -")
    parser.add_argument(
        "--attempts",
        type=int,
        help="stop each log after this many valid attempts, including crashes",
    )
    parser.add_argument("--at", type=numeric_checkpoints, help="record the best kept score at these attempt counts")
    parser.add_argument("--memory-gb", type=memory_limit, help="also rank kept runs within this measured GB budget")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="write a deterministic JSON report")
    output.add_argument("--html", action="store_true", help="write a self-contained HTML review")
    parser.add_argument("--strict", action="store_true", help="exit 1 after reporting skipped rows")
    args = parser.parse_args()
    if args.compare_to == args.path == "-":
        parser.error("stdin can be used for only one log")

    def load(path):
        review = None
        if args.html or args.at is not None or args.memory_gb is not None:
            review = Trajectory(args.memory_gb, args.at)
        return read_run(path, args.top, args.attempts, review)

    try:
        current = load(args.path)
        skipped = current["skipped"]
        report = current
        if args.compare_to is not None:
            reference = load(args.compare_to)
            skipped += reference["skipped"]
            report = {
                "reference": reference,
                "current": current,
                "comparison": compare(reference, current),
            }
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    if args.html:
        from run_review import render_html
        print(render_html(report, args.attempts))
    elif args.json:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    elif args.compare_to is not None:
        print(render_comparison(report))
    else:
        print(render(report))
    return int(args.strict and skipped > 0)


if __name__ == "__main__":
    sys.exit(main())
