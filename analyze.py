"""Summarize one autoresearch results.tsv in a single, bounded pass."""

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
MICRO = 1_000_000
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
    if re.search(r"[\x00-\x08\x0a-\x1f\x7f-\x9f]", text):
        raise ValueError("control_character")
    fields = text.split("\t")
    if len(fields) != 5:
        raise ValueError("column_count")
    commit, bpb, memory, status, description = (field.strip() for field in fields)
    if not commit or not description or any(c.isspace() for c in commit):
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
        return raw.decode("utf-8-sig").removesuffix("\n").removesuffix("\r")
    except UnicodeDecodeError:
        raise ValueError("invalid_utf8") from None


def summarize(lines, top: int = 5) -> dict:
    """Compute notebook metrics in log order, retaining only the top K deltas."""
    if not 0 <= top <= MAX_TOP:
        raise ValueError(f"top must be between 0 and {MAX_TOP}")
    counts = dict(keep=0, discard=0, crash=0)
    errors = Counter()
    examples = []
    headers = 0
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

        counts[row.status] += 1
        if row.status == "crash":
            continue
        if baseline is None:
            baseline = row
        if peak is None or row.memory_gb > peak.memory_gb:
            peak = row
        if row.status != "keep":
            continue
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

    if not headers:
        raise ValueError("missing results.tsv header")
    decided = counts["keep"] + counts["discard"]
    gain = baseline.score - best.score if best else None
    return {
        "experiments": sum(counts.values()),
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


def render(report: dict) -> str:
    counts = report["counts"]
    lines = [
        f"{report['experiments']} experiments | {counts['keep']} kept | "
        f"{counts['discard']} discarded | {counts['crash']} crashed",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="results.tsv", help="results.tsv or - for stdin")
    parser.add_argument(
        "--top", type=int, default=5, help=f"number of changes to show (0-{MAX_TOP})"
    )
    parser.add_argument("--json", action="store_true", help="write a deterministic JSON report")
    parser.add_argument("--strict", action="store_true", help="exit 1 after reporting skipped rows")
    args = parser.parse_args()
    try:
        if args.path == "-":
            report = summarize(records(sys.stdin.buffer), args.top)
        else:
            with open(args.path, "rb") as stream:
                report = summarize(records(stream), args.top)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    if args.json:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    else:
        print(render(report))
    return int(args.strict and report["skipped"] > 0)


if __name__ == "__main__":
    sys.exit(main())
