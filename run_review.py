"""Offline, script-free experiment reports. Only explicit report fields become markup."""

from html import escape


STYLE = """
:root{color-scheme:light;--ink:#152e42;--soft:#4d6170;--line:#cad4d8;--paper:#f3f5f4;
--blue:#20507b;--green:#076958;--warn:#8b4521;font:16px/1.48 system-ui,sans-serif;color:var(--ink);background:var(--paper)}
*{box-sizing:border-box}
body,h1,h2,h3,p,ol,figure{margin:0}
body{font-variant-numeric:tabular-nums}
main,footer,header>div{width:min(1090px,92%);margin:auto}
header{background:#112d40;color:white;padding:26px 0}
header>div,.legend,.head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header span,.label{text-transform:uppercase;letter-spacing:.12em;font-size:.76rem;font-weight:720}
header span{color:#ace9d6}
h1{font:550 clamp(2rem,5vw,3rem)/1.12 Georgia,serif;letter-spacing:-.03em;margin-top:4px}
header p{font-weight:610}
h2{font:550 clamp(1.55rem,3.5vw,2rem)/1.2 Georgia,serif;letter-spacing:-.02em}
h3{font-size:1rem}
main{padding:28px 0}
main>section,details{margin-top:24px}
main>section:first-child{margin-top:0}
.label,.muted,footer,figcaption,small{color:var(--soft)}
.label{display:block;margin-bottom:6px}
.em{color:var(--green)}
.ref{color:var(--blue)}
.box,details{background:white;border:1px solid var(--line);border-radius:10px;padding:clamp(14px,2.5vw,26px)}
.notice{border-left:5px solid var(--warn);border-radius:2px;background:#fff3e5;color:#713110;padding:16px 20px;margin-top:18px}
.notice li+li{margin-top:4px}
.notice ul{padding-left:20px;margin:6px 0}
.grid,.scores{display:grid;align-items:start;gap:16px}
.grid:has(>:nth-child(2)){grid-template-columns:1fr 1fr;align-items:stretch}
.scores{grid-template-columns:repeat(auto-fit,minmax(min(195px,100%),1fr));border-top:1px solid var(--line);padding-top:18px;margin-top:18px}
.scores b,.big{font-size:clamp(1.38rem,3vw,1.88rem);line-height:1.25;letter-spacing:-.04em;overflow-wrap:anywhere}
.card{min-width:0;border-top-width:4px;overflow-wrap:anywhere}
.card.now{border-top-color:var(--green)}
.card.then{border-top-color:var(--blue)}
.card p,.box>p,.legend,figcaption{margin-top:10px}
.card h3{margin-top:18px}
.head{align-items:baseline}
.legend{justify-content:flex-start;font-size:.92rem;font-weight:650;gap:18px}
svg{display:block;width:100%;height:auto;max-height:320px;margin:15px auto 0}
figcaption,small,footer{font-size:.92rem}
.scroll{overflow-x:auto;margin-top:14px}
table{border-collapse:collapse;font-size:.94rem;width:100%;text-align:right;white-space:nowrap}
th,td{padding:8px;border-bottom:1px solid var(--line)}
th{font-weight:630}
tr>:first-child{text-align:left}
tbody tr:nth-child(even){background:#f1f5f6}
caption{text-align:left;font-weight:620;margin-bottom:7px}
summary{font-weight:680;cursor:pointer}
details li{overflow-wrap:anywhere;padding:10px 0;border-bottom:1px solid var(--line)}
details ol{padding-left:24px}
summary:focus-visible,.scroll:focus-visible,a:focus-visible{outline:3px solid #a24d21;outline-offset:3px}
footer{padding:0 0 28px}
code{font:500 1em ui-monospace,monospace}
@media(max-width:745px){.grid:has(>:nth-child(2)){grid-template-columns:1fr}.scores{gap:18px}svg{margin-top:8px}}
@media print{
 :root{background:white;font-size:11px}
 header{padding:0 0 6px;border-bottom:2px solid}
 header,header span{background:white;color:var(--ink)}
 main,footer,header>div{width:100%}
 .box,details{padding:10px}
 .card p,.box>p,.legend,figcaption{margin-top:5px}
 .scroll{margin-top:6px}
 h1{font-size:26px}h2{font-size:18px}
 main{padding:10px 0}
 main>section,details{margin-top:8px}
 .grid:has(>:nth-child(2)){grid-template-columns:1fr 1fr}
 .scores{grid-template-columns:1fr 1fr 1fr;padding-top:9px;margin-top:9px}
 .scores b,.big{font-size:18px}
 .card,figure,tr,li,.notice,.scores,summary{break-inside:avoid}
 h2,h3,summary{break-after:avoid}
 th,td{padding:3px}
 .scroll{overflow:visible}table{font-size:10px;white-space:normal}
 svg{max-height:132px;margin-top:7px}details:not([open]){display:none}
}
"""

NOTICES = {
    "different_attempt_counts": "Attempt counts differ. Compare only the rows reached by both runs.",
    "missing_baseline": "At least one run has no measured baseline.",
    "different_baselines": "The first measured commits or scores differ. The starting points may explain the gap.",
    "skipped_rows": "Invalid rows were skipped. Check the line numbers before relying on the totals.",
}


def bpb(value):
    return "Unavailable" if value is None else f"{value:.6f}"


def gb(value):
    if value is None:
        return "Unavailable"
    return f"{value:.6f}".rstrip("0").rstrip(".") + " GB"


def number(value, unit=""):
    if value is None:
        return "Unavailable"
    if isinstance(value, int):
        return f"{value:+d}" + unit
    label = f"{value:+.6f}"
    if unit == " GB":
        label = label.rstrip("0").rstrip(".")
    return label + unit


def tile(label, value):
    return f'<div><span class="label">{label}</span><b>{value}</b></div>'


def headline(report):
    compare = report.get("comparison")
    if compare is None:
        run = report
        points = run["trajectory"]
        winner = points["best"]
        title = "Best eligible result" if winner else "No eligible result"
        metrics = [
            tile("Best kept BPB", bpb(winner["val_bpb"] if winner else None)),
            tile("Peak memory", gb(run["peak_memory"]["memory_gb"] if run["peak_memory"] else None)),
            tile("Crashes", run["counts"]["crash"]),
        ]
        lead = "The lowest eligible validation score is shown. Every valid row counts toward the attempt budget."
    else:
        delta = compare["eligible_bpb_saved"]
        if delta is None:
            title = "One or both runs have no eligible result"
        elif compare["warnings"]:
            title = "Check the runs before comparing scores"
        elif delta == 0:
            title = "The best eligible scores match"
        else:
            direction = "current" if delta > 0 else "reference"
            title = f"The {direction} run recorded the lower eligible score"
        metrics = [
            tile("BPB saved", number(delta)),
            tile("Extra peak memory", number(compare["extra_peak_gb"], " GB")),
            tile("Extra crashes", number(compare["extra_crashes"])),
        ]
        lead = ("Positive savings mean the current run used fewer validation bits per byte. "
                "The other two figures show how much peak memory and crash counts changed.")
    return (f'<section class="box"><h2>{title}</h2><p>{lead}</p>'
            f'<div class="scores">{"".join(metrics)}</div></section>')


def warnings(report, runs, attempts):
    items = [NOTICES[k] for k in report.get("comparison", {}).get("warnings", [])]
    if len(runs) == 1 and runs[0][1]["skipped"]:
        items.append(NOTICES["skipped_rows"])
    for label, run in runs:
        if attempts and run["experiments"] < attempts:
            items.append(f"{label} ended before the requested {attempts:,} attempts.")
        review = run["trajectory"]
        if review["unreached"]:
            items.append(label + " did not reach " + ", ".join(map(str, review["unreached"])) + " attempts.")
        if not review["best"]:
            items.append(f"{label} has no kept score within the selection criteria.")
        if run["skipped"]:
            lines = ", ".join(str(item["line"]) for item in run["skip_examples"])
            items.append(f'{label} skipped {run["skipped"]:,} rows. First affected lines include {lines}.')
    if not items:
        return ""
    return ('<aside class="notice" aria-label="Review warnings"><strong>Before you rerun</strong><ul>'
            + "".join(f"<li>{line}</li>" for line in items) + "</ul></aside>")


def candidate(label, run):
    review = run["trajectory"]
    winner = review["best"]
    category = "now" if label == "Current" else "then"
    all_best = run["best_kept"]
    peak = run["peak_memory"]
    counts = run["counts"]
    summary = (f'{run["experiments"]:,} attempts · {counts["keep"]:,} kept · '
               f'{counts["discard"]:,} discarded · {counts["crash"]:,} crashed')
    result = ""
    if winner:
        result = (
            f'<p><span class="big">{bpb(winner["val_bpb"])}</span> BPB · {gb(winner["memory_gb"])}</p>'
            f'<p><code>{escape(winner["commit"])}</code> · Line {winner["line"]} · '
            f'Attempt {review["first_reached"]:,}</p>'
            f'<p>{escape(winner["description"])}</p>'
        )
    else:
        result = "<p>No eligible keep</p>"
    extra = ""
    if all_best and winner != all_best:
        extra = (f'<p>Without the memory limit, line {all_best["line"]} reached '
                 f'{bpb(all_best["val_bpb"])} BPB using {gb(all_best["memory_gb"])}.</p>')
    return (
        f'<article class="box card {category}"><span class="label">{label}</span>'
        f'<h2>{review["eligible_keeps"]:,} eligible '
        f'{"keep" if review["eligible_keeps"] == 1 else "keeps"}</h2>{result}{extra}'
        f'<p class="muted">{summary}</p><p class="muted">Peak over all measurements · '
        f'{gb(peak["memory_gb"] if peak else None)}</p></article>'
    )


def chart(series, budgets):
    # Each x position is a reported checkpoint. The table gives the exact budget.
    scores = [point["best_bpb"] for _, values in series for point in values.values()
              if point["best_bpb"] is not None]
    if not scores or len(budgets) < 2:
        return ""
    low, high = min(scores), max(scores)
    labels = f"Score range from {bpb(low)} to {bpb(high)} BPB"
    parts = [
        '<figure><div class="legend">',
        '<span class="em">● Current</span>',
        '<span class="ref">□ Reference</span>' if len(series) == 2 else "",
        '</div><svg viewBox="0 0 800 248" role="img" aria-label="Best eligible result at each checkpoint. '
        'See the table for exact scores."><title>' + labels + '</title>',
    ]
    for y in (16, 64, 112, 160, 208):
        parts.append(f'<path stroke="#c4ced5" fill="none" d="M12 {y} H788"/>')
    # Space the labels far enough apart for twelve-digit checkpoint values.
    gap = 65 if budgets[-1] < 100_000 else 148
    next_label = 0
    for i, budget in enumerate(budgets):
        x = 12 + i * 776 / (len(budgets) - 1)
        if i not in (0, len(budgets) - 1) and (x < next_label or x > 788 - gap):
            continue
        anchor = "start" if not i else "end" if i + 1 == len(budgets) else "middle"
        parts.append(f'<text x="{x:.2f}" y="243" font-size="15" fill="#4d6170" '
                     f'text-anchor="{anchor}">{budget:,}</text>')
        next_label = x + gap
    for label, values in series:
        now = label == "Current"
        color = "#076958" if now else "#20507b"
        points, markers = [], []
        for i, budget in enumerate(budgets):
            value = values.get(budget, {}).get("best_bpb")
            if value is None:
                continue
            x = 12 + i * 776 / (len(budgets) - 1)
            y = 112 if high == low else 16 + 192 * (value - low) / (high - low)
            points.append(f"{x:.2f},{y:.2f}")
            marker = (f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.2" fill="{color}"/>' if now else
                      f'<rect x="{x-6:.2f}" y="{y-6:.2f}" width="12" height="12" '
                      f'fill="white" stroke="{color}" stroke-width="2.5"/>')
            markers.append(marker)
        if points:
            dash = '' if now else ' stroke-dasharray="7 5"'
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{dash} '
                         f'points="{" ".join(points)}"/>')
            parts.extend(markers)
    parts.append(
        f'</svg><figcaption>{labels}. Higher points show lower scores. '
        'Numbers below the chart show attempt counts. Checkpoints are evenly spaced. '
        'Lines connect reported measurements. They do not show elapsed time.</figcaption></figure>'
    )
    return "".join(parts)


def progress(runs):
    series = [(label, {p["attempts"]: p for p in run["trajectory"]["checkpoints"]})
              for label, run in runs]
    budgets = sorted({n for _, rows in series for n in rows})
    if not budgets:
        return '<section class="box"><h2>No valid attempts</h2></section>'
    # A shorter run's last checkpoint may fall between the other run's requested
    # checkpoints. Never copy a past value forward or infer a result in that case.
    header = '<th scope="col">Attempts</th>' + "".join(
        f'<th scope="col">{label} BPB</th><th scope="col">{label} crashes</th>' for label, _ in series
    )
    entries = []
    for budget in budgets:
        cells = [f'<th scope="row">{budget:,}</th>']
        for _, values in series:
            point = values.get(budget)
            if point is None:
                cells.append('<td colspan="2">No checkpoint</td>')
            else:
                cells.append(f'<td>{bpb(point["best_bpb"])}</td><td>{point["crashes"]:,}</td>')
        entries.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<section class="box"><h2>Progress by attempt count</h2>' + chart(series, budgets)
        + '<div class="scroll" tabindex="0" role="region" aria-label="Checkpoint results">'
        + '<table><caption>Lowest eligible BPB so far and total crashes</caption>'
        + f'<thead><tr>{header}</tr></thead><tbody>{"".join(entries)}</tbody></table></div>'
        + '<p class="muted">Unavailable means no eligible score yet. Each crash counts as an attempt. '
          'Invalid rows and repeated headers are excluded.</p></section>'
    )


def changes(label, run):
    if not run["top_hits"]:
        return ""
    items = []
    for row in run["top_hits"]:
        items.append(
            f'<li><strong>{number(row["delta_bpb"])} BPB</strong> · '
            f'Lines {row["previous_kept_line"]} → {row["line"]} · <code>{escape(row["commit"])}</code>'
            f'<p>{escape(row["description"])}</p></li>'
        )
    return (
        f'<details><summary>{label} · Changes between successive keeps</summary>'
        '<p>Includes all keeps regardless of memory. Positive means a lower validation score.</p>'
        f'<ol>{"".join(items)}</ol></details>'
    )


def render_html(report, attempts=None):
    if "comparison" in report:
        runs = [("Reference", report["reference"]), ("Current", report["current"])]
    else:
        runs = [("Current", report)]
    limit = runs[0][1]["trajectory"]["memory_limit_gb"]
    scope = "Every keep eligible" if limit is None else "Kept results up to " + gb(limit)
    cap = f"First {attempts:,} valid attempts" if attempts is not None else "Full input"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        'style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">'
        f'<title>Run review · {scope}</title><style>{STYLE}</style></head><body>'
        '<header><div><div><span>Autoresearch · Results</span><h1>Run review</h1></div>'
        f'<div><p>{scope}</p><p>{cap}</p></div></div></header><main>'
        + headline(report) + warnings(report, runs, attempts)
        + '<section class="grid" aria-label="Candidates to reproduce">'
        + "".join(candidate(label, run) for label, run in runs) + "</section>"
        + progress(runs) + "".join(changes(label, run) for label, run in runs)
        + '</main><footer>Check the hardware, dataset and training time separately. '
          'Reported memory can be rounded. Allow headroom before rerunning. '
          'This file includes experiment labels and commit identifiers.</footer></body></html>'
    )
