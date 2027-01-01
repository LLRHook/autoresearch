# autoresearch

![teaser](progress.png)

*One day, frontier AI research used to be done by meat computers in between eating, sleeping, having other fun, and synchronizing once in a while using sound wave interconnect in the ritual of "group meeting". That era is long gone. Research is now entirely the domain of autonomous swarms of AI agents running across compute cluster megastructures in the skies. The agents claim that we are now in the 10,205th generation of the code base, in any case no one could tell if that's right or wrong as the "code" is now a self-modifying binary that has grown beyond human comprehension. This repo is the story of how it all began. -@karpathy, March 2026*.

The idea: give an AI agent a small but real LLM training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model. The training code here is a simplified single-GPU implementation of [nanochat](https://github.com/karpathy/nanochat). The core idea is that you're not touching any of the Python files like you normally would as a researcher. Instead, you are programming the `program.md` Markdown files that provide context to the AI agents and set up your autonomous research org. The default `program.md` in this repo is intentionally kept as a bare bones baseline, though it's obvious how one would iterate on it over time to find the "research org code" that achieves the fastest research progress, how you'd add more agents to the mix, etc. A bit more context on this project is here in this [tweet](https://x.com/karpathy/status/2029701092347630069).

## How it works

The repo is deliberately kept small and only really has a three files that matter:

- **`prepare.py`** — fixed constants, one-time data prep (downloads training data, trains a BPE tokenizer), and runtime utilities (dataloader, evaluation). Not modified.
- **`train.py`** — the single file the agent edits. Contains the full GPT model, optimizer (Muon + AdamW), and training loop. Everything is fair game: architecture, hyperparameters, optimizer, batch size, etc. **This file is edited and iterated on by the agent**.
- **`program.md`** — baseline instructions for one agent. Point your agent here and let it go. **This file is edited and iterated on by the human**.

By design, training runs for a **fixed 5-minute time budget** (wall clock, excluding startup/compilation), regardless of the details of your compute. The metric is **val_bpb** (validation bits per byte) — lower is better, and vocab-size-independent so architectural changes are fairly compared.

## Quick start

**Requirements:** A single NVIDIA GPU (tested on H100), Python 3.12 (the project default), [uv](https://docs.astral.sh/uv/).

```bash

# 1. Install uv project manager (if you don't already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Download data and train tokenizer (one-time, ~2 min)
uv run prepare.py

# 4. Manually run a single training experiment (~5 min)
uv run train.py
```

If the above commands all work ok, your setup is working and you can go into autonomous research mode.

**Platforms support**. This code currently requires that you have a single NVIDIA GPU. In principle it is quite possible to support CPU, MPS and other platforms but this would also bloat the code. I'm not 100% sure that I want to take this on personally right now. The code is just a demonstration and I don't know how much I'll support it going forward. People can reference (or have their agents reference) the full/parent nanochat repository that has wider platform support and shows the various solutions (e.g. a Flash Attention 3 kernels fallback implementation, generic device support, autodetection, etc.), feel free to create forks or discussions for other platforms and I'm happy to link to them here in the README in some new notable forks section or etc.

## Running the agent

Simply spin up your Claude/Codex or whatever you want in this repo (and disable all permissions), then you can prompt something like:

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

The `program.md` file is essentially a super lightweight "skill".

## Review an experiment history offline

Use Python 3.12 to inspect one run's `results.tsv` without installing the training
dependencies. The analyzer reads the log once and writes the report to stdout.

```bash
python analyze.py                       # reads results.tsv in the current directory
python analyze.py results.tsv --top 10  # rank changes against the previous keep
python analyze.py results.tsv --json --strict > report.json
python analyze.py today.tsv --compare-to yesterday.tsv --attempts 50
python -m unittest -v test_analyze test_run_review
```

The [example log](program.md#logging-results) has two keeps, one discard and one
crash. Its keep rate is 2/3. The best kept commit is `b2c3d4e`, down 0.004700
bits per byte from the baseline.

- The first valid keep or discard sets the baseline. Crashes count toward total
  attempts only. Peak memory includes discards. Best kept means lowest kept
  `val_bpb`, which can differ from the latest keep.
- Each change is the previous kept score minus the new kept score. A simpler
  model may be kept even with a zero or negative change. Ties favor earlier
  lines. JSON uses a fraction for `keep_rate` and `null` for unavailable metrics.
- Use `-` for stdin. A repeated header resumes the same history. Every valid
  row counts, including retries of the same commit. Remove overlapping copies
  before concatenating logs and analyze independent runs separately.
- Use the five tab-separated fields in `program.md`, one UTF-8 line per attempt.
  Blank lines, a UTF-8 BOM and CRLF are accepted. Scores and GB use positive
  decimals with up to eight integer and six fractional digits, or two zeros for a crash.
  A complete last row needs no final newline.
- The reader skips malformed rows and lines over 16 KiB, reports counts and
  shows the first five affected line numbers. It retains at most 50 ranked
  changes (`--top 0` hides them). `--strict` exits 1 after reporting skipped
  rows. An unreadable file, wrong initial header or invalid option exits 2.

### Compare two experiments

Use `--compare-to` for two independent histories. The command above takes the first
50 valid attempts in each file. A crash consumes a slot. Repeated headers and
invalid records do not. Reading stops at the requested count, so errors beyond
that point are outside the report. Omit `--attempts` to process each complete log.

Positive BPB saved means today’s best kept score was lower. Positive extra peak
GB or extra crashes means today’s run used more memory or crashed more often.
Missing measurements stay unavailable. The comparison flags unequal attempt
counts, missing or different baselines, and skipped rows. Check hardware,
data and training time separately. The five columns cannot establish those.

With `--json` the result contains `reference` and `current` summaries plus a
`comparison` object. The original single-log JSON format stays unchanged.
Use `-` for either input. Strict mode checks both logs before returning status 1.

### Pick a run to reproduce

```bash
python analyze.py today.tsv --compare-to yesterday.tsv --attempts 100 \
  --memory-gb 24 --at 5,10,25,50,100 --html > review.html
```

Open the resulting file locally. It includes an accessible chart and the exact
scores, plus expandable lists of changes. No scripts, training libraries or
network connection are needed. Commit identifiers and experiment descriptions
are visible in the file. Review them before sharing it.

- `--memory-gb 24` selects the lowest validation BPB among kept attempts that
  reported **at most** 24 GB. The first equally good attempt wins. Peak memory,
  crash counts, raw best and top changes still cover the whole attempt budget.
  A discarded measurement can set the peak but cannot win. Recorded memory can
  be rounded, so leave headroom when choosing the next run.
- `--at` accepts up to 32 comma-separated positive counts. The report records
  those checkpoints in one pass and includes the last valid attempt reached.
  It marks requested counts beyond the end. If omitted, the review samples
  powers of two up through 2³¹ plus the last attempt. Only `--attempts` limits
  how many valid records are read.
- Text and JSON also accept either option. The JSON then gains a `trajectory`
  per run. `comparison.eligible_bpb_saved` uses the memory limit, while
  `comparison.bpb_saved` retains its original meaning. Missing candidates produce
  `null`. Without these options the text and JSON formats are unchanged.
  Use one output mode per command.

A checkpoint describes what had happened by that attempt. If the two runs
finish at different counts, compare rows present on both sides. A missing
checkpoint carries no estimate. Check starting conditions, hardware and
training time before making a decision.

## Project structure

```
prepare.py      — constants, data prep + runtime utilities (do not modify)
train.py        — model, optimizer, training loop (agent modifies this)
program.md      — agent instructions
analyze.py      — offline results.tsv summary (standard library only)
run_review.py   — static HTML report for one or two logs
pyproject.toml  — dependencies
```

## Design choices

- **Single file to modify.** The agent only touches `train.py`. This keeps the scope manageable and diffs reviewable.
- **Fixed time budget.** Training always runs for exactly 5 minutes, regardless of your specific platform. This means you can expect approx 12 experiments/hour and approx 100 experiments while you sleep. There are two upsides of this design decision. First, this makes experiments directly comparable regardless of what the agent changes (model size, batch size, architecture, etc). Second, this means that autoresearch will find the most optimal model for your platform in that time budget. The downside is that your runs (and results) become not comparable to other people running on other compute platforms.
- **Self-contained.** No external dependencies beyond PyTorch and a few small packages. No distributed training, no complex configs. One GPU, one file, one metric.

## Notable forks

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos)
- [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx)

## License

MIT
