# Evaluation harness

Code used to measure the engine against chain-of-thought and self-consistency baselines on public
benchmarks (GSM8K, MATH-500, AIME 2025 and five BIG-Bench Hard tasks). It is research code, not
part of the installed package, and it runs only against local models through Ollama.

## Setup

```bash
pip install -e ".[dev]"
pip install -r research/requirements.txt
```

Datasets are downloaded on first use into `research/data/` and checked against the sha256 hashes in
`research/data_manifest.json`.

## Running

```bash
python -m research.harness.run research/configs/offline-sim.json --estimate   # workload, no calls
python -m research.harness.run research/configs/offline-sim.json              # simulated backend
python -m research.harness.run research/configs/offline-sim.json --summarize  # summary.md/json
python -m research.harness.analysis research/configs/offline-sim.json         # diagnostics.md
```

`offline-sim.json` uses a simulated backend and needs no model. The other configs call Ollama.
The run pauses while the machine is on battery or has less than 3 GB of free disk.

Outputs go to `research/results/<name>/` and model responses are cached in `research/cache/`. Both
are ignored by git: results are reported in `docs/research/`, not committed.

## Tests

```bash
python -m pytest research/tests
```
