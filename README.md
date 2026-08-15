# Multilingual Eval Pipeline (Qwen / DROP / SNIPS / SkillsBench)

Minimal, modular pipeline for the base-model language ablation (English vs Urdu
vs Urdu code-switched). No stratified sampling — just a flat sample size cap.

## 0. One-time setup

```bash
cd eval_pipeline
bash setup_env.sh
```

This creates `venv/`, installs PyTorch (CUDA 12.1 build) + everything in
`requirements.txt`, and checks that your GPU and Docker are visible.

If the torch install line fails, check your actual CUDA version with
`nvidia-smi` and swap the index URL in `setup_env.sh` accordingly
(cu121 / cu124 / etc. — see https://pytorch.org/get-started/locally/).

Every new terminal session, reactivate with:
```bash
source venv/bin/activate
```

## 1. Point it at your repo

Open `config.py` and set:
- `REPO_ROOT` — path to your actual repo (Benchmarks/, Frameworks/, etc.)
- Check `DATASET_PATHS` matches your real DROP/SNIPS filenames — the loader
  assumes `Benchmarks/samples/drop/drop_en.json` etc. Adjust if different.

## 2. Check the SkillsBench harness CLI

Your `eval_skillsbench_native.py` already exists — this pipeline doesn't
reimplement it, just calls it. Run:
```bash
python Frameworks/AgentEvolver/arr_integration/eval_skillsbench_native.py --help
```
and update the flag names built in `run_evals.py::run_skillsbench()` to match
whatever it actually expects (the current ones — `--language`, `--n_samples`,
`--tasks_dir`, `--output`, `--model` — are placeholders based on the notes).

## 3. Run the evals

```bash
# DROP + SNIPS, all three languages
python run_evals.py --dataset drop --all_languages
python run_evals.py --dataset snips --all_languages

# Or one language at a time / with a sample cap
python run_evals.py --dataset drop --language ur --sample_size 100

# SkillsBench (routes to Docker harness — make sure Docker is running)
python run_evals.py --dataset skillsbench --all_languages --sample_size 12
```

Each run writes `results/<dataset>_<language>_<framework>.json`.

## 4. Run the statistics

```bash
python stats/analyze.py --dataset drop
python stats/analyze.py --dataset snips
python stats/analyze.py --dataset skillsbench --metric judge_score
```

This pairs results by `query_id` across languages, runs McNemar (binary
metrics) or Wilcoxon (continuous metrics) for every pairwise language
comparison, applies Holm-Bonferroni correction, and writes both a `.csv`
and a `.tex` table to `results/`.

## File map

```
eval_pipeline/
  setup_env.sh          <- run once
  requirements.txt
  config.py              <- EDIT THIS: paths, model, languages, sample sizes
  run_evals.py            <- main entry point
  utils/
    model_pipeline.py     <- HF model loading + generation
    dataset_loader.py     <- loads DROP/SNIPS JSON per language
    metrics.py             <- EM/F1/accuracy scoring
  stats/
    analyze.py              <- McNemar/Wilcoxon + Holm-Bonferroni
  results/                    <- output JSON/CSV/LaTeX lands here
```

## Notes / things you'll likely need to tweak

- **Dataset JSON format is assumed**, not verified against your real files.
  If `drop_en.json` etc. don't exist under that name/shape, either rename
  your files to match or edit `utils/dataset_loader.py::_load_json` +
  `load_dataset`.
- **`generate_batch` is sequential**, not GPU-batched. Fine for ~100 DROP/SNIPS
  samples on a 4090; if you scale up a lot, batch the tokenizer calls.
- **SkillsBench CLI flags are placeholders** — see step 2 above, this is the
  one integration point you must verify by hand since I don't have your
  actual `eval_skillsbench_native.py` argparse definition.
- `config.FRAMEWORK_NAME` defaults to `"baseline"` (raw Qwen, no framework).
  Change it when you later evaluate an actual self-evolving framework, so
  results files don't overwrite each other.
