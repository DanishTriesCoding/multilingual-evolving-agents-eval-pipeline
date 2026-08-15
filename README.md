# Multilingual Eval Pipeline (Qwen / DROP / SNIPS / AppWorld)

A modular, highly scalable pipeline for language model evaluations across English, Urdu, and Urdu Code-Switched datasets. It supports both local inference via vLLM and remote inference via API providers (OpenAI, Groq, Gemini).

## Features
- **Supported Benchmarks**: DROP (Exact Match/F1), SNIPS (Intent Accuracy), and AppWorld/SkillsBench (Task Execution).
- **Multiple Inference Backends**: Run locally with vLLM for high throughput or use external APIs (Groq, Gemini, OpenAI).
- **True Reproducible Sampling**: Locks evaluated sample IDs (via `fixed_ids.json` or `appworld_sample_ids.json`) to guarantee apples-to-apples comparisons across languages.
- **Multilingual Normalization**: Custom metrics that properly map Urdu numerals and text for accurate EM/F1 calculation.
- **AppWorld Integration**: Built-in interactive agent loop (`run_appworld.py`) for evaluating autonomous code-execution agents.
- **Statistical Tests**: Includes scripts to run McNemar and Wilcoxon statistical tests with Holm-Bonferroni correction to measure significance across language variations.

## 0. Environment Setup

### Install Dependencies
Run the setup script to create a virtual environment, install PyTorch (CUDA 12.1), and install all requirements:
```bash
bash setup_env.sh
source venv/bin/activate
```
*(Check `setup_env.sh` and update the PyTorch index URL if your CUDA version differs.)*

### vLLM Setup (Local Inference)
If you are evaluating models locally, start the vLLM server in a separate terminal:
```bash
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16
```
This runs an OpenAI-compatible server on `localhost:8000`, which `run_evals.py` and `run_appworld.py` will automatically target.

### API Setup (Remote Inference)
If you prefer API evaluations, export your keys:
```bash
export GROQ_API_KEY="your_key"
export GEMINI_API_KEY="your_key"
export OPENAI_API_KEY="your_key"
```
Then, edit `config.py` and set `USE_API = True`.

## 1. Configuration (`config.py`)
Before running, open `config.py` and verify:
- `REPO_ROOT`: Must point to the base directory containing your `Benchmarks/` folder.
- `DATASET_PATHS`: Ensure the paths match your DROP/SNIPS/SkillsBench locations.
- `MODEL_NAME`: The model string you are evaluating (e.g., `Qwen/Qwen2.5-3B-Instruct`).
- `USE_API` / `API_PROVIDER` / `API_MODEL`: Toggle API vs local inference.
- `SAMPLE_SIZE`: Limits the number of evaluation queries (e.g., 1000 for DROP). Set to `None` for full datasets.

## 2. Running Static Evals (DROP / SNIPS)
The main entry point for text benchmarks is `run_evals.py`.

```bash
# Run DROP for English only
python run_evals.py --dataset drop --language en

# Run SNIPS for all configured languages (en, ur, ur_cs)
python run_evals.py --dataset snips --all_languages

# Override sample size on the fly
python run_evals.py --dataset drop --language ur_cs --sample_size 500
```
Outputs are saved in the `results/` directory as JSON arrays containing individual predictions, plus a summary JSON.

## 3. Running Agent Evals (AppWorld)
For AppWorld tasks, we provide a dedicated agent loop that extracts generated Python code and feeds execution feedback back to the LLM.

```bash
# Run the AppWorld evaluation loop
python run_appworld.py
```
This reads `experiments/appworld_sample_ids.json` (or creates it if missing based on `sample_size`).
After execution, use the analysis script to summarize the runs:
```bash
# Summarize AppWorld metrics (Success Rate, Task Goal Completion)
python appworld_metrics.py

# Analyze the true split/category and required apps of the sample
python analyze_sample_appworld.py
```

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

## File Map
```
.
├── config.py                  # Core configuration (paths, sampling, models)
├── run_evals.py               # Main CLI for DROP/SNIPS
├── run_appworld.py            # Main CLI for AppWorld interactive agent
├── appworld_metrics.py        # AppWorld success rate calculator
├── analyze_sample_appworld.py # AppWorld subsample breakdown
├── setup_env.sh               # Environment setup script
├── experiments/               # Locked sample IDs for reproducibility
├── results/                   # JSON outputs and metrics land here
├── stats/
│   └── analyze.py             # McNemar/Wilcoxon + Holm-Bonferroni
└── utils/
    ├── api_pipeline.py        # OpenAI/Groq/Gemini API integration
    ├── model_pipeline.py      # Local vLLM client integration
    ├── dataset_loader.py      # Dataset parsing and prompt building
    └── metrics.py             # EM/F1 and Urdu normalization logic
```

## Notes
- **Sampling Reproducibility:** When `SAMPLE_SIZE` is used, `dataset_loader.py` saves a `fixed_ids.json` to ensure the exact same examples are evaluated across all languages. Delete this file if you wish to draw a new random sample.
- **SkillsBench Subprocess:** If you run `--dataset skillsbench` via `run_evals.py`, it shells out to an external Docker harness (`eval_skillsbench_native.py`). Make sure Docker is running.
