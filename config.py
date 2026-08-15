"""
config.py
=========
Single source of truth for paths and run settings.
EDIT THIS FILE to point at your actual repo layout — nothing else should need editing
to change model, benchmark, language, or sample size.
"""
import os
from pathlib import Path

# ------------------------------------------------------------------------------
# 1. Repo root — change this to wherever your repo lives on disk
# ------------------------------------------------------------------------------
REPO_ROOT = Path("/home/csalt/Desktop/Evolving-Agents-Danish").resolve()

# ------------------------------------------------------------------------------
# 2. Model
# ------------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
MODEL_DTYPE = "bfloat16"      # fine for a 24GB 4090
MAX_NEW_TOKENS = 512
DEVICE = "cuda"


# ------------------------------------------------------------------------------
# API Run Configuration
# ------------------------------------------------------------------------------
USE_API = False  # Set to True when running API evaluations, False for local HF                 ##MAJOR KNOB

# Provider choices: "gemini", "groq", "openai", "anthropic"
API_PROVIDER = "groq" 

# Model names per provider:
# Gemini: "gemini-2.0-flash" or "gemini-1.5-flash"
# Groq: "llama-3.3-70b-versatile"
# OpenAI: "gpt-4o"
API_MODEL = "llama-3.1-8b-instant" # Change to your desired model for API runs

# Keys (Reads from terminal env vars, or fallback string)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_FREE_GEMINI_KEY_HERE")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "YOUR_FREE_GROQ_KEY_HERE")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_KEY_HERE")

# ------------------------------------------------------------------------------
# 3. Languages to evaluate — code must match your filename suffixes
# ------------------------------------------------------------------------------
LANGUAGES = ["en", "ur", "ur_cs"]   # english, urdu translation, urdu code-switched

# ------------------------------------------------------------------------------
# 4. Dataset paths (DROP / SNIPS)
# ------------------------------------------------------------------------------
# TODO: adjust these globs/filenames to match what's actually inside
#       Benchmarks/samples/drop and Benchmarks/samples/snips in your repo.
# Expected convention assumed here: one JSON file per language, e.g.
#   Benchmarks/samples/drop/drop_en.json
#   Benchmarks/samples/drop/drop_ur.json
#   Benchmarks/samples/drop/drop_ur_cs.json
# Each JSON is assumed to be a list of records with at least:
#   {"query_id": ..., "question": ..., "context": ... (drop only), "answer": ...}

BENCHMARKS_DIR = REPO_ROOT / "Benchmarks"

DATASET_PATHS = {
    "drop": {
        "en": BENCHMARKS_DIR / "drop" / "drop_10k.jsonl",
        "ur": BENCHMARKS_DIR / "drop" / "drop_10k_ur_translate.jsonl",
        "ur_cs": BENCHMARKS_DIR / "drop" / "drop_10k_ur_code_switch.jsonl"
    },
    "snips": {
        "en": BENCHMARKS_DIR / "SNIPS" / "test",
        "ur": BENCHMARKS_DIR / "SNIPS" / "ur_translate" / "test",
        "ur_cs": BENCHMARKS_DIR / "SNIPS" / "ur_code_switch" / "test"
    },
    "skillsbench": BENCHMARKS_DIR / "skillsbench"
}

# ------------------------------------------------------------------------------
# 5. SkillsBench (routed to your existing Docker harness, not reimplemented here)
# ------------------------------------------------------------------------------
SKILLSBENCH_SCRIPT = (
    REPO_ROOT / "Frameworks" / "AgentEvolver" / "arr_integration" / "eval_skillsbench_native.py"
)
SKILLSBENCH_TASKS_DIR = BENCHMARKS_DIR / "skillsbench"

# TODO: eval_skillsbench_native.py likely has its own CLI. Run:
#   python eval_skillsbench_native.py --help
# and update the argument list built in run_evals.py::run_skillsbench() to match.

# ------------------------------------------------------------------------------
# 6. Sampling — kept intentionally simple (no stratification)
# ------------------------------------------------------------------------------
SAMPLE_SIZE = {
    "drop": 1000,        # None = use full set; or set an int e.g. 100
    "snips": None,
    "skillsbench": 12,   # SkillsBench is expensive -> keep small by default
}
RANDOM_SEED = 42

# ------------------------------------------------------------------------------
# 7. Output locations
# ------------------------------------------------------------------------------
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FRAMEWORK_NAME = "baseline"   # set to e.g. "AgentEvolver" when evaluating a framework instead of raw Qwen
