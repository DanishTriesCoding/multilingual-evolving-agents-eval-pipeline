"""
run_evals.py
============
Main entry point. Runs the base-model language ablation on one dataset,
one language, at a time (call it 3x per dataset for en/ur/ur_cs, or use
--all_languages to loop automatically).

Examples
--------
# DROP, English, full sample
python run_evals.py --dataset drop --language en

# SNIPS, all three languages, 50 samples each
python run_evals.py --dataset snips --all_languages --sample_size 50

# SkillsBench, Urdu code-switched, 10 tasks (shells out to your Docker harness)
python run_evals.py --dataset skillsbench --language ur_cs --sample_size 10
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import config
from utils.dataset_loader import load_dataset, build_prompt
from utils.metrics import exact_match, f1_score, snips_accuracy


def run_text_dataset(dataset_name: str, language: str, sample_size, pipeline):
    print(f"\n=== Running {dataset_name.upper()} | language={language} ===")
    data = load_dataset(dataset_name, language, sample_size=sample_size)
    query_ids = [x["query_id"] for x in data]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate query_ids detected!")
    print(f"{len(data)} samples loaded.")

    results = []
    total_em, total_f1, total_acc = 0.0, 0.0, 0.0

    for record in data:
        prompt = build_prompt(dataset_name, record)
        prediction = pipeline.generate(prompt)

        entry = {
            "query_id": record["query_id"],
            "dataset": dataset_name,
            "language": language,
            "framework": config.FRAMEWORK_NAME,
            "prediction": prediction,
            "gold": record["answer"],
        }

        if dataset_name == "drop":
            em = exact_match(prediction, record["answer"])
            f1 = f1_score(prediction, record["answer"])
            entry["exact_match"] = em
            entry["f1"] = f1
            total_em += em
            total_f1 += f1

        elif dataset_name == "snips":
            acc = snips_accuracy(prediction, record["answer"])
            entry["accuracy"] = acc
            total_acc += acc

        results.append(entry)

    count = len(results)
    model_short_name = config.MODEL_NAME.split("/")[-1]

    # --- 1. CALCULATE OVERALL METRICS ---
    summary = {
        "dataset": dataset_name,
        "language": language,
        "model": config.MODEL_NAME,
        "framework": config.FRAMEWORK_NAME,
        "sample_count": count
    }

    if dataset_name == "drop":
        summary["overall_exact_match"] = round(total_em / count, 4) if count > 0 else 0.0
        summary["overall_f1"] = round(total_f1 / count, 4) if count > 0 else 0.0
    elif dataset_name == "snips":
        summary["overall_accuracy"] = round(total_acc / count, 4) if count > 0 else 0.0

    # --- 2. SAVE INDIVIDUAL SAMPLE PREDICTIONS ---
    out_path = config.RESULTS_DIR / f"{dataset_name}_{language}_{model_short_name}_{config.FRAMEWORK_NAME}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved sample results -> {out_path}")

    # --- 3. SAVE SEPARATE OVERALL SUMMARY JSON ---
    summary_path = config.RESULTS_DIR / f"{dataset_name}_{language}_{model_short_name}_{config.FRAMEWORK_NAME}_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved dataset summary  -> {summary_path}")

    # --- 4. PRINT SUMMARY TO CONSOLE ---
    print(f"\n--- {dataset_name.upper()} ({language}) Summary ---")
    for key, val in summary.items():
        print(f"  {key}: {val}")

    return out_path


def run_skillsbench(language: str, sample_size):
    """
    Shells out to the existing Docker-based harness rather than reimplementing
    execution logic here. TODO: check the real CLI with:
        python eval_skillsbench_native.py --help
    and adjust the argument names below to match (this assumes plausible
    --language / --n_samples / --output flags as placeholders).
    """
    print(f"\n=== Running SKILLSBENCH | language={language} ===")

    if not config.SKILLSBENCH_SCRIPT.exists():
        print(f"ERROR: {config.SKILLSBENCH_SCRIPT} not found. Check config.REPO_ROOT.")
        sys.exit(1)

    out_path = config.RESULTS_DIR / f"skillsbench_{language}_{config.FRAMEWORK_NAME}.json"

    # Map our pipeline languages to the harness's expected arguments
    lang_arg = "en"
    variant_args = []
    
    if language == "ur":
        lang_arg = "ur"
        variant_args = ["--variant", "translate"]
    elif language == "ur_cs":
        lang_arg = "ur"
        variant_args = ["--variant", "code_switch"]

    # 172.17.0.1 is the default bridge IP for Docker on Linux to reach the host
    llm_host_ip = "172.17.0.1"

    cmd = [
        sys.executable, str(config.SKILLSBENCH_SCRIPT),
        "--lang", lang_arg,
        *variant_args,
        "--limit", str(sample_size or config.SAMPLE_SIZE["skillsbench"]),
        "--skillsbench-root", str(config.SKILLSBENCH_TASKS_DIR),
        "--output", str(out_path),
        "--llm-host-ip", llm_host_ip,
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=False)

    if result.returncode != 0:
        print(f"SkillsBench harness exited with code {result.returncode}.")
        sys.exit(result.returncode)

    print(f"Saved -> {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["drop", "snips", "skillsbench"])
    parser.add_argument("--language", choices=config.LANGUAGES)
    parser.add_argument("--all_languages", action="store_true", help="Run en, ur, ur_cs in sequence")
    parser.add_argument("--sample_size", type=int, default=None)
    args = parser.parse_args()

    if not args.language and not args.all_languages:
        parser.error("Provide --language or --all_languages")

    languages = config.LANGUAGES if args.all_languages else [args.language]
    sample_size = args.sample_size if args.sample_size is not None else config.SAMPLE_SIZE.get(args.dataset)
    if args.sample_size is not None:
        print("WARNING: manual sample_size override active")

    if args.dataset in ("drop", "snips"):
        # Switch between API and Local HuggingFace Pipeline
        if config.USE_API:
            from utils.api_pipeline import APIPipeline
            pipeline = APIPipeline()
        else:
            from utils.model_pipeline import ModelPipeline
            pipeline = ModelPipeline()
        for lang in languages:
            run_text_dataset(args.dataset, lang, sample_size, pipeline)

    elif args.dataset == "skillsbench":
        for lang in languages:
            run_skillsbench(lang, sample_size)




if __name__ == "__main__":
    main()
