import json
import os
import random
import config

def load_dataset(dataset_name, language, sample_size=None):
    all_data = []
    
    if dataset_name == "drop":
        path = config.DATASET_PATHS["drop"][language]
        
        # PERFECT FIX: If the language isn't English, use the "_ur" keys 
        # (since both "ur" and "ur_cs" files use the "_ur" suffix)
        suffix = "" if language == "en" else "_ur"
        q_key = f"question{suffix}"
        p_key = f"passage{suffix}"
        a_key = f"answers_spans{suffix}"

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                record = json.loads(line)
                
                spans_obj = record.get(a_key, {})
                spans = spans_obj.get("spans", [])
                
                all_data.append({
                    "query_id": record["query_id"],
                    "question": record.get(q_key, ""),
                    "context": record.get(p_key, ""),
                    "answer": spans[0] if spans else ""
                })
                    
    elif dataset_name == "snips":
        path = config.DATASET_PATHS["snips"][language]
        with open(path / "seq.in", "r", encoding="utf-8") as f_in, open(path / "label", "r", encoding="utf-8") as f_lbl:
            for i, (text, label) in enumerate(zip(f_in, f_lbl)):
                all_data.append({
                    "query_id": f"snips_{i}",
                    "question": text.strip(),
                    "context": "",
                    "answer": label.strip()
                })

    elif dataset_name == "skillsbench":
        path = config.DATASET_PATHS["skillsbench"]
        lang_files = {
            "en": "instruction.md",
            "ur": "instruction_ur_translate.md",
            "ur_cs": "instruction_ur_code_switch.md"
        }
        target_file = lang_files.get(language, "instruction.md")
        
        for task_dir in sorted(path.iterdir()):
            if not task_dir.is_dir(): continue
            md_path = task_dir / target_file
            if md_path.exists():
                with open(md_path, "r", encoding="utf-8") as f:
                    all_data.append({
                        "query_id": task_dir.name,
                        "question": f.read(),
                        "context": "",
                        "answer": ""
                    })

    # --- TRUE RANDOM SAMPLING LOGIC ---
    if sample_size and sample_size < len(all_data):
        ids_file = config.RESULTS_DIR / f"{dataset_name}_fixed_ids.json"
        
        # 1. If the lock file doesn't exist, randomly sample across the whole dataset
        if not ids_file.exists():
            random.seed(config.RANDOM_SEED)  # Ensure reproducibility (e.g., 42)
            sampled_records = random.sample(all_data, sample_size)
            selected_ids = [rec["query_id"] for rec in sampled_records]
            
            with open(ids_file, "w", encoding="utf-8") as f:
                json.dump(selected_ids, f, indent=2)
            print(f"\n[*] Created new random reproducible subset -> {ids_file}")
        
        # 2. Read the locked IDs
        with open(ids_file, "r", encoding="utf-8") as f:
            fixed_ids = set(json.load(f))
            
        # 3. Filter the dataset to only include those exact IDs
        final_data = [rec for rec in all_data if rec["query_id"] in fixed_ids]
        return final_data
        
    return all_data

def build_prompt(dataset_name, record):
    if dataset_name == "drop":
        # Using the strict prompt so Qwen doesn't ruin the F1 score with conversational filler
        return (
            f"Passage: {record['context']}\n"
            f"Question: {record['question']}\n"
            f"Extract the exact answer span, number, or date from the passage. "
            f"Output ONLY the raw answer string and nothing else.\n"
            f"Answer:"
        )
    elif dataset_name == "snips":
        return (
            f"Classify the intent of the following text into exactly one of these categories:\n"
            f"- PlayMusic\n"
            f"- AddToPlaylist\n"
            f"- RateBook\n"
            f"- SearchScreeningEvent\n"
            f"- BookRestaurant\n"
            f"- GetWeather\n"
            f"- SearchCreativeWork\n\n"
            f"Output ONLY the exact category name and nothing else.\n"
            f"Text: {record['question']}\n"
            f"Intent:"
        )
    elif dataset_name == "skillsbench":
        return record["question"]
    return ""