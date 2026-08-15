import json
import os
from collections import Counter
from appworld import AppWorld, load_task_ids

def analyze_subsample(sample_file=os.path.join("experiments", "appworld_sample_ids.json")):
    # Load the 100 locked IDs from the experiments folder
    try:
        with open(sample_file, "r") as f:
            task_ids = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find {sample_file}. Make sure your sample file exists.")
        return

    print(f"Analyzing {len(task_ids)} tasks from {sample_file}...\n")

    # Fixed: Use AppWorld's actual split names ('test_challenge', not 'test_challenging')
    categories = ["test_normal", "test_challenge", "dev", "train"]
    category_map = {}
    for cat in categories:
        try:
            for tid in load_task_ids(cat):
                category_map[tid] = cat
        except Exception:
            pass

    app_counter = Counter()
    category_counter = Counter()

    for task_id in task_ids:
        # Map task ID to its true split category
        task_category = category_map.get(task_id, "unknown")
        category_counter[task_category] += 1

        # Load the task metadata without running the full simulation
        with AppWorld(task_id, experiment_name="analysis_dummy") as world:
            task = world.task
            
            # Count the apps required for this task
            for app in task.allowed_apps:
                app_counter[app] += 1

    print("=== True Category / Split Breakdown ===")
    for cat, count in category_counter.most_common():
        print(f"- {cat}: {count} tasks")

    print("\n=== Apps Required by Subsample ===")
    for app, count in app_counter.most_common():
        print(f"- {app.capitalize()}: {count} tasks")

if __name__ == "__main__":
    analyze_subsample()