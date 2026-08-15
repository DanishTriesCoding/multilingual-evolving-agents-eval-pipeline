import json
import os
from appworld.evaluator import evaluate_tasks, evaluate_task

def main():
    EXPERIMENT_NAME = "qwen_7b_eval" 
    SAMPLE_FILE_PATH = os.path.join("experiments", "appworld_sample_ids.json")
    
    try:
        with open(SAMPLE_FILE_PATH, "r") as f:
            task_ids = json.load(f)
    except FileNotFoundError:
        print(f"Error: {SAMPLE_FILE_PATH} not found.")
        return

    print(f"Loaded {len(task_ids)} tasks. Evaluating...\n")
    
    passed_count = 0
    failed_count = 0
    
    # Evaluate task by task cleanly
    for task_id in task_ids:
        try:
            tracker = evaluate_task(
                task_id=task_id,
                experiment_name=EXPERIMENT_NAME,
                suppress_errors=True
            )
            metrics = getattr(tracker, 'metrics', {})
            success = metrics.get("success", False)
            tgc = metrics.get("task_goal_completion", 0.0)
            
            if success or tgc > 0.0:
                passed_count += 1
                print(f"Task {task_id}: SUCCESS (TGC: {tgc*100:.1f}%)")
            else:
                failed_count += 1
                print(f"Task {task_id}: FAILED (TGC: 0.0%)")
        except Exception as e:
            failed_count += 1
            print(f"Task {task_id}: Error ({e})")

    print("\n" + "="*40)
    print("=== FINAL EVALUATION SUMMARY ===")
    print("="*40)
    print(f"Total Tasks Evaluated: {len(task_ids)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")
    print(f"Overall Success Rate: {(passed_count / len(task_ids)) * 100:.1f}%")

if __name__ == "__main__":
    main()
