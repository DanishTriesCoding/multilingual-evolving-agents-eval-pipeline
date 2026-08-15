import code
import os
import json
import random
from openai import OpenAI
from appworld import AppWorld, load_task_ids

# --- CONFIGURATION ---
# Change this when you switch models so you don't overwrite previous runs!
EXPERIMENT_NAME = "qwen_7b_eval" 
# Save the sample IDs in the experiments folder
SAMPLE_FILE_PATH = os.path.join("experiments", "appworld_sample_ids.json")
# ---------------------

BT = "\x60\x60\x60"

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="vllm", 
)

def extract_code(text):
    if f"{BT}python" in text:
        return text.split(f"{BT}python")[1].split(BT)[0].strip()
    elif BT in text:
        return text.split(BT)[1].split(BT)[0].strip()
    return None  # signal "no code found" instead of guessing

def build_appworld_prompt(instruction):
    return (
        "You are an autonomous AI agent executing tasks in a programmatic environment.\n"
        "You must achieve the user's task by executing Python code step-by-step.\n\n"
        "EXAMPLE OF CORRECT BEHAVIOR:\n"
        "Thought: I need to interact with Spotify. Let me see what functions are available first.\n"
        "```python\n"
        "print(apis.api_docs.show_api_descriptions(app_name='spotify'))\n"
        "```\n"
        "Observation: [{'name': 'show_playlist_library', 'description': '...'}, ...]\n"
        "Thought: 'show_playlist_library' looks relevant. Let me check its exact arguments before calling it.\n"
        "```python\n"
        "print(apis.api_docs.show_api_doc(app_name='spotify', api_name='show_playlist_library'))\n"
        "```\n"
        "Observation: {'parameters': [{'name': 'access_token', 'required': True, ...}]}\n"
        "Thought: It needs an access_token, from logging in first. NEVER guess credentials — "
        "fetch real ones from supervisor.\n"
        "```python\n"
        "print(apis.supervisor.show_account_passwords())\n"
        "```\n"
        "Observation: [{'account_name': 'spotify', 'password': 'a8x!k2Lp'}, ...]\n"
        "Thought: I have the password. account_name here is just which app it's for, not the login username — "
        "I need my actual email/username too. Let me check supervisor's account info.\n"
        "```python\n"
        "print(apis.supervisor.show_profile())\n"        "```\n"
        "Observation: {'email': 'jane.smith@example.com', 'first_name': 'Jane', ...}\n"
        "Thought: Now I'll check spotify's login API for its exact required args, then log in.\n"
        "```python\n"
        "print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))\n"
        "```\n"
        "Observation: {'parameters': [{'name': 'username', ...}, {'name': 'password', ...}]}\n"
        "```python\n"
        "response = apis.spotify.login(username='jane.smith@example.com', password='a8x!k2Lp')\n"
        "print(response)\n"
        "```\n"
        "Observation: {'access_token': 'abc123...'}\n"
        "Thought: Login succeeded. Now I use this access_token for the actual task.\n\n"
        "CRITICAL RULES:\n"
        "1. DO NOT write the entire solution at once. Write short chunks of code, print results, and wait for the Observation.\n"
        "2. DO NOT GUESS API NAMES OR ARGUMENTS. Before calling any function, use "
        "apis.api_docs.show_api_descriptions(app_name='<app>') to see what exists, then "
        "apis.api_docs.show_api_doc(app_name='<app>', api_name='<api>') to see its exact required arguments.\n"
        "3. You MUST use print() statements to view data returned by APIs.\n"
        "4. NEVER invent or fabricate data — no fake emails, passwords, usernames, file names, or IDs. "
        "For the user's own real info (email, address, saved passwords, payment cards), use the 'supervisor' app "
        "(e.g. apis.supervisor.show_account_passwords()) — look up its usage via api_docs first, as in rule 2.\n"
        "5. For any purchase/order task, you MUST call the actual order-placing/checkout API "
        "(not just add-to-cart) before calling complete_task().\n"
        "6. If code fails with the same or similar error twice in a row, STOP repeating it — check api_docs "
        "for the correct usage instead.\n"
        "7. Before calling apis.supervisor.complete_task(), verify your work succeeded by re-fetching what you changed.\n\n"
        "8. 'account_name' from show_account_passwords() identifies WHICH APP the password belongs to — "
        "it is NOT the login username. Use email or your real username from apis.supervisor.show_account() "
        "as the username, and the matching password from show_account_passwords() for that app.\n\n"
        "9. If the task asks a question (e.g. 'How many...', 'What is...', 'Which...'), you must answer it: "
        "apis.supervisor.complete_task(answer=<concise_answer>) — e.g. answer='10' or answer='yes'. "
        "If the task is an action (e.g. 'Start my Spotify player'), leave answer as default (do not pass it): "
        "apis.supervisor.complete_task().\n"
        "10. If you determine the task genuinely cannot be completed (e.g. required data doesn't exist), "
        "call apis.supervisor.complete_task(status='fail') rather than fabricating success or looping forever.\n\n"
        f"User Task: {instruction}\n\n"
        "Thought: Let's start by seeing what apps are available."
    )

def query_local_qwen(prompt):
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-7B-Instruct",  # Updated to match the 7B model running on vLLM
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=1024,
    )
    return response.choices[0].message.content

def get_or_create_sample(sample_size, sample_file=SAMPLE_FILE_PATH):
    # Ensure the experiments directory exists
    os.makedirs(os.path.dirname(sample_file), exist_ok=True)
    
    if os.path.exists(sample_file):
        with open(sample_file, "r") as f:
            task_ids = json.load(f)
        print(f"Loaded {len(task_ids)} saved task IDs from {sample_file}.")
        return task_ids
    else:
        categories = ["test_normal", "test_challenge", "dev", "train"]
        all_task_ids = []
        
        for category in categories:
            try:
                category_tasks = load_task_ids(category)
                all_task_ids.extend(category_tasks)
                print(f"Loaded {len(category_tasks)} tasks from {category}.")
            except Exception:
                pass
                
        actual_size = min(sample_size, len(all_task_ids))
        print(f"Total pool size across all categories: {len(all_task_ids)} tasks.")
        
        rng = random.Random(42)
        sampled_ids = rng.sample(all_task_ids, actual_size)
        
        with open(sample_file, "w") as f:
            json.dump(sampled_ids, f, indent=4)
        print(f"Created new sample of {actual_size} tasks and saved to {sample_file}.")
        return sampled_ids

def main():
    sample_size = 5
    task_ids = get_or_create_sample(sample_size)

    for task_id in task_ids:
        print(f"\n{'='*40}\nStarting Task: {task_id} (Experiment: {EXPERIMENT_NAME})")
        
        # Now uses the dynamic EXPERIMENT_NAME variable
        with AppWorld(task_id, experiment_name=EXPERIMENT_NAME) as world:
            prompt = build_appworld_prompt(world.task.instruction)
            previous_code = None
            consecutive_repeats = 0
            for turn in range(25):
                print(f"\n--- Turn {turn + 1} ---")
                
                response = query_local_qwen(prompt)
                code = extract_code(response)

                if code is None:
                    print("No valid code block found. Nudging model to produce code.")
                    prompt += f"\n{response}\nObservation:\nERROR: Your response did not contain a python code block. You MUST respond with a Thought: line followed by a {BT}python code block.\nThought:"
                    continue

                if code.strip() == previous_code:
                    consecutive_repeats += 1
                else:
                    consecutive_repeats = 0
                    previous_code = code.strip()

                if consecutive_repeats >= 2:
                    print(f"Repeat-detector triggered at turn {turn+1}: breaking loop.")
                    break

                print(f"Model generated {len(code.splitlines())} lines of code.")
                

                    
                execution_output = world.execute(code)
                print(f"Observation preview: {str(execution_output)[:120]}...")
                
                if "apis.supervisor.complete_task" in code:
                    print("Model called complete_task API. Ending turn loop.")
                    break
                    
                prompt += f"\n{response}\nObservation:\n{execution_output}\nThought:"
            
            print(f"Task {task_id} finished. AppWorld is saving execution record.")

if __name__ == "__main__":
    main()