"""
model_pipeline.py
==================
API Client for vLLM. Connects directly to the local vLLM OpenAI-compatible 
server running on port 8000 to maximize throughput and avoid OOM errors.
"""

import requests
import config
from tqdm import tqdm

class ModelPipeline:
    def __init__(self, model_name: str = None, dtype: str = None, device: str = None):
        self.model_name = model_name or config.MODEL_NAME
        self.api_url = "http://localhost:8000/v1/chat/completions"
        print(f"Connected to vLLM server at {self.api_url} for model {self.model_name}")

    def generate(self, prompt: str, max_new_tokens: int = None) -> str:
        max_tokens = max_new_tokens or config.MAX_NEW_TOKENS
        
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0  # Deterministic for reproducible evals
        }
        
        try:
            response = requests.post(self.api_url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"API Error during generation: {e}")
            return ""

    def generate_batch(self, prompts: list[str], max_new_tokens: int = None) -> list[str]:
        outputs = []
        for p in tqdm(prompts, desc="Generating (vLLM)"):
            outputs.append(self.generate(p, max_new_tokens=max_new_tokens))
        return outputs