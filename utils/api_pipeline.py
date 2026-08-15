"""
api_pipeline.py
===============
API-based inference pipeline using OpenAI-compatible endpoints.
Supports Google Gemini, Groq, OpenAI, and OpenRouter out of the box.
"""

import time
from openai import OpenAI
import config

class APIPipeline:
    def __init__(self, provider: str = None, model_name: str = None):
        self.provider = provider or config.API_PROVIDER
        self.model = model_name or config.API_MODEL
        
        if self.provider == "gemini":
            # Google Gemini supports the standard OpenAI ChatCompletions endpoint
            self.client = OpenAI(
                api_key=config.GEMINI_API_KEY,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
            )
        elif self.provider == "groq":
            self.client = OpenAI(
                api_key=config.GROQ_API_KEY,
                base_url="https://api.groq.com/openai/v1"
            )
        elif self.provider == "openai":
            self.client = OpenAI(
                api_key=config.OPENAI_API_KEY
            )
        else:
            raise ValueError(f"Unsupported API provider: {self.provider}")

        print(f"Initialized APIPipeline using [{self.provider}] with model [{self.model}]")

    def generate(self, prompt: str) -> str:
        """Sends a single prompt to the API with retry handling for rate limits."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                    max_tokens=config.MAX_NEW_TOKENS,
                )
                return response.choices[0].message.content.strip()
                
            except Exception as e:
                print(f"\n[API Warning] Error on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 * (attempt + 1))  # Exponential backoff for rate limits
                else:
                    return ""