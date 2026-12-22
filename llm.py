import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types


# Load environment variables from .env
load_dotenv()

# Get Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. "
        "Please add it to your .env file."
    )


# Create one reusable Gemini client
client = genai.Client(api_key=api_key)


# Model used by all our agents
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def call_llm(
    system: str,
    user: str,
    max_tokens: int = 2000
) -> tuple[str, dict]:
    """
    Send a request to Gemini.

    Returns:
        Generated text and performance metrics.
    """

    start = time.perf_counter()

    response = client.models.generate_content(
        model=MODEL,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
        ),
    )

    # Extract generated text
    generated_text = response.text

    if not generated_text:
        raise ValueError(
            "Gemini returned no text response."
        )

    # Extract usage information
    usage = response.usage_metadata

    input_tokens = (
        usage.prompt_token_count or 0
        if usage else 0
    )

    output_tokens = (
        usage.candidates_token_count or 0
        if usage else 0
    )

    metrics = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_sec": round(
            time.perf_counter() - start, 2
        ),
    }

    return generated_text, metrics
