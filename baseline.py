# baseline.py
import json
import sys
from llm import call_llm

SYSTEM_PROMPT = """You are an expert LinkedIn content creator for the tech industry.
You write information-dense posts that teach something concrete.
Only include facts you are confident are true. Never invent statistics,
names, dates, or quotes. If unsure about a number, leave it out.
"""

USER_TEMPLATE = """Topic: {topic}

Write 4 different LinkedIn posts on this topic, each with a different angle:
1. A story-style post
2. A listicle (numbered tips or facts)
3. A hot-take / opinion post
4. A beginner's guide post

Each post: 120-200 words, a strong first line (hook), short paragraphs, and 3-5 hashtags at the end.

Reply with ONLY valid JSON, no extra text, in this exact format:
{{"posts": [{{"angle": "story", "text": "..."}}, {{"angle": "listicle", "text": "..."}}, {{"angle": "hot_take", "text": "..."}}, {{"angle": "beginner_guide", "text": "..."}}]}}
"""


def clean_json(text: str) -> dict:
    """Models sometimes wrap JSON in ```json fences. Strip them, then parse."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


def run_baseline(topic: str) -> dict:
    user_prompt = USER_TEMPLATE.format(topic=topic)
    text, metrics = call_llm(SYSTEM_PROMPT, user_prompt, max_tokens=3000)
    posts = clean_json(text)["posts"]
    return {"topic": topic, "posts": posts, "metrics": metrics}


if __name__ == "__main__":
    topic = sys.argv[1] if len(sys.argv) > 1 else "ICPC and competitive programming"
    result = run_baseline(topic)

    for post in result["posts"]:
        print(f"\n===== {post['angle'].upper()} =====\n{post['text']}")

    print("\n--- METRICS ---")
    print(result["metrics"])

    # Save the output so we can compare against the multi-agent version later
    with open("baseline_output.json", "w") as f:
        json.dump(result, f, indent=2)