"""Shared prompt and JSON parsing for the tool-calling experiments."""
import json

SYSTEM = ("Choose the tools needed to answer the user. Return only a JSON array of "
          "calls, each with name and arguments. Preserve argument types. "
          "If any necessary tool is unavailable, return [].")


def prompt(tokenizer, row, examples=()):
    user = "Tools: " + json.dumps(row["tools"], ensure_ascii=False) + "\nUser: " + row["query"]
    messages = [{"role": "system", "content": SYSTEM}]
    for example in examples:
        text = "Tools: " + json.dumps(example["tools"], ensure_ascii=False) + "\nUser: " + example["query"]
        messages.extend([{"role": "user", "content": text},
                         {"role": "assistant", "content": json.dumps(example["answers"], ensure_ascii=False)}])
    messages.append({"role": "user", "content": user})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def parse_calls(text):
    try:
        calls = json.loads(text.strip())
        if not isinstance(calls, list):
            return None
        if any(not isinstance(c, dict) or not isinstance(c.get("name"), str)
               or not isinstance(c.get("arguments"), dict) for c in calls):
            return None
        return calls
    except (ValueError, TypeError):
        return None

