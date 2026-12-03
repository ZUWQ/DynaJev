"""Check both request modes, reasoning streams, and mode isolation on localhost."""
import json
import os
import time
from pathlib import Path

from openai import OpenAI

client = OpenAI(base_url=os.environ.get("DYNAJEV_LOCAL_MODEL_URL", "http://127.0.0.1:18001/v1"), api_key="EMPTY", timeout=600, max_retries=0)
output = Path(__file__).resolve().parents[1] / "logs/local-service-check.json"
output.parent.mkdir(parents=True, exist_ok=True)
records = []
for thinking in (False, True, False):
    started = time.monotonic()
    extra_body = {"top_k": 20, "chat_template_kwargs": {"enable_thinking": thinking}}
    if thinking:
        extra_body["thinking_token_budget"] = 512
    response = client.chat.completions.create(
        model="qwen3-14b-local", messages=[{"role": "user", "content":
            "A robot starts at (0,0). It moves up 2 squares, right 3, down 1. "
            "Find its final coordinates. End your answer with the coordinates inside \\boxed{}."}],
        max_tokens=1024, temperature=0.6 if thinking else 0.7, top_p=0.95 if thinking else 0.8,
        seed=0, extra_body=extra_body,
    )
    message = response.choices[0].message
    reasoning = (getattr(message, "reasoning", None)
                 or getattr(message, "reasoning_content", None))
    assert message.content and "3" in message.content and "1" in message.content, response
    assert bool(reasoning) == thinking, response
    records.append({"thinking": thinking, "elapsed_seconds": time.monotonic() - started,
                    "response": response.model_dump()})
    print(f"thinking={thinking}: {response.usage.completion_tokens} tokens, "
          f"{records[-1]['elapsed_seconds']:.2f}s", flush=True)
reasoning_parts, answer_parts, usage, finish_reason = [], [], None, None
with client.chat.completions.create(
    model="qwen3-14b-local", messages=[{"role": "user", "content": "Calculate 17 * 23."}],
    max_tokens=2048, temperature=0.6, top_p=0.95, seed=0, stream=True,
    stream_options={"include_usage": True},
    extra_body={"top_k": 20, "thinking_token_budget": 512,
                "chat_template_kwargs": {"enable_thinking": True}},
) as stream:
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage.model_dump()
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        finish_reason = chunk.choices[0].finish_reason or finish_reason
        reasoning_parts.append(getattr(delta, "reasoning", None)
                               or getattr(delta, "reasoning_content", None) or "")
        answer_parts.append(delta.content or "")
records.append({"stream": True, "reasoning": "".join(reasoning_parts),
                "answer": "".join(answer_parts), "usage": usage, "finish_reason": finish_reason})
output.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")
assert "".join(reasoning_parts) and "391" in "".join(answer_parts) and usage, records[-1]
print(f"Stream finish_reason={finish_reason}; completion_tokens={usage['completion_tokens']}")
if finish_reason == "length":
    print("The stream reached the check's output cap; reasoning and answer fields were both received.")
print(f"PASS: both modes, mode isolation and reasoning stream. Evidence: {output}")
