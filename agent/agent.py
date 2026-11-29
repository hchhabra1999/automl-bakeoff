"""AutoML-ops agent: answers questions about the bake-off and can start cheap, confirmed runs.

    uv run python -m agent.agent "Which model should I use for demand forecasting, and is it clearly better?"

Tool use is a plain-text protocol (the model answers `ACTION: {json}` or `FINAL: text`) instead of
Gemini's native function calling, because this trial project returns 403 for any request that carries
config (system instruction, temperature, tools); only bare requests are accepted. A side benefit is
that the loop works with any model and is trivial to test with a scripted fake.

Model via GEMINI_MODEL (default gemini-3.7-flash), endpoint via GEMINI_LOCATION (default global: the
2.5 models are not callable here and the 3.x models are served from the global endpoint).
Not every model is open to this project: gemini-3.5-flash and gemini-3-flash-preview return 403, while
gemini-3.7-flash, gemini-3.1-flash-lite and gemini-3.1-pro-preview work. Tools are described in plain
English and the marker is ACTION, because describing them as `name(signature)` makes Gemini 3.x try a
native function call and the platform rejects the reply as MALFORMED_FUNCTION_CALL (empty text).
"""
import inspect
import json
import os
import sys
from collections.abc import Callable

from bakeoff.config import PROJECT

from .tools import TOOLS

MAX_STEPS = 8

INSTRUCTIONS = """You are an AutoML operations assistant for a benchmark of four AutoML tools on two tasks:
A = 28-day category demand forecasting (metric WAPE, lower is better); B = 90-day repeat purchase
(metric PR-AUC, higher is better). Answer ONLY from tool results; never invent numbers. When asked which
model is best, say whether the lead over the simple baseline is statistically clear and mention the
caveats the tools return. For cost questions use compare_costs (one call) rather than estimate_cost per contender. If a contender has no row in the leaderboard its accuracy is NOT measured yet: say so and do not judge its value for money. Never start a run unless the user explicitly asks; runs above the auto-run
limit must be handed back as a command. Be concise.

You have these tools (call them only through an ACTION line):
{tools}

Reply with EXACTLY ONE line, in one of these two forms:
ACTION: {{"tool": "<tool name>", "args": {{...}}}}
FINAL: <your answer for the user>
Do not use any other format and do not wrap the line in code fences.
"""


def _tool_docs() -> str:
    lines = []
    for t in TOOLS:
        params = ", ".join(f"{n} ({getattr(p.annotation, '__name__', str(p.annotation))})"
                           for n, p in inspect.signature(t).parameters.items())
        lines.append(f"* {t.__name__}: {(t.__doc__ or '').strip().splitlines()[0]} Arguments: {params or 'none'}.")
    return "\n".join(lines)


def parse_reply(text: str) -> tuple[str, object]:
    """('tool', {name, args}) | ('final', text). Anything unparseable is treated as the final answer."""
    t = text.strip()
    for marker in ("ACTION:", "TOOL:"):
        if t.startswith(marker):
            body = t.removeprefix(marker).strip().removeprefix("```json").removesuffix("```").strip()
            try:
                call = json.loads(body)
                return "tool", {"name": call.get("tool", call.get("name")), "args": call.get("args", {})}
            except (json.JSONDecodeError, AttributeError, TypeError):
                return "final", "I could not parse my own tool call, so I stopped rather than guess."
    return "final", t.removeprefix("FINAL:").strip()


def run_tool(name: str, args: dict) -> str:
    registry = {t.__name__: t for t in TOOLS}
    if name not in registry:
        return json.dumps({"error": f"unknown tool {name!r}", "available": sorted(registry)})
    try:
        return json.dumps(registry[name](**args), default=str)
    except Exception as exc:  # noqa: BLE001  report any tool failure back to the model
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


def _gemini_generate(prompt: str) -> str:
    from google import genai
    client = genai.Client(vertexai=True, project=PROJECT, location=os.environ.get("GEMINI_LOCATION", "global"))
    resp = client.models.generate_content(model=os.environ.get("GEMINI_MODEL", "gemini-3.7-flash"), contents=prompt)
    return resp.text or ""


def ask(question: str, generate: Callable[[str], str] | None = None) -> str:
    generate = generate or _gemini_generate
    transcript = INSTRUCTIONS.format(tools=_tool_docs()) + f"\nUser question: {question}\n"
    for _ in range(MAX_STEPS):
        reply = ""
        for attempt in range(3):  # empty replies happen (e.g. MALFORMED_FUNCTION_CALL): retry, then fail loudly
            reply = generate(transcript + ("" if attempt == 0 else "\n(Your last reply was empty. Reply with one ACTION or FINAL line.)\n"))
            if reply.strip():
                break
        else:
            raise RuntimeError("The model returned an empty reply three times in a row.")
        kind, payload = parse_reply(reply)
        if kind == "final":
            return str(payload)
        result = run_tool(payload["name"], payload["args"])  # type: ignore[index]
        transcript += f"\nACTION: {json.dumps(payload)}\nRESULT: {result}\n"
    return "Stopped after too many tool calls without a final answer."


def main() -> None:
    print(ask(" ".join(sys.argv[1:]) or "Summarise the results of both tasks."))


if __name__ == "__main__":
    main()
