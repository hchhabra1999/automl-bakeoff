import json

from agent import agent


def _scripted(replies):
    seen = []

    def gen(prompt: str) -> str:
        seen.append(prompt)
        return replies.pop(0)
    gen.seen = seen
    return gen


def test_parse_reply_variants():
    assert agent.parse_reply('ACTION: {"tool": "check_drift", "args": {}}') == ("tool", {"name": "check_drift", "args": {}})
    assert agent.parse_reply('TOOL: {"name": "check_drift"}')[0] == "tool"      # legacy marker still accepted
    assert agent.parse_reply('ACTION: ```json\n{"tool": "x"}\n```')[0] == "tool"
    assert agent.parse_reply("FINAL: done") == ("final", "done")
    assert agent.parse_reply("plain text")[0] == "final"
    assert "could not parse" in agent.parse_reply("ACTION: {broken")[1]


def test_loop_executes_tool_then_answers(monkeypatch):
    monkeypatch.setattr(agent, "run_tool", lambda name, args: json.dumps({"ok": name}))
    gen = _scripted(['ACTION: {"tool": "check_drift", "args": {}}', "FINAL: no drift"])
    assert agent.ask("any drift?", generate=gen) == "no drift"
    assert 'RESULT: {"ok": "check_drift"}' in gen.seen[1]      # result was fed back to the model


def test_unknown_tool_and_bad_args_are_reported_not_raised():
    assert "unknown tool" in agent.run_tool("rm_rf", {})
    assert "error" in agent.run_tool("get_leaderboard", {"wrong": 1})


def test_loop_gives_up_after_max_steps():
    gen = _scripted(['ACTION: {"tool": "nope", "args": {}}'] * agent.MAX_STEPS)
    assert "too many tool calls" in agent.ask("q", generate=gen)


def test_empty_replies_are_retried_then_fail_loudly():
    import pytest
    gen = _scripted(["", "  ", "FINAL: recovered"])
    assert agent.ask("q", generate=gen) == "recovered"
    assert "last reply was empty" in gen.seen[1]
    with pytest.raises(RuntimeError, match="empty reply"):
        agent.ask("q", generate=_scripted(["", "", ""]))


def test_tool_docs_are_plain_english_not_signatures():
    docs = agent._tool_docs()
    assert "get_leaderboard:" in docs and "Arguments: task (str)" in docs and "->" not in docs
