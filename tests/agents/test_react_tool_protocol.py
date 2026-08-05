"""Verify the ReAct agent keeps the tool-call protocol intact when a model
misbehaves. Every tool call has to be answered by a `tool` message or the next
request is malformed, and a call the agent silently ignores never counts as an
attempt, so the retry loop spins instead of falling back."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)

from ptcgbench.agents.interfaces.executor import ToolCallExecutor
from ptcgbench.agents.interfaces.observer import StateObserver
from ptcgbench.agents.react_agent import ReActAgent
from ptcgbench.agents.tools.tool_schemas import get_tool_schemas
from ptcg.core.action import ChooseCardAction
from ptcg.core.envs import PokemonTCG


@pytest.fixture
def game_info():
    env = PokemonTCG(seed=42, record_game=False)
    obs, reward, done, info = env.reset()
    return obs, info


@pytest.fixture
def agent():
    """A ReActAgent with just the pieces predict() touches — the real
    constructor would build an LLM client and write a profile to disk."""
    a = ReActAgent.__new__(ReActAgent)
    a.model = "gptoss"
    a.temperature = 0.0
    a.max_retries = 3
    a.max_messages = 40
    a.trace = []
    a.trace_recorder = MagicMock()
    a.observer = StateObserver()
    a.executor = ToolCallExecutor()
    a.tool_dispatcher = MagicMock()
    a._tool_schemas = get_tool_schemas()
    a._client = MagicMock()
    a._messages = [{"role": "system", "content": "sys"}]
    return a


def _tool_call(call_id: str, name: str, arguments: str):
    return ChatCompletionMessageFunctionToolCall(
        id=call_id, type="function", function=Function(name=name, arguments=arguments)
    )


def _reply(*tool_calls):
    """One completion, built from the SDK types so the history the agent stores
    is shaped exactly like the one a real response produces."""
    message = ChatCompletionMessage(
        role="assistant", content="thinking", tool_calls=list(tool_calls) or None
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _scripted_client(monkeypatch, *replies):
    """Hand back one canned completion per call, so the agent's retry loop runs
    against a model whose answers we choose."""
    from ptcgbench.agents import react_agent

    responses = iter(replies)
    monkeypatch.setattr(react_agent, "chat_completion_with_retry", lambda *a, **kw: next(responses))


def _good_call(info):
    """A choose_card call the executor will match — at reset every available
    action is a ChooseCardAction."""
    action = next(a for a in info["raw_available_actions"] if isinstance(a, ChooseCardAction))
    arguments = json.dumps({"chosen_cards": [c.name for c in action.chosen]})
    return _tool_call("ok", "choose_card", arguments), action


def _unanswered_calls(messages):
    """Tool call ids the history never replies to."""
    answered = {m["tool_call_id"] for m in messages if m.get("role") == "tool"}
    return [
        c["id"]
        for m in messages
        if m.get("role") == "assistant"
        for c in (m.get("tool_calls") or [])
        if c["id"] not in answered
    ]


def test_unparseable_arguments_are_answered_and_retried(agent, game_info, monkeypatch):
    obs, info = game_info
    good, expected = _good_call(info)
    _scripted_client(
        monkeypatch,
        _reply(_tool_call("bad", "attack", "{not json")),
        _reply(good),
    )

    assert agent.predict(obs, info) is expected
    assert _unanswered_calls(agent._messages) == []
    assert any("valid JSON" in m["content"] for m in agent._messages if m.get("role") == "tool")


def test_unknown_tool_is_answered_and_retried(agent, game_info, monkeypatch):
    obs, info = game_info
    good, expected = _good_call(info)
    _scripted_client(
        monkeypatch,
        _reply(_tool_call("bogus", "play_item", "{}")),  # a name the model invented
        _reply(good),
    )

    assert agent.predict(obs, info) is expected
    assert _unanswered_calls(agent._messages) == []
    assert any("Unknown tool" in m["content"] for m in agent._messages if m.get("role") == "tool")


def test_rejected_action_is_answered_and_retried(agent, game_info, monkeypatch):
    obs, info = game_info
    good, expected = _good_call(info)
    _scripted_client(
        monkeypatch,
        _reply(_tool_call("nope", "choose_card", '{"chosen_cards": ["Not A Real Card"]}')),
        _reply(good),
    )

    assert agent.predict(obs, info) is expected
    assert _unanswered_calls(agent._messages) == []


def test_history_stays_valid_when_every_retry_fails(agent, game_info, monkeypatch):
    """The fallback keeps the game moving, and the conversation it leaves behind
    is still one the next request can be built from."""
    obs, info = game_info
    _scripted_client(
        monkeypatch,
        *[_reply(_tool_call(f"bogus{i}", "play_item", "{}")) for i in range(agent.max_retries)],
    )

    action = agent.predict(obs, info)

    assert action in info["raw_available_actions"]
    assert _unanswered_calls(agent._messages) == []


def test_several_tool_calls_in_one_reply_are_all_answered(agent, game_info, monkeypatch):
    """Only the first usable call becomes the action, but the others still need
    a reply of their own."""
    obs, info = game_info
    good, expected = _good_call(info)
    _scripted_client(monkeypatch, _reply(good, _tool_call("extra", "play_item", "{}")))

    assert agent.predict(obs, info) is expected
    assert _unanswered_calls(agent._messages) == []


def test_truncation_never_leaves_a_reply_without_its_call(agent):
    """Dropping the oldest messages must not strand a `tool` message at the
    front of the history, where it would answer nothing."""
    agent.max_messages = 4
    agent._messages += [
        {"role": "user", "content": "state"},
        {"role": "assistant", "tool_calls": [{"id": "a", "type": "function"}]},
        {"role": "tool", "tool_call_id": "a", "content": "OK"},
        {"role": "tool", "tool_call_id": "a2", "content": "OK"},
        {"role": "user", "content": "state"},
    ]

    agent._truncate_history()

    assert len(agent._messages) <= agent.max_messages
    assert agent._messages[0]["role"] == "system"
    assert agent._messages[1]["role"] != "tool"
