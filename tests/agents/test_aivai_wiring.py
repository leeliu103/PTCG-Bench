"""Verify the backend's AI vs AI wiring without calling a real LLM: one agent
instance per side, each told which deck it plays, and every step handed to the
agent whose turn it is."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# backend/main.py imports its siblings by bare name, so add backend/ before it.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

import main as backend


@pytest.fixture
def stub_agents(monkeypatch):
    """Build stand-in agents, so no LLM client or battle record is created."""
    monkeypatch.setattr(backend, "_build_agent", lambda config: MagicMock())


def _config(**kwargs):
    return backend.GameConfig(deck1="charizard_ex", deck2="miraidon_ex", **kwargs)


def test_both_builds_one_agent_per_side(stub_agents):
    agents = backend._build_agents(_config(agent="react", agent_player="both"))

    assert set(agents) == {"player1", "player2"}
    # Separate instances, or the two sides would share one conversation.
    assert agents["player1"] is not agents["player2"]
    agents["player1"].notify_game_start.assert_called_once_with(
        "charizard-ex", "miraidon-ex", opponent_name="agent"
    )
    agents["player2"].notify_game_start.assert_called_once_with(
        "miraidon-ex", "charizard-ex", opponent_name="agent"
    )


def test_single_player_builds_one_agent_facing_the_human(stub_agents):
    agents = backend._build_agents(_config(agent="react", agent_player="player2"))

    assert set(agents) == {"player2"}
    agents["player2"].notify_game_start.assert_called_once_with(
        "miraidon-ex", "charizard-ex", opponent_name="human"
    )


def test_no_agent_configured_builds_nothing():
    assert backend._build_agents(_config()) == {}


def test_agent_step_dispatches_to_the_player_on_turn(stub_agents, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # the env recorder writes battle_log/ under cwd
    created = asyncio.run(backend.create_game(_config(agent="react", agent_player="both")))
    game = backend.games[created["gameId"]]
    on_turn = game["info"]["turn"].name.lower()
    waiting = "player2" if on_turn == "player1" else "player1"
    for agent in game["agents"].values():
        agent.predict.return_value = game["info"]["raw_available_actions"][0]

    response = asyncio.run(backend.agent_step(created["gameId"]))

    assert response["success"]
    game["agents"][on_turn].predict.assert_called_once()
    game["agents"][waiting].predict.assert_not_called()
