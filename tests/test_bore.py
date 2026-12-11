"""Engine replay and visibility boundaries for the native cheese search."""

from dataclasses import replace

import pytest

from conftest import cheese_start
from tetris.ai.bore import BoreAgent, _LIBRARY
from tetris.ai.cheese import CheeseEnv, _observe, run_episode, run_episode_from
from tetris.engine.constants import PieceType
from tetris.engine.game import Action, Game

pytestmark = pytest.mark.skipif(not _LIBRARY.exists(), reason="build bots/build/libbore.so first")


def test_empty_hold_wins_immediately():
    env = CheeseEnv(level=1)
    game = cheese_start(env, 500002, 4)  # O, next T
    result = run_episode_from(game, BoreAgent(), env, navigate=True)
    assert result.won and result.pieces == 1
    assert result.inputs[0][0] is Action.HOLD
    assert result.decisions[0].placement.piece is PieceType.T


def test_two_piece_finish_and_input_replay():
    env = CheeseEnv(level=2)
    game = cheese_start(env, 35, 6, 9)
    direct = run_episode_from(game.clone(), BoreAgent(), env)
    replay = run_episode_from(game, BoreAgent(), env, navigate=True)
    assert replay.won and replay.pieces == 2
    assert replay.decisions == direct.decisions


def test_hold_locked_and_queue_truncated():
    env = CheeseEnv(level=18)
    game = Game(env.game_config(), seed=7)
    game.tick([Action.HOLD])
    obs = _observe(game, env)
    agent = BoreAgent(width=8)
    move = agent.decide(obs)
    assert not move.hold and move.placement.piece is obs.active
    game.queue[5] = PieceType((game.queue[5] + 1) % 7)
    assert agent.decide(_observe(game, env)) == move
    with pytest.raises(ValueError, match="five previews"):
        agent.decide(replace(obs, queue=tuple(game.queue)))


def test_no_hold_no_half_turn_and_immediate_refill():
    env = CheeseEnv(level=4, stack=2, previews=2, refill_on_clear=True, hold_enabled=False, allow_180=False)
    result = run_episode(BoreAgent(width=32), env, 13, navigate=True)
    assert result.won and result.dug == 4
    assert all(Action.HOLD not in p and Action.ROT_180 not in p for p in result.inputs)
