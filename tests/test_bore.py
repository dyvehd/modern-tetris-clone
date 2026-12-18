"""Engine replay and visibility boundaries for the native cheese search."""

from dataclasses import replace

import pytest

from conftest import cheese_start
from tetris.ai.bore import (
    BasaltAgent, BoreAgent, ChiselAgent, FlintAgent, StrataAgent, _draw_mask, _LIBRARY, _search_queue,
)
from tetris.ai.cheese import CheeseEnv, _observe, run_episode, run_episode_from
from tetris.engine.constants import PieceType
from tetris.engine.game import Action, Game

pytestmark = pytest.mark.skipif(not _LIBRARY.exists(), reason="build bots/build/libbore.so first")
AGENTS = [BoreAgent, StrataAgent, FlintAgent, ChiselAgent, BasaltAgent]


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


@pytest.mark.parametrize("agent_type", AGENTS)
def test_hold_locked_and_queue_truncated(agent_type):
    env = CheeseEnv(level=18)
    game = Game(env.game_config(), seed=7)
    game.tick([Action.HOLD])
    obs = _observe(game, env)
    agent = agent_type(width=8)
    move = agent.decide(obs)
    assert not move.hold and move.placement.piece is obs.active
    game.queue[5] = PieceType((game.queue[5] + 1) % 7)
    assert agent.decide(_observe(game, env)) == move
    with pytest.raises(ValueError, match="five previews"):
        agent.decide(replace(obs, queue=tuple(game.queue)))


def test_public_bag_boundary_and_edits():
    env = CheeseEnv(level=18)
    game = Game(env.game_config(), seed=7)
    game.tick()
    obs = _observe(game, env)
    all_pieces = (1 << 7) - 1
    # Six visible deals leave exactly one possibility at the opening.
    assert _draw_mask(obs) == 1 << game.queue[5]
    assert _draw_mask(replace(obs, queue=(obs.active,) * 5)) == all_pieces
    game.tick([Action.HOLD, Action.HARD_DROP])
    obs = _observe(game, env)
    # Holding from empty and placing advanced the stream twice. Only
    # the last preview belongs to the second bag.
    assert _draw_mask(obs) == all_pieces ^ (1 << obs.queue[-1])
    assert _draw_mask(replace(obs, queue=obs.queue[:-1])) == all_pieces
    assert _draw_mask(replace(obs, queue=())) == all_pieces


@pytest.mark.parametrize("agent_type", AGENTS)
def test_guaranteed_residue_ends_bag_without_reading_hidden_queue(agent_type):
    env = CheeseEnv(level=100)
    game = Game(env.game_config(), seed=7)
    game.tick()
    obs = _observe(game, env)
    visible = (obs.active, *obs.queue)
    missing, = set(PieceType).difference(visible)
    full = (1 << 7) - 1
    for state in (obs, replace(obs, hold=missing, pieces_placed=6)):
        queue, draws = _search_queue(state, True)
        assert tuple(queue) == (*visible, missing)
        assert draws == full
        queue, draws = _search_queue(state, False)
        assert tuple(queue) == visible
        assert draws == 1 << missing
    agent = agent_type()
    decision = agent.decide(obs)
    game.queue[5] = obs.active
    assert agent.decide(_observe(game, env)) == decision
    with pytest.raises(ValueError, match="five previews"):
        agent.decide(replace(obs, queue=tuple(game.queue[:6])))


@pytest.mark.parametrize("level", [9, 12, 100])
def test_flint_parallel_forecast_matches_serial(monkeypatch, level):
    # No refill, a partial refill and a full six-row sample. These openings
    # let the forecast overturn the best visible move.
    env = CheeseEnv(level=level)
    game = Game(env.game_config(), seed=0)
    game.tick()
    obs = _observe(game, env)
    agent = FlintAgent(width=64)
    monkeypatch.delenv("FLINT_THREADS", raising=False)
    serial = agent.decide(obs)
    monkeypatch.setenv("FLINT_THREADS", "4")
    assert agent.decide(obs) == serial


def test_no_extension_on_ambiguous_or_unaligned_bags():
    env = CheeseEnv(level=18)
    game = Game(env.game_config(), seed=7)
    game.tick()
    obs = _observe(game, env)
    for state in (replace(obs, queue=obs.queue[:-1]), replace(obs, can_hold=False),
                  replace(obs, pieces_placed=1), replace(obs, queue=(obs.active,) * 5)):
        queue, draws = _search_queue(state, True)
        assert tuple(queue) == (state.active, *state.queue)
        assert draws == _draw_mask(state)
        assert draws.bit_count() > 1


@pytest.mark.parametrize("size", [2, 3, 4])
def test_residue_order_is_not_visible_to_the_agent(size):
    env = CheeseEnv(level=18)
    game = Game(env.game_config(), seed=7)
    game.tick()
    # Advance without holding until the previews end inside the next bag.
    for i in range(8 - size):
        game.active.x = (i % 3) * 3
        game.tick([Action.HARD_DROP])
    obs = _observe(game, env)
    assert _draw_mask(obs).bit_count() == size
    agent = BoreAgent(width=32, residue_limit=size)
    move = agent.decide(obs)
    # Only one hidden piece is normally buffered. Bring the rest of the
    # bag into the engine queue and reverse the whole unseen suffix.
    while len(game.queue) < env.previews + size:
        game.queue.append(game.bag.next_piece())
    game.queue[env.previews:] = reversed(game.queue[env.previews:])
    assert agent.decide(_observe(game, env)) == move


@pytest.mark.parametrize("agent_type", AGENTS)
def test_single_preview_preserves_two_piece_finish(agent_type):
    env = CheeseEnv(level=2, previews=1)
    game = cheese_start(env, 35, 6, 9)
    result = run_episode_from(game, agent_type(), env, navigate=True)
    assert result.won and result.pieces == 2


def test_refill_forecast_averages_only_possible_holes():
    # Four cells on the left, over cheese whose hole is on the right.
    # Under those four cells the pocket needs two pieces instead of one.
    env = CheeseEnv(level=2, stack=1)
    game = cheese_start(env, 35, 9)
    game.tick()
    agent = BoreAgent(width=8)
    target = tuple((38, x) for x in range(4))

    def cost(settings):
        obs = replace(_observe(game, settings), active=PieceType.I)
        _, moves, costs = agent.analyze(obs)
        return next(c for (p, hold), c in zip(moves, costs) if not hold and p.cells == target)

    visible = cost(replace(env, messiness=50.0))
    assert cost(env) - visible == pytest.approx(4 / 9, abs=1e-5)
    assert cost(replace(env, level=1)) == pytest.approx(cost(replace(env, level=1, messiness=50.0)))


@pytest.mark.parametrize("agent_type", AGENTS)
@pytest.mark.parametrize("instant", [False, True])
def test_no_hold_no_half_turn_and_small_stack_refill(agent_type, instant):
    env = CheeseEnv(level=4, stack=2, previews=2, refill_on_clear=instant, hold_enabled=False, allow_180=False)
    result = run_episode(agent_type(width=32), env, 13, navigate=True)
    assert result.won and result.dug == 4
    assert all(Action.HOLD not in p and Action.ROT_180 not in p for p in result.inputs)
