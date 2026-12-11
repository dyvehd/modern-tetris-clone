"""Headless Tetris environment for AI development.

Design goals:
- ``TetrisEnv`` is a thin, gym-style wrapper around ``Game``: one ``step`` =
  one logic tick (1/60 s), fully deterministic under a seed.
- The board is exposed as plain integers (row bitmasks) so search/learning
  code (and a future Numba/Cython port) can operate without engine objects.
- ``reachable_placements`` enumerates where the active piece can be dropped,
  the standard interface for placement-selection AIs.

Example:
    env = TetrisEnv(seed=42)
    obs = env.reset()
    obs, info = env.step(Action.HARD_DROP)
"""

from __future__ import annotations

from dataclasses import dataclass

from .board import collides, ghost_y, rotation_target
from .constants import PREVIEW_COUNT, PieceType, SPAWN_X, SPAWN_Y
from .game import Action, Btn, Game, GameConfig

__all__ = ["Action", "Btn", "Game", "GameConfig", "TetrisEnv", "Observation", "reachable_placements"]


@dataclass
class Observation:
    """Full state snapshot for AI consumption."""

    rows: tuple[int, ...]  # FIELD_H row bitmasks (row 0 = top)
    piece: tuple[PieceType, int, int, int] | None  # (type, rot, x, y)
    next: tuple[PieceType, ...]
    hold: PieceType | None
    can_hold: bool
    combo: int
    b2b: int
    score: int
    lines: int
    level: int
    attack_sent: int
    pending_garbage: int
    pieces_placed: int
    tick: int
    over: bool
    won: bool

    def visible_rows(self) -> tuple[int, ...]:
        return self.rows[-20:]


class TetrisEnv:
    def __init__(self, config: GameConfig | None = None, seed: int | None = None) -> None:
        self.game = Game(config or GameConfig(), seed)

    # ------------------------------------------------------------- lifecycle

    def reset(self, seed: int | None = None) -> Observation:
        self.game = Game(self.game.cfg, self.game.seed if seed is None else seed)
        return self.observe()

    def step(self, action: Action, held: frozenset[Btn] = frozenset()) -> tuple[Observation, dict]:
        """Advance one logic tick with a single action."""
        self.game.tick([action], held)
        return self.observe(), self.info()

    def step_tick(self, actions: list[Action] | tuple[Action, ...] = (), held: frozenset[Btn] = frozenset()) -> tuple[Observation, dict]:
        """Advance one logic tick with several simultaneous actions."""
        self.game.tick(actions, held)
        return self.observe(), self.info()

    def add_garbage(self, rows: int) -> None:
        """Simulate an opponent sending garbage."""
        self.game.add_garbage(rows)

    # ----------------------------------------------------------------- views

    def observe(self) -> Observation:
        g = self.game
        return Observation(
            rows=tuple(g.rows),
            piece=(g.active.type, g.active.rot, g.active.x, g.active.y) if g.active else None,
            next=tuple(g.queue[:PREVIEW_COUNT]),
            hold=g.hold_type,
            can_hold=g.cfg.hold_enabled and g.can_hold and not g.over,
            combo=g.combo,
            b2b=g.b2b_chain,
            score=g.score,
            lines=g.lines,
            level=g.level,
            attack_sent=g.attack_sent,
            pending_garbage=sum(len(b.rows) for b in g.garbage_queue),
            pieces_placed=g.pieces_placed,
            tick=g.tick_count,
            over=g.over,
            won=g.won,
        )

    def info(self) -> dict:
        return {"events": list(self.game.events)}

    # ----------------------------------------------------------- AI helpers

    def reachable_placements(self) -> list[tuple[int, int, int]]:
        """Hard-drop landing spots via shifts and kicked rotations, without gravity."""
        p = self.game.active
        if p is None:
            return []
        return _landings(self.game.rows, p.type, (p.x, p.y, p.rot))

    def clone(self) -> TetrisEnv:
        env = TetrisEnv.__new__(TetrisEnv)
        env.game = self.game.clone()
        return env


def reachable_placements(rows: list[int], piece: PieceType) -> list[tuple[int, int, int]]:
    """Standalone placement search from the spawn position (module-level
    helper for batch simulation / feature engineering)."""
    return _landings(rows, piece, (SPAWN_X[piece], SPAWN_Y, 0))


def _landings(rows: list[int], piece: PieceType, start: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    x, y, rot = start
    if collides(rows, piece, rot, x, y):
        return []
    seen = {start}
    frontier = [start]
    landings = set()
    while frontier:
        x, y, rot = frontier.pop()
        landings.add((x, rot, ghost_y(rows, piece, rot, x, y)))
        for nx in (x - 1, x + 1):
            state = (nx, y, rot)
            if state not in seen and not collides(rows, piece, rot, nx, y):
                seen.add(state)
                frontier.append(state)
        for delta in (1, -1, 2):
            target = rotation_target(rows, piece, rot, x, y, delta)
            if target is not None:
                nr, nx, ny, _ = target
                state = (nx, ny, nr)
                if state not in seen:
                    seen.add(state)
                    frontier.append(state)
    return sorted(landings)
