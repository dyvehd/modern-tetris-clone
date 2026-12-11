"""Bore: a preview-limited cheese beam with hole deadlines, not a learned policy."""

from __future__ import annotations

import ctypes as C
from pathlib import Path

from ..engine.constants import (
    FIELD_H, KICKS_180, KICKS_I, KICKS_JLSTZ, PIECE_CELLS, PREVIEW_COUNT,
    SPAWN_X, SPAWN_Y, PieceType,
)
from .agents import BaseAgent
from .cheese import Decision, Obs, candidate_moves

_LIBRARY = Path(__file__).resolve().parents[3] / "bots/build/libbore.so"


def _rules(allow_180: bool):
    """Pack the engine's geometry once. C++ uses screen-space kick offsets."""
    data = [SPAWN_Y]
    for piece in PieceType:
        turns = () if piece == PieceType.O else ((1, -1, 2) if allow_180 else (1, -1))
        data.extend((SPAWN_X[piece], len(turns)))
        quarter = KICKS_I if piece == PieceType.I else KICKS_JLSTZ
        for rot, cells in enumerate(PIECE_CELLS[piece]):
            for x, y in cells:
                data.extend((x, y))
            for delta in turns:
                table = KICKS_180 if delta == 2 else quarter
                for dx, dy in table[rot, (rot + delta) % 4]:
                    data.extend((dx, -dy))
    return (C.c_int8 * len(data))(*data)


_RULES = (_rules(False), _rules(True))
# Remaining cheese, filler debt, buried cells, height, side transitions,
# Deep wells, fragmentation, top-out risk, history, pocket packing, reserve.
DEFAULT_WEIGHTS = (0.72, 0.015, 0.09, 0.49, 0.008, 0.85, 0.03, 1.0, 0.15, 1.0, 0.92)


class BoreAgent(BaseAgent):
    """Rank legal engine moves by estimated material needed to uncover the digs."""

    def __init__(self, width: int = 192, weights: tuple[float, ...] = DEFAULT_WEIGHTS):
        if not 1 <= width <= 65536 or len(weights) != len(DEFAULT_WEIGHTS):
            raise ValueError(f"Expected width 1..65536 and {len(DEFAULT_WEIGHTS)} weights")
        self.name = f"bore-{width}"
        self.width = width
        self._weights = (C.c_float * len(weights))(*weights)
        self._search = C.CDLL(str(_LIBRARY)).bore_decide
        byte_p = C.POINTER(C.c_int8)
        self._search.argtypes = [
            byte_p, C.POINTER(C.c_uint16), byte_p, *([C.c_int] * 7),
            byte_p, C.c_int, C.c_int, C.POINTER(C.c_float), C.POINTER(C.c_float),
        ]
        self._search.restype = C.c_int

    def decide(self, obs: Obs) -> Decision:
        return self.analyze(obs)[0]

    def analyze(self, obs: Obs):
        """Return the beam decision plus root moves and their one-ply costs."""
        if len(obs.rows) != FIELD_H or len(obs.queue) > PREVIEW_COUNT:
            raise ValueError("Expected a 40-row field and at most five previews")
        if any(not isinstance(p, PieceType) for p in (obs.active, *obs.queue)) or (
            obs.hold is not None and not isinstance(obs.hold, PieceType)
        ):
            raise ValueError("Invalid piece in search input")
        if any(not 0 <= row < 1 << 10 for row in obs.rows):
            raise ValueError("Expected ten-bit board rows")
        remaining = obs.goal - obs.cheese_dug
        if not 0 <= obs.cheese_on_board <= min(obs.stack, remaining, FIELD_H):
            raise ValueError("Inconsistent cheese counters")
        moves = candidate_moves(obs)
        if not moves:
            raise ValueError("No reachable placement")
        queue = (C.c_int8 * (len(obs.queue) + 1))(obs.active, *obs.queue)
        targets = (C.c_int8 * (len(moves) * 4))(
            *(v for p, hold in moves for v in (hold, p.rot, p.x, p.y))
        )
        costs = (C.c_float * len(moves))()
        index = self._search(
            _RULES[obs.allow_180], (C.c_uint16 * FIELD_H)(*obs.rows), queue, len(queue),
            -1 if obs.hold is None else obs.hold, obs.hold_enabled, obs.cheese_on_board,
            remaining, obs.stack, obs.refill_on_clear, targets, len(moves), self.width, self._weights, costs,
        )
        if index == -2:
            raise MemoryError("Bore beam allocation failed")
        # When every root placement tops out, still play a legal move.
        placement, hold = moves[max(0, index)]
        return Decision(placement, hold), moves, costs
