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
FINISH_WEIGHTS = (0.72, 0.015, 0.09, 0.49, 0.008, 0.85, 0.03, 1.0, 0.15, 1.0, 0.92)
CRUISE_WEIGHTS = (0.992, -0.0071, 0.1845, 0.1339, 0.0617, 0.6302, 0.0437, 1.0, 0.1969, 1.0, 0.8574)
_Weights = C.c_float * len(FINISH_WEIGHTS)

_Features = C.c_float * 24


class _Sample(C.Structure):
    _fields_ = [
        ("board", C.c_uint16 * FIELD_H), ("cheese", C.c_int), ("raised", C.c_int),
        ("cursor", C.c_int), ("hold", C.c_int), ("cost", C.c_float), ("features", _Features),
    ]


class _Pruning(C.Structure):
    _fields_ = [
        ("depth", C.c_int), ("ranks", C.c_int * 2), ("captured", C.c_int),
        ("weights", _Features), ("samples", _Sample * 2),
    ]


def _draw_mask(obs: Obs) -> int:
    """Possible first unseen draws, assuming an aligned seven-bag."""
    full = (1 << 7) - 1
    visible = (obs.active, *obs.queue)
    # A filled hold accounts for one additional deal, not one per swap.
    used = (obs.pieces_placed + int(obs.hold is not None) + len(visible)) % 7
    if not obs.can_hold or not used or used > len(visible):
        return full
    mask = full
    for p in visible[-used:]:
        if not mask & (1 << p):  # edited queue, not a standard bag
            return full
        mask ^= 1 << p
    return mask


def _search_queue(obs: Obs, finish: bool):
    """Known deals for the beam and the possible draws *after* those deals."""
    draws = _draw_mask(obs)
    if finish and draws.bit_count() == 1:
        # The only remaining piece ends its bag. Do not draw it again
        # from the old mask when the conditional rollout starts.
        last = draws.bit_length() - 1
        queue = (C.c_int8 * (len(obs.queue) + 2))(obs.active, *obs.queue, last)
        return queue, (1 << 7) - 1
    return (C.c_int8 * (len(obs.queue) + 1))(obs.active, *obs.queue), draws


class BoreAgent(BaseAgent):
    """Rank legal moves by material needed to uncover the digs.

    During the finish, extend the beam through a guaranteed deal. Limits
    2–4 also search all possible orders of small bag remainders.
    """

    _strategy = 0  # Native Strategy::Bore

    def __init__(self, width: int = 384, weights: tuple[float, ...] | None = None, *,
                 residue_limit: int = 1):
        if residue_limit not in (1, 2, 3, 4):
            raise ValueError("Expected residue limit 1..4")
        self.residue_limit = residue_limit
        if not 1 <= width <= 65536 or (weights is not None and len(weights) != len(FINISH_WEIGHTS)):
            raise ValueError(f"Expected width 1..65536 and {len(FINISH_WEIGHTS)} weights")
        self.name = f"bore-{width}"
        self.width = width
        self._weights = _Weights(*(weights if weights is not None else FINISH_WEIGHTS))
        self._cruise = _Weights(*CRUISE_WEIGHTS) if weights is None else self._weights
        self._pruning = None
        self._search = C.CDLL(str(_LIBRARY)).bore_search_basalt
        byte_p = C.POINTER(C.c_int8)
        self._search.argtypes = [
            byte_p, C.POINTER(C.c_uint16), byte_p, *([C.c_int] * 7),
            byte_p, C.c_int, C.c_int, C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_int, C.c_int,
            C.POINTER(C.c_float), C.POINTER(_Pruning), C.c_int, C.c_int,
        ]
        self._search.restype = C.c_int

    def decide(self, obs: Obs) -> Decision:
        return self.analyze(obs)[0]

    def analyze(self, obs: Obs):
        """Return the beam decision plus root moves and their one-ply costs."""
        return self._analyze(obs, None)

    def _analyze(self, obs: Obs, statistics: list | None):
        if len(obs.rows) != FIELD_H or len(obs.queue) > PREVIEW_COUNT:
            raise ValueError("Expected a 40-row field and at most five previews")
        if any(not isinstance(p, PieceType) for p in (obs.active, *obs.queue)) or (
            obs.hold is not None and not isinstance(obs.hold, PieceType)
        ):
            raise ValueError("Invalid piece in search input")
        if any(not 0 <= row < 1 << 10 for row in obs.rows):
            raise ValueError("Expected ten-bit board rows")
        remaining = obs.goal - obs.cheese_dug
        # A zero refill target marks timed Survival, not a height cap.
        if not 0 <= obs.cheese_on_board <= min(obs.stack or FIELD_H, remaining, FIELD_H):
            raise ValueError("Inconsistent cheese counters")
        moves = candidate_moves(obs)
        if not moves:
            raise ValueError("No reachable placement")
        finish = remaining <= 2 * obs.stack
        queue, draws = _search_queue(obs, finish or self._strategy != 0)
        targets = (C.c_int8 * (len(moves) * 4))(
            *(v for p, hold in moves for v in (hold, p.rot, p.x, p.y))
        )
        costs = (C.c_float * len(moves))()
        # Shortlist count, best beam cost, mean rollout loss and loss range.
        stats = (C.c_float * (4 * len(moves)))() if statistics is not None else None
        # During sustained refills, avoid repeated jagged surfaces. Switch
        # back to short-race costs within two stacks of the finish. Derive
        # the phase from the observation so undo and agent reuse are safe.
        weights = self._weights if finish else self._cruise
        index = self._search(
            _RULES[obs.allow_180], (C.c_uint16 * FIELD_H)(*obs.rows), queue, len(queue),
            -1 if obs.hold is None else obs.hold, obs.hold_enabled, obs.cheese_on_board,
            remaining, obs.stack, obs.refill_on_clear, targets, len(moves), self.width, weights, costs,
            draws, obs.messiness == 100.0, stats, self._pruning,
            min(self.residue_limit, len(obs.queue)) if finish else 1, self._strategy,
        )
        if index == -2:
            raise MemoryError("Bore beam allocation failed")
        if statistics is not None:
            statistics.extend(zip(*[iter(stats)] * 4))
        # When every root placement tops out, still play a legal move.
        placement, hold = moves[max(0, index)]
        return Decision(placement, hold), moves, costs


class StrataAgent(BoreAgent):
    """Search stratified continuations of the public preview and garbage."""

    _strategy = 1

    def __init__(self, width: int = 384):
        super().__init__(width)
        self.name = f"strata-{width}"


class FlintAgent(BoreAgent):
    """Compare first moves with independent beams on matched futures."""

    _strategy = 2

    def __init__(self, width: int = 384):
        super().__init__(width)
        self.name = f"flint-{width}"


class ChiselAgent(BoreAgent):
    """Recheck shortlisted openings independently before forecasting."""

    _strategy = 3

    def __init__(self, width: int = 384):
        super().__init__(width)
        self.name = f"chisel-{width}"


class BasaltAgent(BoreAgent):
    """Compare two-lock prefixes on matched, partially revealed futures."""

    _strategy = 4

    def __init__(self, width: int = 768):
        super().__init__(width)
        self.name = f"basalt-{width}"
