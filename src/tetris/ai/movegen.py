"""Movement-graph placement enumeration (movegen) for the AI layer.

Given a playfield and a piece, enumerate every resting placement that is
actually reachable by legal inputs — shifts, SRS rotations (kicks
included, optionally 180), single gravity steps and sonic drops — starting
from the standard spawn state. Spin-ins are found because this is a BFS
over movement states, not a drop-column enumeration: a T-spin slot that no
fall can enter shows up here with its spin classification, and nothing
unreachable ever does.

In untimed play a gravity step represents waiting for one row of descent.
Rotations, kicks and corner checks use the same board primitives as Game.
Only a rotation directly into a rest
is spin-eligible: a hard drop that travels any distance is a fall.

Movement states are tiny and closed: at most 4 rotations x 13 x-values x
~26 rows, deduped by a visited set — there is no state explosion to
contain. A full enumeration costs on the order of a thousand collision
checks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..engine import board as B
from ..engine.constants import (
    PIECE_CELLS,
    SPAWN_X,
    SPAWN_Y,
    TSPIN_UPGRADE_KICKS,
    PieceType,
)
from ..engine.game import Action

# Arrival classes mirror the engine's last_action / last_kick_index state
# that feeds spin detection at lock time.
CLS_PLAIN = 0  # arrived by a shift or soft drop — never a spin
CLS_ROT = 1  # arrived by a rotation — spin-eligible
CLS_UPGRADE = 2  # fifth SRS quarter-turn kick, upgrades a mini

_CLS_BIT = {CLS_PLAIN: 1, CLS_ROT: 2, CLS_UPGRADE: 4}

_ROTATIONS = ((1, Action.ROT_CW), (-1, Action.ROT_CCW), (2, Action.ROT_180))


@dataclass(frozen=True)
class Placement:
    """One reachable resting placement, in ActivePiece coordinates."""

    piece: PieceType
    rot: int
    x: int
    y: int
    spin: str  # "none" | "mini" | "full" — the engine's verdict at lock
    cells: tuple[tuple[int, int], ...]  # absolute (row, col), sorted

    @property
    def key(self) -> tuple:
        """Identity after locking: cell set + spin (I/S/Z/O rotations that
        occupy identical cells are the same placement)."""
        return (self.cells, self.spin)


def spin_class(rows: list[int], piece: PieceType, rot: int, x: int, y: int, cls: int) -> str:
    """Spin verdict for a resting placement with the given arrival class."""
    if piece is not PieceType.T or cls == CLS_PLAIN:
        return "none"
    return B.tspin_corners(rows, rot, x, y, cls == CLS_UPGRADE)


def successors(
    rows: list[int], piece: PieceType, rot: int, x: int, y: int, allow_180: bool
) -> list[tuple[int, int, int, int, Action]]:
    """All movement edges from a state as (rot, x, y, arrival_cls, action).
    A gravity step can stop above a landing; a sonic drop cannot."""
    out = []
    for dx, action in ((-1, Action.LEFT), (1, Action.RIGHT)):
        nx = x + dx
        if not B.collides(rows, piece, rot, nx, y):
            out.append((rot, nx, y, CLS_PLAIN, action))
    ny = B.ghost_y(rows, piece, rot, x, y)
    if ny > y:
        out.append((rot, x, ny, CLS_PLAIN, Action.SOFT_DROP))
        if ny > y + 1:
            out.append((rot, x, y + 1, CLS_PLAIN, Action.GRAVITY_STEP))
    if piece is not PieceType.O:
        for delta, action in (_ROTATIONS if allow_180 else _ROTATIONS[:2]):
            target = B.rotation_target(rows, piece, rot, x, y, delta)
            if target is not None:
                new_rot, nx, ny, kick = target
                upgrade = kick == 4 and (rot, new_rot) in TSPIN_UPGRADE_KICKS
                out.append((new_rot, nx, ny, CLS_UPGRADE if upgrade else CLS_ROT, action))
    return out


def _movement_masks(
    rows: list[int], piece: PieceType, allow_180: bool
) -> dict[tuple[int, int, int], int]:
    """BFS from spawn over (rot, x, y) states; value = bitmask of the
    arrival classes. Expand each position once: successor classes depend
    only on the outgoing edge, never on how the parent was reached."""
    if B.collides(rows, piece, 0, SPAWN_X[piece], SPAWN_Y):
        return {}  # block out: the piece cannot spawn at all
    # In empty air every orientation and horizontal position is reachable
    # without kicks. Skip the identical layers above the tallest block.
    top = next((i for i, row in enumerate(rows) if row), len(rows))
    start = (0, SPAWN_X[piece], max(SPAWN_Y, top - 4))
    masks: dict[tuple[int, int, int], int] = {start: _CLS_BIT[CLS_PLAIN]}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        rot, x, y = state
        for n_rot, nx, ny, cls, _action in successors(rows, piece, rot, x, y, allow_180):
            key = (n_rot, nx, ny)
            previous = masks.get(key, 0)
            if not previous:
                queue.append(key)
            masks[key] = previous | _CLS_BIT[cls]
    return masks


def enumerate_placements(
    rows: list[int], piece: PieceType, *, allow_180: bool = True
) -> list[Placement]:
    """All reachable resting placements of ``piece`` on ``rows``.

    Sorted by (y, x, rot); duplicates that lock identical cells with the
    same spin (I/O/S/Z 180-symmetric rotations) are collapsed to one entry.
    The reported spin is the best class the position admits.
    """
    masks = _movement_masks(rows, piece, allow_180)
    out: list[Placement] = []
    seen: set[tuple] = set()
    for rot, x, y in sorted(masks):
        if not B.collides(rows, piece, rot, x, y + 1):
            continue  # not resting — just a waypoint state
        bits = masks[(rot, x, y)]
        cls = (
            CLS_UPGRADE
            if bits & _CLS_BIT[CLS_UPGRADE]
            else CLS_ROT
            if bits & _CLS_BIT[CLS_ROT]
            else CLS_PLAIN
        )
        spin = spin_class(rows, piece, rot, x, y, cls)
        cells = tuple(sorted((y + cy, x + cx) for cx, cy in PIECE_CELLS[piece][rot]))
        key = (cells, spin)
        if key in seen:
            continue
        seen.add(key)
        out.append(Placement(piece, rot, x, y, spin, cells))
    out.sort(key=lambda p: (p.y, p.x, p.rot))
    return out
