"""Playfield helpers operating on row bitmasks (see constants for layout).

The board is a plain ``list[int]`` of length FIELD_H. Everything here is a
module-level function on plain data so the AI layer (and a later
Numba/Cython port) can work without object overhead.
"""

from __future__ import annotations

from .constants import (
    EDITOR_GRAY,
    FIELD_H,
    FIELD_W,
    FULL_ROW,
    KICKS_180,
    KICKS_I,
    KICKS_JLSTZ,
    PIECE_CELLS,
    PIECE_ROWS,
    PieceType,
    T_BOX_CORNERS,
    T_FRONT_CORNERS,
)


def _positioned_masks(piece: PieceType, rot: int) -> dict[int, tuple[tuple[int, int], ...]]:
    """Legal box origins include negative x when the left columns are blank."""
    cells = PIECE_CELLS[piece][rot]
    left = min(x for x, _ in cells)
    right = max(x for x, _ in cells)
    return {
        x: tuple((dy, (mask >> left) << (x + left)) for dy, mask in PIECE_ROWS[piece][rot])
        for x in range(-left, FIELD_W - right)
    }


_MASKS = {p: tuple(_positioned_masks(p, r) for r in range(4)) for p in PieceType}


def collides(rows: list[int], piece: PieceType, rot: int, x: int, y: int) -> bool:
    """Would the piece at (x, y) overlap the stack or leave the field?"""
    masks = _MASKS[piece][rot].get(x)
    if masks is None or y + masks[0][0] < 0 or y + masks[-1][0] >= FIELD_H:
        return True
    for dy, mask in masks:
        if rows[y + dy] & mask:
            return True
    return False


def ghost_y(rows: list[int], piece: PieceType, rot: int, x: int, y: int) -> int:
    """Lowest valid y for the piece (hard-drop / ghost position)."""
    masks = _MASKS[piece][rot].get(x)
    if masks is None or y + 1 + masks[0][0] < 0:
        return y
    # Each mask can descend only as far as its first obstacle. Scan the
    # lowest first so the floor bounds every subsequent scan.
    limit = FIELD_H - 1 - masks[-1][0]
    for dy, mask in reversed(masks):
        i = y + dy
        end = limit + dy
        while i < end and not rows[i + 1] & mask:
            i += 1
        limit = i - dy
        if limit == y:
            break
    return limit


def merge_piece(rows: list[int], piece: PieceType, rot: int, x: int, y: int) -> None:
    for dy, mask in _MASKS[piece][rot][x]:
        rows[y + dy] |= mask


def rotation_target(
    rows: list[int], piece: PieceType, rot: int, x: int, y: int, delta: int
) -> tuple[int, int, int, int] | None:
    """First fitting SRS test as (rotation, x, y, kick index)."""
    if piece is PieceType.O:
        return None
    new_rot = (rot + delta) % 4
    table = KICKS_180 if delta == 2 else KICKS_I if piece is PieceType.I else KICKS_JLSTZ
    for i, (kx, ky) in enumerate(table[rot, new_rot]):
        nx, ny = x + kx, y - ky
        if not collides(rows, piece, new_rot, nx, ny):
            return new_rot, nx, ny, i
    return None


def tspin_corners(rows: list[int], rot: int, x: int, y: int, upgrade: bool) -> str:
    """Classify a T whose final movement was a rotation."""
    occupied = []
    for dx, dy in T_BOX_CORNERS:
        cx, cy = x + dx, y + dy
        occupied.append(not (0 <= cx < FIELD_W and 0 <= cy < FIELD_H) or (rows[cy] >> cx) & 1)
    if sum(occupied) < 3:
        return "none"
    a, b = T_FRONT_CORNERS[rot]
    return "full" if upgrade or (occupied[a] and occupied[b]) else "mini"


def full_rows(rows: list[int]) -> list[int]:
    return [i for i, row in enumerate(rows) if row == FULL_ROW]


def clear_rows(rows: list[int], indices: list[int]) -> None:
    """Remove the given row indices and shift everything above down."""
    if not indices:
        return
    drop = set(indices)
    kept = [row for i, row in enumerate(rows) if i not in drop]
    rows[:] = [0] * (FIELD_H - len(kept)) + kept


def garbage_row(hole: int) -> int:
    """A garbage row: all columns filled except ``hole``."""
    return FULL_ROW & ~(1 << hole)


def gray_component(
    styles: list[list[int]], ry: int, x: int, max_size: int = 5
) -> list[tuple[int, int]] | None:
    """The 4-connected cells of editor-gray style containing (ry, x).

    Returns None as soon as the component exceeds ``max_size`` cells (so a
    large gray region never gets auto-colored). Assumes (ry, x) itself is
    editor-gray.
    """
    seen = {(ry, x)}
    out: list[tuple[int, int]] = [(ry, x)]
    queue = [(ry, x)]
    while queue:
        cy, cx = queue.pop()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if (ny, nx) in seen or not (0 <= ny < FIELD_H and 0 <= nx < FIELD_W):
                continue
            if styles[ny][nx] == EDITOR_GRAY:
                seen.add((ny, nx))
                out.append((ny, nx))
                if len(out) > max_size:
                    return None
                queue.append((ny, nx))
    return out


def piece_from_cells(cells) -> PieceType | None:
    """The tetromino exactly matching a set of 4 connected cells, else None.

    Any connected 4-cell polyomino is one of the 7 tetrominoes, so the match
    is unique (chirality included: an L-shaped set is an L or a J, never
    both). Cells are (row, col) pairs; they are translated and compared
    against every rotation of every piece, so position/orientation don't
    matter — only the shape does.
    """
    cells = sorted(set(cells))
    if len(cells) != 4:
        return None
    # connected? (every cell must reach every other via 4-directional steps)
    reach = {cells[0]}
    queue = [cells[0]]
    while queue:
        cy, cx = queue.pop()
        for nb in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if nb in cells and nb not in reach:
                reach.add(nb)
                queue.append(nb)
    if len(reach) != 4:
        return None
    min_y = min(y for _, y in cells)
    min_x = min(x for x, _ in cells)
    norm = tuple(sorted((y - min_y, x - min_x) for x, y in cells))
    for piece, rots in PIECE_CELLS.items():
        for rot_cells in rots:
            rmin_y = min(y for _, y in rot_cells)
            rmin_x = min(x for x, _ in rot_cells)
            rnorm = tuple(sorted((y - rmin_y, x - rmin_x) for x, y in rot_cells))
            if rnorm == norm:
                return piece
    return None


def from_ascii(art: str) -> list[int]:
    """Build a 40-row field from bottom-anchored ASCII art.

    Only the last lines matter; art is aligned to the bottom of the field.
    '#' or 'X' = filled, '.' or ' ' = empty. Lines beyond 40 are ignored.
    """
    lines = art.strip("\n").splitlines()
    rows = [0] * FIELD_H
    base = FIELD_H - len(lines)
    for i, line in enumerate(lines):
        ry = base + i
        if ry < 0:
            continue
        for x, ch in enumerate(line[:FIELD_W]):
            if ch in "#Xx":
                rows[ry] |= 1 << x
    return rows


def to_ascii(rows: list[int], visible_only: bool = False) -> str:
    start = FIELD_H - 20 if visible_only else 0
    out = []
    for row in rows[start:]:
        out.append("".join("#" if row >> x & 1 else "." for x in range(FIELD_W)))
    return "\n".join(out)
