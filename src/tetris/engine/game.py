"""The Tetris game state machine.

This is the heart of the engine: a deterministic, fixed-timestep (60 Hz)
simulation of Guideline/Jstris rules with zero rendering dependencies.

One logic tick:
    1. spawn delay (ARE / line-clear delay) countdown, if configured > 0
    2. spawn (garbage rise -> optional IHS/IRS -> block-out check)
    3. input actions, in order: rotations, shifts, hard drop, hold
    4. gravity (with soft-drop factor), lock delay, lock, line clears

Key rule sources:
    - SRS:            https://harddrop.com/wiki/SRS
    - T-spin:         https://harddrop.com/wiki/T-Spin (3-corner + front-corner
                      mini rule + TST-kick upgrade, walls count as filled)
    - Lock delay:     Guideline move-reset budget or Jstris L1/L2/L3 timers
    - Scoring/attack: https://harddrop.com/wiki/Jstris (see scoring.py)
"""

from __future__ import annotations

import math
import random
from copy import copy, deepcopy
from dataclasses import dataclass, field
from enum import IntEnum

from . import board as B
from .constants import (
    EDITOR_GRAY,
    FIELD_H,
    FIELD_W,
    PIECE_CELLS,
    PieceType,
    SPAWN_X,
    SPAWN_Y,
    TICKS_PER_SEC,
    TSPIN_UPGRADE_KICKS,
    VISIBLE_TOP,
    ms_to_ticks,
)
from .rng import SevenBag
from .scoring import evaluate_clear


class Action(IntEnum):
    """Discrete inputs the engine understands (one logic tick each)."""

    NOOP = 0
    LEFT = 1
    RIGHT = 2
    ROT_CW = 3
    ROT_CCW = 4
    ROT_180 = 5
    SOFT_DROP = 6  # one tick of soft-drop gravity
    HARD_DROP = 7
    HOLD = 8
    GRAVITY_STEP = 9  # advance one row of gravity in untimed practice


class Btn(IntEnum):
    """Virtual buttons; the ``held`` set passed to tick() is used for soft
    drop and (if the TGM-style flags are on) initial rotation/hold."""

    LEFT = 0
    RIGHT = 1
    SOFT = 2
    ROT_CW = 3
    ROT_CCW = 4
    ROT_180 = 5
    HARD = 6
    HOLD = 7


def cheese_refill_target(stack: int, cleared: bool, instant: bool) -> int:
    """Minimum stack after a lock, before capping by the remaining goal."""
    return min(stack, 3) if cleared and not instant else stack


@dataclass
class GameConfig:
    lock_delay_ms: int = 500
    max_move_resets: int = 15  # -1 = infinite (Guideline "Infinity")
    are_ms: int = 0  # entry delay
    line_clear_delay_ms: int = 0  # Jstris/TETR.IO default: instant clears
    gravity_g: float = 1.0  # 1G = 60 rows/s = 1 row per tick
    gravity_curve: bool = False  # Guideline marathon curve (ignores gravity_g)
    soft_drop_factor: float = 5.0  # math.inf allowed (instant soft drop)
    hold_enabled: bool = True
    # TGM-style held-at-spawn inputs. Jstris/TETR.IO/Nullpomino/Techmino do
    # not have these (IRS/IHS exist only in the TGM series). Initial DAS, by
    # contrast, is universal — it lives in the input controller, not here.
    irs_enabled: bool = False  # initial rotation: rotate key held at spawn
    ihs_enabled: bool = False  # initial hold: hold key held at spawn
    garbage_delay_ms: int = 500
    garbage_cap_per_rise: int = 8
    garbage_cancel: bool = True
    goal_lines: int | None = None  # sprint/marathon goal; None = endless
    score_level_multiplier: bool = False  # Guideline marathon scoring style
    # Cheese (dig) race: the field starts with — and is topped back up to —
    # this many garbage rows. With a goal, only the rows still needed
    # can enter the field. See cheese_refill_on_clear for refill timing.
    cheese_rows: int = 0
    # Cheese messiness (TETR.IO's term, %): the chance per row that the hole
    # moves to a different column. 0% pins every hole to a single column
    # (clean, four-tris-style shafts); 100% — Jstris default cheese — never
    # lets two adjacent rows share a hole, so nothing lines up for an I.
    cheese_messiness: float = 100.0
    # Jstris keeps at least three rows during combos and refills fully on
    # a miss. TETR.IO-style (True) refills fully even on clears.
    cheese_refill_on_clear: bool = False
    jstris_lock: bool = False  # L2/L3 time limits instead of a move budget
    survival: bool = False
    cheese_interval: float = 1.0  # seconds between Survival rises


@dataclass
class ActivePiece:
    type: PieceType
    rot: int
    x: int
    y: int


@dataclass
class GarbageBatch:
    rows: list[int]  # hole column per garbage row
    due_tick: int


@dataclass
class Game:
    cfg: GameConfig
    seed: int | None = None

    # field / pieces -----------------------------------------------------
    rows: list[int] = field(default_factory=lambda: [0] * FIELD_H, init=False)
    # Piece colors and row provenance: -1 empty, -2 cheese, -4 incoming
    # garbage. Only clearing cheese advances a dig race.
    styles: list[list[int]] = field(init=False)
    bag: SevenBag = field(init=False)
    queue: list[PieceType] = field(default_factory=list, init=False)
    # position within the current 7-bag of already-dealt pieces (0-6); pure
    # phase bookkeeping for the queue preview's bag separators and the zen
    # queue editor's offset. queue[0] is the (bag_pos+1)-th piece of its bag.
    bag_pos: int = field(default=0, init=False)
    active: ActivePiece | None = field(default=None, init=False)
    hold_type: PieceType | None = field(default=None, init=False)
    can_hold: bool = field(default=True, init=False)

    # per-piece state ------------------------------------------------------
    lowest_y: int = field(default=0, init=False)
    move_resets: int = field(default=0, init=False)
    lock_timer: int = field(default=0, init=False)  # ticks grounded
    grounded: bool = field(default=False, init=False)
    piece_ticks: int = field(default=0, init=False)
    grounded_ticks: int = field(default=0, init=False)
    gravity_accum: float = field(default=0.0, init=False)
    # last successful movement, for T-spin eligibility:
    #   None, "rotate" (with kick bookkeeping), "shift", "fall"
    last_action: str | None = field(default=None, init=False)
    last_rot_from: int = field(default=0, init=False)
    last_rot_to: int = field(default=0, init=False)
    last_kick_index: int = field(default=0, init=False)

    # spawn/ARE ------------------------------------------------------------
    spawn_delay: int = field(default=0, init=False)

    # garbage ---------------------------------------------------------------
    garbage_queue: list[GarbageBatch] = field(default_factory=list, init=False)
    _garbage_rng: random.Random = field(init=False, repr=False)
    _last_hole: int = field(default=-1, init=False)

    # cheese (dig) mode -------------------------------------------------------
    cheese_on_board: int = field(default=0, init=False)
    # garbage rows actually dug (cleared rows that contained cheese); the
    # cheese goal counts these, not total line clears — clearing your own
    # stacked lines never advances the race (Techmino's dig counter)
    cheese_dug: int = field(default=0, init=False)
    _cheese_hole: int = field(default=-1, init=False)
    _cheese_last_clear: bool = field(default=False, init=False)

    # stats -----------------------------------------------------------------
    tick_count: int = field(default=0, init=False)
    score: int = field(default=0, init=False)
    lines: int = field(default=0, init=False)
    level: int = field(default=1, init=False)
    combo: int = field(default=0, init=False)
    b2b_chain: int = field(default=0, init=False)
    b2b_best: int = field(default=0, init=False)
    combo_best: int = field(default=0, init=False)
    pieces_placed: int = field(default=0, init=False)
    attack_sent: int = field(default=0, init=False)
    garbage_received: int = field(default=0, init=False)
    tspins: int = field(default=0, init=False)
    quads: int = field(default=0, init=False)
    perfect_clears: int = field(default=0, init=False)

    over: bool = field(default=False, init=False)
    won: bool = field(default=False, init=False)
    events: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.bag = SevenBag(self.seed)
        # Hole draws must never change later bags (or vice versa).
        self._garbage_rng = random.Random(None if self.seed is None else f"garbage:{self.seed}")
        self.styles = [[-1] * FIELD_W for _ in range(FIELD_H)]
        self._refill_queue()
        self._cheese_refill()  # cheese modes start on a full cheese stack
        self.lock_delay_ticks = max(0, ms_to_ticks(self.cfg.lock_delay_ms))
        self.are_ticks = max(0, ms_to_ticks(self.cfg.are_ms))
        self.clear_delay_ticks = max(0, ms_to_ticks(self.cfg.line_clear_delay_ms))
        self.garbage_delay_ticks = max(0, ms_to_ticks(self.cfg.garbage_delay_ms))
        if self.cfg.survival:
            if not math.isfinite(self.cfg.cheese_interval) or self.cfg.cheese_interval < 0.1:
                raise ValueError("Cheese interval must be at least 0.1 seconds")
            self.rise_interval = round(self.cfg.cheese_interval * TICKS_PER_SEC)
            # Capture the same opening even if the first input is hold/drop.
            self._spawn(frozenset())

    # ------------------------------------------------------------------ util

    def _refill_queue(self) -> None:
        while len(self.queue) < 7:
            self.queue.append(self.bag.next_piece())

    @property
    def seconds(self) -> float:
        return self.tick_count / TICKS_PER_SEC

    def clone(self) -> Game:
        clone = copy(self)
        clone.cfg = copy(self.cfg)
        clone.rows = self.rows.copy()
        clone.styles = [row.copy() for row in self.styles]
        clone.active = copy(self.active)
        clone.queue = self.queue.copy()
        clone.bag = deepcopy(self.bag)
        clone._garbage_rng = copy(self._garbage_rng)
        clone.garbage_queue = [GarbageBatch(b.rows.copy(), b.due_tick) for b in self.garbage_queue]
        clone.events = [event.copy() for event in self.events]
        return clone

    # ------------------------------------------------------------------ tick

    def tick(self, actions: list[Action] | tuple[Action, ...] = (), held: frozenset[Btn] = frozenset()) -> None:
        """Advance the simulation by one logic tick (1/60 s)."""
        if self.over:
            return
        self.events = []
        self.tick_count += 1
        # The clock runs through entry/clear delay. Process the boundary
        # before inputs, so even a hard drop on the boundary can't defer a rise.
        if self.cfg.survival and self.tick_count % self.rise_interval == 0:
            self._survival_rise()
            if self.over:
                return

        if self.active is None:
            if self.spawn_delay > 0:
                self.spawn_delay -= 1
                if self.spawn_delay == 0:
                    self._spawn(held)
                return  # inputs are ignored during ARE/line delay
            self._spawn(held)
            if self.over:
                return

        soft = Btn.SOFT in held or Action.SOFT_DROP in actions
        for action in actions:
            if self.active is None:  # hard drop may have ended the game
                break
            self._apply_action(action, held)
            if action is Action.HARD_DROP:
                return  # no more inputs or gravity on the newly dealt piece

        if self.active is not None:
            self._apply_gravity(soft, held)

    def _apply_action(self, action: Action, held: frozenset[Btn]) -> None:
        piece = self.active
        assert piece is not None
        if action is Action.ROT_CW:
            self._try_rotate(piece, 1)
        elif action is Action.ROT_CCW:
            self._try_rotate(piece, -1)
        elif action is Action.ROT_180:
            self._try_rotate(piece, 2)
        elif action is Action.LEFT:
            self._try_shift(piece, -1)
        elif action is Action.RIGHT:
            self._try_shift(piece, 1)
        elif action is Action.HARD_DROP:
            self._hard_drop(piece, held)
        elif action is Action.HOLD:
            self._do_hold(held)
        elif action is Action.GRAVITY_STEP and self.cfg.gravity_g == 0:
            self.gravity_accum = 1.0
        # Action.SOFT_DROP / NOOP: soft drop is handled via gravity below.

    # ------------------------------------------------------------- movement

    def _on_successful_move(self) -> None:
        """Move-reset: a successful shift/rotation while grounded restarts the
        lock timer, up to max_move_resets times per piece."""
        if self.grounded and (
            self.cfg.jstris_lock or self.cfg.max_move_resets < 0 or self.move_resets < self.cfg.max_move_resets
        ):
            self.lock_timer = 0
            self.move_resets += 1
        piece = self.active
        if piece is not None:
            self.grounded = B.collides(self.rows, piece.type, piece.rot, piece.x, piece.y + 1)
            if piece.y > self.lowest_y:
                self.lowest_y = piece.y
                self.move_resets = self.lock_timer = 0

    def _try_shift(self, piece: ActivePiece, dx: int) -> bool:
        if B.collides(self.rows, piece.type, piece.rot, piece.x + dx, piece.y):
            return False
        piece.x += dx
        self.last_action = "shift"
        self._on_successful_move()
        return True

    def _try_rotate(self, piece: ActivePiece, delta: int) -> bool:
        """Attempt an SRS rotation. Returns True if the piece moved."""
        target = B.rotation_target(self.rows, piece.type, piece.rot, piece.x, piece.y, delta)
        if target is None:
            return False
        self.last_rot_from = piece.rot
        piece.rot, piece.x, piece.y, self.last_kick_index = target
        self.last_rot_to = piece.rot
        self.last_action = "rotate"
        self.grounded_ticks = 0
        self._on_successful_move()
        return True

    def _hard_drop(self, piece: ActivePiece, held: frozenset[Btn]) -> None:
        gy = B.ghost_y(self.rows, piece.type, piece.rot, piece.x, piece.y)
        dist = gy - piece.y
        piece.y = gy
        self.score += 2 * dist
        if dist:
            self.last_action = "fall"
        self._lock(held)

    # -------------------------------------------------------------- gravity

    def _apply_gravity(self, soft: bool, held: frozenset[Btn]) -> None:
        piece = self.active
        assert piece is not None
        start = piece.y
        self.piece_ticks += 1
        if self.cfg.jstris_lock and self.piece_ticks >= 20 * TICKS_PER_SEC:
            piece.y = B.ghost_y(self.rows, piece.type, piece.rot, piece.x, start)
            if piece.y != start:
                self.last_action = "fall"
            self._lock(held)
            return

        if soft and math.isinf(self.cfg.soft_drop_factor):
            piece.y = B.ghost_y(self.rows, piece.type, piece.rot, piece.x, start)
            self.gravity_accum = 0.0
            self.grounded = True
        else:
            self.gravity_accum += self._current_gravity_g() * (self.cfg.soft_drop_factor if soft else 1.0)
            while self.gravity_accum >= 1:
                if B.collides(self.rows, piece.type, piece.rot, piece.x, piece.y + 1):
                    self.gravity_accum = 0.0
                    break
                piece.y += 1
                self.gravity_accum -= 1
            self.grounded = B.collides(self.rows, piece.type, piece.rot, piece.x, piece.y + 1)

        if piece.y > start:
            self.last_action = "fall"
            if soft:
                self.score += piece.y - start
        if piece.y > self.lowest_y:
            self.lowest_y = piece.y
            self.move_resets = self.lock_timer = 0

        # Going airborne pauses the timer. Returning to the same height
        # must not grant another reset after the move budget is exhausted.
        if self.grounded:
            self.lock_timer += 1
            self.grounded_ticks += 1
            if self.lock_timer >= self.lock_delay_ticks or (
                self.cfg.jstris_lock and self.grounded_ticks >= 5 * TICKS_PER_SEC
            ):
                self._lock(held)

    def _current_gravity_g(self) -> float:
        if not self.cfg.gravity_curve:
            return self.cfg.gravity_g
        # Tetris Worlds / Guideline marathon curve: seconds per row.
        lvl = min(self.level, 20)
        sec_per_row = max((0.8 - 0.007 * (lvl - 1)) ** (lvl - 1), 1 / (60 * 20))
        return 1.0 / (sec_per_row * TICKS_PER_SEC)

    # ----------------------------------------------------------------- lock

    def _detect_tspin(self, piece: ActivePiece) -> str:
        """Classify a resting T using the three-corner and fifth-kick rules."""
        if piece.type is not PieceType.T or self.last_action != "rotate":
            return "none"
        upgrade = self.last_kick_index == 4 and (self.last_rot_from, self.last_rot_to) in TSPIN_UPGRADE_KICKS
        return B.tspin_corners(self.rows, piece.rot, piece.x, piece.y, upgrade)

    def _lock(self, held: frozenset[Btn] = frozenset()) -> None:
        piece = self.active
        assert piece is not None
        tspin = self._detect_tspin(piece)
        B.merge_piece(self.rows, piece.type, piece.rot, piece.x, piece.y)
        for cx, cy in PIECE_CELLS[piece.type][piece.rot]:
            px = piece.x + cx
            if 0 <= px < FIELD_W:
                self.styles[piece.y + cy][px] = piece.type.value
        self.pieces_placed += 1
        if tspin != "none":
            self.tspins += 1
        # the trainer mode consumes the placement's absolute cells (move
        # annotation, live feedback); emitted before any line clear
        self.events.append({
            "kind": "lock",
            "piece": piece.type,
            "cells": tuple(sorted(
                (piece.y + cy, piece.x + cx)
                for cx, cy in PIECE_CELLS[piece.type][piece.rot]
            )),
            "tspin": tspin,
        })

        # Lock out: the piece came to rest entirely above the visible field.
        cells = PIECE_CELLS[piece.type][piece.rot]
        lockout = all(piece.y + cy < VISIBLE_TOP for cx, cy in cells)

        cleared = B.full_rows(self.rows)
        n = len(cleared)
        if self.cfg.cheese_rows or self.cfg.survival:
            # a cleared row that contained garbage counts as dug cheese
            dug = sum(-2 in self.styles[i] for i in cleared)
            self.cheese_on_board -= dug
            self.cheese_dug += dug
            # Clearing only player-built rows also continues the combo.
            self._cheese_last_clear = n > 0
        if n:
            B.clear_rows(self.rows, cleared)
            # shift the style grid the same way
            drop = set(cleared)
            kept = [s for i, s in enumerate(self.styles) if i not in drop]
            self.styles[:] = [[-1] * FIELD_W for _ in cleared] + kept
            self.lines += n
            if n == 4:
                self.quads += 1
            self.combo += 1
            self.combo_best = max(self.combo_best, self.combo)
        else:
            self.combo = 0
        # A lock that clears no lines never affects the B2B chain
        # (including T-spins with 0 lines, per Guideline).

        pc = n > 0 and all(row == 0 for row in self.rows)
        if pc:
            self.perfect_clears += 1

        if n or tspin != "none":
            outcome = evaluate_clear(
                n,
                tspin,
                self.combo,
                self.b2b_chain,
                pc,
                level_multiplier=self.level if self.cfg.score_level_multiplier else 1,
            )
            if outcome.difficult:
                self.b2b_chain += 1
                self.b2b_best = max(self.b2b_best, self.b2b_chain)
            elif n > 0:
                self.b2b_chain = 0
            self.score += outcome.score
            self._send_attack(outcome.attack)
            if n:
                self.events.append(
                    {
                        "kind": "clear",
                        "lines": n,
                        "label": outcome.label,
                        "b2b": outcome.b2b_extended,
                        "pc": pc,
                        "attack": outcome.attack,
                        "combo": self.combo if self.combo >= 2 else 0,
                    }
                )
            else:
                self.events.append({"kind": "tspin", "label": outcome.label})

        self.level = 1 + self.lines // 10
        self.active = None
        if lockout:
            self._game_over(won=False)
            return
        progress = self.cheese_dug if self.cfg.cheese_rows else self.lines
        if self.cfg.goal_lines is not None and progress >= self.cfg.goal_lines:
            self._game_over(won=True)
            return
        if n and self.clear_delay_ticks > 0:
            self.spawn_delay = max(self.clear_delay_ticks, self.are_ticks)
        elif self.are_ticks > 0:
            self.spawn_delay = self.are_ticks
        else:
            self._spawn(held)  # ARE 0: next piece enters immediately

    # ---------------------------------------------------------------- spawn

    def _send_attack(self, attack: int) -> None:
        """Outgoing attack cancels pending incoming garbage first (Jstris)."""
        if attack <= 0:
            return
        remaining = attack
        if self.cfg.garbage_cancel:
            while remaining > 0 and self.garbage_queue:
                batch = self.garbage_queue[0]
                if len(batch.rows) <= remaining:
                    remaining -= len(batch.rows)
                    self.garbage_queue.pop(0)
                else:
                    batch.rows = batch.rows[remaining:]
                    remaining = 0
        self.attack_sent += remaining

    def add_garbage(self, count: int) -> None:
        """Queue incoming garbage rows (from an opponent / trainer)."""
        if count <= 0 or self.over:
            return
        holes: list[int] = []
        for _ in range(count):
            if self._last_hole < 0 or self._garbage_rng.random() < 0.5:
                self._last_hole = self._garbage_rng.randrange(FIELD_W)
            holes.append(self._last_hole)
        self.garbage_queue.append(
            GarbageBatch(rows=holes, due_tick=self.tick_count + self.garbage_delay_ticks)
        )
        self.garbage_received += count

    def _apply_due_garbage(self) -> None:
        """Insert due garbage at the bottom, pushing the stack up."""
        if self.combo or not self.garbage_queue:
            return  # full blocking: cancel on clears, rise on a combo break
        holes = []
        cap = self.cfg.garbage_cap_per_rise
        while self.garbage_queue and len(holes) < cap:
            batch = self.garbage_queue[0]
            if batch.due_tick > self.tick_count:
                break
            take = min(len(batch.rows), cap - len(holes))
            holes.extend(batch.rows[:take])
            del batch.rows[:take]
            if not batch.rows:
                self.garbage_queue.pop(0)
        if holes:
            self._rise(holes, -4)

    def _rise(self, holes: list[int], style: int) -> None:
        n = len(holes)
        overflow = n > FIELD_H or any(self.rows[:n])
        del self.rows[:n]
        del self.styles[:n]
        for hole in holes[-FIELD_H:] if n > FIELD_H else holes:
            self.rows.append(B.garbage_row(hole))
            self.styles.append([style] * FIELD_W)
        self.events.append({"kind": "garbage", "rows": n})
        if overflow:
            self._game_over(won=False)

    # --------------------------------------------------------------- cheese

    def _next_cheese_hole(self) -> int:
        """Hole column for the next cheese row: with probability
        ``cheese_messiness`` the hole moves to a different column than the
        row above, otherwise it stays (TETR.IO's messiness model). At 100%
        adjacent holes never align (Jstris); at 0% the hole never moves."""
        prev = self._cheese_hole
        messiness = min(max(self.cfg.cheese_messiness, 0.0), 100.0) / 100.0
        if prev >= 0 and self._garbage_rng.random() >= messiness:
            return prev
        hole = prev
        while hole == prev:
            hole = self._garbage_rng.randrange(FIELD_W)
        self._cheese_hole = hole
        return hole

    def _survival_rise(self) -> None:
        self.cheese_on_board += 1
        self._rise([self._next_cheese_hole()], -2)
        if self.over:
            return
        if self.rows[VISIBLE_TOP - 1]:
            self._game_over(won=False)
            return
        p = self.active
        if p is not None and B.collides(self.rows, p.type, p.rot, p.x, p.y):
            # Carry a grounded piece without granting a fresh lock delay.
            p.y -= 1
            self.lowest_y -= 1

    def _cheese_target(self) -> int:
        target = cheese_refill_target(
            self.cfg.cheese_rows, self._cheese_last_clear, self.cfg.cheese_refill_on_clear
        )
        if self.cfg.goal_lines is None:
            return target
        return min(target, max(0, self.cfg.goal_lines - self.cheese_dug))

    def _cheese_refill(self) -> None:
        """Cheese (dig) mode: rise new garbage rows so the stack holds the
        target number of cheese rows. Called once per spawned piece (and at
        game start), so the stack only shrinks on a tick you actually clear."""
        if self.cfg.survival or not self.cfg.cheese_rows or self.over:
            return
        count = self._cheese_target() - self.cheese_on_board
        if count <= 0:
            return
        self.cheese_on_board += count
        self._rise([self._next_cheese_hole() for _ in range(count)], -2)

    def _spawn(
        self,
        held: frozenset[Btn],
        forced_type: PieceType | None = None,
        apply_garbage: bool = True,
        reset_hold: bool = True,
    ) -> None:
        """Spawn the next piece (or a hold swap). Applies garbage first,
        then the optional TGM-style IHS/IRS, then the block-out check."""
        if apply_garbage and not self.over:
            self._apply_due_garbage()
            if self.cfg.cheese_rows:
                self._cheese_refill()
            if self.over:
                return

        piece_type = forced_type if forced_type is not None else self._take_from_queue()

        # IHS (TGM-style, off by default): hold button held at spawn swaps
        # the incoming piece.
        ihs = (
            self.cfg.ihs_enabled
            and self.cfg.hold_enabled
            and forced_type is None  # a hold swap cannot chain into itself
            and reset_hold
            and Btn.HOLD in held
        )
        if ihs:
            previous = self.hold_type
            self.hold_type = piece_type
            piece_type = previous if previous is not None else self._take_from_queue()
            self.can_hold = False
            self.events.append({"kind": "hold"})

        piece = ActivePiece(piece_type, 0, SPAWN_X[piece_type], SPAWN_Y)
        self.grounded = False
        self.piece_ticks = self.grounded_ticks = 0
        self.last_action = None

        # IRS (TGM-style, off by default): rotation button(s) held at spawn
        # rotate the piece as it enters.
        if self.cfg.irs_enabled:
            irs_delta = 0
            if Btn.ROT_180 in held:
                irs_delta = 2
            elif Btn.ROT_CW in held:
                irs_delta = 1
            elif Btn.ROT_CCW in held:
                irs_delta = -1
            if irs_delta:
                self._try_rotate(piece, irs_delta)

        if B.collides(self.rows, piece.type, piece.rot, piece.x, piece.y):
            # Block out: no room at the spawn location.
            self.active = piece
            self._game_over(won=False)
            return

        self.active = piece
        self.lowest_y = piece.y
        self.move_resets = 0
        self.lock_timer = 0
        self.grounded = False
        self.gravity_accum = 0.0
        self.can_hold = self.cfg.hold_enabled and reset_hold and not ihs

    def _take_from_queue(self) -> PieceType:
        self._refill_queue()
        self.bag_pos = (self.bag_pos + 1) % 7
        return self.queue.pop(0)

    def _do_hold(self, held: frozenset[Btn]) -> None:
        if not self.cfg.hold_enabled or not self.can_hold or self.active is None:
            return
        current = self.active.type
        previous = self.hold_type
        self.hold_type = current
        self.can_hold = False
        self.active = None
        self.events.append({"kind": "hold"})
        # Jstris: hold swaps spawn instantly (no ARE), no garbage rise.
        self._spawn(held, forced_type=previous, apply_garbage=False, reset_hold=False)

    # ----------------------------------------------------------------- end

    def _game_over(self, won: bool) -> None:
        if self.over:
            return
        self.over = True
        self.won = won
        self.active = None
        self.events.append({"kind": "topout" if not won else "finish"})

    # ------------------------------------------------------- test/AI helpers

    def spawn_forced(self, piece_type: PieceType) -> None:
        """Spawn a specific piece next (testing / puzzle setup)."""
        self.spawn_delay = 0
        self.active = None
        self._spawn(frozenset(), forced_type=piece_type)

    def set_queue(self, pieces: list[PieceType], bag_offset: int = 0) -> None:
        """Replace the upcoming queue (zen sandbox queue editor, four-tris
        BagSet-style). The entered sequence is dealt first; fresh shuffled
        7-bags follow once it runs out. ``bag_offset`` (0-6) is how many
        pieces of the current bag were already dealt before the sequence —
        it positions where the bag boundaries (preview separators) fall.
        An empty sequence clears the queue, i.e. back to pure random bags."""
        self.bag.discard_remainder()
        self.queue[:] = pieces
        self.bag_pos = bag_offset % 7
        self._refill_queue()

    # mouse board editor (zen sandbox, four-tris EditBoard-style) ----------
    # Direct rows/styles writes; no lock, no line clear, no stats. A paint
    # over an occupied cell only restyles it (the rows bit is already set).

    def edit_paint(self, ry: int, x: int, style: int = EDITOR_GRAY) -> bool:
        """Occupy a cell with an editor block (gray by default, a piece's
        color after tetromino recognition). Returns True if it changed."""
        if not (0 <= ry < FIELD_H and 0 <= x < FIELD_W):
            return False
        if (self.rows[ry] >> x & 1) and self.styles[ry][x] == style:
            return False
        self.rows[ry] |= 1 << x
        self.styles[ry][x] = style
        return True

    def edit_erase(self, ry: int, x: int) -> bool:
        """Empty a cell whatever its style. Returns True if it changed."""
        if not (0 <= ry < FIELD_H and 0 <= x < FIELD_W):
            return False
        if not (self.rows[ry] >> x & 1):
            self.styles[ry][x] = -1
            return False
        self.rows[ry] &= ~(1 << x)
        self.styles[ry][x] = -1
        return True

    def set_rows(self, rows: list[int]) -> None:
        self.rows[:] = rows
        self.styles = [[-1] * FIELD_W for _ in range(FIELD_H)]
