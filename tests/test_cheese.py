"""Cheese (dig) race: starting stack, messiness, refill trigger, goal cap.

Mechanics: Jstris-style dirty cheese (adjacent holes never align) with a
per-row hole-change chance ("messiness", TETR.IO's term), with a three-row
combo floor (Jstris) or full refill after every placement (TETR.IO).
Cross-checked against four-tris' cheese code and Techmino's
parts/eventsets/dig_*.lua + getHolePos, 2026-09-07.
"""

from conftest import hard_drop, make_game, place

from tetris.config import AppConfig, make_mode_config
from tetris.engine.constants import FIELD_H, FIELD_W, FULL_ROW, PieceType
from tetris.engine.game import Action, Game


def hole_of(row: int) -> int:
    holes = [x for x in range(FIELD_W) if not (row >> x) & 1]
    assert len(holes) == 1
    return holes[0]


def test_cheese_starts_with_a_full_stack():
    game = make_game(cheese_rows=9, goal_lines=10)
    assert game.cheese_on_board == 9
    assert all(row == 0 for row in game.rows[:-9])
    for row in game.rows[-9:]:
        assert bin(row).count("1") == FIELD_W - 1  # one hole per row
    assert all(v == -2 for line in game.styles[-9:] for v in line)


def test_non_cheese_game_has_no_cheese():
    game = make_game()
    assert game.cfg.cheese_rows == 0
    assert game.cheese_on_board == 0
    assert all(row == 0 for row in game.rows)


def test_messiness_100_holes_never_align_adjacent_rows():
    game = make_game(cheese_rows=9, goal_lines=None)
    holes = [hole_of(row) for row in game.rows[-9:]]
    holes += [game._next_cheese_hole() for _ in range(40)]
    assert all(a != b for a, b in zip(holes, holes[1:]))


def test_messiness_0_pins_a_single_column():
    game = make_game(cheese_rows=9, goal_lines=None, cheese_messiness=0.0)
    holes = [hole_of(row) for row in game.rows[-9:]]
    holes += [game._next_cheese_hole() for _ in range(40)]
    assert len(set(holes)) == 1


def test_messiness_is_a_per_row_column_change_chance():
    game = make_game(cheese_rows=9, goal_lines=None, cheese_messiness=50.0)
    holes = [game._next_cheese_hole() for _ in range(300)]
    changes = sum(a != b for a, b in zip(holes, holes[1:]))
    # 50% chance to move per row: ~150 of 299 transitions (seed-pinned)
    assert 80 < changes < 220


def test_combo_restores_only_missing_rows_and_respects_remaining_goal():
    game = make_game(cheese_rows=9, goal_lines=14, cheese_messiness=0)
    hole = hole_of(game.rows[-1])
    # Four aligned digs per I: 9 -> 5 -> 1 (+2) -> 0 (+3).
    for dug, height in [(4, 5), (8, 3), (11, 3)]:
        place(game, PieceType.I, x=hole - 2, y=0, rot=1)
        hard_drop(game)
        assert (game.cheese_dug, game.cheese_on_board) == (dug, height)


def test_three_row_dig_reveals_one_new_hole_unless_at_goal_cap():
    for goal, expected in [(100, 3), (3, 2), (None, 3)]:
        game = make_game(cheese_rows=3, goal_lines=goal)
        hole = hole_of(game.rows[-3])
        survivors = game.rows[-2:]
        place(game, PieceType.I, x=hole - 2, y=0, rot=1)
        hard_drop(game)
        assert (game.cheese_dug, game.cheese_on_board) == (1, expected)
        assert game.rows[FIELD_H - expected:FIELD_H - expected + 2] == survivors


def test_jstris_refill_waits_for_the_combo_to_break():
    game = make_game(cheese_rows=9, goal_lines=None)
    hole = hole_of(game.rows[-1])
    place(game, PieceType.I, x=hole - 2, y=36, rot=1)  # vertical I down the shaft
    hard_drop(game)
    # messiness 100: the row above has a different hole, so exactly one line
    assert game.lines == 1
    assert game.cheese_on_board == 8  # the downstack combo keeps the field reduced
    # a non-clearing placement ends the combo: the stack tops back up to 9
    game.rows[32] = FULL_ROW & ~(1 << 4)  # stack top: no hole under cols 0-1
    place(game, PieceType.O, x=0, y=0)
    hard_drop(game)
    assert game.lines == 1  # the O cleared nothing
    assert game.cheese_on_board == 9


def test_clearing_player_junk_keeps_the_combo_and_suppresses_refill():
    # Jstris: the downstack combo is "cleared any line", not "dug cheese" —
    # a placement that clears only player junk keeps the combo alive, so the
    # field stays reduced (no refill) even though no cheese was dug
    game = make_game(cheese_rows=9, goal_lines=None)
    hole = hole_of(game.rows[-1])
    place(game, PieceType.I, x=hole - 2, y=36, rot=1)  # dig: combo active
    hard_drop(game)
    assert game.combo == 1 and game.cheese_on_board == 8
    # a player row with one gap at col 0, sitting right on the cheese: a
    # vertical I down col 0 completes it — a clean clear, no cheese dug
    game.rows[30] = FULL_ROW & ~1
    game.styles[30] = [PieceType.O.value] * FIELD_W
    game.styles[30][0] = -1
    place(game, PieceType.I, x=-2, y=28, rot=1)
    hard_drop(game)
    assert game.lines == 2  # the junk row cleared
    assert game.cheese_dug == 1  # but no cheese was in it
    assert game.combo == 2  # the combo is alive
    assert game.cheese_on_board == 8  # ...so Jstris tops nothing back up


def test_tetrio_refill_flag_tops_up_even_after_clears():
    game = make_game(cheese_rows=9, goal_lines=None, cheese_refill_on_clear=True)
    hole = hole_of(game.rows[-1])
    place(game, PieceType.I, x=hole - 2, y=36, rot=1)
    hard_drop(game)
    assert game.lines == 1
    assert game.cheese_on_board == 9  # topped back up on the same placement
    assert bin(game.rows[39]).count("1") == FIELD_W - 1  # bottom row is cheese


def test_placement_without_a_clear_never_digs():
    game = make_game(cheese_rows=9, goal_lines=10)
    place(game, PieceType.O, x=0, y=0)  # ghost-drops from the top
    hard_drop(game)
    assert game.lines == 0
    assert game.cheese_on_board == 9  # unchanged: nothing was dug
    # the O rests directly on top of the 9-row cheese stack (rows 31-39)
    assert game.rows[29] == 0b0000000011
    assert game.rows[30] == 0b0000000011


def test_refill_capped_at_lines_still_needed():
    game = make_game(cheese_rows=9, goal_lines=10)
    game.rows[:] = [0] * FIELD_H
    game.cheese_dug = 8
    game.cheese_on_board = 0
    game._cheese_refill()
    assert game.cheese_on_board == 2  # min(9, 10 - 8)
    assert all(row == 0 for row in game.rows[:-2])
    assert bin(game.rows[39]).count("1") == FIELD_W - 1


def test_reaching_the_goal_wins():
    game = make_game(cheese_rows=9, goal_lines=10)
    game.rows[:] = [0] * (FIELD_H - 1) + [FULL_ROW & ~(1 << 3)]
    game.styles[:] = [[-1] * FIELD_W for _ in range(FIELD_H)]
    game.styles[-1] = [-2] * FIELD_W
    game.cheese_on_board = 1
    game.lines = 9
    game.cheese_dug = 9
    place(game, PieceType.I, x=1, y=36, rot=1)  # fills the col-3 shaft
    hard_drop(game)
    assert game.cheese_dug == 10
    assert game.over and game.won
    # the last clear was counted as dug, and the refill target had hit 0,
    # so no fresh cheese rose after it
    assert game.cheese_on_board == 0


def test_final_dig_precedes_blocked_next_spawn():
    game = make_game(cheese_rows=1, goal_lines=1)
    game.rows[-1] = FULL_ROW ^ 1
    game.rows[17] = 1 << 4  # shifts into the next O's spawn on clear
    game.queue[0] = PieceType.O
    before = game.queue.copy()
    place(game, PieceType.I, x=-2, y=18, rot=1)
    hard_drop(game)
    assert game.won and game.cheese_dug == game.pieces_placed == 1
    assert game.queue == before and game.active is None
    assert [e["kind"] for e in game.events] == ["lock", "clear", "finish"]


def test_piece_and_hole_streams_do_not_depend_on_interleaving():
    a = make_game(cheese_rows=9, goal_lines=18)
    b = make_game(cheese_rows=9, goal_lines=100)
    assert a.rows == b.rows
    holes = [a._next_cheese_hole() for _ in range(30)]
    pieces = [a._take_from_queue() for _ in range(70)]
    assert pieces == [b._take_from_queue() for _ in range(70)]
    assert holes == [b._next_cheese_hole() for _ in range(30)]
    c = b.clone()
    c.add_garbage(10)
    assert [c._take_from_queue() for _ in range(21)] == [b._take_from_queue() for _ in range(21)]


def test_incoming_garbage_is_not_race_progress():
    game = make_game(cheese_rows=1, goal_lines=1, garbage_delay_ms=0)
    game.add_garbage(1)
    game.spawn_forced(PieceType.I)
    hole = hole_of(game.rows[-1])
    # Open a second gap in the cheese so the I reaches the incoming
    # row without completing the cheese row as well.
    game.rows[-2] = FULL_ROW ^ (1 << hole) ^ (1 << ((hole + 1) % FIELD_W))
    game.active.x, game.active.rot = hole - 2, 1
    hard_drop(game)
    assert game.lines == 1 and game.cheese_dug == 0 and not game.over


def test_clearing_your_own_stack_does_not_count_toward_the_goal():
    game = make_game(cheese_rows=9, goal_lines=10)
    place(game, PieceType.O, x=4, y=29)  # spawn first (no-op top-up)
    # replace the field with two player-built rows and a 2-wide shaft: no
    # cheese anywhere, but a double is one drop away
    game.rows[:] = [0] * FIELD_H
    game.styles[:] = [[-1] * FIELD_W for _ in range(FIELD_H)]
    built = FULL_ROW & ~((1 << 4) | (1 << 5))
    game.rows[-2] = built
    game.rows[-1] = built
    game.styles[-2] = [PieceType.O.value] * FIELD_W
    game.styles[-1] = [PieceType.O.value] * FIELD_W
    game.cheese_on_board = 0
    hard_drop(game)  # the O sinks into the shaft and doubles
    assert game.lines == 2
    assert game.cheese_dug == 0  # own lines never count
    assert not game.over  # the race is untouched
    # Even a player-only clear restores the combo floor, not the full stack.
    assert game.cheese_on_board == 3
    place(game, PieceType.O, x=0, y=0)
    hard_drop(game)
    assert game.lines == 2  # cleared nothing
    assert game.cheese_on_board == 9


def test_infinite_cheese_refills_forever():
    game = make_game(cheese_rows=9, goal_lines=None)
    game.cheese_on_board = 2
    game._cheese_refill()
    assert game.cheese_on_board == 9
    assert not game.over


def test_survival_rises_from_empty_to_topout_while_idle():
    base = AppConfig()
    base.rules.cheese_rows = 10
    rules, _ = make_mode_config("Survival", base)
    # Isolate overflow from the normal lock-out of a piece supported by
    # the last few rows. The default lock delay is covered separately.
    rules.lock_delay_ms = 5000
    game = Game(rules, seed=27)
    assert not any(game.rows)
    for second in range(1, 22):
        previous = game.rows.copy()
        for _ in range(59):
            game.tick()
        assert game.rows == previous
        assert not game.over
        game.tick()
        assert game.cheese_on_board == second
        assert game.rows[:-1] == previous[1:]
        assert game.rows[-1].bit_count() == 9
        if second > 1:
            assert game.rows[-1] != previous[-1]
    assert game.over and not game.won and game.seconds == 21


def test_survival_contact_with_rising_stack_starts_lock_delay():
    rules, _ = make_mode_config("Survival", AppConfig())
    game = Game(rules, seed=27)
    for _ in range(21 * 60):
        game.tick()
        if game.over:
            break
    assert game.over and not game.won
    assert game.pieces_placed == 1
    assert game.cheese_on_board == game.tick_count // 60
    assert game.tick_count % 60 == game.lock_delay_ticks - 1


def test_survival_digs_and_regular_clears_do_not_defer_a_rise():
    rules, _ = make_mode_config("Survival", AppConfig())
    game = Game(rules, seed=7)
    for _ in range(60):
        game.tick()
    # Drop a vertical I through three player rows and one cheese hole.
    x = hole_of(game.rows[-1])
    game.rows[-4:-1] = [FULL_ROW ^ (1 << x)] * 3
    game.active.type = PieceType.I
    game.active.rot = 1
    game.active.x = x - 2
    game.tick([Action.HARD_DROP])
    assert (game.lines, game.cheese_dug, game.cheese_on_board) == (4, 1, 0)
    assert not any(game.rows) and not game.over
    for _ in range(58):
        game.tick()
    assert not any(game.rows)
    game.tick([Action.HOLD])
    assert game.cheese_on_board == 1
    game.tick([Action.HARD_DROP])
    assert game.cheese_on_board == 1


def test_survival_clock_runs_through_entry_delay():
    rules, _ = make_mode_config("Survival", AppConfig())
    rules.are_ms = 1500
    game = Game(rules, seed=9)
    game.tick([Action.HARD_DROP])
    for _ in range(59):
        game.tick()
    assert game.active is None and game.cheese_on_board == 1


# --- mode presets / config ---------------------------------------------------

def test_cheese_mode_presets():
    base = AppConfig()
    rules, trainer = make_mode_config("Cheese 10", base)
    assert rules.cheese_rows == 9 and rules.goal_lines == 10 and not trainer
    rules, _ = make_mode_config("Cheese ∞", base)
    assert rules.cheese_rows == 9 and rules.goal_lines is None


def test_user_cheese_rows_override_and_no_leak():
    base = AppConfig()
    base.rules.cheese_rows = 10  # four-tris/Techmino stack size
    rules, _ = make_mode_config("Cheese 10", base)
    assert rules.cheese_rows == 10
    # ...and it must not turn non-cheese modes into cheese
    for mode in ("Marathon", "Sprint 40 Lines", "Zen", "VS Sandbox"):
        rules, _ = make_mode_config(mode, base)
        assert rules.cheese_rows == 0, mode
