# Modern Tetris Clone

A Tetris Guideline clone aimed at *Jstris*-style rules (TETR.IO / Puyo Puyo
Tetris as secondary references), with a browser cheese trainer.

## Play in a browser

Requires Node 22.12+ or 24, Python 3.11+, and Zig 0.14.1. From the repo root:

```bash
uv pip install --target tmp/web-sdk ziglang==0.14.1   # skip if zig is on PATH
cd web
npm ci
npm run dev
```

`npm run build` produces a static `web/dist/` site. Serve it over HTTP(S);
the game and bot run in the browser. The build uses your desktop bindings,
DAS, ARR and SDF as initial defaults. In **Controls**, drag a slider or type
a value. SDF is 1–40 rows per second or 41 for instant soft drop.
**Infinite hold** (off by default) lets you swap pieces repeatedly before locking.
Open Settings in the upper right. Under **Display**, hide the side panels or enable Focus mode.
**Focus mode** centers the board, including Hold, Next and live stats.
Board zoom ranges from 50% to 200% and stops at the available space.
Use the faint Settings icon in the upper right to restore your layout.
Undo, pause and restart use key bindings. After restarting, Undo returns
to the game you just left, one placement back. Redo (Ctrl+Y) reapplies
undone placements.
**Display** adjusts grid, playfield and landing shadow opacity, board zoom,
and a local background image with visibility and blur controls.
**Flint** (default) searches ahead for efficient digs. **Intuitive**
predicts the most likely reachable placement using a model trained on human
games. The selected coach drives hints, bot play and move comparisons.
Choose **Auto play** to watch the coach or **Step** for one placement.
Race length offers **10L**, **18L**, **100L**, **Infinite**, or a custom line count.
Scroll **Moves** to browse the full current game.
Select an entry in **Moves** to compare it with the coach. Restarting
clears the move history. Grades are
provisional: search costs are not measured losses in pieces. **On-board grade**
briefly shows your rating after a hard drop or a timed lock. Toggle it in Coach.
Turn on **Idle placement hint** in Coach to show the current recommendation
after a delay without locking a piece. The delay defaults to 5 seconds.
Press **backquote** for a temporary hint even when placement hints are off.
The first press starts calculating later placements in the background.
Repeated presses reveal one more placement and reset the 4.5-second timer.
The plan stops before an unknown refill or when the visible pieces run out.

**Skins & audio** accepts static Jstris 9-tile sheets, 12-tile TETR.IO PLUS
strips, square atlases and connected sheets. Choose the format manually if
the dimensions are ambiguous. Import individual sounds, or a ZIP with
`move`, `rotate`, `hold`, `drop`, `clear`, `win`, `lose` and `undo` audio
files (WAV, MP3 or other browser-supported formats). Missing cues use
Interface sounds. Hold and Undo are silent unless you supply sounds for them.
Imports are stored locally, not uploaded.

Included community assets: [GDlike](https://github.com/MianSoft/gdlike-skin-tetr.io)
by NitenTeria and MianSoft (MIT), [Mars HD](https://github.com/mjanetmars/skins4jstris)
by MarsCat (Unlicense), and [Interface Sounds](https://kenney.nl/assets/interface-sounds)
by Kenney (CC0).

## Desktop client and Python engine

```
┌────────────────────────────┐
│  tetris.engine (pure stdlib)│  ← deterministic, fixed-timestep (60 Hz),
│  board / SRS / scoring /    │    zero pygame imports, bitmask playfield,
│  game / env                 │    Numba/Cython-portable hot paths
└──────────┬─────────────────┘
           │ tick(actions, held)
┌──────────┴─────────────────┐
│  tetris.input               │  ← DAS/ARR/SDF keyboard logic (also pygame-free)
└──────────┬─────────────────┘
┌──────────┴─────────────────┐
│  tetris.render + tetris.app │  ← pygame-ce visualization on top
└────────────────────────────┘
```

The engine never imports pygame (enforced by a unit test). The AI works
against `tetris.engine.env.TetrisEnv` — see [AI environment](#ai-environment).

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[game,dev]"   # or: uv pip install ...
.venv/bin/python -m tetris          # menu → pick a mode → Enter
.venv/bin/pytest                    # 210 correctness tests
```

Modes: **Marathon** (Guideline curve gravity, 150 lines), **Sprint 40 Lines**
(0.02G), **Cheese 10 / 18 / 100 / ∞** (dig races, see below), **100L Cheese
Trainer** (dig 100 lines at 0G with an AI beside you), **Survival**, **Zen**
(endless 0.02G, `Ctrl+Z` undo), **Zen 0G** (endless, no gravity — pieces
stay where you move them; they only lock via lock delay against the stack or
a hard drop), **VS Sandbox** (garbage trainer: sends 4 rows every 15 s). The
endless modes (Zen, Zen 0G, VS Sandbox) support **undo**: `Ctrl+Z` steps the
last placement back — the placed piece returns to your hands and the board,
queue, hold and score revert with it. The history survives restarts:
`R` then `Ctrl+Z` reaches into the game you just left, and `Ctrl+Z` on the
game-over screen steps back out of a top-out (TETR.IO zen behaviour).
The zen modes are also **mouse-editable sandboxes** (see below).

### Survival

Select **Survival** in the web trainer's mode menu or on the desktop start
screen. The board starts empty. A messy row rises every second by default,
even if you never touch a key. Set **Cheese interval (s)** in the browser,
or use Left/Right on Survival in the desktop menu (minimum 0.1 seconds).
Clears, combos and holds don't change the clock. There is no refill or
finish line: your result is time survived until top-out. Pause stops the clock.

`Ctrl+Z` restores the board immediately after the preceding placement, or
the original empty board if you undo the first placement. The same cheese
holes will repeat, but elapsed time and the countdown to the next row keep
running. With **Move ratings** enabled, the web trainer's **Retry mistakes**
uses the same undo for manual moves. **Retry on...** chooses which ratings
trigger it, from Brilliant through Blunder (default: Mistake and Blunder).

Flint waits when there is no cheese, then digs at the selected playback
speed. Try 2–3 PPS. Each rise refreshes the advice. You can still request
a hint (backquote in the browser) or step through a move on an empty field.
On desktop, use F2 for shadows and F4 for automove.

### Cheese race (dig mode)

The field starts on — and is topped back up to — a stack of garbage rows
with one hole each. **Messiness** (TETR.IO's term, default **100%**) is the
per-row chance that the hole moves to a different column: at 100% — Jstris
default cheese — two adjacent rows never share a hole, so nothing lines up
for an I piece; at 0% every hole sits in the same column (clean, four-tris
style). The **goal counts only dug cheese** — clearing lines of your own
stack never advances the counter. By default, as in Jstris, a placement
that clears nothing refills the stack. During a combo (including clears
of player-built lines only), garbage rises only enough to keep **three
rows** on the field, or fewer if the configured stack is smaller. Refill is
capped at the cheese lines still needed either way — the cheese only runs
out as you approach the goal and the last dig finishes the race (Jstris
goals 10/18/100 plus endless). The stack is **9 rows like Jstris**; put
`[rules] cheese_rows = 10` in `settings.toml` for the four-tris/Techmino
height, `[rules] cheese_messiness = 50` to loosen/tighten the holes, and
`[rules] cheese_refill_on_clear = true` for TETR.IO's instant refill
(topped back up after every placement, clears included).

The left panel carries the race stats: the basics (time, PPS, blocks
used, attack) plus the Jstris+ advanced block — **APP** (attack per
piece), **PPD** (pieces per downstack-line dug — lower is better),
**Block pace** (a forecast of the total pieces you'll need to finish,
from your pace so far: remaining/dug × pieces + pieces) and **Time
pace** (the same extrapolation on the clock, forecast total time).
PPD and the two paces appear only in cheese-with-goal modes; every
formula is the Jstris+ definition (github.com/JstrisPlus/
jstris-plus-userscript, `src/stats.js`), shown as `-` until the first
line is dug. The game-over screen repeats the block with your final
numbers.

### 100L cheese trainer (AI coaching mode)

The same 100-line cheese race, **zero gravity, infinite SDF**, with a bot
beside you. The AI answers every decision point with a *placement* — and
navigation is always the repo's own movegen/pathfinder, so a hint is
exactly what the bot's choice can actually reach in our engine (the same
placement protocol every learner uses).

- **Gravity step** — press `.` in manual trainer play to descend one row
  without locking. AI paths can use this to rotate midway through a fall.
- **AI shadows** — the bot's PLAN drawn as corner-tick outlines on the
  board (clearly not your piece's solid ghost), each shadow in its own
  piece's color. Rank 0 is the move that gets played (the same placement
  the bot plays in step mode); deeper ranks (F7/F8 choose how many, the
  "lookahead") are its planned placements for the NEXT pieces — simulated
  through the real engine, so with lookahead 2 a rank-2 shadow belongs to
  the piece two placements from now, never an alternative spot for the
  current one. A dotted shadow means "hold first".
- **Model picker** — F6 cycles the backend: `cheese-beam` (this repo's
  corrected beam20x4, the cheese specialist — pure Python, always
  available), `bore`, `strata` and `flint` (CPU cheese searches, build below),
  `fusion` (MochBot, heuristic beam, no model file),
  `cold-clear` (MinusKelvin's Cold Clear), `misamino` (the classic
  MisaMino core), `zetris` (MisaMino configured with Zetris's stock
  style — the real Zetris core is a Windows C++/CLI DLL, so this is the
  closest Linux port) and `blockfish` (iitalics/mystery's dedicated
  cheese-race B* bot — its lineage holds the least-pieces 100L cheese
  records; adapted through `bots/blockfish-shim`, which recovers
  placements by replaying the engine's own finesse move sequences, and
  reports ranked candidates only since its search stops at the first
  line clear). The external engines are optional: their shared
  libraries build with `bots/build_bots.sh` and a missing one simply
  drops out of the picker.
- **Automove** — F4 lets the bot play (its inputs replay one per frame
  through the real engine, so you watch it navigate); F10/F9 set the
  pace. **F5 = step mode**: the bot moves only when you press your
  hard-drop key, one move per press.
- **Live feedback** — F3. With shadows off (F2), every placement you make
  is compared against the bot's: a differing placement is auto-undone
  (the zen-undo machinery puts the piece back in your hands) so you take
  it again.
- **Chess-style annotation** — every placement is ranked among the bot's
  scored candidates: best / good / inaccuracy / mistake / blunder labels
  (a z-gap against the candidate spread, so the numbers are comparable
  across bots), with running accuracy and top-move rate on the HUD.
- The trainer's hotkeys (F1-F10) are printed on the pause screen; the AI
  panel sits under the next queue. Thinking happens on a worker thread —
  a hint may land a beat after a spawn (250 ms for the Python beam,
  ~10 ms for the native engines).

### Zen sandbox editors (four-tris inspired)

In the zen modes (Zen, Zen 0G, VS Sandbox) the playfield and the queue are
directly editable with the mouse:

- **Left click / drag** paints gray blocks; **right click** or
  **Shift + left click** (draggable too) erases any cell. Painting works on
  the visible field and the buffer strip shown above it, and is interpolated
  so fast drags leave no gaps. Every stroke is one `Ctrl+Z` undo step.
- **4-cell drag = tetromino**: dragging across exactly 4 cells that form a
  connected shape colors them with that piece's color (a straight line
  becomes a cyan I, an L-shape a J or an L by chirality, ...). Any connected
  4-cell shape is one of the 7 tetrominoes, so the match is always unique.
  A 5th cell reverts the four to gray — the coloring only happens for
  *exactly* 4. Like four-tris's AutoColor, separate clicks that complete a
  4-cell gray component also color it; oversized regions never recolor.
  Edited lines behave exactly like placed ones (they clear normally).
- **Queue editor**: left click the next-pieces preview to open a dialog.
  Type a sequence of piece letters (`IJLOSTZ`, any length — prefilled with
  the current queue; empty = back to random bags) and a **7-bag offset**
  (0–6, default 0): how many pieces of the current bag were already dealt
  before your sequence, i.e. where the bag boundaries fall. `TAB` switches
  fields, `ENTER` applies, `ESC` cancels. The queue then deals your sequence
  followed by fresh shuffled 7-bags, and the preview draws **bag
  separators** at the boundaries (offset 2 with a 7-piece sequence shows
  the first separator after 5 pieces). The game freezes while the dialog is
  open, and a queue edit is also one `Ctrl+Z` step.

### Controls (Jstris-like defaults)

| Action | Keys |
| --- | --- |
| Move left / right | ← / → |
| Soft drop | ↓ |
| Hard drop | Space |
| Rotate CW / CCW / 180 | ↑ or X / Z or Ctrl / A |
| Hold | C or Shift |
| Pause / restart / menu | Esc or P / R / Q |
| Undo last action (Zen modes, trainer) | Ctrl + Z |
| AI trainer: AI / shadows / feedback | F1 / F2 / F3 (trainer mode) |
| AI trainer: automove / step mode | F4 / F5 (trainer mode) |
| AI trainer: model / lookahead / PPS | F6 / F7-F8 / F9-F10 (trainer mode) |
| Paint / erase board cells (Zen modes) | left mouse / right or Shift+left |
| Edit the piece queue (Zen modes) | left click the next preview |
| Open settings | S (main menu) or S / O (pause) |
| Screenshot | F12 |

### In-game settings (S in the menu, S/O in pause)

- **Handling**: DAS (0–333 ms), ARR (0–100 ms, 0 = instant to wall), soft
  drop speed (1–40x, past 40x = ∞ instant). `LEFT/RIGHT` adjusts in steps of
  5 (hold `Shift` for ±1); changes apply **live** to the running game.
- **Key remapping**: select any action, press `Enter`, then press the key you
  want (modifiers like `lshift`/`lctrl` work; `Backspace` clears a binding;
  `Esc` cancels). Rebindings are active immediately, including mid-game.
- `R` resets handling + keys to defaults; leaving the screen auto-saves to
  `settings.toml` (repo root) — hand-edited sections like `[rules]` are
  preserved on save.

All keybinds, DAS/ARR/SDF, gravity, lock delay, garbage behaviour etc. can also be
overridden in a `settings.toml` (repo root or `~/.config/modern-tetris-clone/`):

```toml
[rules]
lock_delay_ms = 500
soft_drop_factor = 20      # math.inf is allowed (instant soft drop)

[input]
das_ms = 133
arr_ms = 0
```

### Input log (mis-drop debugging)

Every session writes `logs/input_<date>_<time>.log` recording each key
press/release (by bound action, so remaps are reflected) and every piece
you take control of, with millisecond timestamps:

```
    12.345 T piece
    12.401 Left (key down)
    12.455 Left (key up)
    12.501 Harddrop (key down)
    12.518 L piece          # next piece spawns the tick the drop resolves
    12.610 Harddrop (key up)
```

The first line of each game records mode, RNG seed (the exact piece
sequence is replayable with it) and your handling; pauses, restarts,
handling changes and top-outs are marked too. A mis-drop can then be
traced to either your own input or a missing/duplicated event — e.g. a
`key down` with no `key up` means the release never reached the game.

Cost is one buffered-free `O_APPEND` write per event (a page-cache
syscall, ~µs) and one identity comparison per logic tick; disable with
`[debug] log_input = false` in `settings.toml` (or point it elsewhere
with `input_log_dir = "..."`). No file is created until a game starts.

## Implemented rules (Guideline / Jstris)

| Rule | Implementation | Default |
| --- | --- | --- |
| SRS wall kicks | Verbatim JLSTZ + I tables from [harddrop wiki](https://harddrop.com/wiki/SRS), pinned by tests (wiki convention +y-up, converted internally) | — |
| 180° rotation | TETR.IO-style six-test kicks (including I). Standard SRS quarter turns. Exact parity with Jstris 180s is unconfirmed. | — |
| 7-bag randomizer | Shuffled bags; the seed fixes piece and garbage streams independently. Different refill timing no longer changes later bags. Historical cheese seeds produce different games; rerun both agents for paired comparisons. | — |
| Spawn | Rows 21–22 from the bottom, fully above the visible field ("later games" behaviour per the SRS wiki); I on the lower row, JLSTZ lean left, O central; block-out + lock-out top-outs | — |
| Ghost piece | Hard-drop shadow | on |
| Hold | Once per piece, resets piece state | on |
| IRS / IHS | **Off** (TGM-only; Jstris/TETR.IO/Nullpomino/Techmino don't rotate or hold a piece because the key was still held at spawn — verified against real games). Available as opt-in `irs_enabled`/`ihs_enabled` flags | off |
| Initial DAS | Held direction carries across spawns (charges while pieces lock; 0 ARR spawns at the wall) | on |
| Lock delay | Live Cheese races use the [Jstris timers](https://github.com/jezevec10/jstris-guide/blob/master/guide.md#lock-delay): 500 ms at rest, 5 s grounded with movement (rotation resets this), 20 s maximum lifetime. Other modes use a 15-move reset budget, renewed at each new lowest row. | 500 ms |
| DAS / ARR | 167 ms / 33 ms (TETR.IO defaults); ARR 0 = instant to wall; opposite-direction press re-arms DAS | 167 / 33 |
| SDF (soft drop factor) | 5× gravity while held | 5 |
| Gravity | Fixed G or the Tetris Worlds marathon curve `(0.8 − 0.007(l−1))^(l−1)` s/row | per mode |
| Line clear delay | **0 ms** (Jstris/TETR.IO style); ARE 0 | 0 |
| T-spin detection | [Three occupied corners](https://tetris.wiki/T-Spin), walls included, and rotation as the last movement. Both front corners or the fifth SRS quarter-turn kick give a full spin. A zero-distance hard drop preserves the spin; a fall of any distance cancels it. | — |
| Scoring | Jstris: 100/300/500/800; T-spin 400/800/1200/1600; mini 100/200; mini TSD counts as TSD; PC +3000; B2B ×1.5 (score); combo +50×(combo−1); soft drop 1/cell, hard drop 2/cell | — |
| Attack (garbage sent) | Jstris table: single 0, double 1, triple 2, quad 4, TSS 2, TSD 4, TST 6, mini TSS 0; B2B +1 (mini TSS keeps the chain but no bonus); PC = 10; combo table 0/0/1/1/1/2/2/3/3/4/4/4/5 (5 from the 13th consecutive clear) | — |
| B2B chain | Quads + any line-clearing T-spin are difficult; non-difficult *clears* break it; non-clearing locks don't touch it | — |
| Garbage | 500 ms delay, cancels against outgoing attacks FIFO, waits through clearing combos, cap 8 rows per rise, single hole per row, overflow = top out | see config |

Known intentional deviations / approximations (flagged for testing):

- **Jstris buffer-zone quirks are not replicated.** Jstris uses a single
  buffer row that is not solid and erases rows locked above it (the 20TSD
  line-clip exploit). We use the Guideline's solid 20 hidden rows instead,
  like TETR.IO.
- Combo counting: the engine's `combo` is "consecutive clearing locks",
  starting at 1. The Jstris combo table is applied as
  `COMBO_ATTACK[combo - 1]` — i.e. the **3rd** consecutive clear is the first
  to add garbage. Jstris's own display convention ("REN x") may differ by one;
  *please verify in game*.
- B2B stacking on a Perfect Clear adds +1 attack (PC otherwise replaces the
  clear's attack). Jstris's exact PC/B2B interaction is unverified.
- IRS/IHS exist only in the TGM series; they are off here (opt-in flags),
  matching Jstris/TETR.IO/Nullpomino/Techmino. Initial DAS, which all of
  those games do have, is on (it lives in the input controller).

## AI environment

`tetris.engine.env` gives a deterministic, gym-style environment:

```python
from tetris.engine.env import TetrisEnv, Action

env = TetrisEnv(seed=42)                 # or GameConfig(...) for rule tweaks
obs = env.reset()

while not obs.over:
    placements = env.reachable_placements()   # [(x, rot, y), ...] hard-drop spots
    # ... pick one / one action per tick:
    obs, info = env.step(Action.HARD_DROP)    # 1 logic tick = 1/60 s
    env.add_garbage(4)                        # simulate an opponent

print(obs.score, obs.lines, obs.attack_sent)
```

- `Observation.rows` is the playfield as 40 integer row bitmasks (row 0 =
  top, bit 0 = leftmost column) — plain data, ready for Numba/Cython or
  tensorization.
- `env.clone()` deep-copies the full simulation (RNG included) for tree
  search; same seed ⇒ identical games (tested).
- `reachable_placements()` searches (x, y, rot) with shifts and kicked rotations and
  returns all hard-drop landings of the current piece — the standard
  interface for placement-selection AIs. It intentionally does *not* model
  lock-delay move resets or T-spin paths yet; use `step()` for those.
- `info["events"]` carries per-tick clear/tspin/garbage events for reward
  shaping.

## AI layer (movement engine)

`tetris.ai` is the bot's mobility core, built for a 0G planning model —
following the architecture shared by MisaMino, Cold Clear, Zetris and
cobra-movegen (see `tmp/` reference clones): **placement enumeration**
decoupled from **target-to-inputs navigation**.

- `enumerate_placements(rows, piece)` — exhaustive BFS over movement states
  from spawn (shifts, SRS rotations with kicks, optional 180, sonic drops)
  → every reachable resting placement, each with its engine-accurate spin
  verdict (`none` / `mini` / `full`, Jstris rules). Spin-in T-spin slots
  (TSD/TST) are found with their classification — a drop-column
  enumeration can never see them.
- `find_path(rows, piece, placement)` → shortest `Action` input sequence
  (ending `HARD_DROP`) that steers the piece from spawn into the target;
  replaying it through `Game.tick` locks exactly the predicted cells with
  the predicted spin (asserted as a test oracle over every placement).
- Movement model: **infinite soft drop only** (sonic drop) — competitive
  standard; placements that require stopping mid-fall are deliberately
  unreachable. A T-spin path ends with rotation → zero-distance hard drop.
- No finite-SDF timing, no lock-delay move budgets, no gravity clocks:
  0G reachability. Timing filters for real-time modes come later, on top.

```python
from tetris.ai import enumerate_placements, find_path

placements = enumerate_placements(game.rows, game.active.type)
best = ...                                  # the future search layer picks
path = find_path(game.rows, game.active.type, best)
for action in path:                         # then drive the real game
    game.tick([action])
```

`tetris.engine.env.reachable_placements()` (the older hard-drop-only
interface) remains for simple agents; `tetris.ai` supersedes it with spin
classification and spin-in reachability.

## AI cheese-race harness

`tetris.ai.cheese` wraps the engine into the episode protocol the AI stack is
built and measured on — **the position-prediction / navigation decoupling
made literal**: an agent predicts *placements* (where the current — or held —
piece should lock); the harness navigates (movegen + pathfinder → inputs).

### Bore, Strata and Flint: CPU cheese search

See [Bore: design, experiments and paired Blockfish results](docs/bore.md)
for the search strategy, per-seed measurements and benchmark protocol.

Build the bots on Linux, then choose **bore**, **strata** or **flint** with F6 in the
100L Cheese Trainer. No GPU, checkpoints, or external bot sources required:

```sh
mkdir -p bots/build
g++ -std=c++17 -O3 -march=native -fPIC -shared bots/bore/search.cpp -o bots/build/libbore.so
```

`tetris.ai.bore.BoreAgent` searches up to five previews plus the active
and held pieces. It estimates how soon each player row must clear to
expose upcoming holes, and how many pieces are needed to fill separated
gaps. It tracks refill height without crediting unseen digs. With 100%
messiness and at most two known rows left in a search position, it also
averages the cost of blocking the next garbage hole. Beyond the previews,
it averages over the next three draws using public seven-bag counts,
comparing each draw with the known reserve. During sustained refills it uses weights
tuned on paired games; within two stacks of the finish it switches to
short-race weights. The trainer recommends the beam's move and ranks
alternatives by their one-placement costs.

`tetris.ai.bore.StrataAgent` extends that beam with sampled seven-bag
orders and garbage refills. On 64 paired 100L races it used 3.36 fewer
pieces on average than default Bore, at about 2.2 times the CPU time per
piece. See [Strata results and reproduction](docs/bore.md#strata).

`tetris.ai.bore.FlintAgent` gives each of up to four first moves its
own search budget on the same simulated futures. It used 1.81 fewer
pieces than Strata on average over 96 paired 100L races, at about 1.63
times the CPU time per piece. See [Flint results and reproduction](docs/bore.md#flint).
Rebuild the library to enable it, then compare with `python
examples/bore_match.py --agent flint --opponent strata --level 100`.
Negative differences favor the first agent.

With the Blockfish shim also built, `python examples/bore_match.py
--workers 4 --episodes 12` plays paired 18L and 100L races through real
inputs. The JSON lines report each seed and a summary per level. Negative
mean differences favor Bore. Failures cost 400 pieces. This compares
piece efficiency, not equal compute: Bore uses width 384; Blockfish uses
its default 50,000-node search.

### Episode API

- `CheeseEnv` — episode parameters: level (cheese lines to dig), stack height
  (Jstris keeps 9), messiness, refill semantics (Jstris vs TETR.IO), hold,
  previews (1–5, default 5), piece cap. 0G + infinite SDF: pieces-per-dug-line is the only
  measured skill.
- `run_episode(agent, env, seed)` — one seeded episode. Two application
  modes: `navigate=True` converts each placement to its shortest input
  sequence and replays it through the real engine (full fidelity, per-piece
  input log); `navigate=False` validates reachability and lock cells before
  placing directly, without replaying inputs. Illegal agent decisions
  raise `InvalidDecision`; a piece cap turns unfinished episodes into
  `capped` results, never hangs.
- `run_batch(...)` → `BatchResult` — ≥1,000-episode batches with win rate,
  mean pieces-to-clear over wins, 95% CI, pieces/line, failure breakdown.
- `Obs` — the frozen snapshot an agent sees (rows, active, hold, previews,
  cheese counters); `Decision(placement, hold)` — what it answers.

Baseline agents (`tetris.ai.agents`): `RandomAgent` (floor) and
`GreedyDigAgent` (greedy line clears, hold when strictly better). At level 1
the greedy agent is optimal wherever 1 piece can win (99% of seeds); the
remaining ~1% — hole 0 with S/O only, hole 9 with Z/O only — genuinely need
2+ pieces (a vertical S's pointy bottom cell sits on its *left* column, so
column 0 is out of reach; Z mirrors this at column 9; O never digs alone).
The pinned edge-seed tests document greedy's 1-ply myopia cost there: the
headroom for search (Deliverable 2).

```python
from tetris.ai import CheeseEnv, GreedyDigAgent, run_batch

env = CheeseEnv(level=10)   # dig 10 lines, Jstris stack/messiness
print(run_batch(GreedyDigAgent(), env, 1000).summary())
```

## AI search baselines

`tetris.ai.search` + `tetris.ai.eval` — the search baselines every learner is
measured against (Deliverable 2 of the cheese-race plan).

- **Eval** (`eval.py`): linear board eval in the Dellacherie lineage, adapted
  for downstacking — holes (heavily weighted: they block the shaft), covered
  cells above holes (depth), aggregate height, bumpiness, row/column
  transitions, well depth, and empty cells of a *partially*-filled bottom row
  (the dig target; a fully-dug board is exempt). Weights are hand-set now;
  rung-1 learning tunes exactly these numbers.
- **`OnePlyAgent`**: best single placement (active or hold) by eval + line
  bonus + win bonus.
- **`BeamAgent`** (`width` × `depth`): beam over the preview queue (depth is
  capped by what the agent can see), hold as a branch at every ply with the
  engine's can_hold semantics, win terminals score a big bonus minus a
  per-piece decay — so among winning plans the *shortest* is preferred.
- **Quiescence rule** (the key correctness property): a placement that
  clears nothing is a beam leaf at *every* ply. Under Jstris refill
  semantics the cheese tops back up after a combo break with RNG hole
  positions the search cannot know, so no future win may be credited
  through a no-clear move. This is what let the beam lose the pinned
  level-1 edge seeds by committing junk on the promise of a next-piece dig
  that the refill destroyed — fixed, the seeds now solve at the true
  2-piece minimum.

Measured (Jstris cheese, stack 9, messiness 100%, 100 episodes/level —
`examples/cheese_baselines.py`):

| level | greedy win% | greedy pieces/line | 1ply | beam20x4 |
|------:|:-----------:|:------------------:|:----:|:--------:|
| 1     | 100         | 1.03               | 1.01 | 1.01 |
| 2     | 100         | 1.39               | 1.20 | **1.16** |
| 3     | 96          | 3.40               | 1.76 | **1.58** |
| 5     | 66          | 6.06               | **3.46** | 3.59 |
| 10    | 40          | 9.60               | 5.12 | **4.86** |

The eval-driven agents never top out (greedy: 40% win at level 10) and
roughly halve pieces-per-line — the reference numbers for the curriculum
ladder. Run `examples/cheese_baselines.py` for the live table.

## AI weight tuning (rung-1 learning)

`tetris.ai.tuning` — cross-entropy method over the downstack eval weights,
the historical quality jump of heuristic Tetris (Dellacherie → BCTS) applied
to the cheese objective: candidates play real seeded episodes through the
*search agent itself*, and the cost is mean pieces-to-clear with failures
charged the full piece cap — survival is a hard constraint, never a
tradeable.

- **Cost** = capped mean pieces across the training levels (``levels=(3,5,10)``).
  Single-level training measurably overfits: weights tuned at level 10
  alone won level 10 (4.185 vs 4.322 pieces/line) but *regressed* levels 3-5.
- **Search**: Gaussian sampling around the elite mean, incumbent always
  evaluated (no-regression guarantee), per-weight clip bounds, smoothing
  blend, fork-pool parallelism — a whole generation evaluates in one
  wall-clock generation time (~90 s for 24 candidates × 40 episodes × 3
  levels on a 16-core laptop).
- **Determinism**: identical config → identical trajectory (seeded sampler,
  fixed episode seeds).
- Tuned models land in `models/*.json` with full history;
  `examples/validate_weights.py` compares a tuned agent to the hand-set
  baseline across the curriculum ladder.

```python
from tetris.ai.tuning import TuningConfig, tune

best, history = tune(TuningConfig(
    agent="beam20x4", levels=(3, 5, 10),
    episodes=40, generations=12, candidates=24,
))
```

## AI curriculum learner (Deliverable 4, GPU-first)

`tetris.ai.policy` + `tetris.ai.curriculum` — the learned placement policy,
torch-native from day one: the same code trains on the local RTX 3050 and,
unchanged (`--device cuda`), on the RTX Pro 6000 server.

- **Architecture**: *score-per-candidate* MLP (the fusion bot's policy
  shape): the state (downscaled board, column heights, piece one-hots,
  cheese counters) is paired with each candidate placement (4x4 pattern,
  position, rotation, hold flag) and scored; softmax over candidates picks
  the decision. Porting to a bigger net or PPO replaces one module.
- **Training**: REINFORCE with moving-average baseline and entropy bonus.
  Rollouts run on CPU through the harness (engine-bound regardless of
  device); every decision of every episode in an iteration is concatenated
  into **one batched forward/backward on the GPU** — the per-decision
  softmax is segmented by candidate group (`scatter_reduce` logsumexp),
  one Adam step per iteration. Reward: −1 per piece + potential-based
  shaping (alpha per cheese line dug — telescope-sums away, so the optimal
  policy is unchanged) + terminal win bonus.
- **Curriculum gates** (the user's rule, made statistical): advance on
  **strict** improvement — learner mean + 95% CI below the reference mean
  over a fresh gate batch — or on a **tie**: matching the baseline within
  the batches' combined noise with no worse win rate (necessary at levels
  where the reference plays the theoretical optimum, like level 1's mean
  1.00; measured: a perfect learner was blocked forever by the strict rule
  alone). With retention on, every easier level is re-gated on advancement;
  a level that blocks twice stops the ladder.
- **Search-oracle distillation** (the fusion-bot recipe, now the
  curriculum's warm-start): measured on this repo, cold-start REINFORCE
  cannot clear even the level-1 gate at sane budgets — sampled win rate
  climbs (~30%) but the argmax stays near-random (~3%), each (piece x
  hole-column) state seeing ~one winning example per iteration. Distilling
  the beam search's decisions as candidate-index labels on the policy's
  own encodings fixes it: 62k decisions x 300 epochs (chunked GPU batches
  — a full batch OOMs a 4 GB 3050) reaches 96% teacher-decision accuracy
  and plays level 1 at the 1.00-piece optimum, level 2 at 100% wins /
  2.44 pieces, level 3 at ~96% wins. RL then fine-tunes from there.
- Checkpoints per passed level: `models/curriculum/cheese_policy_L{N}.json`.

```bash
.venv/py.sh examples/cheese_learner.py --max-level 10 --distill-episodes 4000
```

- **DAgger hard-state mining** (`tetris.ai.dagger`): behavioral cloning
  leaves a compounding-error gap — the policy's rare missteps land on board
  states the teacher never visited, and ~1% of level-2 episodes top out
  that the beam wins easily (measured: 99% win but 2.71 mean pieces vs the
  beam's 2.18). DAgger closes the distribution shift: roll the *current*
  policy, label every visited state with the *teacher's* move (mixture
  play, beta decaying 0.8→0), re-distill. Measured on the RTX 3050:
  7 rounds × 400 episodes → 2.51 mean pieces at the same 99% win rate.
  The remaining gap to the beam is scale (rounds, episodes, net size) —
  the RTX Pro 6000 workload.

## AI value network (expert iteration, rounds 1-2)

`tetris.ai.value` + `tetris.ai.valuebeam` — the reviews' convergence
point, implemented: a twin-headed value net (softplus cost-to-go +
sigmoid failure probability) on the v7 **afterstate candidate rows**,
trained on return labels from strong-teacher rollouts, then plugged
into the beam as its leaf evaluator — `ValueBeamAgent` scores each
ply's children in one batched GPU forward and keeps the beam's
engine-exact transitions, refill-exact leaves, and win-guarantee
semantics intact.

**Round 1** (beam-teacher MC returns, 5.4M rows): the net calibrates
across boards but single-visit MC labels give almost no *within-board*
discrimination — a pure-V beam random-walks between search horizons
(L10: 0% win). Blending the linear eval back in (`eval_blend=.5`)
restores reliability and **beats the pure-linear beam of the same
size** (L10: 26.87 vs 28.50 at 10×3) at half the 40×5 reference's
runtime.

**Round 2** (blockfish labels): the cheese-trainer backend layer
(external bots under one placement protocol) is merged, and
`BlockfishAgent` plays our harness with legality/navigation 100% ours.
blockfish is also the **second acceptance bar**: on the locked manifest
L10 **17.13 pieces, 100% win, 1.7 s/ep** — 20% better than beam
40×5+linear (21.47) at 1/10 the time. Its per-candidate B* ratings +
`run_episode_from` counterfactual continuations produced **contrast
labels** (974k rows): within-board pair concordance rose to 0.60
(chance 0.50) and held-out q-MAE fell to 1.57 (round 1: 6.64) — but
the labels cover only blockfish's winning lines, so the V-beam's
off-distribution play still collapses (pure-V L10 0% win; blend .5
24.81). Round 3: on-policy relabeling — play the V-beam, label its
visited states with blockfish (DAgger for V; the collector already
separates player from labeler). Checkpoints + acceptance manifests:
`models/value/`; runners: `examples/value_experiment.py` (round 1),
`examples/bf_collect.py` + `bf_train.py` + `bf_eval.py` (round 2).

```bash
.venv/py.sh examples/value_experiment.py --stage collect --episodes 3000
.venv/py.sh examples/value_experiment.py --stage train --hidden 256 --layers 3
.venv/py.sh examples/value_experiment.py --stage eval
```

## Project layout

```
src/tetris/
  engine/          # pure, dependency-free simulation
    constants.py   # field, piece data, SRS kick tables, colors
    rng.py         # 7-bag
    board.py       # bitmask playfield ops
    scoring.py     # Jstris score/attack/B2B/combo tables
    game.py        # state machine: rotation, lock delay, gravity, hold,
                   # T-spin detection, garbage, spawns/top-out
    env.py         # TetrisEnv + placement search
  ai/              # bot mobility core (0G planning model)
    movegen.py     # exhaustive reachable-placement BFS + spin classes
    pathfinder.py  # placement -> shortest Action input sequence
    cheese.py      # cheese-race episode harness (env, obs, agent protocol)
    agents.py      # baselines: random, greedy dig
    eval.py        # downstack linear eval (Dellacherie-lineage features)
    search.py      # 1-ply + beam agents (hold-as-branch, quiescence leaves)
    tuning.py      # cross-entropy weight tuning (rung-1 learning)
  input/           # DAS/ARR controller (no pygame)
  render/          # pygame-ce renderer
  trainer/         # 100L cheese trainer: bot backends (ctypes), the
                   # advisor worker thread, chess-style annotation, the
                   # trainer state machine (shadows / automove / feedback)
  app.py           # 60 Hz fixed-timestep game loop, menus
bots/             # native bot backends, built by bots/build_bots.sh from
                   # the reference clones in tmp/ (MisaMino portable core,
                   # the fusion and blockfish shim crates; cold-clear
                   # uses its upstream C API directly) — all optional at
                   # runtime
  config.py        # defaults + settings.toml override
tests/             # 232 tests pinning all of the above
```

## Verification checklist (for pro-player review)

Things that most need human eyes on a real keyboard:

1. **Spawn visibility** — pieces appear in the buffer rows above the skyline
   (Guideline rows 21–22) and drop into view, like TETR.IO's buffer rendering.
2. **Lock delay feel** — check the three live Cheese timers separately
   from the move-reset budget in other modes.
3. **DAS/ARR** — 167/33 defaults; ARR 0 teleports to the wall; re-pressing
   the other direction resets DAS (matches TETR.IO default, no DCD yet).
4. **T-spins** — mini vs full on front corners; TST kicks upgrade to full;
   only hard drops that travel zero rows preserve the spin.
5. **180 rotation** — SRS+ kicks (osk's table): T on the floor N→S pops
   **up 1** ("off-the-floor"); horizontal 180s kick sideways ("unhook") or
   jump **up 2**, never down. If Jstris's 180 option ever feels different,
   tell me — its wiki documentation was removed.
6. **Combo attack start** — +1 garbage from the 3rd consecutive clear.
7. **Garbage** — delay/cancel/cap/rise defaults are approximations of VS
   rules; the trainer mode exercises them.
8. **Cheese race** — compare the stack size and refill rhythm against Jstris
   cheese (9 rows, topped up after every placement that clears nothing, combo
   junk clears included, shrinking near the goal).
9. **Next preview scale** — pieces drawn at board-cell size in ~3-row slots,
   queue top aligned with the visible board top (Jstris measurements).
10. **Sandbox editors** — compare the 4-cell auto-coloring and the queue
    editor against four-tris (stroke behavior, the 5th-cell revert, the bag
    offset's effect on the preview separators).
