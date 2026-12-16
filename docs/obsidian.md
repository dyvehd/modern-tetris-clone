# Obsidian: can a learned evaluator improve five-preview cheese search?

**Decision: keep Flint as the reference.** We found a missing movement option and a refill-rule error, but no neural evaluator that earned a place in the game. On 48 fresh paired 100L seeds, doubling Flint's search budget saved −0.04 pieces. Giving it ten previews instead of five at the same beam width saved 6.08. That extra information helped the planner *when it had it*. Training a five-preview network on its hypothetical decisions did not reproduce the gain.

Obsidian is an offline investigation, not a selectable bot. This report follows [Bore through Basalt](bore.md). The human comparison used the refill fix `451069ed8c`; the subsequent gravity fix `c8f20747d4` is the reference for the search and learning experiments. Results from different rules or seed panels are not head-to-head comparisons.

## What counts as an improvement?

The objective is **pieces placed to dig 100 garbage rows**, not speed, score or attack. Lower is better. A normal agent sees the board, active piece, hold, five previews, counters and rules. It may deduce the remainder of a seven-bag. It cannot inspect the seed, hidden queue or future holes. The offline information experiments below are explicit exceptions.

- **Race comparisons** pair the same piece stream and ordered garbage holes. Each player determines *when* rows rise. Savings are reference cost minus challenger cost. Intervals are paired 95% Student t intervals over seeds unless noted. A failed race costs 400 pieces.
- **Decision comparisons** force two different first moves from one public position. Both branches then use the same policy on the same sampled future. New pieces and holes become visible only when the rules reveal them. A positive human advantage means the human opening took fewer pieces to finish. This measures the opening **under that continuation policy**, not how the human would have continued on the bot's board.
- **Ranking accuracy** asks which of two candidates had the lower sampled mean cost. We exclude tied labels and award half credit for tied predictions. This does not measure playing strength. A model can win many small comparisons and lose more pieces on a few large mistakes.

## 1. Reconstructing expert play exposed two rule differences

We took the 44 games at or below 184 blocks on the [Jstris 100L least-blocks leaderboard](https://jstris.jezevec10.com/cheese/least-blocks?lines=100L) at collection time. They were played by Qinghan and freyhoe. The ranks below refer to that snapshot. This is a selection of exceptional outcomes from two players, not a random human sample.

The V3 exports contain LZ-String URI-compressed JSON. The configuration gives the seed and rules; the Base64 event stream records inputs, gravity and garbage additions with hole columns. It does **not** store a board snapshot per move. We used [jstris-replay-reconstructor at 35eb0f5](https://github.com/jush0147/jstris-replay-reconstructor/tree/35eb0f574f327bdd939210157088e146eb7af25b), regenerated the piece stream, and independently merged each placement, cleared rows and checked the recorded rises. The reconstructed previews, holds and hole order matched all 7,962 placements. All games finished with 100 digs. In 43 games the last input preceded the metadata duration by 1–10 ms; one stream lacked the explicit terminator. Neither issue prevented completion.

### Refill during a combo

Our old model suppressed all refill on a clear. In the recordings, a clear could reveal a new hole **without breaking the combo**. With nine starting rows, compute the following *after* removing completed lines, before the next decision:

```python
target = min(3 if lines_cleared else 9, remaining_goal)
rows_to_add = max(0, target - garbage_still_on_board)
```

This predicted every recorded transition: 4,308 digs without refill, 92 digs with immediate refill, 1,127 player-only clears without refill and 2,435 non-clearing locks, of which 1,524 refilled. The exception affected 28 of 44 games. For example, [freyhoe's 170](https://jstris.jezevec10.com/replay/88720417) added holes in columns 3 and 7 (one-based) immediately after locks 28 and 29. Both ended with three garbage rows.

The [engine](../src/tetris/engine/game.py), [Python beam](../src/tetris/ai/search.py), [native search](../bots/bore/search.cpp) and [Basalt forecast](../bots/bore/fast.h) now account for the floor. Smaller stacks cap it; instant-refill mode still fills the stack on every lock.

### A one-row wait, not a missing kick

Only three expert placements were absent from our movement graph: [#12, turn 33](https://jstris.jezevec10.com/replay/61974743), [#32, turn 169](https://jstris.jezevec10.com/replay/79627720) and [#40, turn 35](https://jstris.jezevec10.com/replay/80099039). All were Qinghan J doubles. In each, a left shift, **one row of gravity**, a 180° turn and a counterclockwise rotation put the J under an overhang. A sonic drop went one row too far. Our kick tables already admitted the sequence from the right height.

The [movement graph](../src/tetris/ai/movegen.py) and native search now skip empty entry layers and allow intermediate descent. In untimed practice `.` advances gravity one row; it does not turn the trainer into a timed game. All three [regression examples](../tests/test_pathfinder.py) replayed to the recorded afterstates on the original boards, and all 7,962 recorded placements became reachable. This establishes coverage of this sample, not complete Jstris equivalence.

On 24 fresh 100L pairs per bot, Bore went from 190.83 to 190.67 and Flint stayed at 186.42. Each used a gravity step once. A pinned-core timing check on 46 matched positions found no slowdown; these small tests do not establish a speedup or a general strength gain.

## 2. Same deals and holes, different games

We replayed five agents through the engine on all 44 streams. Beyond the human finish, pieces continued from the replay randomizer. Agents got the ordered holes, **not** the human's refill timestamps. All 220 bot games cleared, and their saved inputs reproduced the finishes. Blockfish used a 50,000 search limit; the other agents used their defaults. CPU budgets were not equal.

| Player | Mean pieces | Best | ≤184 | Fewer / equal / more than recorded human | Excess pieces vs. human (95% CI) |
|---|---:|---:|---:|---:|---:|
| Recorded human | 180.95 | 170 | 44 | — | — |
| Blockfish | 199.61 | 184 | 1 | 0 / 1 / 43 | 18.66 (16.10 to 21.22) |
| Bore | 185.80 | 173 | 21 | 10 / 7 / 27 | 4.84 (2.32 to 7.36) |
| Strata | 183.70 | 173 | 25 | 16 / 4 / 24 | 2.75 (0.77 to 4.73) |
| Flint | 182.36 | 173 | 29 | 21 / 2 / 21 | 1.41 (−0.37 to 3.19) |
| Basalt | 182.25 | 169 | 33 | 14 / 7 / 23 | 1.30 (−0.73 to 3.32) |

Flint and Basalt both used 181 on the 170-block record's stream. Basalt's 169 came on **another** stream, [Qinghan's 184, rank 40](https://jstris.jezevec10.com/replay/80099039). It is a local simulation, not a submitted record. Basalt saved 0.11 pieces over Flint (−1.72 to 1.95) at 2.28× the CPU time per piece. Selection by human outcome makes these poor estimates of average performance on fresh seeds.

## 3. Four stages of decision analysis

### Stage 1 — Compare structure, not placement numbers

After two players diverge, turn 50 is usually a different problem for each. We compared whole-game statistics and progress at equal numbers of digs. Across 264 trajectories (49,046 placements), we checked the accounting identity `4 × pieces = digs + 10 × ordinary clears + remaining player cells`. Each garbage row consumes one player cell. Avoiding an ordinary clear saves 2.5 pieces **only if final residue is held constant**.

| Per-game mean | Human | Blockfish | Bore | Strata | Flint | Basalt |
|---|---:|---:|---:|---:|---:|---:|
| Player stack height | 2.77 | 2.66 | 2.70 | 2.75 | 2.80 | 2.79 |
| Boards with covered player-area cells | 7.43% | 8.86% | 9.44% | 11.32% | 11.42% | 11.59% |
| Ordinary lines cleared | 61.16 | 68.73 | 63.09 | 62.27 | 61.75 | 61.64 |
| Player cells left at finish | 12.23 | 11.18 | 12.27 | 12.09 | 11.95 | 12.64 |
| Pieces for final 20 digs | 35.68 | 39.70 | 36.66 | 36.73 | 36.09 | 35.66 |

A covered cell is empty with a player block above it in the same column, excluding garbage rows. Humans left fewer such boards despite similar height. This suggested a hypothesis about cleanup cost, **not** a reason to increase the hole penalty. Blockfish also kept relatively clean boards and used the most pieces.

### Stage 2 — Ask both agents on the human board

We queried Flint and Basalt on every original public observation. We compared resulting occupancy, garbage progress and hold rather than raw inputs. Flint matched the human on 81.66%, Basalt on 82.18%, and the bots matched each other on 94.54%.

Of 1,175 positions where both bots agreed against the human, we excluded the three unreachable J moves, ten positions without enough remaining moves and 89 where at least one bot returned to the human state after two locks. That left **1,073 disagreements**. Rechecking after the gravity fix changed four bot comparisons. We retained the original groups for screening but required unchanged decisions for confirmation. Both corrected agents independently selected all three previously missed J moves.

### Stage 3 — Screen alternative openings

For each disagreement we sampled 16 new futures consistent with the visible seven-bag suffix and last visible hole. We forced each opening, then used width-24 Bore on both branches. We stopped at a finish or an exact rejoin: same board, reserve, counters and remaining streams. The 1,073 positions and three separate J checks produced 17,216 pairs, including 4,378 early rejoins. We verified sampled bag and garbage constraints and replayed selected native traces through engine navigation.

| Original group | Positions | Human better / tied / worse by mean | Human savings per decision (95% CI) |
|---|---:|---:|---:|
| Only human avoids a new covered cell | 104 | 34 / 6 / 64 | −0.64 (−0.93 to −0.34) |
| Only AI avoids one | 65 | 24 / 8 / 33 | −0.35 (−0.72 to 0.04) |
| Other | 904 | 291 / 117 / 496 | −0.42 (−0.52 to −0.31) |
| All | 1,073 | 349 / 131 / 593 | −0.43 (−0.53 to −0.34) |

Intervals resample source games together (10,000 bootstrap samples). Excluding the four changed positions gave −0.44. These are alternative first-move effects, **not additive savings per race**.

The two eight-future halves correlated only 0.133. The top tenth selected by the first half averaged −0.04 on the second. We froze 18 unchanged positions with at least one piece saved in *each* half and a screening score of at least two (`4 × mean / max(sample SD, 1)`). Both halves contributed to selection; neither is confirmation.

### Stage 4 — Test the frozen 18 on fresh futures

We generated 128 new worlds per position and reused each world across three default-width continuation agents. All 6,912 pairs used navigated inputs. The selected Stage 3 average was **+3.25**. It did not replicate.

| Continuation | Width | Human savings (95% CI) | Positions favoring human | Exact rejoins |
|---|---:|---:|---:|---:|
| Bore | 384 | −0.194 (−0.357 to −0.031) | 7/18 | 761 |
| Flint | 384 | −0.144 (−0.306 to 0.018) | 6/18 | 733 |
| Basalt | 768 | −0.180 (−0.343 to −0.017) | 3/18 | 716 |
| Combined | — | −0.172 (−0.277 to −0.068) | 6/18 | 2,210 |

Intervals use 128 replicate means over the fixed panel, averaging the three policies within each replicate for the combined result. They describe future randomness, not uncertainty over all possible human positions. Only one opening was positive under all three policies. None passed the all-policy test (largest one-sided paired p-value across policies, Holm correction over 18 positions). Removing #7 turn 1 post hoc reduced the combined effect to −0.078 (−0.182 to 0.027).

The clearest example was #34 turn 83. Qinghan held I and placed O on the left, covering a cell; the bots placed O on the right. The weak screen estimated +4.31 for the human. **All 384 full-strength pairs reached the identical state after exactly three locks.** The two-lock filter had missed an ordering difference. Across the panel the human branches accumulated slightly fewer covered cells during the first ten locks but dug about 0.13 fewer rows and used nearly the same number of holds. A cleaner intermediate board need not finish sooner.

We changed both the futures and the continuation strength. These experiments cannot apportion the reversal between selection noise and policy dependence. The three bots also share an evaluation lineage. We rejected the screened winners as training truth, not the possibility of useful human strategies.

## 4. Experiment A — Can extra computation produce a teacher?

The offline harness multiplied both visible width and the number of sampled forecast cycles. These are **nominal settings**, not enforced wall-clock budgets. Default widths were 384 for Flint and 768 for Basalt. On 32 development positions the default variants matched production. The 16× settings changed only two Flint decisions and one Basalt decision. The development panel is small and not a random sample of every bot's own play.

| Nominal scale | Flint pieces, 8 pairs | Measured CPU ratio | Basalt pieces, 8 pairs | Measured CPU ratio |
|---|---:|---:|---:|---:|
| 1× | 184.88 | 1.00× | 185.00 | 1.00× |
| 2× | 182.63 | 2.19× | 182.50 | 2.03× |
| 4× | 183.88 | 4.47× | 179.38 | 4.10× |
| 8× | 183.25 | 9.62× | 181.50 | 8.23× |
| 16× | 183.00 | 19.09× | 185.13 | 16.04× |

We also changed one control at a time: doubled visible width, doubled forecast cycles, extended depth (Flint 6→10, Basalt 10→14), or varied openings (Flint 4→8, Basalt 8→4). None established an independent improvement on the eight-seed screen. We selected one budget per agent and tested on **48 different seeds**:

| Agent | Default → challenger | Pieces saved (95% CI) | Fewer / same / more | CPU ms/piece |
|---|---:|---:|---:|---:|
| Flint 2× | 185.65 → 185.69 | −0.04 (−1.67 to 1.58) | 20 / 5 / 23 | 112 → 241 |
| Basalt 4× | 185.27 → 183.75 | 1.52 (−0.15 to 3.19) | 27 / 5 / 16 | 244 → 1,001 |

There may be a modest Basalt gain, but the attractive 5.63-piece screening result shrank substantially. We found no reliable monotonic scaling curve to distill.

## 5. Experiment B — Which extra information helps?

Only the offline planner received extra information. We extended Flint's visible queue, with or without replacing sampled forecast holes by the **next six actual holes**, subject to the remaining goal. This is not an all-knowing solver. The five-preview baseline still uses legal bag deductions. Every setting played the same 48 replication streams.

| Previews | Width 384, hidden holes | Width 384, known holes | Approx. matched CPU, hidden | Approx. matched CPU, known |
|---|---:|---:|---:|---:|
| 5 | 185.65 | 183.35 | 185.65 | 183.13 |
| 7 | 181.60 | 180.15 | 181.90 | 180.88 |
| 10 | 179.56 | 178.60 | 179.29 | 177.96 |
| 14 | 180.67 | 182.10 | 180.88 | 184.06 |

The matched runs calibrated widths on the development panel; measured CPU was 101–112 ms/piece, not an exact time limit. The matched ten-preview, hidden-hole agent saved 6.35 pieces (5.09 to 7.62), winning 44 pairs, tying two and losing two. At fixed width the benefit persisted at 6.08 (4.49 to 7.68). Increasing five-preview width alone to 480 saved only 0.42 (−0.66 to 1.49).

Fourteen previews plus known holes performed worse than ten plus known holes. More information can change which plans an approximate beam prunes. This result is about **this planner**, not an optimal preview count or an attainable five-preview lower bound. The 1,168 races across the initial screen, replication and fixed-width controls all cleared. The controls reuse the replication seeds; they are not a second independent replication.

## 6. Experiment C — Can a public-input student recover the advantage?

### Data and model

We sampled 12 positions per game from 128 synthetic 100L races played by width-48 Bore. Whole games went to train/development/test (96/16/16). Each pair contained Flint's move and a different 2× Flint move if available, otherwise Basalt's alternative, otherwise a randomly selected high-ranked rejected placement. Candidate order was shuffled. Of 1,536 pairs, 1,377 came from rejected placements, 101 from Basalt and only 58 from doubled Flint. Most labels therefore teach how to reject weaker moves, not how to improve Flint.

- **Strategic targets:** 7,296 matched pairs of width-48 Bore completions (4/6/8 futures per train/dev/test position). The target was the mean cost difference. A 64-position subset of test games received six new navigated full-strength Flint pairs each. This checks the labels; it is not a new game split.
- **Tactical targets:** 2,803 distinct two- or three-line endgame examples, split 2,250/553. Exhaustive reachable placement search proved the shortest win up to three locks. A stored `4` means **more than three**, not exactly four. Training used clipped differences. An independent Python recursion agreed on 64 sampled candidate labels.
- **Inputs:** 20×10 occupancy before and after a candidate, garbage cells, garbage holes and covered cells, plus played piece, reserve, remaining visible queue, inferred bag, progress, expected refill count and structural features. No newly revealed hole or deal, seed, bot identity or actual future is supplied. The model scores a pair of public afterstates, not a full policy over every move.
- **Models:** linear residual (1,072 parameters), MLP (141,504) and four-block, 32-channel residual CNN (191,748). A shared scorer adds a learned correction to the heuristic difference, whose slope was fit on strategic training pairs. AdamW optimized weighted smooth L1 loss; noisier strategic targets received less weight, tactical pairs weight 0.25. Epoch selection used development loss only.
- **Privileged supervision:** for each of the 1,152 strategic training positions, sample eight hypothetical futures and ask ten-preview Flint. Votes for neither candidate abstain. Add a soft pairwise loss to the CNN and compare with a same-initialization control. The teacher favored the challenger over Flint on only 74 positions. At inference both models still use five previews.

### Held-out ranking

The hard test sampled two Flint–Basalt disagreements from each expert replay. We rechecked both agents under the corrected movement rules. **Human choices were not the labels.** After an eight-future screen, we froze predictions and evaluated 32 additional matched Flint futures per position (2,816 pairs). The table uses only the fresh 32 for that column.

| Ranker | Standard, 187 non-ties | Full Flint relabel, 61 non-ties | Tactical, 553 | Disagreements, 81 non-ties |
|---|---:|---:|---:|---:|
| One-ply heuristic | 77.5% | 80.3% | 95.9% | 40.7% |
| Linear residual | 78.6% | 80.3% | 87.3% | 39.5% |
| MLP | 79.1% | 80.3% | 69.8% | 35.8% |
| CNN | 76.5% | 77.0% | 95.1% | 38.3% |
| CNN, matched control | 77.5% | 78.7% | 84.4% | 40.7% |
| CNN, privileged supervision | 80.7% | 78.7% | 97.1% | 37.0% |
| Full Flint search | 86.1% | 90.2% | — | 39.5% |
| Basalt | — | — | — | 60.5% |

On hard decisions, the CNN saved −0.025 pieces per decision versus Flint (−0.150 to 0.101); the privileged CNN saved −0.051 (−0.178 to 0.076). Even Basalt's +0.130 (−0.044 to 0.304) was uncertain. These intervals use paired game means over 44 replays, including ties. They are **not** whole-race gains.

The most useful diagnostic was label stability. Reduced-width and full Flint estimates correlated 0.781 on the 64 ordinary positions, 61 of which involved rejected alternatives. On actual disagreements the initial eight and fresh 32 estimates correlated just 0.115; the two independent halves of the fresh 32 correlated 0.249. The privileged model's tactical result is interesting, but one matched initialization and a small strategic corpus do not establish transfer. No student passed the ranking gate. **We did not run a neural-guided whole-race benchmark or change production search.**

## 7. What to try next

1. **Improve the labels before enlarging the network.** Sample genuine search disagreements and a random control group. Measure split-half reliability before scaling. Retain equivalent moves and use independent futures to confirm promising overrides.
2. **Predict consequences over 5–15 locks.** Test dig progress, ordinary clears, cavity persistence, reserve dependence and reconvergence as auxiliary targets. Compare predictions with full completions; do not substitute these proxies for the race objective.
3. **Respect the order of information.** When several hypothetical worlds still look identical, require the planner to make the same decision in all of them. Compare this with independently optimized worlds at equal CPU. A plan that relies on an unrevealed deal can look better to a privileged teacher than it is to the player.
4. **Promote only after a fresh race test.** Require better held-out decisions first, then measure paired 100L efficiency, failures and CPU cost with normal five-preview observations. No new human collection or remote GPU is necessary for the first label-quality test.

## 8. Evidence and reproduction

The production code and regression tests are in Git. **The research data, offline fork, model weights and scripts below are local, ignored artifacts.** A clean clone alone cannot reproduce these tables. The archive `tmp/obsidian-results.zip` contains 42 files (SHA-256 `2794e94610fee06a80f6c310d86d72c2a1908f1b2fee200dec97b23c1f5fa0d7`). It includes the offline fork, the native screening helper, synthetic labels, frozen disagreement inputs, predictions and raw race counts. It does **not** include the original replay corpus, reconstruction dependency or complete Stage 1–4 harness. Preserve `tmp/jstris-replays/` separately.

| Local directory | Evidence |
|---|---|
| `tmp/jstris-replays/` | `leaderboard.csv`, `streams.json`, `reconstructed/refills.csv`, `comparison.csv`, `matches.jsonl`, `structure.csv`, `agreement.csv`, `disagreements.csv` |
| `tmp/jstris-replays/` | `stage3-results.jsonl`, `stage4-candidates.csv`, `stage4-pairs.jsonl`, `stage4-summary.csv`, `stage4-structure.csv` |
| `tmp/obsidian/` | `scaling.csv`, `replication.csv`, `constant-width.csv` and per-race JSONL files |
| `tmp/obsidian/` | `ranking.csv`, `sensitivity-ranking.csv`, `precision.csv`, pair-level predictions, `.pt` checkpoints and training inputs |

### Recompute summaries and retrain from archived labels

Use a fresh checkout of `c8f20747d4` with the archive copied into `tmp/`. Run from the repository root. Use a scratch copy: training writes checkpoints and reports. The original machine had a Ryzen 7 5800HS and an RTX 3050 Laptop GPU (4 GB); CPU times depend on scheduling and hardware. Compiler and GPU differences can change close decisions.

```sh
unzip -q tmp/obsidian-results.zip
export PYTHONPATH=src
d=tmp/obsidian
mkdir -p bots/build
build() { g++ -std=c++17 -O3 -march=native -fPIC -shared -I. "$1" -o "$2"; }
build bots/bore/search.cpp bots/build/libbore.so
build "$d/search.cpp" "$d/lab.so"
build "$d/tactics.cpp" "$d/tactics.so"
build tmp/jstris-replays/screen.cpp "$d/screen.so"
python "$d/report.py"
python "$d/replicate.py"
python "$d/controls.py"
python "$d/precision.py"
```

The last three runners reuse completed JSONL records by key. `precision.py` summarizes the **archived** predictions against the 32 new futures; run it before retraining if you want the published results. To retrain locally with the original CUDA package selection:

```sh
train() {
  uv run --no-project --python 3.12 --with 'torch==2.7.1+cu128' \
    --with numpy --with scipy --index https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match python tmp/obsidian/train.py "$@"
}
train
train --external
train --sensitivity
train --sensitivity --external
python tmp/obsidian/precision.py
```

### Regenerate rather than summarize

Use a separate, empty output directory laid out as `tmp/obsidian/` with the archived source files and rebuilt libraries. Collectors create new files exclusively, while race runners resume existing keys. Restore the local `tmp/jstris-replays/reconstructed/game1.jsonl` through `game44.jsonl` and `decisions.jsonl` for calibration and disagreement selection. Without them, reuse the archived `dev.jsonl`, `widths.json` and `disputed.jsonl` instead of regenerating those subsets.

- Search: `python "$d/scaling.py" dev race`, then `report.py`, `replicate.py`, `controls.py` in that directory. Screening seeds start at `935710000` (8); replication at `936810000` (48). Recalibration is timing-dependent; use the archived widths for an exact configuration match.
- Learning: `python "$d/labels.py" exact labels confirm`, then `privileged.py` and `disputed.py`. Synthetic strategic seeds start at `963100000`, tactical seeds at `963200000`. Train and run the precision comparison as above. Oracle experiments load `tmp/obsidian/lab.so`, never the game's `libbore.so` as a privileged engine.
- Human study: use the snapshot's replay IDs, not today's ranks. `stage3.py` refreshes the original decisions; `screen.py` expects `screen.so` beside it. `stage4.py validate` checks the frozen panel, `stage4.py run` resumes pairs, and `stage4_summary.py` requires SciPy. Some earlier collection and reconstruction steps were interactive; their saved outputs, not an end-to-end regeneration command, are the record of those stages.
