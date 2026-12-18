# Bore: beating Blockfish at cheese race with five previews

Bore is a CPU search bot for a specific objective: **use as few pieces as possible to clear a fixed number of garbage rows**. It doesn't optimize speed, attack or score. Its main design choice is to plan for several possible next pieces without treating any of them as visible.

This report describes `1f8a78a81f`. For the earlier learning experiments, see [Direction and preliminary results](ai-direction-and-results.md).

## Result against Blockfish

On 48 fresh paired seeds per distance, both bots cleared every race. Lower means are better. The last column counts games in which Bore used fewer, the same, or more pieces.

| Goal | Bore mean | Blockfish mean | Mean pieces saved (95% interval) | Fewer / same / more |
|---|---:|---:|---:|---:|
| 18L | 31.79 | 33.83 | 2.04 (1.17–2.91) | 32 / 9 / 7 |
| 100L | 190.38 | 201.79 | 11.42 (8.84–13.99) | 42 / 2 / 4 |

[Per-seed piece counts](bore-match.csv) are from the same run. For each seed, subtract Bore's count from Blockfish's. The interval is the mean of those paired differences plus or minus 2.012 times their sample standard error (47 degrees of freedom). It describes sampling uncertainty for these settings, not performance against every version or search budget of Blockfish.

**This compares piece efficiency, not equal compute.** Bore used a beam width of 384. Blockfish used a search limit of 50,000. Those numbers measure different things. Both played through this project's engine and bot adapters, not on the live Jstris service.

## What the player knows

The [episode harness](../src/tetris/ai/cheese.py) uses a nine-row garbage stack, 100% messiness, delayed refill, hold, 180° turns and five previews. With zero gravity and instant soft drop, the benchmark tests placement decisions rather than input speed. The harness converts each decision to a reachable input sequence and plays it through the engine. A failure costs 400 pieces.

Both agents get the same starting seed for each pair. The engine uses separate piece and garbage streams, so causing a refill at a different time doesn't change the future piece sequence. Boards can still diverge immediately. Bore receives the public board, active piece, hold, previews, counters and rules. It gets neither the seed nor the hidden queue or future garbage holes.

For example, at spawn the active piece and five previews show six members of the opening seven-bag. A player can deduce the seventh. After that, the bot counts deals using pieces placed, whether hold is occupied, and the visible pieces. Filling hold consumes an extra deal; swapping a full hold does not. If it cannot reconstruct the current bag suffix, or detects a duplicate in that suffix, it considers all seven pieces possible. This inference assumes normal bag alignment; a hand-edited queue can violate it.

## How Bore picks a move

### 1. Search reachable placements, not just vertical drops

The [Python agent](../src/tetris/ai/bore.py) asks the engine for legal first placements, including hold. The [C++ search](../bots/bore/search.cpp) explores later moves using the engine's shapes and kick tables. It represents each column as bits, so one collision calculation tests all heights for a given orientation and horizontal position. If each position has at most one landing and the entry area is clear, direct drops suffice. Otherwise it explores shifts, kicks and drops to find tucks and spins.

At each depth Bore keeps a limited set of promising boards. It merges equivalent states while accounting for hold, queue position, garbage remaining and refill displacement. Search can stop when all surviving plans start with the same move. The first winning depth reached is preferred; **beam pruning means this is not a proof of global optimality**.

### 2. Estimate the work blocking the next digs

A low, flat board isn't always cheap to dig. Suppose a player-built row covers the next garbage hole. Its gaps need urgent attention. If the same row covers only the fifth hole, the first four digs may help fill it. A tetromino that fills one garbage cell has up to three other cells available for that work.

Bore estimates how much filler is due before each dig and how much can fit into those spare cells. It also estimates how many pieces are needed to fill disconnected pockets: four empty cells in separate pockets can cost more than four adjacent cells. These are heuristics, not exact bounds. Other terms cover buried gaps, wells, height, roughness, top-out risk and the value of the reserve. A discounted history term distinguishes paths that reach similar endpoints.

With more than two stacks left, Bore uses weights tuned on paired games for sustained refills. At 18 or fewer lines under the default rules, it uses the short-race weights. As the goal approaches, leftover blocks matter less: the race ends when the last garbage row clears, not when the board is empty.

### 3. Value a move before the next reveal

The visible search normally leaves one known piece available, either in hold or at the end of the preview sequence. Bore checks whether that piece can finish the race. For up to 32 promising positions it also estimates the cost of **three successive unknown draws**.

For each possible first draw, Bore compares using it with using the known piece. It commits to a placement before averaging over the next draw, removes drawn pieces from the hypothetical bag, and starts a fresh bag when needed. It discounts later estimates. When two branches play the same piece on the same board, they can share landing scores even if their reserves differ.

The order of decisions matters. For a given first move, Bore takes the best available continuation **for each possible reveal**, then averages those costs. Only then does it compare first moves. This rewards flexibility without letting the bot change its first move after learning the draw. Later hypothetical placements use a greedy approximation, not an exhaustive game tree.

The benchmark version tracked how far refills raise the field, but did not model the cost of covering their holes. The [subsequent refill experiment](#forecasting-the-next-garbage-hole) changed that estimate without giving Bore credit for clearing unseen rows.

## What the experiments established

The following are development comparisons, separate from the Blockfish benchmark. Each row compares two versions on the same openings within that experiment. Do not subtract means across rows: the seed sets differ.

| Change | Goal | Pairs | Before | After |
|---|---|---:|---:|---:|
| Use separate weights during sustained refills | 100L | 48 | 202.40 | 197.65 |
| Replace visible-only scoring with two conditional draws | 18L | 64 | 34.14 | 32.80 |
| Same change | 100L | 64 | 200.08 | 192.19 |
| Three draws and width 384 instead of two draws and width 192 | 18L | 64 | 32.22 | 31.86 |
| Same change | 100L | 64 | 192.16 | 190.22 |

The largest measured improvement here came from modeling future draws. The last comparison changed depth and width together, so it cannot establish how much each contributed. Its short-race gain was small relative to sampling noise.

Several alternatives did not earn a place in the current bot:

- **Wider beams alone:** doubling or quadrupling width beyond 384 increased CPU time without a consistent improvement across both distances.
- **Learned board evaluation:** small value networks trained on self-play sometimes improved a screening set but did not reliably win on fresh full-width races. Some aggressive mixtures produced failures. This is evidence against those mixtures, not against reinforcement learning in general.
- **Learning from a wider search:** a model trained to retain ancestors of the wider beam's preferred path improved some ranking metrics. That did not translate into a clear reduction in pieces per race.
- **Sharing credit across first moves:** rewarding several moves for reaching a common later board looked promising in screening but lost on independent 18L and 100L pairs.

## Reproduce the head-to-head

From the repository root on Linux, use the project Python environment, a C++17 compiler and Rust/Cargo. Bore alone needs no external bot sources; see the [standalone build](../README.md#bore-cpu-cheese-search). The [Blockfish shim](../bots/blockfish-shim/Cargo.toml) expects an upstream checkout in `tmp/blockfish`. The local upstream revision recorded for this experiment was `739953f9331b7648f269fc52cff5aae330108ccd`.

```sh
# With tmp/blockfish/blockfish-engine present:
CARGO="$(command -v cargo)" bash bots/build_bots.sh
python examples/bore_match.py --band 770000000 --episodes 48 --workers 6 > bore-match.jsonl
```

The [runner](../examples/bore_match.py) uses `band + 1000 * level + i` for `i` from 0 to 47. It writes each pair and a summary per distance. Its difference is **Bore minus Blockfish**, the opposite sign from pieces saved above. To compare a new candidate, keep this band for regression checks and choose a new band before testing for improvement. Report failures and paired uncertainty, not just the best mean across trials.

## Forecasting the next garbage hole

The next hole at 100% messiness is uniformly distributed over the nine columns other than the last hole. Bore uses the **bottom garbage row at the time of the decision** as the anchor, even if a simulated placement clears it. If the observation contains no garbage, Bore uses all ten columns. It never reads the garbage generator. Other messiness settings retain the original height-only treatment of future rows.

The new estimate applies only when more garbage is due and a search position has **at most two known garbage rows left**. For each possible next hole, ask how many pieces the packing heuristic would charge if a row with that hole were appended. Average those costs and subtract one ordinary garbage transition so positions on either side of the cutoff are comparable. The implementation groups holes that force the same set of blocking rows to clear. It doesn't add rows to the simulated board or assume a hypothetical dig is a win.

For example, consider a horizontal I covering the leftmost four columns directly above one garbage row with its hole at the far right. Four of the nine next holes would force that I's row to be filled. Filling its six gaps plus the current hole needs at least two pieces rather than one. The forecast adds **4/9** to the packing cost.

We also tried applying this estimate at every depth regardless of remaining rows, scoring likely conflicts over multiple refills, and searching hypothetical refilled boards. None gave a reliable improvement. The two-row cutoff limits the estimate to blockers that are less likely to disappear before the refill matters.

### Paired comparison with the previous Bore

Both versions used width 384 and replayed inputs. After selecting the cutoff, we ran 96 pairs per distance on band `549000000` and replicated on 256 new pairs per distance on band `553000000`. Both bots cleared every race. The table reports the **replication only**; positive savings favor the forecast. Intervals use the paired sample standard error and a 95% Student t interval. [Counts for both runs](bore-refill.csv).

| Goal | Previous Bore | With forecast | Mean pieces saved (95% interval) | Fewer / same / more |
|---|---:|---:|---:|---:|
| 18L | 32.09 | 32.06 | 0.03 (−0.12–0.18) | 36 / 184 / 36 |
| 100L | 189.79 | 188.88 | 0.91 (0.12–1.70) | 126 / 31 / 99 |

The evidence supports a small gain on 100L, not a measurable gain on 18L. These are not the Blockfish seeds. To repeat the comparison, build each revision's native library alongside its matching Python binding (the native interface changed). Run the head-to-head command above separately for the previous Bore (`2cc4b91b24`) and the forecast version, using `--band 553000000 --episodes 256`. Compare the two `bore` columns by level and seed, not the differences against Blockfish.

## Extending the beam with a guaranteed deal

During the finish phase (at most two stacks remaining), if the current bag has exactly one unseen piece, Bore now includes that piece in its normal beam. The following three-draw rollout starts with a **fresh bag**, so the inferred piece can occur again but is no longer guaranteed. The five-preview input limit hasn't changed. Only the identity of the extra piece is exact; placement search is still pruned.

In an initial test on band `680000000`, extending throughout the race saved 0.35 pieces on 18L but showed no clear gain on 100L, while adding about 5–6% CPU time. The table below compares **finish-only** extension with the forecast bot on independent band `689000000`, width 384, using the seed formula above. All races cleared.

| Goal | Pairs | Before | Extended | Mean pieces saved (95% interval) | Fewer / same / more |
|---|---:|---:|---:|---:|---:|
| 18L | 512 | 32.21 | 32.07 | 0.14 (0.02–0.26) | 81 / 376 / 55 |
| 100L | 256 | 189.32 | 189.21 | 0.11 (−0.01–0.23) | 18 / 227 / 11 |

The short-race improvement replicated. The 100L result is inconclusive.

### Conditional extensions for larger remainders

`BoreAgent(residue_limit=2)` also explores both orders when two pieces remain. Limits `3` and `4` include all smaller remainders and explore up to six and 24 orders respectively, provided the remainder fits in the preview window. These are finish-phase experiments. The default remains `1`.

The search shares the visible beam, then keeps up to 12 placements per order prefix for each shortlisted board. It averages the possible suffixes before selecting a visible plan for each first reveal, then averages the reveals **within each current move** before choosing that move. The orders are exhaustive; the placement search is not.

On band `698000000` (384 paired 18L races, 192 paired 100L races), the two-piece extension cost 0.086 pieces on 18L and saved 0.141 on 100L. A second band `702000000` (512 and 256 pairs) found the opposite: 0.105 saved on 18L and 0.004 lost on 100L. Neither larger remainder showed a reliable gain when tested individually. Searching through four roughly doubled 18L search CPU time on the first band.

## Strata

Strata uses the same public observations and reachable moves as Bore. It
extends the visible search through a deducible last bag piece throughout the
race. Both bots use width 384. The extra work comes mainly after the visible
beam:

- Keep up to 96 positions. Generate 12–15 hypothetical continuations so
  each possible first draw occurs equally often. Sample subsequent pieces
  without replacement until the bag resets. Sampling is deterministic and
  independent of the game seed.
- At 100% messiness, sample up to five future holes per continuation,
  excluding the previous hole. All positions in that continuation get
  the same holes. Pending rows stay inaccessible until the refill rule
  brings them into play.
- Search five more placements at width 40. At each depth, count the best
  plan per first move, weighting it by `exp(best cost − plan cost)`.
  A finish earns credit for the remaining depths plus a bonus. Choose the
  first move with the most accumulated credit. This lets plans change
  with new information, but is an approximation: a simulated plan can
  exploit an entire sampled future that the player doesn't yet know.

With more than seven rows left, Strata averages Bore's cost with a linear
estimate of continuation cost. The latter is a rounded ridge fit on
synthetic positions: sample states from a width-40 beam on random bags
and nonrepeating garbage holes, search six more locks, and predict the
best resulting board's cruise cost relative to starting garbage depth.
The fit used 105,008 examples after reserving 5,000 for prediction checks.
It distinguishes a blocker on the bottom player row from one higher up,
and a deep well with an I in hold from one without. The coefficients are
built in; there is no model download or training step to play.

### Paired comparison with default Bore

100L was the primary distance. On 64 held-out pairs per distance both
bots cleared every race through replayed inputs. All 128 Bore piece
counts also matched a separate run of the unmodified library.
[Per-seed results](strata-match.csv). Savings are Bore minus Strata;
intervals use the paired standard error and Student's t with 63 degrees
of freedom. Fewer / same / more refers to Strata's piece count.

| Goal | Bore | Strata | Mean pieces saved (95% interval) | Fewer / same / more |
|---|---:|---:|---:|---:|
| 100L | 189.83 | 186.47 | 3.36 (1.28–5.44) | 38 / 3 / 23 |
| 18L | 32.23 | 31.69 | 0.55 (0.04–1.05) | 25 / 24 / 15 |

This is not an equal-time comparison. Including navigation and replay,
CPU milliseconds per piece were 23.1 vs 51.4 on 100L and 21.1 vs 38.3 on
18L (Bore vs Strata). To reproduce on Linux with the project environment:

```sh
mkdir -p bots/build
python -m ziglang c++ -std=c++17 -O3 -march=native -fPIC -shared bots/bore/search.cpp -o bots/build/libbore.so
python examples/bore_match.py --opponent strata --band 842000000 --episodes 64 --workers 4
```

The run used Python 3.12 and `ziglang==0.14.1` on arm64. The normal g++
build also targets C++17. Compiler and platform can affect close search
ties. The default opponent without `--opponent strata` remains Blockfish.

## Flint

Flint keeps Strata's public information, width-384 visible search and board
evaluation. It changes how moves compete **after the previews run out**.
In Strata, plans starting with one move can fill the shared beam before a
different move has time to pay off. Flint takes the first four distinct
opening moves in the ranked beam and keeps up to 48 positions for each.
It searches six more placements at width 24 **per move**, using the same
sampled pieces and holes for every move in a trial.

At each depth, Flint compares the best surviving plan for each move. It
uses 78% board cost and 22% history-adjusted cost. Finishing costs zero,
with one piece of credit per subsequent depth. The loss relative to the
best move is capped at four to limit the influence of a bad sample.
The first depth has weight 1, rising by 0.24 per depth. The bot minimizes
total weighted loss across depths and samples. Like Strata, it replans
after each real lock; the samples are not extra previews.

Native Flint uses one thread by default. Set `FLINT_THREADS=4` to split
forecast trials across up to four threads per decision, including the
calling thread. This reduces latency at the cost of more total CPU time.
Leave it unset when running many games in parallel. The same trials vote
in the same order at every thread count. WebAssembly stays single-threaded.

### Paired comparison with default Strata

The independent beams saved 1.30 pieces on 96 development pairs at 100L.
The table reports **only fresh confirmation races**. Both agents cleared
every race through replayed inputs. Savings are Strata minus Flint; the
intervals use paired standard errors and Student's t. [Per-seed counts](flint-match.csv).

| Goal | Pairs | Strata | Flint | Mean pieces saved (95% interval) | Fewer / same / more |
|---|---:|---:|---:|---:|---:|
| 100L | 96 | 187.43 | 185.61 | 1.81 (0.51–3.12) | 47 / 12 / 37 |
| 18L | 32 | 31.69 | 31.81 | −0.13 (−0.70–0.45) | 6 / 17 / 9 |

The gain is on 100L, the primary distance. There is no clear effect on
18L. This is not equal compute: including navigation and replay, Flint
used 83.2 vs Strata's 51.0 CPU ms per piece on 100L, and 61.2 vs 37.6
on 18L. With the same build as above, run:

```sh
python examples/bore_match.py --agent flint --opponent strata --band 989000000 --level 100 --episodes 96 --workers 4
python examples/bore_match.py --agent flint --opponent strata --band 989000000 --level 18 --episodes 32 --workers 4
```

The runner reports Flint minus Strata, the opposite sign from savings.

## Chisel: independent visible re-search

Chisel is an experimental comparison, **not a replacement for Flint**.
With more than 15 rows left and refills pending, it takes the top four
openings from the shared visible beam and searches each again at half
width. This gives an opening a chance to recover plans lost when two
openings reached the same board. It then forecasts eight placements
with up to 80 starting boards per opening. After four trials it keeps
up to three openings, after eight trials up to two. Forecast width
increases from 16 to 28 to 48 as the field narrows. A large lead
can end the comparison early.

On 16 fresh paired 100L races, both agents cleared every race through
replayed inputs. Chisel averaged 186.31 pieces versus Flint's 185.25.
Chisel used fewer pieces on five seeds, tied on two and used more on
nine. The mean saving was **−1.06 pieces** (paired 95% Student t
interval −3.95 to 1.83), at 111.7 versus 84.2 CPU ms per piece.
This did not support a five-piece improvement.

Rebuild the native library with the matching Python binding, then run:

```sh
python examples/bore_match.py --agent chisel --opponent flint --band 637000000 --level 100 --episodes 16 --workers 4
```

## Basalt: comparing two-move plans

Basalt is an opt-in experiment. It keeps up to eight openings and four
replies per opening from a width-768 visible beam. On the standard
100L settings it forecasts ten more locks using sampled bags and holes,
not extra previews. A shared search tracks which two-move plans reach
each board. It prunes hypothetical positions taller than six player rows;
the visible search still uses the full field.

For 60% of the vote, trials with the same first sampled deal must agree
on a reply. The other 40% can use the best reply per trial. In the last
20 lines, sampling covers every possible ordered pair of next deals.
A forecast that reaches the goal earns credit for finishing earlier.

### Paired 100L results

Both bots cleared all 64 races in the confirmation, replication and
default panels through replayed inputs. Basalt saved **0.97 pieces**
on average (paired 95% Student t interval **−0.51 to 2.45**), at 182.7
versus Flint's 82.9 CPU ms per piece. These results do not establish
that Basalt is stronger. [Per-seed counts](basalt-match.csv).

| Panel | Band | Pairs | Flint | Basalt | Fewer / same / more for Basalt |
|---|---:|---:|---:|---:|---:|
| Confirmation | 914000000 | 20 | 184.35 | 183.30 | 12 / 0 / 8 |
| Replication | 536000000 | 32 | 185.13 | 184.09 | 19 / 1 / 12 |
| Default runner | 800000000 | 12 | 183.42 | 182.75 | 7 / 0 / 5 |
| Development | 724000000 | 20 | 187.65 | 182.65 | 17 / 1 / 2 |
| First published Flint seeds | 989000000 | 16 | 184.31 | 186.38 | 5 / 3 / 8 |

The five-piece gain was on seeds used to tune the finish. The published
Flint seeds were also used during experimentation. Neither panel enters
the 64-pair estimate. To reproduce a panel, substitute its band and pair
count below. The runner reports Basalt minus Flint, not savings.

```sh
python examples/bore_match.py --agent basalt --opponent flint --level 100 --band 536000000 --episodes 32 --workers 4
```

## Next experiments

1. **Learn differences between moves.** From the same observation, play several alternatives against matched hypothetical futures. Train a small ranking model on their relative piece costs, keeping the current search as a baseline. Evaluate complete races, not just prediction error.
2. **Separate search quality from compute.** Compare challengers both at their intended settings and at similar CPU time per decision. Keep a fresh paired confirmation set outside tuning.
