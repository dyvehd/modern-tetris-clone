"""Compare Bore to Blockfish or Strata on paired, replayed 18L and 100L races."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import fmean, stdev
from time import perf_counter, process_time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tetris.ai.blockfish_agent import BlockfishAgent
from tetris.ai.bore import BoreAgent, StrataAgent
from tetris.ai.cheese import CheeseEnv, run_episode


def play(pair: tuple[int, int], *, opponent: str) -> dict:
    level, seed = pair
    env = CheeseEnv(level=level)
    result = {"level": level, "seed": seed}
    other = StrataAgent() if opponent == "strata" else BlockfishAgent(search_limit=50_000)
    for name, agent in (("bore", BoreAgent()), (opponent, other)):
        cpu = process_time()
        start = perf_counter()
        race = run_episode(agent, env, seed, navigate=True)
        result[name] = {
            "pieces": race.pieces,
            "dug": race.dug,
            "reason": race.reason,
            "cost": race.pieces if race.won else env.piece_cap,
            "seconds": round(perf_counter() - start, 3),
            "cpu_seconds": round(process_time() - cpu, 4),
        }
    return result


def summarize(games: list[dict], opponent: str) -> dict:
    diff = [g["bore"]["cost"] - g[opponent]["cost"] for g in games]
    n = len(diff)
    summary = {
        "level": games[0]["level"], "pairs": n,
        "bore_better": sum(d < 0 for d in diff), "ties": diff.count(0),
        "mean_difference": fmean(diff),
        "paired_standard_error": stdev(diff) / n**0.5 if n > 1 else None,
    }
    for name in ("bore", opponent):
        summary[name] = {
            "clears": sum(g[name]["reason"] == "cleared" for g in games),
            "mean_cost": fmean(g[name]["cost"] for g in games),
            "cpu_ms_per_piece": 1000 * sum(g[name]["cpu_seconds"] for g in games)
                                / sum(g[name]["pieces"] for g in games),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", choices=("blockfish", "strata"), default="blockfish")
    parser.add_argument("--episodes", type=int, default=12, help="paired games per level")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--band", type=int, default=800_000_000, help="seed base before level offset")
    args = parser.parse_args()
    if args.episodes < 1 or args.workers < 1:
        parser.error("--episodes and --workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for level in (18, 100):
            pairs = [(level, args.band + level * 1000 + i) for i in range(args.episodes)]
            games = []
            for game in pool.map(partial(play, opponent=args.opponent), pairs):
                print(json.dumps(game), flush=True)
                games.append(game)
            print(json.dumps({"summary": summarize(games, args.opponent)}), flush=True)


if __name__ == "__main__":
    main()
