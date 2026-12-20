"""Score a trained network: how many scrambled cubes does it solve?

    python -m rl.evaluate
    python -m rl.evaluate --run ten-mlp --max-turns 10 --cubes 2000

No search: it always takes the turn that leads to the best-scoring cube.
"""

import argparse

import torch

from rl.env import ACTIONS, Cubes
from rl.live import MAIN_RUN, load_network
from rl.network import score


def best_actions(network, cubes, states):
    """The turn that leads to the lowest score, for each cube. A turn that solves it always wins."""
    children = cubes.expand(states)
    scores = score(network, children.flatten(0, 1)).view(-1, ACTIONS)
    return scores.masked_fill(cubes.solved(children), -torch.inf).argmin(1)


def move_limit(length):
    """How many turns a cube gets before it counts as failed."""
    return 2 * length + 4


def solve(network, cubes, states, limit):
    """Returns how many turns each cube took, or -1 if it wasn't solved within the limit."""
    taken = torch.where(cubes.solved(states), 0, -1)
    for turn in range(1, limit + 1):
        left = (taken < 0).nonzero().squeeze(1)
        if not len(left):
            break
        moved = cubes.step(states[left], best_actions(network, cubes, states[left]))
        states = states.index_copy(0, left, moved)
        taken[left[cubes.solved(moved)]] = turn
    return taken


def exam_lengths(max_turns):
    """Up to 10 scramble lengths, spread evenly from 1 to max_turns."""
    rows = min(10, max_turns)
    return [round(1 + i * (max_turns - 1) / max(1, rows - 1)) for i in range(rows)]


def exam(network, max_turns, count, device, seed=12345):
    """[(scramble length, share solved, average turns)] on the same cubes every time."""
    cubes, results = Cubes(device, seed), []
    for length in exam_lengths(max_turns):
        states = cubes.scrambled(torch.full((count,), length, device=cubes.device))
        taken = solve(network, cubes, states, move_limit(length))
        won = taken[taken >= 0].float()
        results.append((length, len(won) / count, won.mean().item() if len(won) else 0.0))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=MAIN_RUN)
    parser.add_argument("--max-turns", type=int, help="longest scramble (default: what it trained on)")
    parser.add_argument("--cubes", type=int, default=1000, help="cubes per scramble length")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, saved = load_network(args.run, device)
    print(f"Run '{args.run}' ({saved['net']}) after {saved['stats']['step']:,} steps")
    print("Scramble   Solved   Average turns")
    for length, share, turns in exam(network, args.max_turns or saved["stats"]["max_turns"], args.cubes, device, 999):
        print(f"{length:>8} {share:>8.1%} {turns:>15.1f}")


if __name__ == "__main__":
    main()
