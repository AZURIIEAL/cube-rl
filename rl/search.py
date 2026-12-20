"""Beam search: solve a cube by keeping many promising positions open at once.

    python -m rl.search                             score it on a range of scrambles
    python -m game.play --player ai                 watch it solve cubes
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from game.play import THINKING
from game.rules import ACTIONS as TURNS
from game.rules import TURNS as CIRCLE_TURNS
from rl.env import ACTIONS, Cubes, relative
from rl.live import MAIN_RUN, load_network
from rl.network import score


@torch.no_grad()
def beam_search(network, cubes, state, width=2000, max_turns=40, record=None):
    """Returns the actions that solve one cube (54 colours), or None if it finds no solution.

    `record` can be a list. It gets one entry per turn, for the diagrams: how many positions were
    reached, how many were new, the best guess, and the positions kept (best first).
    """
    beam = relative(torch.as_tensor(state, dtype=torch.uint8, device=cubes.device)[None])
    if cubes.solved(beam)[0]:
        return []
    keys = torch.randint(-2**62, 2**62, (54,), device=cubes.device, generator=cubes.random)

    def fingerprint(states):
        return (states.long() * keys).sum(-1)

    seen, steps = fingerprint(beam), []
    for _ in range(max_turns):
        children = cubes.expand(beam).flatten(0, 1)
        solved = cubes.solved(children).nonzero()
        if len(solved):
            return _trace(steps, solved[0, 0].item())
        prints, order = fingerprint(children).sort()
        new = torch.ones_like(prints, dtype=torch.bool)
        new[1:] = prints[1:] != prints[:-1]             # the same cube reached in two ways
        new &= ~torch.isin(prints, seen)                # a cube from an earlier turn
        picks = order[new]
        if not len(picks):
            return None
        best = score(network, children[picks]).topk(min(width, len(picks)), largest=False)
        if record is not None:
            record.append((len(children), len(picks), best.values[0].item(), children[picks[best.indices]]))
        picks = picks[best.indices]
        beam = children[picks]
        seen = torch.cat([seen, fingerprint(beam)])
        steps.append(picks)
    return None


def _trace(steps, pick):
    """Follow a solved child back to the start. Pick = parent's place in the beam * 12 + action."""
    actions = [pick % ACTIONS]
    for picks in reversed(steps):
        pick = picks[pick // ACTIONS].item()
        actions.append(pick % ACTIONS)
    return actions[::-1]


class SearchPlayer:
    """A player for game.play: finds a whole solution, then plays it one turn at a time."""

    def __init__(self, run=MAIN_RUN, width=2000):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.network, _ = load_network(run, self.device)
        self.cubes, self.width = Cubes(self.device), width
        self.worker = ThreadPoolExecutor(1)     # searching happens here, so the window stays smooth
        self.cube, self.search, self.plan = None, None, []

    def __call__(self, game):
        """The next (circle, direction), THINKING while it searches, or None if it can't solve the cube."""
        if self.plan and game.state == self.cube:
            return self._play(game)
        if self.search is None or game.state != self.cube:
            self.cube = list(game.state)
            self.search = self.worker.submit(beam_search, self.network, self.cubes, self.cube, self.width)
        if not self.search.done():
            return THINKING
        self.plan, self.search = self.search.result() or [], None
        return self._play(game) if self.plan else None

    def _play(self, game):
        circle, direction = TURNS[self.plan.pop(0)]
        self.cube = [game.state[i] for i in CIRCLE_TURNS[circle][direction]]     # what it should see next
        return circle, direction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=MAIN_RUN)
    parser.add_argument("--width", type=int, default=2000, help="positions kept open at each turn")
    parser.add_argument("--cubes", type=int, default=100, help="cubes per scramble length")
    parser.add_argument("--lengths", type=int, nargs="+", default=[8, 10, 12, 14, 16, 20, 25])
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, _ = load_network(args.run, device)
    cubes = Cubes(device, 999)
    print("Scramble   Solved   Average turns   Seconds per cube")
    for length in args.lengths:
        states = cubes.scrambled(torch.full((args.cubes,), length, device=cubes.device))
        start = time.perf_counter()
        plans = [beam_search(network, cubes, state, args.width) for state in states]
        taken = (time.perf_counter() - start) / args.cubes
        won = [len(plan) for plan in plans if plan is not None]
        average = sum(won) / len(won) if won else 0.0
        print(f"{length:>8} {len(won) / args.cubes:>8.1%} {average:>15.1f} {taken:>18.2f}", flush=True)


if __name__ == "__main__":
    main()
