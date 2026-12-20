"""Watch 100 test cubes being solved by a network while it trains.

    python -m rl.watch                    watch the main run
    python -m rl.watch --run ten-mlp      watch another run

Open and close this whenever you like: it's separate from training. The cubes are new
scrambles, not the training batches, which are only scored once and thrown away.

Click: see one cube large   C: cubes or circles   V: view off/on   +/-: speed   Esc: back or close
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pygame
import torch

from game.rules import ACTIONS
from game.style import Turn
from game.view import View
from game.view_grid import COLUMNS, GridView
from rl.env import ACTIONS as ACTION_COUNT
from rl.env import Cubes
from rl.evaluate import exam_lengths, move_limit
from rl.live import MAIN_RUN, LiveNetwork
from rl.network import score

CUBES = COLUMNS * COLUMNS
REST = 2.0  # seconds to look at the results before the next round


@dataclass
class Shown:
    """The parts of a game that the large view draws."""
    state: list
    moves: int


def think(network, cubes, states):
    """Each cube's next turn, and its estimated turns left now."""
    children = cubes.expand(states)
    together = torch.cat([states, children.flatten(0, 1)])
    scores = score(network, together, chunk=1024)
    after = scores[len(states):].view(-1, ACTION_COUNT).masked_fill(cubes.solved(children), -torch.inf)
    return after.argmin(1), scores[:len(states)]


class Show:
    """Rounds of 100 cubes, each solved as far as the newest network can."""

    def __init__(self, live, speed=2.0, seed=None):
        self.live, self.speed = live, speed
        self.cubes = Cubes("cpu", seed)
        self.worker = ThreadPoolExecutor(1)     # thinking happens here, so the window stays smooth
        self.states = None
        self.step = 0

    def start(self):
        """A new round with the newest network. Needs at least one snapshot."""
        self.network, self.step = self.live.network, self.live.stats["step"]
        options = exam_lengths(self.live.stats["max_turns"])
        self.rows = [options[row * len(options) // COLUMNS] for row in range(COLUMNS)]
        self.lengths = torch.tensor(self.rows).repeat_interleave(COLUMNS)
        self.limits = torch.tensor([move_limit(int(n)) for n in self.lengths])
        self.states = self.cubes.scrambled(self.lengths)
        self.taken = torch.zeros(CUBES, dtype=torch.long)
        self.guesses = torch.full((CUBES,), float("nan"))
        self.before, self.actions = self.states, torch.full((CUBES,), -1)
        self.progress, self.rest = 1.0, 0.0
        self._judge()
        self._think()

    def _judge(self):
        self.won = self.cubes.solved(self.states)
        self.lost = ~self.won & (self.taken >= self.limits)
        self.active = (~self.won & ~self.lost).nonzero().squeeze(1)

    def _think(self):
        self.thought = None
        if len(self.active):
            self.thought = self.worker.submit(think, self.network, self.cubes, self.states[self.active])

    def update(self, dt):
        self.live.refresh()
        if self.states is None:
            if self.live.network:
                self.start()
            return
        self.progress = min(1.0, self.progress + dt * self.speed)
        if self.progress < 1.0:
            return
        if self.thought is None:
            self.rest += dt
            if self.rest >= REST:
                self.start()
        elif self.thought.done():
            actions, guesses = self.thought.result()
            self.guesses[self.active] = guesses
            self.before, self.actions = self.states, torch.full((CUBES,), -1)
            self.actions[self.active] = actions
            self.states = self.states.index_copy(0, self.active, self.cubes.step(self.states[self.active], actions))
            self.taken[self.active] += 1
            self._judge()
            self._think()
            self.progress = 0.0

    def cells(self):
        if self.states is None:
            return []
        cells = []
        for state, won, lost, taken, guess in zip(self.states.tolist(), self.won.tolist(), self.lost.tolist(),
                                                  self.taken.tolist(), self.guesses.tolist()):
            caption = (f"{taken} turn{'' if taken == 1 else 's'}" if won else "gave up" if lost
                       else "" if guess != guess else f"guess {max(0.0, guess):.1f}")
            cells.append((state, "won" if won else "lost" if lost else None, caption))
        return cells

    def message(self):
        if self.states is None:
            return "Waiting for the first network"
        return (f"This round: {int(self.won.sum())} of {CUBES} solved, {int(self.lost.sum())} gave up"
                f"  ·  network from step {self.step:,}")

    def large(self, index):
        """One cube for the large view: its game, the turn in progress and a message."""
        action, taken = int(self.actions[index]), int(self.taken[index])
        if action >= 0 and self.progress < 1.0:
            circle, direction = ACTIONS[action]
            turn = Turn(circle, self.progress * (1 - 2 * direction))
            return Shown(self.before[index].tolist(), taken - 1), turn, ""
        status = "Solved!" if self.won[index] else "Gave up" if self.lost[index] else ""
        return Shown(self.states[index].tolist(), taken), None, status


class Watcher:
    """Connects the input, the show and the two ways of looking at it."""

    def __init__(self, live, speed=2.0, seed=None):
        self.show = Show(live, speed, seed)
        self.grid = GridView()
        self.close_up = View("One of the test cubes", keys=("Esc or click  back to all cubes", "+ −  speed"), hint="")
        self.focus, self.shown, self.selected = None, True, 0

    def handle(self, event):
        """Returns False when the window should close."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.focus is not None:
                self.focus = None
            elif self.shown and self.show.states is not None:
                self.focus = self.grid.cell_at(event.pos)
            self.grid.redraw()
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                if self.focus is None:
                    return False
                self.focus = None
                self.grid.redraw()
            elif event.key == pygame.K_c:
                self.grid.circles = not self.grid.circles
            elif event.key == pygame.K_v:
                self.shown, self.focus = not self.shown, None
                self.grid.redraw()
            elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.show.speed = min(20, self.show.speed + 1)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.show.speed = max(1, self.show.speed - 1)
        return True

    def update(self, dt):
        if self.shown:
            self.show.update(dt)
        else:
            self.show.live.refresh()  # the numbers stay up to date, but nothing is solved

    def draw(self):
        if self.focus is None:
            self.grid.draw(self.show.cells(), self.show.rows if self.show.states is not None else [],
                           self.show.live.stats, self.show.message(), self.show.speed, self.shown)
            return
        game, turn, status = self.show.large(self.focus)
        if turn:
            self.selected = turn.circle
        self.close_up.draw(game, turn, self.selected, None, self.show.speed, status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=MAIN_RUN)
    parser.add_argument("--speed", type=float, default=2.0, help="turns per second")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be above 0")
    torch.set_num_threads(2)  # leave the processor to training
    pygame.init()
    watcher = Watcher(LiveNetwork(args.run), args.speed)
    ticker = pygame.time.Clock()
    while True:
        dt = min(ticker.tick(60 if watcher.focus is not None else 30) / 1000, 0.1)
        for event in pygame.event.get():
            if not watcher.handle(event):
                return
        watcher.update(dt)
        watcher.draw()


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()
