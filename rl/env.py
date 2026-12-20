"""Batches of cubes for training: scrambling, turning and checking thousands at once.

Cubes are (N, 54) colours, and actions are 0 to 11 as in game.rules.ACTIONS. Action a ^ 1 undoes a.
"""

import torch

from game.rules import ACTION_TURNS, SOLVED

ACTIONS = len(ACTION_TURNS)
CENTRES = [4, 13, 22, 31, 40, 49]


class Cubes:
    def __init__(self, device, seed=None):
        self.device = torch.device(device)
        self.turns = torch.as_tensor(ACTION_TURNS, device=self.device)
        self.goal = torch.tensor(SOLVED, dtype=torch.uint8, device=self.device)
        self.random = torch.Generator(self.device)
        if seed is not None:
            self.random.manual_seed(seed)

    def scrambled(self, lengths):
        """One cube per entry of `lengths`, mixed by that many random turns."""
        count = len(lengths)
        states = self.goal.repeat(count, 1)
        last = None
        for turn in range(int(lengths.max()) if count else 0):
            if last is None:
                actions = torch.randint(ACTIONS, (count,), device=self.device, generator=self.random)
            else:                                       # any action except the one that undoes the last
                actions = torch.randint(ACTIONS - 1, (count,), device=self.device, generator=self.random)
                actions += actions >= (last ^ 1)
            last = actions
            states = torch.where((turn < lengths)[:, None], self.step(states, actions), states)
        return states

    def training_batch(self, count, max_turns):
        """Scrambles of 1 to max_turns turns, mixed evenly."""
        return self.scrambled(torch.randint(1, max_turns + 1, (count,), device=self.device, generator=self.random))

    def step(self, states, actions):
        return states.gather(1, self.turns[actions])

    def expand(self, states):
        """Every cube after each of the 12 actions: (N, 54) -> (N, 12, 54)."""
        return states[:, self.turns]

    def solved(self, states):
        """Works for any leading shape. Assumes the centres haven't moved."""
        return (states == self.goal).all(-1)


def relative(states):
    """Rename colours by the face their centre is on, for cubes whose centres have moved."""
    names = torch.empty(len(states), 6, dtype=states.dtype, device=states.device)
    faces = torch.arange(6, dtype=states.dtype, device=states.device).expand(len(states), 6)
    names.scatter_(1, states[:, CENTRES].long(), faces)
    return names.gather(1, states.long())
