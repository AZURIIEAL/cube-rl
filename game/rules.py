"""The rules of the cube, with no graphics. Used by both training and the viewer.

The state is the colour at each of the 54 sticker positions, numbered like this:

               0  1  2
               3  4  5                 up
               6  7  8
  36 37 38     9 10 11    18 19 20    27 28 29
  39 40 41    12 13 14    21 22 23    30 31 32     left, front, right, back
  42 43 44    15 16 17    24 25 26    33 34 35
              45 46 47
              48 49 50                 down
              51 52 53

Every turn is the turn of one of nine circles, numbered group * 3 + ring:

  group 0 = top, 1 = left, 2 = right      ring 0 = inner, 1 = middle, 2 = outer

Directions are as seen on the circles: 0 = clockwise, 1 = anticlockwise.
"""

import math
import random

import numpy as np

CLOCKWISE, ANTICLOCKWISE = 0, 1
CIRCLE_NAMES = "UEDFSBRML"       # the standard cube name of each circle's slice
GROUP_AXIS = (1, 2, 0)           # the 3D axis each group turns around: 0 = x, 1 = y, 2 = z
SOLVED = [face for face in range(6) for _ in range(9)]  # up, front, right, back, left, down

# The agent's 12 actions, as (circle, direction). It never needs the middle circles.
ACTIONS = [(CIRCLE_NAMES.index(name), direction) for name in "UDRLFB" for direction in (0, 1)]


def _build_stickers():
    """Each position as ((x, y, z) of its cubie, outward direction). x = right, y = up, z = front."""
    layout = (
        (lambda r, c: (c - 1, 1, r - 1), (0, 1, 0)),
        (lambda r, c: (c - 1, 1 - r, 1), (0, 0, 1)),
        (lambda r, c: (1, 1 - r, 1 - c), (1, 0, 0)),
        (lambda r, c: (1 - c, 1 - r, -1), (0, 0, -1)),
        (lambda r, c: (-1, 1 - r, c - 1), (-1, 0, 0)),
        (lambda r, c: (c - 1, -1, 1 - r), (0, -1, 0)),
    )
    return [(place(r, c), normal) for place, normal in layout for r in range(3) for c in range(3)]


STICKERS = _build_stickers()


def circle_slice(circle):
    """The slice a circle turns, as (axis, layer). Inner circles are layer 1, outer are -1."""
    group, ring = divmod(circle, 3)
    return GROUP_AXIS[group], 1 - ring


def circle_at(axis, layer):
    return GROUP_AXIS.index(axis) * 3 + 1 - layer


def _build_circle(circle):
    """The 12 positions on a circle, in clockwise order."""
    axis, layer = circle_slice(circle)
    a, b = (axis + 1) % 3, (axis + 2) % 3

    def angle(i):
        place, normal = STICKERS[i]
        return math.atan2(place[b] + normal[b] / 2, place[a] + normal[a] / 2)

    on = [i for i, (place, normal) in enumerate(STICKERS) if place[axis] == layer and not normal[axis]]
    return sorted(on, key=angle, reverse=True)


CIRCLE_DOTS = [_build_circle(circle) for circle in range(9)]


def _build_turn(circle):
    """Where each position's colour comes from in a clockwise turn."""
    source = list(range(54))
    dots = CIRCLE_DOTS[circle]
    for i, dot in enumerate(dots):          # the circle slides three places along
        source[dots[(i + 3) % 12]] = dot
    axis, layer = circle_slice(circle)
    if layer:                               # inner and outer circles also spin a face
        a, b = (axis + 1) % 3, (axis + 2) % 3
        index = {sticker: i for i, sticker in enumerate(STICKERS)}
        for i, (place, normal) in enumerate(STICKERS):
            if normal[axis] == layer:
                moved = list(place)
                moved[a], moved[b] = place[b], -place[a]
                source[index[tuple(moved), normal]] = i
    return source


def _reverse(source):
    back = [0] * 54
    for to, start in enumerate(source):
        back[start] = to
    return back


# TURNS[circle][direction][position] is where that position's new colour comes from
TURNS = [(turn, _reverse(turn)) for turn in map(_build_turn, range(9))]
ACTION_TURNS = np.array([TURNS[circle][direction] for circle, direction in ACTIONS])


def is_solved(state):
    return all(len(set(state[face:face + 9])) == 1 for face in range(0, 54, 9))


class CubeGame:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        """Back to a solved cube."""
        self.state = list(SOLVED)
        self.history = []        # the player's turns, for undo
        self.trail = []          # every turn since solved, with turns that cancel removed
        self.scrambled = False

    @property
    def moves(self):
        return len(self.history)

    @property
    def solved(self):
        return is_solved(self.state)

    @property
    def over(self):
        """A scrambled cube has been solved."""
        return self.scrambled and self.solved

    def _turn(self, circle, direction):
        self.state = [self.state[i] for i in TURNS[circle][direction]]
        if self.trail and self.trail[-1] == (circle, 1 - direction):
            self.trail.pop()
        else:
            self.trail.append((circle, direction))

    def turn(self, circle, direction):
        """One quarter turn by the player."""
        self._turn(circle, direction)
        self.history.append((circle, direction))

    def step(self, action):
        """One of the agent's 12 actions. Returns True if the cube is now solved."""
        self.turn(*ACTIONS[action])
        return self.solved

    def undo(self):
        """Take back the player's last turn."""
        if self.history:
            circle, direction = self.history.pop()
            self._turn(circle, 1 - direction)

    def scramble_turns(self, count=25):
        """Random turns that never directly undo each other."""
        turns = []
        while len(turns) < count:
            circle, direction = self.rng.choice(ACTIONS)
            if not turns or turns[-1] != (circle, 1 - direction):
                turns.append((circle, direction))
        return turns

    def scramble(self, turns):
        """Mix the cube. The turns don't count as moves."""
        for circle, direction in turns:
            self._turn(circle, direction)
        self.history = []
        self.scrambled = True


def step_many(states, actions):
    """Turn many cubes at once: states (N, 54), actions (N,) from 0 to 11."""
    return np.take_along_axis(states, ACTION_TURNS[actions], axis=1)


def expand_many(states):
    """Every cube after each of the 12 actions: (N, 54) -> (N, 12, 54)."""
    return states[:, ACTION_TURNS]


def solved_many(states):
    faces = states.reshape(-1, 6, 9)
    return (faces == faces[:, :, :1]).all(axis=(1, 2))
