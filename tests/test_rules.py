import numpy as np
import pytest

from game.rules import (ACTIONS, CIRCLE_DOTS, CIRCLE_NAMES, SOLVED, STICKERS, TURNS, CubeGame, expand_many,
                        is_solved, solved_many, step_many)

# Standard notation is clockwise looking at the face, so D, L and B look anticlockwise on the circles
MOVES = {name: (CIRCLE_NAMES.index(name), int(name in "DLB")) for name in "URFDLB"}


def play(game, text):
    for move in text.split():
        circle, direction = MOVES[move[0]]
        if move.endswith("'"):
            direction = 1 - direction
        for _ in range(2 if move.endswith("2") else 1):
            game.turn(circle, direction)


def order(text):
    """How many times a sequence repeats before the cube is back to the start."""
    game, count = CubeGame(), 0
    while True:
        play(game, text)
        count += 1
        if game.state == SOLVED:
            return count


def test_every_dot_is_on_two_circles():
    dots = [dot for circle in CIRCLE_DOTS for dot in circle]
    assert all(len(circle) == 12 for circle in CIRCLE_DOTS)
    assert all(dots.count(i) == 2 for i in range(54))


@pytest.mark.parametrize("circle", range(9))
def test_four_turns_cancel_out(circle):
    game = CubeGame()
    for turn in range(4):
        game.turn(circle, 0)
        assert (game.state == SOLVED) == (turn == 3)
    game.turn(circle, 0)
    game.turn(circle, 1)
    assert game.state == SOLVED


def test_known_turns():
    game = CubeGame()
    play(game, "U")  # the front's top row comes from the right
    assert game.state[9:12] == [2, 2, 2] and game.state[36:39] == [1, 1, 1]
    game.reset()
    play(game, "R")  # the top's right column comes from the front
    assert [game.state[i] for i in (2, 5, 8)] == [1, 1, 1]
    game.reset()
    play(game, "F")  # the right's left column comes from the top
    assert [game.state[i] for i in (18, 21, 24)] == [0, 0, 0]


def test_known_sequence_lengths():
    """These are well known for a real cube."""
    assert order("R U R' U'") == 6
    assert order("R U") == 105
    assert order("R U2 D' B D'") == 1260


def test_pieces_stay_whole():
    """The stickers of a corner or edge always move together."""
    cubie = [place for place, _ in STICKERS]
    for turns in TURNS:
        for source in turns:
            for i in range(54):
                for j in range(54):
                    assert (cubie[i] == cubie[j]) == (cubie[source[i]] == cubie[source[j]])


def test_scramble_undo_and_trail():
    game = CubeGame(seed=1)
    game.scramble(game.scramble_turns(25))
    mixed = list(game.state)
    assert not game.solved and game.moves == 0
    game.turn(4, 0)
    game.turn(0, 1)
    assert game.moves == 2
    game.undo()
    game.undo()
    game.undo()  # nothing left: the scramble itself can't be undone
    assert game.state == mixed and game.moves == 0
    while game.trail:
        circle, direction = game.trail[-1]
        game.turn(circle, 1 - direction)
    assert game.over


def test_turning_the_whole_cube_still_counts_as_solved():
    game = CubeGame()
    for circle in (0, 1, 2):
        game.turn(circle, 0)
    assert game.state != SOLVED and game.solved


def test_many_cubes_match_one():
    rng = np.random.default_rng(0)
    games = [CubeGame() for _ in range(50)]
    states = np.tile(np.array(SOLVED, dtype=np.uint8), (50, 1))
    for _ in range(20):
        actions = rng.integers(0, len(ACTIONS), 50)
        children = expand_many(states)
        states = step_many(states, actions)
        assert (children[np.arange(50), actions] == states).all()
        for game, action in zip(games, actions):
            game.step(action)
    assert (states == [game.state for game in games]).all()
    assert solved_many(states).tolist() == [is_solved(game.state) for game in games]
    assert solved_many(np.array([SOLVED])).all()
