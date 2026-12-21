"""Drives the real window with simulated input, without showing it."""

import math
import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import numpy as np
import pygame
import pytest

from game.play import Session, make_player
from game.rules import CIRCLE_DOTS, STICKERS, TURNS, CubeGame, circle_slice
from game.style import SS, Turn
from game.view import View
from game.view_circles import ANGLES, CENTRES, HOME, RADIUS, RING_GAP
from game.view_cube import spin


@pytest.fixture
def session():
    pygame.init()
    session = Session(CubeGame(seed=3), View("Test"))
    session.draw()
    return session


def finish(session, seconds=20.0):
    for _ in range(int(seconds * 60)):
        session.update(1 / 60)
        if not session.busy:
            return


def press(session, key):
    session.handle(pygame.event.Event(pygame.KEYDOWN, key=key))


def drag(session, points):
    """Drag through window positions and let go."""
    session.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=points[0]))
    for before, after in zip(points, points[1:]):
        session.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=after,
                                          rel=(after[0] - before[0], after[1] - before[1])))
    session.draw()
    session.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=points[-1]))
    finish(session)


def turned(circle, direction):
    game = CubeGame()
    game.turn(circle, direction)
    return game.state


def path_for(view, dot, circle, amount, steps=24):
    """Window positions a dot passes through in a turn."""
    points = []
    for k in range(steps + 1):
        x, y = view.to_screen(view.dots(Turn(circle, amount * k / steps))[dot])
        points.append((x / SS, y / SS))
    return points


def test_dots_run_clockwise_round_every_circle():
    for circle in range(9):
        axis, layer = circle_slice(circle)
        assert (np.diff(ANGLES[circle]) > 0).all()
        assert ANGLES[circle][-1] - ANGLES[circle][0] < math.tau
        for dot in CIRCLE_DOTS[circle]:
            assert math.dist(HOME[dot], CENTRES[axis]) == pytest.approx(RADIUS - RING_GAP * layer)


@pytest.mark.parametrize("circle", range(9))
@pytest.mark.parametrize("direction", (0, 1))
def test_both_drawings_end_a_turn_where_the_rules_say(session, circle, direction):
    amount = 1 - 2 * direction
    dots = session.view.circles.dots(Turn(circle, amount))
    axis, layer = circle_slice(circle)
    for to, start in enumerate(TURNS[circle][direction]):
        assert dots[start] == pytest.approx(HOME[to], abs=1e-6)
        place, normal = STICKERS[start]
        matrix = spin(axis, amount) if place[axis] == layer else np.eye(3)
        assert tuple(np.round(matrix @ place)) == STICKERS[to][0]
        assert tuple(np.round(matrix @ normal)) == STICKERS[to][1]


@pytest.mark.parametrize("circle", range(9))
@pytest.mark.parametrize("direction", (0, 1))
def test_keys(session, circle, direction):
    press(session, (pygame.K_1, pygame.K_2, pygame.K_3)[circle // 3])
    press(session, (pygame.K_q, pygame.K_w, pygame.K_e)[circle % 3])
    press(session, (pygame.K_RIGHT, pygame.K_LEFT)[direction])
    finish(session)
    assert session.selected == circle
    assert session.game.state == turned(circle, direction)


@pytest.mark.parametrize("circle", range(9))
def test_dragging_every_dot(session, circle):
    for dot in CIRCLE_DOTS[circle]:
        for direction in (0, 1):
            session.reset()
            drag(session, path_for(session.view.circles, dot, circle, 1 - 2 * direction))
            assert session.game.state == turned(circle, direction), (dot, direction)


@pytest.mark.parametrize("circle", range(9))
def test_dragging_every_sticker_on_the_cube(session, circle):
    tried = 0
    cube = session.view.cube
    for yaw, pitch in ((0, 0), (math.pi, -1.1)):  # the usual view, then from behind and below
        cube.reset_camera()
        cube.orbit(yaw * SS / 0.008, pitch * SS / 0.008)
        for sticker in CIRCLE_DOTS[circle]:
            for direction in (0, 1):
                session.reset()
                session.draw()
                # Swipe straight across the face, the way the slice turns, for about three quarters of a turn
                place, normal = STICKERS[sticker]
                surface = np.array(place) + np.array(normal) / 2
                swipe = spin(circle_slice(circle)[0], 1 - 2 * direction) @ normal
                (x, y), (x2, y2) = cube.project([surface, surface + swipe * 0.1]) / SS
                if cube.pick((x * SS, y * SS)) != ("sticker", sticker):
                    continue  # on the far side
                drag(session, [(x + (x2 - x) * k, y + (y2 - y) * k) for k in range(19)])
                assert session.game.state == turned(circle, direction), (sticker, direction)
                tried += 1
    assert tried == 24


def test_short_drag_springs_back(session):
    drag(session, path_for(session.view.circles, 10, 0, 0.3))
    assert session.game.solved and session.game.moves == 0 and not session.busy


def test_dragging_a_line_for_a_half_turn(session):
    view, (cx, cy) = session.view.circles, CENTRES[circle_slice(0)[0]]
    start = (ANGLES[0][0] + ANGLES[0][1]) / 2
    path = []
    for angle in np.linspace(start, start + ANGLES[0][6] - ANGLES[0][0], 40):
        x, y = view.to_screen((cx + 100 * math.cos(angle), cy + 100 * math.sin(angle)))
        path.append((x / SS, y / SS))
    assert view.pick(session.view.scaled(path[0])) == ("circle", 0)
    drag(session, path)
    assert session.game.history == [(0, 0), (0, 0)]


def test_orbiting_changes_only_the_camera(session):
    before, panel = session.view.cube.yaw, session.view.panels[1]
    x, y = panel.left // SS + 10, panel.top // SS + 10
    drag(session, [(x, y), (x + 50, y + 20)])
    assert session.view.cube.yaw != before and session.game.moves == 0


def test_scramble_undo_and_keys_while_busy(session):
    press(session, pygame.K_s)
    session.update(1 / 60)
    press(session, pygame.K_RIGHT)  # ignored during a scramble
    press(session, pygame.K_s)
    finish(session)
    assert len(session.game.trail) == 25 and session.game.moves == 0 and session.game.scrambled
    mixed = list(session.game.state)
    press(session, pygame.K_RIGHT)
    press(session, pygame.K_RIGHT)  # waits for the first
    finish(session)
    assert session.game.moves == 2
    for _ in range(3):
        press(session, pygame.K_z)
        finish(session)
    assert session.game.state == mixed


def test_keys_and_reset_during_a_drag(session):
    path = path_for(session.view.circles, 10, 0, 0.8)
    session.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=path[0]))
    for point in path[1:]:
        session.handle(pygame.event.Event(pygame.MOUSEMOTION, pos=point, rel=(0, 0)))
    press(session, pygame.K_RIGHT)
    press(session, pygame.K_s)
    session.update(1 / 60)
    assert session.turn.amount == pytest.approx(0.8, abs=0.01)  # still held by the mouse
    press(session, pygame.K_r)
    session.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=path[-1]))
    finish(session)
    assert session.game.moves == 0 and session.game.solved and not session.busy


def test_undo_bot_solves(session):
    session.choose = make_player("undo")
    for _ in range(60 * 60):
        session.update(1 / 60)
        if session.game.over and not session.scrambling:
            break
    assert session.game.over and session.game.moves == 25


def test_a_bot_that_gives_up_gets_a_new_cube(session):
    session.choose = lambda game: None
    statuses = []
    for _ in range(60 * 10):
        session.update(1 / 60)
        statuses.append(session.status())
    gave_up = statuses.index("Gave up on this one")
    assert "Scrambling" in statuses[gave_up:]


def solve_with_bot(session):
    for _ in range(60 * 60):
        session.update(1 / 60)
        if session.game.over and session.arranging:
            return


def test_scrambling_by_hand_then_starting_the_bot(session):
    session.choose = make_player("undo")
    press(session, pygame.K_m)
    for _ in range(60 * 3):
        session.update(1 / 60)
    assert session.game.solved and not session.busy     # the bot waits
    press(session, pygame.K_RETURN)
    session.update(1 / 60)
    assert session.arranging                            # nothing to solve yet

    press(session, pygame.K_RIGHT)
    press(session, pygame.K_w)
    press(session, pygame.K_RIGHT)                      # a middle circle
    press(session, pygame.K_RETURN)                     # Start waits for both turns
    solve_with_bot(session)
    assert session.game.over and session.game.moves == 2
    assert session.status() == "Solved in 2 moves!"

    drag(session, path_for(session.view.circles, 10, 0, 1))     # turning it begins a new scramble
    assert session.game.moves == 1 and session.arranging
    x, y = session.view.button.center
    drag(session, [(x // SS, y // SS)])                 # click Start
    solve_with_bot(session)
    assert session.game.over and session.game.moves == 1


def test_player_cannot_turn_while_the_bot_solves(session):
    session.choose, session.manual = lambda game: "thinking", True
    session.reset()
    press(session, pygame.K_RIGHT)
    finish(session)
    press(session, pygame.K_RETURN)
    session.update(1 / 60)
    mixed = list(session.game.state)
    press(session, pygame.K_RIGHT)
    drag(session, path_for(session.view.circles, 10, 0, 1))
    assert session.game.state == mixed and session.status() == "Thinking..."
    press(session, pygame.K_SPACE)
    press(session, pygame.K_r)
    assert session.arranging and session.game.solved and not session.paused


def test_a_hand_scramble_stays_when_the_bot_gives_up(session):
    session.choose, session.manual = lambda game: None, True
    session.reset()
    press(session, pygame.K_RIGHT)
    press(session, pygame.K_RETURN)
    for _ in range(60 * 3):
        session.update(1 / 60)
    assert session.arranging and session.game.state == turned(0, 0)
    assert session.status() == "Gave up on this one"
    press(session, pygame.K_m)
    session.update(1 / 60)
    assert not session.manual and session.scrambling
