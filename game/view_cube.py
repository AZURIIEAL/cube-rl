"""Draws the 3D cube, and works out what the mouse is doing to it."""

import math

import numpy as np
import pygame

from game.rules import STICKERS, circle_at, circle_slice
from game.style import COLOURS, GOLD, HOVER, PLASTIC, SS, TEXT, ink, mix

DISTANCE = 11.0                       # from the camera to the middle of the cube, in cubies
LIGHT = np.array([0.35, 0.85, 0.55]) / np.linalg.norm([0.35, 0.85, 0.55])
CUBIES = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
NORMALS = [tuple(s if i == axis else 0 for i in range(3)) for axis in range(3) for s in (1, -1)]
STICKER_AT = {sticker: i for i, sticker in enumerate(STICKERS)}


def _rounded_square(half, corner, steps=5):
    points = []
    for quarter in range(4):
        middle = math.pi / 4 + quarter * math.pi / 2
        cx, cy = (math.copysign(half - corner, f(middle)) for f in (math.cos, math.sin))
        for k in range(steps):
            angle = (quarter + k / (steps - 1)) * math.pi / 2
            points.append((cx + corner * math.cos(angle), cy + corner * math.sin(angle)))
    return np.array(points)


def _face_shape(outline, normal, lift):
    """Place a flat outline on one side of a cubie."""
    axis = next(i for i in range(3) if normal[i])
    shape = np.zeros((len(outline), 3))
    shape[:, (axis + 1) % 3], shape[:, (axis + 2) % 3] = outline[:, 0], outline[:, 1]
    shape[:, axis] = normal[axis] * lift
    return shape


SIDES = {n: _face_shape(_rounded_square(0.5, 0.07), n, 0.5) for n in NORMALS}
LABELS = {n: _face_shape(_rounded_square(0.42, 0.12), n, 0.505) for n in NORMALS}


def spin(axis, amount):
    """The rotation for a turn of `amount` quarter turns, clockwise on the circles."""
    angle = -amount * math.pi / 2
    a, b = (axis + 1) % 3, (axis + 2) % 3
    matrix = np.eye(3)
    matrix[a, a] = matrix[b, b] = math.cos(angle)
    matrix[a, b], matrix[b, a] = -math.sin(angle), math.sin(angle)
    return matrix


class CubeView:
    def __init__(self, rect):
        self.rect = rect
        self.zoom = min(rect.width, rect.height) * 0.152 * DISTANCE
        self.font = pygame.font.SysFont("segoeui,arial", 16 * SS, bold=True)
        self.sides = []          # what was drawn, back to front, for finding the mouse
        self.reset_camera()

    def reset_camera(self):
        self.yaw, self.pitch = math.radians(-45), math.radians(32)
        self._aim()

    def orbit(self, dx, dy):
        """Look from somewhere else. The cube itself doesn't change."""
        self.yaw += dx * 0.008 / SS
        self.pitch = max(-1.5, min(1.5, self.pitch + dy * 0.008 / SS))
        self._aim()

    def _aim(self):
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        around = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        tilt = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        self.look = tilt @ around                   # world to camera; the camera looks along -z
        self.eye = self.look.T @ (0, 0, DISTANCE)   # where the camera is, in the world

    def project(self, points):
        seen = np.atleast_2d(points) @ self.look.T
        size = self.zoom / (DISTANCE - seen[:, 2])
        return np.stack([self.rect.centerx + seen[:, 0] * size, self.rect.centery - seen[:, 1] * size], axis=1)

    def draw(self, canvas, state, turn, selected, hover, numbers):
        self.sides = []
        still = np.eye(3)
        axis, layer = circle_slice(turn.circle) if turn else (1, None)
        turned = spin(axis, turn.amount) if turn else still
        chosen_axis, chosen_layer = circle_slice(selected)
        hover_axis, hover_layer = circle_slice(hover[1]) if hover and hover[0] == "circle" else (0, None)

        def depth(cubie):
            # Slices can't cut through each other, so draw whole slices from the farthest to the nearest
            centre = (turned if cubie[axis] == layer else still) @ cubie
            return -abs(cubie[axis] - self.eye[axis]), -np.linalg.norm(centre - self.eye)

        for cubie in sorted(CUBIES, key=depth):
            rotation = turned if cubie[axis] == layer else still
            plastic = PLASTIC
            if cubie[chosen_axis] == chosen_layer:
                plastic = mix(PLASTIC, GOLD, 0.75)
            elif cubie[hover_axis] == hover_layer:
                plastic = mix(PLASTIC, HOVER, 0.6)
            for normal in NORMALS:
                sticker = STICKER_AT.get((cubie, normal))
                if sticker is None and not turn:
                    continue                        # an inside wall, hidden unless a slice is turning
                facing = rotation @ normal
                if facing @ (self.eye - rotation @ (np.array(cubie) + np.array(normal) / 2)) <= 0:
                    continue                        # facing away
                shade = 0.72 + 0.28 * max(0.0, float(facing @ LIGHT))
                side = self.project((SIDES[normal] + cubie) @ rotation.T)
                pygame.draw.polygon(canvas, mix((0, 0, 0), PLASTIC if sticker is None else plastic, shade), side)
                self.sides.append((side, sticker))
                if sticker is None:
                    continue
                colour = mix((0, 0, 0), COLOURS[state[sticker]], shade)
                label = self.project((LABELS[normal] + cubie) @ rotation.T)
                pygame.draw.polygon(canvas, colour, label)
                if hover == ("sticker", sticker):
                    pygame.draw.polygon(canvas, TEXT, label, 4 * SS)
                if numbers and not turn:
                    image = self.font.render(str(sticker), True, ink(colour))
                    canvas.blit(image, image.get_rect(center=tuple(label.mean(axis=0))))

    def pick(self, point):
        """What is under the mouse: ("sticker", position) or None."""
        for side, sticker in reversed(self.sides):
            edge = np.roll(side, -1, axis=0) - side
            to = np.array(point) - side
            cross = edge[:, 0] * to[:, 1] - edge[:, 1] * to[:, 0]
            if (cross >= 0).all() or (cross <= 0).all():
                return ("sticker", sticker) if sticker is not None else None
        return None

    def drag(self, hit, point):
        return CubeDrag(self, hit, point)


class CubeDrag:
    """Pulls a sticker across the cube's face."""

    def __init__(self, view, hit, point):
        self.start = np.array(point, dtype=float)
        self.circle = None
        place, normal = STICKERS[hit[1]]
        surface = np.array(place) + np.array(normal) / 2
        self.options = []
        for axis in range(3):
            if not normal[axis]:
                # Which way, and how far, the sticker moves on screen in a clockwise quarter turn
                along = -np.cross(np.eye(3)[axis], normal)
                before, after = view.project([surface - along / 2, surface + along / 2])
                self.options.append((circle_at(axis, place[axis]), (after - before) * 1.5 * math.pi / 2))

    def move(self, point):
        """Returns (circle, quarter turns so far), or None until the direction is clear."""
        move = np.array(point) - self.start
        if self.circle is None:
            if np.hypot(*move) < 6 * SS:
                return None
            self.circle, self.pull = max(self.options, key=lambda o: abs(move @ o[1]) / np.hypot(*o[1]))
        return self.circle, float(move @ self.pull / (self.pull @ self.pull))
