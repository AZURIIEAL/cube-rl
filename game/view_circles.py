"""Draws the cube as nine circles, and works out what the mouse is doing to them.

Each circle is one slice of the cube, and each sticker is a dot where two circles cross.
"""

import math

import numpy as np
import pygame

from game.rules import CIRCLE_DOTS, STICKERS, circle_at, circle_slice
from game.style import COLOURS, GOLD, HOVER, LINE, MUTED, PANEL, SS, TEXT, ink, mix

# Circle centres for the x, y and z axes, and the radius of layer 0. From the original design:
# https://github.com/AdamWhiteHat/RubiksCubeControlWpf
CENTRES = {0: (280, 260), 1: (220, 160), 2: (160, 260)}
MIDDLE, RADIUS, RING_GAP = (220, 207), 130, 30
DOT = 10.5
LABEL_ANGLE = {1: -90, 2: 150, 0: 30}   # where each group's key labels go, in degrees


def crossing(place, normal):
    """Where a sticker sits, in design units. Also works part-way through a face's spin."""
    axis = next(i for i in range(3) if normal[i])
    one, two = (i for i in range(3) if i != axis)
    (x1, y1), (x2, y2) = CENTRES[one], CENTRES[two]
    r1, r2 = RADIUS - RING_GAP * place[one], RADIUS - RING_GAP * place[two]
    dx, dy = x2 - x1, y2 - y1
    apart = math.hypot(dx, dy)
    along = (r1 * r1 - r2 * r2 + apart * apart) / (2 * apart)
    across = math.sqrt(r1 * r1 - along * along)
    x, y = x1 + along * dx / apart, y1 + along * dy / apart
    options = [(x + s * across * dy / apart, y - s * across * dx / apart) for s in (1, -1)]
    # Two circles cross twice: once for each of two opposite faces
    options.sort(key=lambda point: math.dist(point, CENTRES[axis]))
    return options[0] if normal[axis] > 0 else options[1]


HOME = [crossing(*sticker) for sticker in STICKERS]


def _angles(circle):
    """The angle of each dot on a circle, always increasing clockwise."""
    cx, cy = CENTRES[circle_slice(circle)[0]]
    angles = np.array([math.atan2(HOME[i][1] - cy, HOME[i][0] - cx) for i in CIRCLE_DOTS[circle]])
    return np.unwrap(angles)


ANGLES = [_angles(circle) for circle in range(9)]


def slid_angle(circle, index, amount):
    """The angle of a circle's dot after sliding it by `amount` quarter turns."""
    def at(i):
        return ANGLES[circle][i % 12] + math.tau * (i // 12)
    whole = math.floor(amount)
    start = index + 3 * whole
    return at(start) + (at(start + 3) - at(start)) * (amount - whole)


class CirclesView:
    def __init__(self, rect):
        self.rect = rect
        self.scale = min(rect.width, rect.height) / 490
        self.small = pygame.font.SysFont("segoeui,arial", 13 * SS, bold=True)
        self.tiny = pygame.font.SysFont("segoeui,arial", 10 * SS, bold=True)

    def to_screen(self, point):
        return (self.rect.centerx + (point[0] - MIDDLE[0]) * self.scale,
                self.rect.centery + (point[1] - MIDDLE[1]) * self.scale)

    def to_design(self, point):
        return ((point[0] - self.rect.centerx) / self.scale + MIDDLE[0],
                (point[1] - self.rect.centery) / self.scale + MIDDLE[1])

    def dots(self, turn):
        """Where every dot is now, in design units."""
        points = list(HOME)
        if not turn:
            return points
        axis, layer = circle_slice(turn.circle)
        centre, radius = CENTRES[axis], RADIUS - RING_GAP * layer
        for index, dot in enumerate(CIRCLE_DOTS[turn.circle]):
            angle = slid_angle(turn.circle, index, turn.amount)
            points[dot] = (centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle))
        if layer:
            a, b = (axis + 1) % 3, (axis + 2) % 3
            cos, sin = math.cos(turn.amount * math.pi / 2), math.sin(turn.amount * math.pi / 2)
            for dot, (place, normal) in enumerate(STICKERS):
                if normal[axis] == layer:
                    spun = list(place)
                    spun[a], spun[b] = place[a] * cos + place[b] * sin, place[b] * cos - place[a] * sin
                    points[dot] = crossing(spun, normal)
        return points

    def draw(self, canvas, state, turn, selected, hover, numbers):
        def ring(circle, colour, width):
            axis, layer = circle_slice(circle)
            pygame.draw.circle(canvas, colour, self.to_screen(CENTRES[axis]),
                               (RADIUS - RING_GAP * layer) * self.scale + width / 2, round(width))

        for circle in range(9):
            ring(circle, LINE, 1.5 * SS)
        if hover and hover[0] == "circle" and hover[1] != selected:
            ring(hover[1], HOVER, 3 * SS)
        ring(selected, mix(PANEL, GOLD, 0.25), 9 * SS)
        ring(selected, GOLD, 3 * SS)
        self._draw_labels(canvas, selected)

        radius = DOT * self.scale
        for dot, point in enumerate(self.dots(turn)):
            at, colour = self.to_screen(point), COLOURS[state[dot]]
            if hover == ("sticker", dot):
                pygame.draw.circle(canvas, TEXT, at, radius + 4 * SS)
            pygame.draw.circle(canvas, mix(colour, (0, 0, 0), 0.6), at, radius + 1.5 * SS)
            pygame.draw.circle(canvas, colour, at, radius)
            if numbers and not turn:
                image = self.tiny.render(str(dot), True, ink(colour))
                canvas.blit(image, image.get_rect(center=at))

    def _draw_labels(self, canvas, selected):
        """The keys that select each circle."""
        for circle in range(9):
            group, ring = divmod(circle, 3)
            axis, layer = circle_slice(circle)
            angle = math.radians(LABEL_ANGLE[axis])
            radius = RADIUS - RING_GAP * layer
            at = self.to_screen((CENTRES[axis][0] + radius * math.cos(angle),
                                 CENTRES[axis][1] + radius * math.sin(angle)))
            chosen = circle == selected
            box = pygame.Rect(0, 0, 30 * SS, 18 * SS)
            box.center = at
            pygame.draw.rect(canvas, GOLD if chosen else PANEL, box, border_radius=9 * SS)
            pygame.draw.rect(canvas, GOLD if chosen else LINE, box, SS, border_radius=9 * SS)
            image = self.small.render(f"{group + 1}{'QWE'[ring]}", True, PANEL if chosen else MUTED)
            canvas.blit(image, image.get_rect(center=at))

    def pick(self, point):
        """What is under the mouse: ("sticker", position), ("circle", circle) or None."""
        at = self.to_design(point)
        dot = min(range(54), key=lambda i: math.dist(HOME[i], at))
        if math.dist(HOME[dot], at) <= DOT + 3:
            return "sticker", dot
        gaps = []
        for circle in range(9):
            axis, layer = circle_slice(circle)
            gaps.append((abs(math.dist(CENTRES[axis], at) - (RADIUS - RING_GAP * layer)), circle))
        gap, circle = min(gaps)
        return ("circle", circle) if gap <= 7 else None

    def drag(self, hit, point):
        return CircleDrag(self, hit, point)


class CircleDrag:
    """Follows the mouse around a circle."""

    def __init__(self, view, hit, point):
        self.view, self.start = view, view.to_design(point)
        self.dot = hit[1] if hit[0] == "sticker" else None
        self.circle = None
        if hit[0] == "circle":
            self._hold(hit[1])

    def _angle(self, at):
        cx, cy = CENTRES[circle_slice(self.circle)[0]]
        return math.atan2(at[1] - cy, at[0] - cx)

    def _hold(self, circle):
        self.circle = circle
        self.last, self.dragged = self._angle(self.start), 0.0
        # Follow the dot that was grabbed, or the one nearest to where the line was grabbed
        index = min(range(12), key=lambda i: math.dist(HOME[CIRCLE_DOTS[circle][i]], self.start))
        home = slid_angle(circle, index, 0)
        self.amounts = np.linspace(-8, 8, 16 * 12 + 1)
        self.angles = [slid_angle(circle, index, amount) - home for amount in self.amounts]

    def _choose(self, at):
        """Of the dot's two circles, the one that runs closest to the drag direction."""
        place, normal = STICKERS[self.dot]
        move = (at[0] - self.start[0], at[1] - self.start[1])

        def match(axis):
            x, y = HOME[self.dot][0] - CENTRES[axis][0], HOME[self.dot][1] - CENTRES[axis][1]
            return abs(move[1] * x - move[0] * y) / math.hypot(x, y)
        axis = max((axis for axis in range(3) if not normal[axis]), key=match)
        return circle_at(axis, place[axis])

    def move(self, point):
        """Returns (circle, quarter turns so far), or None until the direction is clear."""
        at = self.view.to_design(point)
        if self.circle is None:
            if math.dist(at, self.start) < 5:
                return None
            self._hold(self._choose(at))
        angle = self._angle(at)
        self.dragged += (angle - self.last + math.pi) % math.tau - math.pi
        self.last = angle
        return self.circle, float(np.interp(self.dragged, self.angles, self.amounts))
