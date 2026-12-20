"""Draws many small cubes at once, with a training panel beside them."""

import math

import pygame

from game.rules import STICKERS
from game.style import BACKDROP, COLOURS, GOLD, LINE, MUTED, PANEL, PLASTIC, SS, TEXT, mix
from game.view_circles import HOME, MIDDLE

WINDOW = (1192, 712)
COLUMNS, TILE = 10, 60
LEFT, TOP, SIDE = 92, 88, 24
WON, LOST = (62, 207, 122), (214, 72, 84)


def _corner(x, y, z):
    """A point on the cube, seen from the front right and above, in cubies."""
    return (x - z) * math.cos(math.pi / 6), (x + z) * 0.5 - y


def _small_faces():
    """The outline of each of the 27 stickers that can be seen, as (position, corners)."""
    faces = []
    for i, (place, normal) in enumerate(STICKERS):
        if sum(normal) < 0:
            continue
        a, b = (axis for axis in range(3) if not normal[axis])
        corners = []
        for da, db in ((-0.42, -0.42), (0.42, -0.42), (0.42, 0.42), (-0.42, 0.42)):
            point = [p + n / 2 for p, n in zip(place, normal)]
            point[a] += da
            point[b] += db
            corners.append(_corner(*point))
        faces.append((i, corners))
    return faces


FACES = _small_faces()
OUTLINE = [_corner(*p) for p in ((-1.5, 1.5, -1.5), (1.5, 1.5, -1.5), (1.5, -1.5, -1.5), (1.5, -1.5, 1.5),
                                 (-1.5, -1.5, 1.5), (-1.5, 1.5, 1.5))]


class GridView:
    """`cells` are (state, result, caption); result is "won", "lost" or None while it's being solved."""

    def __init__(self):
        self.window = pygame.display.set_mode(WINDOW)
        pygame.display.set_caption("Cube training")
        self.canvas = pygame.Surface([d * SS for d in WINDOW])
        font = lambda px, bold=False: pygame.font.SysFont("segoeui,arial", px * SS, bold=bold)
        self.tiny, self.caption, self.small, self.medium = font(10), font(10, True), font(14), font(24, True)
        self.circles = False
        self._drawn = {}     # what each tile shows now, so only tiles that changed are redrawn
        self._frame = None
        self.tiles = pygame.Surface((COLUMNS * TILE * SS, COLUMNS * TILE * SS))
        self.tiles.fill(BACKDROP)

    def redraw(self):
        """Something else used the window, so draw everything next time."""
        self._frame = None

    def cell_at(self, point):
        column, row = (point[0] - LEFT) // TILE, (point[1] - TOP) // TILE
        return row * COLUMNS + column if 0 <= column < COLUMNS and 0 <= row < COLUMNS else None

    def _text(self, font, text, colour, surface=None, **anchor):
        image = font.render(text, True, colour)
        (surface or self.canvas).blit(image, image.get_rect(**anchor))

    def _draw_tile(self, index, state, result, caption):
        row, column = divmod(index, COLUMNS)
        box = pygame.Rect(column * TILE * SS, row * TILE * SS, TILE * SS, TILE * SS)
        self.tiles.fill(BACKDROP, box)
        tile = box.inflate(-4 * SS, -4 * SS)
        edge = {"won": WON, "lost": LOST}.get(result)
        pygame.draw.rect(self.tiles, mix(PANEL, edge, 0.22) if edge else PANEL, tile, border_radius=7 * SS)
        if edge:
            pygame.draw.rect(self.tiles, edge, tile, 2 * SS, border_radius=7 * SS)
        x, y = tile.centerx, tile.top + 21 * SS
        if self.circles:
            size = 0.092 * SS
            for dot, (dx, dy) in enumerate(HOME):
                at = x + (dx - MIDDLE[0]) * size, y + (dy - MIDDLE[1]) * size
                pygame.draw.circle(self.tiles, COLOURS[state[dot]], at, 1.5 * SS)
        else:
            size = 5.9 * SS
            pygame.draw.polygon(self.tiles, PLASTIC, [(x + px * size, y + py * size) for px, py in OUTLINE])
            for sticker, corners in FACES:
                pygame.draw.polygon(self.tiles, COLOURS[state[sticker]],
                                    [(x + px * size, y + py * size) for px, py in corners])
        self._text(self.caption, caption, TEXT if edge else MUTED, self.tiles, center=(x, tile.bottom - 9 * SS))

    def draw(self, cells, rows, stats, message, speed, shown=True):
        """`rows` holds the scramble length of each row of ten."""
        changed = False
        if shown:
            for index, cell in enumerate(cells):
                key = (tuple(cell[0]), cell[1], cell[2], self.circles)
                if self._drawn.get(index) != key:
                    self._drawn[index], changed = key, True
                    self._draw_tile(index, *cell)
        frame = (tuple(rows), repr(stats), message, speed, shown, self.circles)
        if not changed and frame == self._frame:
            return
        self._frame = frame

        self.canvas.fill(BACKDROP)
        self._text(self.medium, "CUBES IN TRAINING", TEXT, midleft=(SIDE * SS, 30 * SS))
        self._text(self.small, message, GOLD, midleft=(SIDE * SS, 60 * SS))
        if shown and cells:
            self.canvas.blit(self.tiles, (LEFT * SS, TOP * SS))
            for row, length in enumerate(rows):
                y = (TOP + (row + 0.5) * TILE) * SS
                self._text(self.small, str(length), TEXT, midright=((LEFT - 10) * SS, y - 7 * SS))
                self._text(self.tiny, "turn mix" if length == 1 else "turns mix", MUTED,
                           midright=((LEFT - 10) * SS, y + 9 * SS))
        else:
            middle = (LEFT + COLUMNS * TILE / 2) * SS, WINDOW[1] / 2 * SS
            self._text(self.medium, "View is off" if cells else "Waiting for training", MUTED, center=middle)
            if cells:
                self._text(self.small, "Training carries on. Press V to show the cubes.", MUTED,
                           center=(middle[0], middle[1] + 34 * SS))
        self._draw_panel(stats, speed)
        pygame.transform.smoothscale(self.canvas, WINDOW, self.window)
        pygame.display.flip()

    def _draw_panel(self, stats, speed):
        left = LEFT + COLUMNS * TILE + SIDE
        box = pygame.Rect(left * SS, TOP * SS, (WINDOW[0] - left - SIDE) * SS, COLUMNS * TILE * SS)
        pygame.draw.rect(self.canvas, PANEL, box, border_radius=18 * SS)
        x, right, y = box.left + 24 * SS, box.right - 24 * SS, box.top + 22 * SS
        if stats:
            y = self._draw_stats(stats, x, right, y)
        keys = ("Click a cube  see it large", "C  cubes or circles", "V  view off or on",
                f"+ −  speed ({speed:g} turns/s)", "Esc  close (training carries on)")
        for i, line in enumerate(reversed(keys)):
            self._text(self.small, line, MUTED, midleft=(x, box.bottom - (24 + i * 21) * SS))

    def _draw_stats(self, stats, x, right, y):
        self._text(self.small, f"Run '{stats['run']}': {stats['status']}", MUTED, topleft=(x, y))
        minutes = stats["minutes"]
        done = stats["seconds"] / 60 / minutes if minutes else stats["step"] / stats["steps"]
        title = f"Step {stats['step']:,}" + ("" if minutes else f" / {stats['steps']:,}")
        self._text(self.medium, title, TEXT, topleft=(x, y + 20 * SS))
        self._meter(x, right, y + 62 * SS, done, GOLD)
        clock = "{}:{:02d}".format(*divmod(int(stats["seconds"]), 60)) + (f" of {minutes:g}:00" if minutes else "")
        rows = (("Training time", clock), ("Cubes trained on", f"{stats['cubes']:,}"),
                ("Loss", "-" if stats["loss"] is None else f"{stats['loss']:.4f}"))
        for i, (name, value) in enumerate(rows):
            at = y + (88 + i * 25) * SS
            self._text(self.small, name, MUTED, midleft=(x, at))
            self._text(self.small, value, TEXT, midright=(right, at))
        y += 172 * SS
        self._text(self.small, "Solved in the last test, by scramble length", TEXT, topleft=(x, y))
        for i, (length, share, _) in enumerate(stats["exam"]):
            at = y + (38 + i * 22) * SS
            self._text(self.small, str(length), MUTED, midright=(x + 20 * SS, at))
            self._meter(x + 34 * SS, right - 54 * SS, at - 3 * SS, share, WON)
            self._text(self.small, f"{share:.0%}", TEXT, midright=(right, at))
        if not stats["exam"]:
            self._text(self.small, "No test yet", MUTED, topleft=(x, y + 28 * SS))
        return y

    def _meter(self, left, right, top, share, colour):
        bar = pygame.Rect(left, top, right - left, 6 * SS)
        pygame.draw.rect(self.canvas, mix(PANEL, LINE, 0.45), bar, border_radius=3 * SS)
        bar.width = int(bar.width * min(1.0, share))
        if bar.width:
            pygame.draw.rect(self.canvas, colour, bar, border_radius=3 * SS)
