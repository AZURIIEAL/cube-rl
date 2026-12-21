"""The window: the circles and the 3D cube side by side, drawn from the same state."""

import pygame

from game.rules import CIRCLE_NAMES
from game.style import BACKDROP, GOLD, LINE, MUTED, PANEL, SS, TEXT
from game.view_circles import CirclesView
from game.view_cube import CubeView

SIDE, MARGIN, HUD, FOOT = 560, 24, 78, 74
GROUPS, RINGS = ("top", "left", "right"), ("inner", "middle", "outer")
KEYS = ("1 2 3  group", "Q W E  circle", "← →  turn", "S  scramble", "Z  undo", "R  reset",
        "N  numbers", "C  camera", "+ −  speed", "Esc  quit")
BOT_KEYS = ("M  scramble by hand", "Enter  start", "Space  pause", *KEYS[:-3], *KEYS[-2:])
HINT = "→ clockwise    ← anticlockwise    or drag either view"


class View:
    def __init__(self, label, keys=KEYS, hint=HINT):
        self.label, self.keys, self.hint = label, "      ".join(keys), hint
        self.window_size = (2 * SIDE + 3 * MARGIN, HUD + SIDE + FOOT)
        self.window = pygame.display.set_mode(self.window_size)
        pygame.display.set_caption("Cube")
        self.canvas = pygame.Surface([d * SS for d in self.window_size])
        font = lambda px, bold=False: pygame.font.SysFont("segoeui,arial", px * SS, bold=bold)
        self.small, self.medium = font(14), font(24, True)
        self.panels = [pygame.Rect((MARGIN + i * (SIDE + MARGIN)) * SS, HUD * SS, SIDE * SS, SIDE * SS)
                       for i in (0, 1)]
        self.button = pygame.Rect(0, 0, 160 * SS, 36 * SS)
        self.button.midright = (self.panels[1].right - 80 * SS, 40 * SS)
        self.circles, self.cube = CirclesView(self.panels[0]), CubeView(self.panels[1])

    @staticmethod
    def scaled(point):
        """From window pixels to canvas pixels."""
        return point[0] * SS, point[1] * SS

    def view_at(self, point):
        """The view under a window position, or None."""
        for panel, view in zip(self.panels, (self.circles, self.cube)):
            if panel.collidepoint(self.scaled(point)):
                return view
        return None

    def on_button(self, point):
        return self.button.collidepoint(self.scaled(point))

    def _text(self, font, text, color, **anchor):
        image = font.render(text, True, color)
        self.canvas.blit(image, image.get_rect(**anchor))

    def draw(self, game, turn, selected, hover, speed, status, numbers=False, button=None):
        self.canvas.fill(BACKDROP)
        left, right, middle = self.panels[0].left, self.panels[1].right, 40 * SS
        self._text(self.medium, "CUBE", TEXT, midleft=(left, middle - 11 * SS))
        self._text(self.small, f"{self.label}  ·  {speed:g} turns/s", MUTED, midleft=(left, middle + 15 * SS))
        self._text(self.medium, status, GOLD, center=(self.canvas.get_width() // 2, middle))
        self._text(self.small, "MOVES", MUTED, midright=(right, middle - 17 * SS))
        self._text(self.medium, str(game.moves), TEXT, midright=(right, middle + 9 * SS))

        if button:
            pygame.draw.rect(self.canvas, PANEL, self.button, border_radius=10 * SS)
            pygame.draw.rect(self.canvas, LINE, self.button, SS, border_radius=10 * SS)
            self._text(self.small, button, TEXT, center=self.button.center)

        for panel, view in zip(self.panels, (self.circles, self.cube)):
            pygame.draw.rect(self.canvas, PANEL, panel, border_radius=18 * SS)
            view.draw(self.canvas, game.state, turn, selected, hover, numbers)

        group, ring = divmod(selected, 3)
        foot = (HUD + SIDE) * SS
        self._text(self.small, f"Selected: {GROUPS[group]} group, {RINGS[ring]} circle ({CIRCLE_NAMES[selected]})",
                   GOLD, midleft=(left, foot + 22 * SS))
        self._text(self.small, self.hint, MUTED, midright=(right, foot + 22 * SS))
        self._text(self.small, self.keys, MUTED, midleft=(left, foot + 50 * SS))
        pygame.transform.smoothscale(self.canvas, self.window_size, self.window)
        pygame.display.flip()
