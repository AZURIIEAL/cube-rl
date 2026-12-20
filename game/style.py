"""What both views share: colours, sizes and the turn in progress."""

from dataclasses import dataclass

# Everything is drawn at double size and shrunk, which smooths the edges.
SS = 2

BACKDROP, PANEL, PLASTIC = (13, 17, 28), (21, 27, 43), (9, 11, 18)
LINE, TEXT, MUTED = (84, 98, 130), (236, 241, 250), (138, 151, 178)
GOLD, HOVER = (255, 205, 96), (150, 190, 255)

# Up, front, right, back, left, down
COLOURS = ((38, 176, 92), (232, 58, 66), (242, 244, 248), (255, 142, 38), (250, 218, 60), (48, 112, 240))


@dataclass
class Turn:
    """A turn in progress. Both views draw it, which is what keeps them together."""
    circle: int
    amount: float = 0.0  # in quarter turns; above 0 is clockwise


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def ink(colour):
    """Dark or white, whichever is readable on this colour."""
    r, g, b = colour
    return (20, 24, 36) if 0.3 * r + 0.59 * g + 0.11 * b > 120 else (255, 255, 255)
