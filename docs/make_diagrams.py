"""Draws the animated diagrams in the READMEs.

    python docs/make_diagrams.py               rewrites docs/diagrams/*.svg
    python docs/make_diagrams.py --refresh     first collects new examples from the trained network

The SVGs use CSS animation and no scripts, so they play on GitHub. Times are in seconds.
The examples are real, and kept in diagram_data.json, because the trained network isn't in git.
"""

import json
import math
import re
import sys
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "diagrams"
DATA = Path(__file__).resolve().parent / "diagram_data.json"
sys.path.insert(0, str(ROOT))

from game.rules import ACTIONS, CIRCLE_DOTS, SOLVED, STICKERS, TURNS, circle_slice  # noqa: E402
from game.style import COLOURS, Turn  # noqa: E402
from game.view_circles import CENTRES, HOME, RADIUS, RING_GAP, CirclesView  # noqa: E402
from game.view_cube import spin  # noqa: E402
from game.view_grid import FACES, OUTLINE  # noqa: E402

# The game's colours
BACKDROP, PANEL, TILE, LINE = "#0d111c", "#151b2b", "#1f283d", "#44516f"
TEXT, MUTED = "#ecf1fa", "#9aa7c2"
GREEN, RED, GOLD, BLUE = "#6ef5aa", "#ff5260", "#ffcd60", "#7cb8ff"
KINDS = {"program": TEXT, "file": GOLD, "rl": BLUE, "game": GREEN}
HEX = ["#%02x%02x%02x" % c for c in COLOURS]
COLOUR_NAMES = ["green", "red", "white", "orange", "yellow", "blue"]
ACTION_NAMES = [f"{circle // 3 + 1}{'QWE'[circle % 3]} {'↻' if direction == 0 else '↺'}" for circle, direction in ACTIONS]


def rounded_path(points, radius=14):
    """A path through the points with rounded corners. Returns (path, length)."""
    d, length, at = f"M{points[0][0]} {points[0][1]}", 0.0, points[0]
    for before, corner, after in zip(points, points[1:], points[2:]):
        a, b = math.dist(before, corner), math.dist(corner, after)
        r = min(radius, a / 2, b / 2)
        enter = [c + (p - c) * r / a for c, p in zip(corner, before)]
        leave = [c + (p - c) * r / b for c, p in zip(corner, after)]
        length += math.dist(at, enter) + 1.62 * r
        d += f"L{enter[0]:g} {enter[1]:g}Q{corner[0]:g} {corner[1]:g} {leave[0]:g} {leave[1]:g}"
        at = leave
    return d + f"L{points[-1][0]} {points[-1][1]}", length + math.dist(at, points[-1])


class Diagram:
    def __init__(self, name, width, height, seconds, title):
        self.name, self.width, self.height, self.seconds, self.title = name, width, height, seconds, title
        self.css, self.back, self.front = [], [], []  # edges go behind nodes

    def animate(self, frames, seconds=None, timing="linear"):
        """Frames are (time, css) pairs. Returns the class name that plays them."""
        seconds = seconds or self.seconds
        name = f"a{len(self.css)}"
        body = "".join(f"{100 * t / seconds:.3f}%{{{css}}}" for t, css in frames)
        self.css.append(f"@keyframes {name}{{{body}}}.{name}{{animation:{name} {seconds:g}s {timing} infinite}}")
        return name

    def lit(self, windows, fade_in=0.12, fade_out=0.45):
        """A class that is visible only during the given (start, end) windows."""
        frames = [(0, "opacity:0")]
        for a, b in windows:
            frames += [(a, "opacity:0"), (a + fade_in, "opacity:1"),
                       (b, "opacity:1"), (b + fade_out, "opacity:0")]
        assert all(x[0] <= y[0] for x, y in zip(frames, frames[1:])), f"{self.name}: {windows} overlap"
        assert frames[-1][0] <= self.seconds, f"{self.name}: {windows} too late"
        return self.animate(frames + [(self.seconds, "opacity:0")])

    def during(self, start, end, shape):
        """Show a shape from start to end, switching at once."""
        first = int(start <= 0)
        frames = [(0, f"opacity:{first}"), (start, "opacity:1"), (end, "opacity:0"), (self.seconds, f"opacity:{first}")]
        if end >= self.seconds:
            frames = [(0, f"opacity:{first}"), (start, "opacity:1"), (self.seconds, "opacity:1")]
        return f'<g class="{self.animate(frames, timing="step-end")}" opacity="{first}">{shape}</g>'

    def text(self, x, y, words, size=14, color=MUTED, anchor="middle", weight=400, extra=""):
        self.front.append(label(x, y, words, size, color, anchor, weight, extra))

    def node(self, x, y, width, height, title, lines=(), kind="program", lit=()):
        """A box centred on x, y."""
        left, top = x - width / 2, y - height / 2
        box = f'x="{left:g}" y="{top:g}" width="{width}" height="{height}" rx="12"'
        stroke = LINE if kind == "program" else KINDS[kind]
        dash = ' stroke-dasharray="5 4"' if kind == "file" else ""
        self.front.append(f'<rect {box} fill="{PANEL}" stroke="{stroke}" stroke-opacity=".7" stroke-width="1.5"{dash}/>')
        if lit:
            self.front.append(f'<g class="{self.lit(lit)}" opacity="0" fill="none" stroke="{GREEN}">'
                              f'<rect {box} stroke-width="10" stroke-opacity=".18"/><rect {box} stroke-width="2.5"/></g>')
        y0 = y + 5 - 9.5 * len(lines)
        self.text(x, y0, title, 16, KINDS[kind], weight=600)
        for i, line in enumerate(lines, 1):
            self.text(x, y0 + 19 * i + 1, line, 13)

    def edge(self, points, runs=(), dashed=False):
        """An arrow. Three cube-coloured dots slide along it during each (start, end) run."""
        d, length = rounded_path(points)
        (x0, y0), (x1, y1) = points[-2:]
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        self.back.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="2"{dash}/>')
        turn = math.degrees(math.atan2(y1 - y0, x1 - x0))
        self.back.append(f'<path d="M0 0L-10 -5.5V5.5Z" fill="{LINE}" transform="translate({x1:g} {y1:g}) rotate({turn:g})"/>')
        if not runs:
            return
        gap = min(13, length / 5)
        for i, color in enumerate((HEX[4], HEX[1], HEX[5])):
            behind = 12 + gap * i
            hidden, gone = f"stroke-dashoffset:{behind:.1f}px", f"stroke-dashoffset:{behind - length - 2 * gap - 24:.1f}px"
            frames = [(0, hidden)]
            for a, b in runs:
                frames += [(a, hidden), (b, gone), (min(b + 0.001, self.seconds), hidden)]
            cls = self.animate(frames + [(self.seconds, hidden)])
            self.back.append(f'<path class="{cls}" d="{d}" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="round" '
                             f'stroke-dasharray=".1 {2 * length + 200:.0f}" stroke-dashoffset="{behind:.1f}"/>')

    def save(self):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
               f'viewBox="0 0 {self.width} {self.height}" role="img" font-family="\'Segoe UI\',system-ui,'
               f'-apple-system,Helvetica,Arial,sans-serif">\n<title>{escape(self.title)}</title>\n<style>\n'
               + "\n".join(self.css)
               + '\n@media (prefers-reduced-motion:reduce){*{animation:none!important}}\n</style>\n'
               + f'<rect width="{self.width}" height="{self.height}" rx="18" fill="{BACKDROP}"/>\n'
               + "\n".join(self.back + self.front) + "\n</svg>\n")
        OUT.mkdir(exist_ok=True)
        (OUT / f"{self.name}.svg").write_text(svg, encoding="utf-8", newline="\n")
        print(f"{self.name}.svg  {len(svg) / 1024:.0f} KB")


def label(x, y, words, size=14, color=MUTED, anchor="middle", weight=400, extra=""):
    return (f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}"{extra}>{escape(words)}</text>')


def small_cube(x, y, size, state):
    """The cube from the front right, standing still. `size` is one cubie."""
    points = lambda corners: " ".join(f"{x + px * size:.1f},{y + py * size:.1f}" for px, py in corners)
    return (f'<polygon points="{points(OUTLINE)}" fill="#090b12"/>'
            + "".join(f'<polygon points="{points(corners)}" fill="{HEX[state[i]]}"/>' for i, corners in FACES))


def small_circles(x, y, scale, state, dot=10.5):
    """The nine circles, standing still, centred on x, y."""
    rings = "".join(f'<circle cx="{cx}" cy="{cy}" r="{RADIUS + RING_GAP * k}"/>' for cx, cy in CENTRES.values() for k in (-1, 0, 1))
    dots = "".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{dot}" fill="{HEX[state[i]]}"/>' for i, (px, py) in enumerate(HOME))
    return (f'<g transform="translate({x:g} {y:g}) scale({scale:g}) translate(-220 -220)">'
            f'<g fill="none" stroke="{LINE}" stroke-width="1.5">{rings}</g>{dots}</g>')


def turned(state, action):
    circle, direction = ACTIONS[action]
    return [state[i] for i in TURNS[circle][direction]]


# ---------------------------------------------------------------- real examples

def collect():
    """Solve real cubes with the trained network, and save what the diagrams need."""
    import torch
    from game.rules import CubeGame
    from rl.env import Cubes
    from rl.live import MAIN_RUN, load_network
    from rl.look_inside import PLACES, read_weights
    from rl.network import score
    from rl.search import beam_search

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network, _ = load_network(MAIN_RUN, device)
    cubes = Cubes(device, 1)
    guess = lambda states: score(network, torch.tensor(states, dtype=torch.uint8, device=device)).tolist()

    # A full scramble with a fairly short solution, so the animation isn't too long
    for seed in range(100):
        game, record = CubeGame(seed), []
        game.scramble(game.scramble_turns(25))
        plan = beam_search(network, cubes, game.state, record=record)
        if plan and len(plan) <= 22:
            break
    states = [list(game.state)]
    for action in plan:
        states.append(turned(states[-1], action))
    assert states[-1] == SOLVED
    # Where the winning position stood in the beam after each turn (1 = the network's favourite)
    ranks = []
    for (*_, beam), state in zip(record, states[1:]):
        same = (beam == torch.tensor(state, dtype=torch.uint8, device=device)).all(1).nonzero()
        ranks.append(same[0, 0].item() + 1)
    data = {"state": states[0], "plan": plan, "guesses": [round(g, 2) for g in guess(states)], "ranks": ranks,
            "reached": [r[0] for r in record], "new": [r[1] for r in record]}

    # The network's choice at some points near the end of that solution
    data["choices"] = []
    for left in (7, 5, 3, 1):
        state = states[-1 - left]
        data["choices"].append({"state": state, "guess": round(guess([state])[0], 2),
                                "children": [round(g, 2) for g in guess([turned(state, a) for a in range(12)])]})

    # One filter on the circle where it fires hardest
    colours, places = read_weights(network)
    which, best = 55, (-1.0,)
    for circle, dots in enumerate(CIRCLE_DOTS):
        base = [float(places[which, dot, [p[0] for p in PLACES[dot]].index(circle)]) for dot in dots]
        shown = [states[0][dot] for dot in dots]
        sums = [base[i] + sum(colours[which, s, shown[(i + s - 1) % 12]] for s in range(3)) for i in range(12)]
        best = max(best, (float(max(sums)), circle, shown, base))
    data["filter"] = {"number": which, "likes": np.round(colours[which], 2).tolist(), "circle": best[1],
                      "colours": best[2], "places": np.round(best[3], 2).tolist()}

    # How training went, from the log
    # The first hour of the main network, when it trained on scrambles of 1 to 10 turns
    log = (ROOT / "logs" / "ten-circles.log").read_text(encoding="utf-8")
    data["training"] = [[float(minutes), [int(share) for share in re.findall(r":\s*(\d+)%", rest)]]
                        for minutes, rest in re.findall(r"([\d.]+) min(.*)", log)]
    DATA.write_text(json.dumps(data), encoding="utf-8", newline="\n")
    print(f"diagram_data.json: {len(plan)} turns, ranks {ranks}")


# ---------------------------------------------------------------- pictures of cubes

VIEW = None


def view_matrix():
    """The direction the cube is seen from, the same as in the game."""
    yaw, pitch = math.radians(-38), math.radians(30)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])


def square(place, normal, rotation, half=0.5):
    """A cubie's side as an SVG matrix for a square from -1 to 1. Also whether it faces us."""
    normal = np.array(normal, dtype=float)
    axis = int(np.abs(normal).argmax())
    a, b = np.eye(3)[(axis + 1) % 3] * half, np.eye(3)[(axis + 2) % 3] * half
    seen = VIEW @ rotation @ np.stack([a, b, np.array(place) + normal / 2, normal], 1)
    (ax, bx, px, _), (ay, by, py, _) = seen[0], -seen[1]
    return (ax, ay, bx, by, px, py), seen[2, 3] > 1e-6


def hero(data):
    global VIEW
    VIEW = view_matrix()
    lead, move, rest, end = 1.2, .42, .08, 2.8
    plan, states = data["plan"], [data["state"]]
    for action in plan:
        states.append(turned(states[-1], action))
    beat = move + rest
    total = lead + beat * len(plan) + end
    starts = [lead + beat * k for k in range(len(plan))]
    d = Diagram("hero", 880, 560, total, "The trained network solving a scrambled cube on the circles and in 3D")

    d.text(36, 50, "CUBE", 26, TEXT, "start", 700)
    d.text(36, 74, "Solved by the trained circle CNN", 14, anchor="start")
    for x, w in ((24, 408), (448, 408)):
        d.back.append(f'<rect x="{x}" y="96" width="{w}" height="408" rx="18" fill="{PANEL}"/>')
    d.text(844, 46, "TURNS", 12, anchor="end", extra=' letter-spacing="1"')
    d.text(730, 46, "GUESS: TURNS LEFT", 12, anchor="end", extra=' letter-spacing="1"')
    marks = [0.0] + [s + move for s in starts] + [total]
    for k, (a, b) in enumerate(zip(marks, marks[1:])):
        words = label(844, 80, str(k), 28, GREEN, "end", 700) + label(730, 80, f"{max(0, data['guesses'][k]):.1f}", 28, GOLD, "end", 700)
        if k == len(plan):
            words += label(440, 538, f"Solved in {len(plan)} turns", 18, GREEN, weight=600)
        d.front.append(d.during(a, b, words))
    d.front.append(d.during(0, lead, label(440, 538, "Scrambled by 25 random turns", 18, MUTED)))

    # The circles. Every dot is followed through the whole solution.
    scale, cx, cy = .86, 228, 300
    place = lambda p: (cx + (p[0] - 220) * scale, cy + (p[1] - 220) * scale)
    for x, y in CENTRES.values():
        sx, sy = place((x, y))
        for k in (-1, 0, 1):
            d.back.append(f'<circle cx="{sx:g}" cy="{sy:g}" r="{(RADIUS + RING_GAP * k) * scale:g}" fill="none" stroke="{LINE}" stroke-width="1.3"/>')
    for circle in sorted({ACTIONS[a][0] for a in plan}):
        axis, layer = circle_slice(circle)
        sx, sy = place(CENTRES[axis])
        windows = [(s, s + move - .05) for s, a in zip(starts, plan) if ACTIONS[a][0] == circle]
        frames = [(0, "opacity:0")]
        for a, b in windows:
            frames += [(a, "opacity:1"), (b, "opacity:0")]
        cls = d.animate(frames + [(total, "opacity:0")], timing="step-end")
        d.back.append(f'<circle class="{cls}" opacity="0" cx="{sx:g}" cy="{sy:g}" r="{(RADIUS - RING_GAP * layer) * scale:g}" '
                      f'fill="none" stroke="{GOLD}" stroke-width="3.5"/>')
    at = {dot: dot for dot in range(54)}        # position now -> position at the start
    tracks = {dot: [(0, place(HOME[dot]))] for dot in range(54)}
    steps = 6
    for start, action in zip(starts, plan):
        circle, direction = ACTIONS[action]
        source = TURNS[circle][direction]
        moving = [to for to in range(54) if source[to] != to]
        paths = [CirclesView.dots(None, Turn(circle, (1 - 2 * direction) * k / steps)) for k in range(steps + 1)]
        for to in moving:
            track = tracks[at[source[to]]]
            track += [(start + move * k / steps, place(paths[k][source[to]])) for k in range(steps)]
            track.append((start + move, place(HOME[to])))
        at = {to: at[source[to]] for to in range(54)}
    for dot, track in tracks.items():
        first = track[0][1]
        track.append((total - .02, track[-1][1]))
        frames = [(t, f"transform:translate({x:.1f}px,{y:.1f}px)") for t, (x, y) in track]
        cls = d.animate(frames)
        d.front.append(f'<circle class="{cls}" style="transform:translate({first[0]:.1f}px,{first[1]:.1f}px)" '
                       f'r="9" fill="{HEX[data["state"][dot]]}"/>')

    # The 3D cube. Each turn is its own group: the slice that turns, and the rest standing still.
    size, ox, oy = 62, 652, 302
    d.back.append('<defs>' + "".join(f'<g id="c{i}"><rect x="-1" y="-1" width="2" height="2" fill="#090b12"/>'
                                     f'<rect x="-.86" y="-.86" width="1.72" height="1.72" rx=".2" fill="{c}"/></g>' for i, c in enumerate(HEX))
                  + '<rect id="wall" x="-1" y="-1" width="2" height="2" fill="#090b12"/></defs>')
    css = lambda m: "matrix(" + ",".join(f"{v * size:.1f}" for v in m) + ")"
    still, motions = np.eye(3), {}

    def motion(action, key, where, normal, half):
        """The class that plays one side's part in a turn. The same turn always reuses it."""
        if (action, key) not in motions:
            circle, direction = ACTIONS[action]
            # Exact positions with no blending in between: browsers distort a side as it turns edge-on
            frames, pictures = [], 14
            for k in range(pictures + 1):
                turned_by = spin(circle_slice(circle)[0], (1 - 2 * direction) * k / pictures)
                matrix, facing = square(where, normal, turned_by, half)
                look = f"transform:{css(matrix)};opacity:1" if facing else "opacity:0"
                if not frames or look != frames[-1][1]:
                    frames.append((move * k / pictures, look))
            # Hold the end until well after the turn, then go back to the start, out of sight
            frames += [(total / 2, frames[0][1]), (total, frames[0][1])]
            motions[action, key] = d.animate(frames, timing="step-end"), frames[0][1]
        return motions[action, key]

    for k, (start, action) in enumerate(zip(starts, plan)):
        circle, _ = ACTIONS[action]
        axis, layer = circle_slice(circle)
        out = tuple(layer if i == axis else 0 for i in range(3))
        inside = tuple(-v for v in out)
        rest_parts, slice_parts = [], []
        matrix, facing = square((0, 0, 0), out, still, 1.5)     # the wall the cut leaves on the rest
        if facing:
            rest_parts.append(f'<use href="#wall" transform="{css(matrix)}"/>')
        cls, first = motion(action, "wall", out, inside, 1.5)   # and on the slice
        delay = f"animation-delay:{start - total:.2f}s"
        slice_parts.append(f'<use href="#wall" class="{cls}" style="{delay};{first}"/>')
        for i, (where, normal) in enumerate(STICKERS):
            if where[axis] == layer:
                cls, first = motion(action, i, where, normal, .5)
                slice_parts.append(f'<use href="#c{states[k][i]}" class="{cls}" style="{delay};{first}"/>')
            else:
                matrix, facing = square(where, normal, still)
                if facing:
                    rest_parts.append(f'<use href="#c{states[k][i]}" transform="{css(matrix)}"/>')
        near = (VIEW @ np.array(out, dtype=float))[2] > 0
        parts = rest_parts + slice_parts if near else slice_parts + rest_parts
        begin = 0 if k == 0 else start
        finish = starts[k + 1] if k + 1 < len(plan) else total
        d.front.append(f'<g transform="translate({ox} {oy})">' + d.during(begin, finish, "".join(parts)) + "</g>")
    d.save()


def decision(data):
    scene = 4.6
    scenes = data["choices"]
    d = Diagram("decision", 880, 430, scene * len(scenes), "The network scores the cube after each of the 12 turns, and the lowest guess wins")
    for x, words in ((105, "The cube now"), (470, "All 12 turns, tried in its head"), (805, "The choice")):
        d.text(x, 42, words, 16, TEXT, weight=600)
    d.text(470, 64, "the number is the network's guess of turns left", 13)
    d.text(440, 408, "Real positions and guesses, from the solution at the top of the page.", 13)
    spot = lambda a: (256 + 86 * (a // 2), 152 + 138 * (a % 2))
    starts = [scene * k for k in range(len(scenes))]
    d.edge([(172, 218), (204, 218)], [(t + .3, t + .9) for t in starts])
    d.edge([(732, 218), (762, 218)], [(t + 2.5, t + 3.0) for t in starts])
    for a in range(12):
        x, y = spot(a)
        d.back.append(f'<rect x="{x - 39}" y="{y - 58}" width="78" height="126" rx="10" fill="{PANEL}"/>')
        d.text(x, y - 40, ACTION_NAMES[a], 12)
    for t, choice in zip(starts, scenes):
        state, scores = choice["state"], choice["children"]
        children = [turned(state, a) for a in range(12)]
        pick = next((a for a in range(12) if children[a] == SOLVED), min(range(12), key=lambda a: scores[a]))
        end = t + scene - .4
        parts = [small_cube(105, 212, 24, state), label(105, 322, f"guess: {max(0, choice['guess']):.1f} turns left", 14, GOLD)]
        d.front.append(f'<g class="{d.lit([(t + .05, end)], .2, .3)}" opacity="0">{"".join(parts)}</g>')
        cubes = "".join(small_cube(*spot(a), 11, children[a]) for a in range(12))
        d.front.append(f'<g class="{d.lit([(t + .8, end)], .2, .3)}" opacity="0">{cubes}</g>')
        for a in range(12):
            x, y = spot(a)
            d.front.append(f'<g class="{d.lit([(t + 1.3 + .06 * a, end)], .15, .3)}" opacity="0">'
                           + label(x, y + 56, f"{max(0, scores[a]):.1f}", 16, GREEN if a == pick else TEXT, weight=600) + "</g>")
        x, y = spot(pick)
        done = children[pick] == SOLVED
        d.front.append(f'<g class="{d.lit([(t + 2.4, end)], .2, .3)}" opacity="0">'
                       f'<rect x="{x - 39}" y="{y - 58}" width="78" height="126" rx="10" fill="none" stroke="{GREEN}" stroke-width="2.5"/></g>')
        d.front.append(f'<g class="{d.lit([(t + 2.9, end)], .2, .3)}" opacity="0">{small_cube(815, 212, 17, children[pick])}'
                       + label(815, 300, "solved!" if done else f"turn {ACTION_NAMES[pick]}", 16, GREEN, weight=600)
                       + label(815, 322, "always wins" if done else "lowest guess", 13) + "</g>")
    d.save()


def learning(data):
    scene = 6.0
    scenes = data["choices"][:3]
    d = Diagram("learning", 880, 400, scene * len(scenes), "How a guess gets its target: one more than the best guess after one turn")
    d.text(440, 40, "How the network teaches itself", 18, TEXT, weight=600)
    for i, (x, words) in enumerate(((130, "1. Guess"), (440, "2. Look one turn ahead"), (745, "3. Correct the guess"))):
        d.back.append(f'<rect x="{(24, 262, 634)[i]}" y="62" width="{(212, 346, 222)[i]}" height="278" rx="16" fill="{PANEL}"/>')
        d.text(x, 92, words, 15, TEXT, weight=600)
    starts = [scene * k for k in range(len(scenes))]
    d.edge([(236, 210), (262, 210)], [(t + .8, t + 1.3) for t in starts])
    d.edge([(608, 210), (634, 210)], [(t + 2.7, t + 3.2) for t in starts])
    d.text(440, 376, "A solved cube always counts as 0. That's the only fact it's given, and everything else spreads out from there.", 13)
    for t, choice in zip(starts, scenes):
        state, scores, guess = choice["state"], [max(1, s) for s in choice["children"]], choice["guess"]
        best = min(range(12), key=lambda a: scores[a])
        target, end = 1 + scores[best], t + scene - .4
        d.front.append(f'<g class="{d.lit([(t + .05, end)], .2, .3)}" opacity="0">{small_cube(130, 200, 25, state)}'
                       + label(130, 312, f"{guess:.2f} turns left", 18, GOLD, weight=600) + "</g>")
        cells = ""
        for a in range(12):
            x, y = 300 + 56 * (a % 6), 148 + 76 * (a // 6)
            cells += small_cube(x, y, 7.5, turned(state, a)) + label(x, y + 34, f"{scores[a]:.1f}", 13, GREEN if a == best else MUTED, weight=600 if a == best else 400)
        x, y = 300 + 56 * (best % 6), 148 + 76 * (best // 6)
        d.front.append(f'<g class="{d.lit([(t + 1.2, end)], .2, .3)}" opacity="0">{cells}</g>')
        d.front.append(f'<g class="{d.lit([(t + 2.2, end)], .2, .3)}" opacity="0"><rect x="{x - 25}" y="{y - 26}" width="50" height="68" rx="8" '
                       f'fill="none" stroke="{GREEN}" stroke-width="2"/>'
                       + label(440, 316, f"best: {scores[best]:.2f}, plus the turn itself: 1", 14, TEXT) + "</g>")
        # A ruler with the guess sliding towards the target
        low, high = min(guess, target) - .35, max(guess, target) + .35
        at = lambda v: 662 + 166 * (v - low) / (high - low)
        gx, tx = at(guess), at(target)
        slide = d.animate([(0, "transform:translateX(0px)"), (t + 4.1, "transform:translateX(0px)"),
                           (t + 4.9, f"transform:translateX({(tx - gx) * .45:.1f}px)"), (end + .3, f"transform:translateX({(tx - gx) * .45:.1f}px)"),
                           (min(end + .31, d.seconds), "transform:translateX(0px)"), (d.seconds, "transform:translateX(0px)")], timing="ease-in-out")
        d.front.append(f'<g class="{d.lit([(t + 3.1, end)], .2, .3)}" opacity="0"><path d="M662 210H828" stroke="{LINE}" stroke-width="3" stroke-linecap="round"/>'
                       f'<path d="M{tx:.1f} 196V224" stroke="{GREEN}" stroke-width="3"/>' + label(tx, 184, f"target {target:.2f}", 14, GREEN, weight=600)
                       + f'<g class="{slide}"><circle cx="{gx:.1f}" cy="210" r="8" fill="{GOLD}"/>' + label(gx, 244, f"guess {guess:.2f}", 14, GOLD, weight=600) + "</g>"
                       + label(745, 290, "nudge the weights, so next", 13) + label(745, 309, "time it guesses a bit closer", 13) + "</g>")
    d.save()


def conv(data):
    f = data["filter"]
    likes, colours, places = np.array(f["likes"]), f["colours"], f["places"]
    rows = [[likes[s][colours[(i + s - 1) % 12]] for s in range(3)] for i in range(12)]
    sums = [places[i] + sum(rows[i]) for i in range(12)]
    beat, start = 1.5, .4
    total = start + 12 * beat + 2.6
    d = Diagram("conv", 880, 430, total, "One filter sliding round one circle")
    for x, words, under in ((145, "One circle", "12 dots of a scrambled cube"), (440, f"Filter #{f['number']}", "its liking for each colour in each slot"),
                            (735, "Its output", "one number for each dot")):
        d.text(x, 40, words, 16, TEXT, weight=600)
        d.text(x, 61, under, 13)
    radius, cy = 100, 222
    point = lambda cx, i, r=radius: (cx + r * math.sin(i * math.pi / 6), cy - r * math.cos(i * math.pi / 6))
    for cx in (145, 735):
        d.back.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="none" stroke="{LINE}" stroke-width="2"/>')
    # The window covers three dots and steps round the circle
    arc = " ".join(f"{x:.1f} {y:.1f}" for x, y in (point(145, i / 4) for i in range(-4, 5)))
    frames = [(0, "transform:rotate(0deg)")]
    for i in range(1, 12):
        frames += [(start + i * beat - .25, f"transform:rotate({30 * (i - 1)}deg)"), (start + i * beat, f"transform:rotate({30 * i}deg)")]
    frames += [(total - .6, "transform:rotate(330deg)"), (total, "transform:rotate(360deg)")]
    d.css.append(f".turn{{transform-origin:145px {cy}px}}")
    d.back.append(f'<g class="turn {d.animate(frames)}"><polyline points="{arc}" fill="none" stroke="{GOLD}" stroke-opacity=".35" stroke-width="42" '
                  f'stroke-linecap="round" stroke-linejoin="round"/><circle cx="{point(145, 0)[0]:g}" cy="{point(145, 0)[1]:g}" r="18" fill="none" stroke="{GOLD}" stroke-width="3"/></g>')
    for i, colour in enumerate(colours):
        x, y = point(145, i)
        d.front.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="13" fill="{HEX[colour]}"/>')
        x, y = point(735, i)
        d.back.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="{TILE}"/>')
    # The filter's table
    left, top, w, h = 352, 112, 38, 34
    peak = np.abs(likes).max()
    for c in range(6):
        d.front.append(f'<circle cx="{left + w * c + w / 2}" cy="{top - 14}" r="7" fill="{HEX[c]}"/>')
    for s, name in enumerate(("before", "this dot", "after")):
        d.text(left - 10, top + h * s + 22, name, 13, anchor="end")
        for c in range(6):
            v = likes[s][c]
            shade = f'fill="{"#ff963c" if v > 0 else "#4696ff"}" fill-opacity="{.08 + .8 * abs(v) / peak:.2f}"'
            d.back.append(f'<rect x="{left + w * c + 1}" y="{top + h * s + 1}" width="{w - 2}" height="{h - 2}" rx="4" {shade}/>')
            d.text(left + w * c + w / 2, top + h * s + 22, f"{v:+.1f}", 12, TEXT)
    most = max(max(sums), .01)
    for i in range(12):
        a, b = start + i * beat, start + (i + 1) * beat - .25
        trio = [colours[(i + s - 1) % 12] for s in range(3)]
        boxes = "".join(f'<rect x="{left + w * c}" y="{top + h * s}" width="{w}" height="{h}" rx="5" fill="none" stroke="{TEXT}" stroke-width="2.5"/>'
                        for s, c in enumerate(trio))
        out = max(sums[i], 0)
        work = label(440, 258, "  ".join(f"{v:+.1f}" for v in rows[i]) + f"   and this place {places[i]:+.1f}", 14, TEXT)
        work += label(440, 288, f"= {sums[i]:+.1f}" + ("" if sums[i] > 0 else ", below zero, so 0"), 18, GREEN if sums[i] > 0 else MUTED, weight=600)
        d.front.append(d.during(a, b, boxes + work))
        x, y = point(735, i)
        frames = [(0, "opacity:0"), (a + .5, "opacity:1"), (total - .3, "opacity:0"), (total, "opacity:0")]
        d.front.append(f'<g class="{d.animate(frames, timing="step-end")}" opacity="0"><circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="{GREEN}" '
                       f'fill-opacity="{.06 + .85 * out / most:.2f}" stroke="{GREEN}" stroke-opacity=".5"/>'
                       + label(x, y + 4, f"{out:.1f}" if out else "0", 11, BACKDROP if out > most * .45 else TEXT, weight=600) + "</g>")
    d.text(440, 366, "This filter taught itself to look for a run of green: it likes green in all three slots.", 14, TEXT)
    d.text(440, 390, "It slides round all 9 circles like this, and so do the 63 others. (The dots are spaced evenly here to keep it simple.)", 13)
    d.save()


def network(data):
    scenes = [(data["state"], data["guesses"][0])] + [(c["state"], c["guess"]) for c in data["choices"]]
    scene = 3.2
    d = Diagram("network", 880, 440, scene * len(scenes), "54 colours go in, pass through four circle blocks, and one number comes out")
    starts, mid = [scene * k for k in range(len(scenes))], 170
    d.text(120, 40, "54 colours", 16, TEXT, weight=600)
    for t, (state, guess) in zip(starts, scenes):
        d.front.append(f'<g class="{d.lit([(t + .05, t + scene - .4)], .2, .25)}" opacity="0">{small_circles(120, mid, .47, state)}</g>')
        d.front.append(f'<g class="{d.lit([(t + 1.9, t + scene - .4)], .2, .25)}" opacity="0">'
                       + label(812, mid + 12, f"{max(0, guess):.1f}", 36, GOLD, weight=700) + "</g>")
    d.edge([(232, mid), (262, mid)], [(t + .3, t + .8) for t in starts])
    for i in range(4):
        x = 302 + 92 * i
        d.node(x, mid, 72, 120, f"Block {i + 1}", ["64", "filters"], "rl", lit=[(t + .7 + .22 * i, t + .85 + .22 * i) for t in starts])
        d.edge([(x + 36, mid), (x + 54, mid)])
    d.node(688, mid, 100, 120, "Dense", ["512 numbers", "sees every dot"], "rl", lit=[(t + 1.6, t + 1.75) for t in starts])
    d.edge([(738, mid), (768, mid)], [(t + 1.7, t + 2.1) for t in starts])
    d.text(812, 40, "One number", 16, TEXT, weight=600)
    d.text(812, mid + 40, "turns left", 13)

    # What happens in one block
    d.back.append(f'<path d="M302 {mid + 62}L60 296M578 {mid + 62}L820 296" stroke="{LINE}" stroke-dasharray="4 5"/>')
    d.back.append(f'<rect x="40" y="296" width="800" height="122" rx="16" fill="{PANEL}" fill-opacity=".5" stroke="{TILE}" stroke-width="1.5"/>')
    d.text(60, 322, "Inside a block", 14, TEXT, "start", 600)
    for x, w, title, lines in ((165, 200, "Slide", ["3-wide filters go round", "all nine circles"]),
                               (420, 190, "Merge", ["each dot combines what", "its two circles found"]),
                               (675, 200, "Add", ["the result is added to", "what the dot already knew"])):
        d.node(x, 368, w, 76, title, lines)
    d.edge([(265, 368), (323, 368)])
    d.edge([(515, 368), (573, 368)])
    d.save()


def search(data):
    ranks, reached, new = data["ranks"], data["reached"], data["new"]
    turns = len(data["plan"])
    beat, start = .55, .5
    total = start + beat * turns + 3.0
    d = Diagram("search", 880, 470, total, "Beam search on a real cube: where the winning path ranked among the 2,000 positions kept at each turn")
    d.text(440, 38, "A real search, turn by turn", 18, TEXT, weight=600)
    d.text(440, 60, "Each column is the 2,000 best positions at that turn, the network's favourite at the top", 13)
    left, right, top, bottom = 96, 850, 92, 352
    x = lambda k: left + 22 + (right - left - 44) * k / (turns - 1)
    y = lambda rank: top + 10 + (bottom - top - 20) * math.log10(rank) / math.log10(2000)
    for rank in (1, 10, 100, 1000, 2000):
        if rank != 1000:
            d.text(left - 12, y(rank) + 4, f"{rank:,}", 12, anchor="end")
        d.back.append(f'<path d="M{left} {y(rank):.1f}H{right}" stroke="{TILE}"/>')
    d.text(0, 0, "place in the beam", 12, extra=f' transform="translate(34 {(top + bottom) / 2}) rotate(-90)"')
    points = [(x(k), y(rank)) for k, rank in enumerate(ranks)] + [(x(turns - 1), y(1))]
    for k in range(turns):
        t = start + beat * k
        shown = [(0, "opacity:0"), (t, "opacity:0"), (t + .15, "opacity:1"), (total - .5, "opacity:1"), (total - .1, "opacity:0"), (total, "opacity:0")]
        cls = d.animate(shown)
        d.text(x(k), bottom + 20, str(k + 1), 12)
        d.back.append(f'<rect class="{cls}" opacity="0" x="{x(k) - 11:.1f}" y="{top}" width="22" height="{bottom - top}" rx="7" fill="{BLUE}" fill-opacity=".16"/>')
        if k:
            (ax, ay), (bx, by) = points[k - 1], points[k]
            d.front.append(f'<path class="{cls}" opacity="0" d="M{ax:.1f} {ay:.1f}L{bx:.1f} {by:.1f}" stroke="{GOLD}" stroke-width="2.5"/>')
        colour = GREEN if k == turns - 1 else GOLD
        d.front.append(f'<circle class="{cls}" opacity="0" cx="{points[k][0]:.1f}" cy="{points[k][1]:.1f}" r="6.5" fill="{colour}"/>')
        finish = start + beat * (k + 1) if k < turns - 1 else total - .3
        if k < turns - 1:
            words = f"turn {k + 1}: {reached[k]:,} positions reached, {new[k]:,} of them new. The winning path is number {ranks[k]:,}"
        else:
            words = f"turn {turns}: solved!"
        d.front.append(d.during(t, finish, label(440, 424, words, 15, TEXT if k < turns - 1 else GREEN, weight=600)))
    d.text(440, bottom + 42, "turn", 12)
    d.text(440, 452, "Gold: the path that ends up solving the cube. Playing only the favourite (place 1) would have lost it.", 13)
    d.save()


def progress(data):
    """How the share solved grew during training."""
    history = [[0, [0] * 10]] + data["training"]
    tick = .28
    total = tick * len(history) + 2.4
    d = Diagram("progress", 880, 360, total, "The share of test cubes solved, by scramble length, during the first hour of training")
    d.text(40, 44, "One hour of training", 18, TEXT, "start", 600)
    d.text(40, 66, "Test cubes solved by taking the single best turn each time, without search", 13, anchor="start")
    base, high, wide = 302, 200, 52
    d.css.append(".grow{transform-box:fill-box;transform-origin:center bottom}")
    for share in (0, 50, 100):
        y = base - high * share / 100
        d.back.append(f'<path d="M78 {y}H846" stroke="{TILE}"/>')
        d.text(68, y + 4, f"{share}%", 12, anchor="end")
    for i in range(10):
        x = 92 + 76 * i
        frames = [(tick * k, f"transform:scaleY({shares[i] / 100:.2f})") for k, (_, shares) in enumerate(history)]
        frames += [(total - .5, frames[-1][1]), (total, "transform:scaleY(0)")]
        last = history[-1][1][i]
        d.front.append(f'<rect class="grow {d.animate(frames)}" x="{x}" y="{base - high}" width="{wide}" height="{high}" rx="4" fill="{HEX[0]}" '
                       f'style="transform:scaleY({last / 100})"/>')
        d.text(x + wide / 2, base + 20, str(i + 1), 13, TEXT)
        d.front.append(f'<g class="{d.lit([(tick * len(history), total - .5)], .2, .3)}" opacity="0">'
                       + label(x + wide / 2, base - high * last / 100 - 7, f"{last}%", 13, TEXT, weight=600) + "</g>")
    d.text(462, 344, "random turns in the scramble", 13)
    for k, (minutes, _) in enumerate(history):
        end = tick * (k + 1) if k + 1 < len(history) else total
        d.front.append(d.during(tick * k, end, label(846, 50, f"{minutes:.0f} min", 26, GOLD, "end", 700)))
    d.save()


# ---------------------------------------------------------------- how the programs fit together

def pipeline():
    d = Diagram("pipeline", 880, 430, 8, "Training saves the network, which the other programs read")
    d.node(125, 215, 180, 72, "rl.train", ["trains the network"], lit=[(0, .7), (6.8, 7.4)])
    d.node(405, 160, 220, 72, "latest.pt", ["saved every minute"], "file", lit=[(1.5, 2.2)])
    d.node(405, 340, 220, 72, "live.pt", ["saved every 5 seconds"], "file", lit=[(1.5, 2.2)])
    for y, name, line in ((70, "rl.evaluate", "scores it without search"), (145, "rl.search", "scores it with beam search"),
                          (220, "game.play --player ai", "watch it solve a cube"), (295, "rl.look_inside", "draws the brain page"),
                          (370, "rl.watch", "watch 100 cubes during training")):
        d.node(735, y, 230, 62, name, [line], lit=[(3.2, 5)])
    out, use = [(.5, 1.8)], [(2.2, 3.5)]
    d.edge([(215, 215), (255, 215), (255, 160), (293, 160)], out)
    d.edge([(215, 215), (255, 215), (255, 340), (293, 340)], out)
    for y in (70, 145, 220, 295):
        d.edge([(515, 160), (566, 160), (566, y), (618, y)], use)
    d.edge([(515, 340), (566, 340), (566, 370), (618, 370)], use)
    d.edge([(405, 124), (405, 50), (125, 50), (125, 177)], [(5.2, 7)], dashed=True)
    d.text(265, 40, "--resume continues a stopped run", 13)
    d.save()


def training_loop():
    dwell, travel = .75, .65
    step = dwell + travel
    total = 2 * 6 * step + 2.4
    d = Diagram("training-loop", 880, 410, total, "The training loop: scramble, look ahead, set targets, learn, refresh, repeat")
    places = [(150, 85), (440, 85), (730, 85), (730, 225), (440, 225), (150, 225)]
    stages = [("Scramble", ["2,048 solved cubes, by", "1 to 10, later 26, turns"]),
              ("Look ahead", ["try all 12 turns on each,", "24,576 cubes to score"]),
              ("Set targets", ["1 + the lowest score,", "from an older copy"]),
              ("Learn", ["move the network's guesses", "towards the targets"]),
              ("Refresh the older copy", ["every 200 steps"]),
              ("Out of time?", ["5 hours in the main run,", "about 85,000 steps"])]
    last = 2 * 6 * step
    for i, ((x, y), (name, lines)) in enumerate(zip(places, stages)):
        d.node(x, y, 212, 90, name, lines, lit=[((i + 6 * lap) * step, (i + 6 * lap) * step + dwell) for lap in (0, 1)])
    ends = [[(256, 85), (332, 85)], [(546, 85), (622, 85)], [(730, 130), (730, 178)],
            [(624, 225), (548, 225)], [(334, 225), (258, 225)], [(150, 180), (150, 132)]]
    for i, points in enumerate(ends):
        runs = [((i + 6 * lap) * step + dwell - .2, (i + 6 * lap + 1) * step + .15) for lap in (0, 1)]
        d.edge(points, runs[:1] if i == 5 else runs)
    d.edge([(150, 270), (150, 350), (333, 350)], [(last - travel - .2, last + .25)])
    d.node(440, 350, 212, 66, "Finished", ["saves latest.pt"], lit=[(last + .1, last + 1.7)])
    d.text(162, 161, "no", 13, anchor="start")
    d.text(162, 305, "yes", 13, anchor="start")
    d.save()


def watching():
    d = Diagram("watching", 880, 260, 5, "Training writes live.pt, and the window reads it")
    for x, w, name in ((20, 220, "Training program"), (470, 390, "Window program")):
        d.back.append(f'<rect x="{x}" y="24" width="{w}" height="170" rx="16" fill="{PANEL}" fill-opacity=".45" stroke="{TILE}" stroke-width="1.5"/>')
        d.text(x + 18, 52, name, 14, anchor="start", weight=600)
    d.node(130, 125, 170, 72, "rl/train.py", ["keeps training"], lit=[(.1, .7)])
    d.node(355, 125, 150, 72, "live.pt", ["weights and stats"], "file", lit=[(1.3, 1.9)])
    d.node(570, 125, 166, 72, "rl/live.py", ["loads the new network"], lit=[(2.9, 3.4)])
    d.node(765, 125, 160, 72, "rl/watch.py", ["solves 100 cubes"], lit=[(3.9, 4.5)])
    d.edge([(215, 125), (278, 125)], [(.5, 1.6)])
    d.edge([(430, 125), (485, 125)], [(2.1, 3.1)])
    d.edge([(653, 125), (683, 125)], [(3.3, 4.2)])
    d.text(570, 228, "checks for a new one every second", 13)
    d.text(130, 228, "writes every 5 seconds or so", 13)
    for x, period in ((130, 5), (570, 1)):
        cls = d.animate([(0, "opacity:1"), (period * .12, "opacity:1"), (min(period * .6, 1), "opacity:.15"), (period, "opacity:.15")], period)
        d.front.append(f'<circle class="{cls}" cx="{x}" cy="206" r="4" fill="{GREEN}"/>')
    d.save()


def find_imports():
    """What each file imports from the project, read from the code: {file: {file: only when needed}}."""
    files = {f"{folder}.{path.stem}": f"{folder}/{path.name}" for folder in ("game", "rl")
             for path in (ROOT / folder).glob("*.py") if path.stem != "__init__"}
    found = {}
    for module, name in files.items():
        found[name] = {}
        for indent, target in re.findall(r"^( *)(?:from|import) ((?:game|rl)\.\w+)", (ROOT / name).read_text(encoding="utf-8"), re.M):
            found[name][files[target]] = bool(indent) and found[name].get(files[target], True)
    return found


def dependencies():
    """The programs on the left and what each one uses, read from the import lines."""
    imports = find_imports()
    columns = ((150, ["game/play.py", "rl/train.py", "rl/watch.py", "rl/evaluate.py", "rl/search.py", "rl/look_inside.py", "rl/tune.py",
                     "rl/export_web.py"]),
               (440, ["rl/live.py", "rl/network.py", "rl/env.py", "rl/brain_page.py"]),
               (730, ["game/rules.py", "game/view.py", "game/view_circles.py", "game/view_cube.py", "game/view_grid.py", "game/style.py"]))
    spots = {}
    for x, names in columns:
        for i, name in enumerate(names):
            spots[name] = x, 100 + i * 66 + (66 if len(names) == 4 else 0)
    assert set(spots) == set(imports), set(spots) ^ set(imports)
    roots, hold = columns[0][1], 2.6
    d = Diagram("dependencies", 880, 656, hold * len(roots), "Which files each program uses")
    for x, words in ((150, "Programs"), (440, "Learning"), (730, "The game")):
        d.text(x, 44, words, 16, TEXT, weight=600)
    for name, (x, y) in spots.items():
        kind = name.split("/")[0]
        d.front.append(f'<rect x="{x - 95}" y="{y - 22}" width="190" height="44" rx="11" fill="{PANEL}" stroke="{KINDS[kind]}" stroke-opacity=".55" stroke-width="1.5"/>')
        d.text(x, y + 5, name, 14, KINDS[kind], weight=600)
    for i, root in enumerate(roots):
        # Everything it needs, directly or through another file
        needed, queue = {root: False}, [root]
        while queue:
            here = queue.pop(0)
            for other, lazy in imports[here].items():
                if not lazy and other not in needed:
                    needed[other] = False
                    queue.append(other)
        for other, lazy in imports[root].items():
            if lazy:
                needed.setdefault(other, True)
        x, y = spots[root]
        parts = f'<rect x="{x - 95}" y="{y - 22}" width="190" height="44" rx="11" fill="{GREEN}" fill-opacity=".14" stroke="{GREEN}" stroke-width="3"/>'
        for other, lazy in needed.items():
            if other == root:
                continue
            ox, oy = spots[other]
            dash = ' stroke-dasharray="5 5"' if lazy else ""
            parts += f'<rect x="{ox - 95}" y="{oy - 22}" width="190" height="44" rx="11" fill="{GREEN}" fill-opacity=".07" stroke="{GREEN}" stroke-width="2"{dash}/>'
            if ox > x and other in imports[root]:
                bend = (x + 95 + ox - 95) / 2 if ox - x < 400 else None
                path = (f"M{x + 95} {y}C{bend} {y} {bend} {oy} {ox - 95} {oy}" if bend else
                        f"M{x + 95} {y}C{x + 125} {y} {x + 125} 78 {x + 175} 78H{ox - 175}C{ox - 125} 78 {ox - 125} {oy} {ox - 95} {oy}")
                parts += f'<path d="{path}" fill="none" stroke="{GREEN}" stroke-opacity=".75" stroke-width="2"{dash}/>'
        d.back.append(f'<g class="{d.lit([(hold * i + .05, hold * (i + 1) - .4)], .2, .3)}" opacity="0">{parts}</g>')
    d.back.reverse()
    d.text(440, 640, "Lit up: everything the program needs. Lines: what it imports itself. Dashed: loaded only when it's used.", 13)
    d.save()


def main():
    import pygame
    pygame.font.init()
    if "--refresh" in sys.argv:
        collect()
    data = json.loads(DATA.read_text(encoding="utf-8"))
    for draw in (hero, decision, learning, conv, network, search, progress):
        draw(data)
    for draw in (pipeline, training_loop, watching, dependencies):
        draw()


if __name__ == "__main__":
    main()
