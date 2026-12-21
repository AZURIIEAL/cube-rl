# The cube game

A Rubik's cube shown as nine circles and as a 3D cube. Turn either one and the other follows.

![The circles and the 3D cube side by side, part-way through the same turn.](../docs/screenshot.png)

Run these from the project folder (the one above this), with the virtual environment active:

```
python -m game.play                    play it yourself
python -m game.play --player ai        watch the trained network solve a cube
python -m game.play --player ai --manual    scramble it yourself, then let the network solve it
python -m game.play --player undo      watch a bot take the scramble back
python -m game.play --player random    watch random turns
```

The network thinks for about 3 seconds before it starts turning. To use another one, add `--run name`.

`--scramble 5` sets how many turns a scramble has, and `--seed 1` makes the scrambles repeatable.

## Scramble it yourself

With any bot, press `M` or click **Scramble by hand** (or start with `--manual`). The cube goes back to solved and waits for you:

1. Turn it with the keys or the mouse, as below. `S` adds a random scramble and `Z` takes a turn back.
2. Press `Enter` or click **Start**, and the bot solves it from there.
3. When it's done, turn the cube again for another go, or press `M` for automatic scrambles.

## Controls

Pick a circle, then turn it:

| | `Q` inner | `W` middle | `E` outer |
|---|---|---|---|
| **`1` top** | U | E | D |
| **`2` left** | F | S | B |
| **`3` right** | R | M | L |

| Key | Action |
|---|---|
| Right / Left | Turn the selected circle clockwise / anticlockwise, as seen on the circles |
| S | Scramble |
| Z | Undo |
| R | Reset to solved |
| N | Show the position numbers |
| C | Reset the camera |
| `+` / `-` | Change speed |
| Space | Pause a bot |
| M | With a bot: scramble by hand, or go back to automatic scrambles |
| Enter | Start the bot after scrambling by hand |
| Esc | Quit |

With the mouse:

| Drag | Result |
|---|---|
| A circle's line | Turns that circle |
| A dot, or a sticker on the cube | Turns one of its two slices, whichever fits the drag direction |
| The space around the cube | Moves the camera |

When you let go, the slice snaps to the nearest quarter turn. Going back to where it started doesn't count as a move.

## How the circles work

Each circle is one slice of the cube, and each dot is one sticker. Every dot sits where two circles cross, because every sticker belongs to two slices that can slide it. A quarter turn moves the 12 dots on a circle three places along. Inner and outer circles also spin the 9 dots of a face.

## Architecture

```
        play.py                          rl/  (training)
  window, input, timing                    |
      |            |                       |
      v            v                       |
   view.py      rules.py  <----------------+
      |         cube logic
      |---- view_circles.py
      |---- view_cube.py
```

| File | Job | Main contents |
|---|---|---|
| `rules.py` | Decides what happens | `CubeGame`, `TURNS`, `ACTIONS`, `step_many()` |
| `view_circles.py` | Draws the circles and reads drags on them | `CirclesView` |
| `view_cube.py` | Draws the 3D cube and reads drags on it | `CubeView` |
| `view.py` | Lays out the window | `View` |
| `view_grid.py` | Draws 100 small cubes, for watching training | `GridView` |
| `style.py` | What the views share | Colours, `Turn` |
| `play.py` | Runs it: input, time, choice of player | `Session`, `main()`, `make_player()` |

### How the two views stay together

They never talk to each other. `Session` holds the game and at most one `Turn`: which circle, and how far it has gone. Both views draw that same turn every frame, and a drag in either view only changes the turn.

## Design patterns

- **Model-View-Controller**: `rules.py` is the model, the views only draw, and `play.py` is the controller.
- **Strategy**: every bot is a function that takes a game and returns a `(circle, direction)`, `THINKING` while it's still working it out, or `None` to give up. Both views offer the same methods (`draw`, `pick` and `drag`), so `Session` treats them alike.
- **Game loop**: 60 frames a second, with turns animated over several frames.

## Using the rules without a window

```python
from game.rules import CubeGame

game = CubeGame(seed=1)
game.scramble(game.scramble_turns(25))
game.step(0)               # one of the 12 actions, 0 to 11
print(game.state, game.solved)
```

`state` is a list of 54 colours, one per position. The numbering is drawn at the top of `rules.py`. For thousands of cubes at once, use `step_many()`, `expand_many()` and `solved_many()`.

The actions are in pairs, clockwise then anticlockwise on screen: U (0, 1), D (2, 3), R (4, 5), L (6, 7), F (8, 9), B (10, 11).

## Making changes

| To change | Edit |
|---|---|
| Colours | `style.py` |
| Circle positions and sizes | The constants at the top of `view_circles.py` |
| Keys | The key tables at the top of `play.py`, and `Session.key()` |
| Add a bot | Add its name to the `--player` choices and the label list in `main()`, and return its function from `make_player()` |
