# Implementation plan

The goal: a Rubik's cube you can turn from a set of circles or from a 3D cube, and later an agent that learns to solve full scrambles by turning the circles.

## Design decisions

| Decision | Choice |
|---|---|
| State | The colours of the 54 dots. Both views draw this one list |
| Controls | Nine circles: 3 groups x 3 circles, each turning clockwise or anticlockwise on screen |
| 3D cube | Follows the circles. Dragging it turns the matching circle |
| Agent's actions | 12: the six inner and outer circles, in both directions |
| Main network | CNN along the circles |
| Baseline network | Residual MLP |
| Learning | Value iteration: estimate the moves left, from scrambles of 1 to 30 turns |
| Solving | Beam search guided by the network |

## Stage 1: the game

- [x] `game/rules.py`: state, the 18 turns, scramble, undo, solved check, and turning many cubes at once
- [x] `game/view_circles.py`: nine circles and 54 dots, picking and dragging
- [x] `game/view_cube.py`: the 3D cube, picking, dragging and camera
- [x] `game/view.py`: the window, with both views side by side
- [x] `game/play.py`: keys, mouse, timing, and two bots
- [x] `tests/`: rules, geometry, and controls driven by simulated input

Done when turning any slice in either view turns the same slice in the other.

## Stage 2: learning

- [x] `rl/network.py`: the circle CNN and the MLP. Both take `(B, 54)` colours and return `(B,)` moves left
- [x] `rl/train.py`: value iteration. Target = 1 + the lowest estimate after each of the 12 turns; solved = 0
- [x] `rl/watch.py`: a window showing 100 cubes being solved during training, which can be opened and closed at any time
- [x] Compare both networks with equal training time on scrambles of up to 10 turns. Only 105,046 cubes are within 5 turns of solved, so a network could memorise those
  - Result (2026-12-20, one 60-minute run each, 2,000 new cubes per length, no search): the MLP won. It solved 90.8% / 54.2% / 4.8% at 8 / 10 / 14 turns, and the circle CNN solved 84.2% / 46.8% / 3.7%. The MLP trained on 215 million cubes and the CNN on 36 million, because the MLP is about 6 times faster
- [ ] Measure training speed, and use it to estimate the time full scrambles need

## Stage 3: full scrambles

- [x] `rl/search.py`: beam search
  - Result (2026-12-20, `ten-mlp`, 2,000 positions per turn, limit 40 turns): solved 100 of 100 scrambles of 25 random turns, in 26.9 turns on average and about 0.5 s of search each
  - Result (2026-12-20, both networks on the same 400 cubes of 25 to 1,000 random turns): the circle CNN solved 400 and the MLP 395. The CNN's solutions were about one turn shorter, and it took 3.1 s per cube against 0.55 s
  - Decision: the circle CNN (`ten-circles`) stays the main network
- [x] Train on longer scrambles: 3 more hours at up to 26 turns
  - Result (2026-12-21, the same 200 cubes of 100 random turns, all solved): 24.4 turns on average, down from 25.9
- [x] `rl/tune.py`: a genetic algorithm that tunes the training settings
  - Result (2026-12-21, 300 new cubes, all solved): no gain. Its best settings averaged 23.81 turns and the control 23.62
  - Decision: the control is the main network, saved as `full-circles`. It was trained in three parts (`ten-circles`, `deep-circles`, `control-ga`), 5 hours in total
- [x] Share solved and average length on long scrambles: done in `rl/search.py`, at 25, 50, 100 and 1,000 random turns
- [x] `python -m game.play --player ai`: find a solution, then play it on both views. Rename colours with `relative()` first, so cubes with moved centres still work

## Stage 4: explaining it

- [x] `rl/look_inside.py` and `rl/brain_page.py`: what the filters learned, as `docs/look_inside.html`
- [x] `docs/make_diagrams.py`: animated diagrams for the README, from real examples
- [x] `docs/index.html`: front page

If full scrambles had stalled, the backup was a network that predicts the last scramble turn, with the same beam search.
