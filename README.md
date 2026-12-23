# cube-rl

[![Tests](https://github.com/AZURIIEAL/cube-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/AZURIIEAL/cube-rl/actions/workflows/tests.yml)

Training a neural network to solve a Rubik's cube with reinforcement learning. The cube is shown two ways at once: as nine flat circles and as a 3D cube. Turn either one and the other follows. The network is a CNN whose filters slide round the circles, written in PyTorch, and the game is written in Python with pygame.

![The trained network solving a scrambled cube in 21 turns. The coloured dots slide round the circles while the 3D cube makes the same turns.](docs/diagrams/hero.svg)

**[Try it in your browser](https://azuriieal.github.io/cube-rl/play.html)**: scramble the cube, press Start, and the network solves it.

The circle design comes from [RubiksCubeControlWpf](https://github.com/AdamWhiteHat/RubiksCubeControlWpf) by AdamWhiteHat. This is a new version in Python.

## Results

Fully scrambled cubes, solved with beam search that keeps 2,000 positions open. In each row, both networks got the same 100 cubes:

| Random turns | Circle CNN (main) | Average solution | MLP (baseline) | Average solution |
|---|---|---|---|---|
| 25 | **100 of 100** | 23.5 turns | 98 of 100 | 26.5 turns |
| 50 | **100 of 100** | 23.8 turns | 99 of 100 | 27.1 turns |
| 100 | **100 of 100** | 24.1 turns | 99 of 100 | 27.4 turns |
| 1,000 | **100 of 100** | 23.9 turns | 99 of 100 | 27.3 turns |

The CNN trained for five hours on an RTX 3050 and the MLP for one, so this table isn't a fair race between them. With one hour each, the CNN averaged 25.4 to 26.1 turns on these cubes. The CNN thinks for about 3 seconds per cube and the MLP for about half a second. More shuffling doesn't make a cube harder after a while, because any cube can be solved in 26 quarter turns or fewer. See [Circle CNN or MLP?](#circle-cnn-or-mlp) for the comparison with equal training time. Both trained networks can be [downloaded](#download-the-trained-networks).

## Setup

Needs Python 3.13. These commands are for Windows PowerShell, and install the PyTorch build for NVIDIA GPUs.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Download the trained networks

To skip training, download the networks from the [v1.0 release](https://github.com/AZURIIEAL/cube-rl/releases/tag/v1.0). Run this in the project folder:

```
$release = "https://github.com/AZURIIEAL/cube-rl/releases/download/v1.0"
mkdir models\full-circles, models\ten-mlp
curl.exe -L "$release/full-circles.pt" -o models\full-circles\latest.pt
curl.exe -L "$release/ten-mlp.pt" -o models\ten-mlp\latest.pt
python -m game.play --player ai
```

`full-circles` (7.4 MB) is the main network, and `ten-mlp` (15.3 MB) is the baseline, used with `--run ten-mlp`. They're for playing and scoring. They can't be trained further with `--resume`, because the optimizer's state isn't included.

## Commands

```
python -m game.play                      play it yourself
python -m game.play --player ai          watch the trained network solve a cube
python -m game.play --player ai --manual scramble it yourself, then let the network solve it
python -m game.play --player undo        watch a bot take the scramble back
python -m rl.train --run full-circles --max-turns 10 --minutes 60               train the main network: one hour on short scrambles,
python -m rl.train --run full-circles --resume --max-turns 26 --minutes 300      then four more on scrambles of up to 26 turns
python -m rl.train --watch               a short run, with a window showing 100 cubes being solved
python -m rl.watch                       open that window again at any time
python -m rl.evaluate                    score the network without search
python -m rl.search                      score it with beam search
python -m rl.look_inside                 see what the network's filters learned
python -m rl.tune                        tune the training settings with a genetic algorithm
python -m rl.export_web                  prepare the network for the web page (needs pip install onnx onnxscript)
python -m pytest                         run the tests
```

`--player ai`, `rl.watch`, `rl.evaluate`, `rl.search` and `rl.look_inside` use the run called `full-circles`. Add `--run name` to use another one. The game's controls are in [game/README.md](game/README.md), and every training option is in [rl/README.md](rl/README.md).

### Scramble it yourself

```
python -m game.play --player ai --manual
```

1. **Scramble:** turn the cube with the keys, or drag the circles or the 3D cube. Middle slices are fine too. `Z` takes a turn back, and `S` adds a random scramble.
2. **Start:** click **Start** or press `Enter`. The network thinks for a few seconds, then solves the cube while you watch.
3. **Go again:** turn the solved cube to begin a new scramble.

In a normal `--player ai` window, press `M` or click **Scramble by hand** to switch to this mode. `M` also switches back to automatic scrambles.

### In the browser

[The web page](https://azuriieal.github.io/cube-rl/play.html) runs the main network on the visitor's own computer, with ONNX Runtime Web. It uses the graphics card if the browser allows it (WebGPU), and the processor otherwise. iPhones and iPads always use the processor, because a [Safari bug](https://bugs.webkit.org/show_bug.cgi?id=304810) closes the page when they use the graphics card. It times the network when it loads, then picks how many positions to keep open (250 to 2,000) so that a full scramble takes about 10 seconds. With fewer positions, solutions are a few turns longer. If it finds nothing, it tries again with twice as many, up to 2,000, which takes longer.

After training a new main network, run `python -m rl.export_web` to update the page. To try the page on your own computer, run `python -m http.server -d docs` and open http://localhost:8000/play.html.

## How the network learns

| | |
|---|---|
| Sees | The colours of the 54 dots |
| Does | Turns one of six circles, clockwise or anticlockwise: 12 possible turns |
| Learns | To guess how many turns a cube is from solved |
| Network | Four circle blocks of 64 filters and two fully connected layers, about 1.9 million weights |

Nobody shows it how to solve a cube. It's told only that a solved cube is 0 turns away, and works out the rest.

### How it picks a turn

It tries all 12 turns in its head, guesses how far each result is from solved, and takes the lowest.

![The cube is copied 12 times with one turn made on each. The network gives each copy a guess, and the lowest one is chosen.](docs/diagrams/decision.svg)

### How it teaches itself

A cube must be one turn further from solved than the best cube it can reach. So the network looks one turn ahead and uses its own guesses there to correct its guess now. This is called value iteration.

![Three steps: guess how far a cube is from solved, score the 12 cubes one turn ahead, then move the guess towards the best of those plus 1.](docs/diagrams/learning.svg)

At first only the cubes next to the solved one get a sensible target. Those guesses become right, then the cubes two turns away can learn from them, and so on outwards:

![Bars for scrambles of 1 to 10 turns growing during an hour of training. Short scrambles reach 100% first. At the end, 8 turns reaches 88%, 9 turns 70% and 10 turns 47%.](docs/diagrams/progress.svg)

### How it solves a full scramble

Taking the single best turn works for short scrambles, but one wrong guess is enough to get lost. **Beam search** keeps the 2,000 most promising positions at every turn and drops the rest, until one of them can be solved.

![A chart of one real search over 21 turns. The path that solves the cube starts near the top of the beam, falls to place 866 at turn 5 and 151 at turn 12, then climbs to first place.](docs/diagrams/search.svg)

In this search the path that solved the cube was once ranked 866th. With only the favourite kept, it would have been thrown away at the first turn.

## Workflow

### From training to a solved cube

![rl.train writes latest.pt and live.pt. rl.evaluate, rl.search, game.play and rl.look_inside read latest.pt, and rl.watch reads live.pt.](docs/diagrams/pipeline.svg)

Dashed yellow boxes are files. Pressing Ctrl+C during training saves both before exiting.

### The training loop

One step trains on 2,048 cubes, so the main network's five hours came to 84,990 steps and about 174 million cubes.

![Each step scrambles cubes, looks one turn ahead, sets targets with an older copy of the network, and learns. The older copy is refreshed every 200 steps.](docs/diagrams/training-loop.svg)

The targets come from an older copy so that the network isn't chasing its own changing answers.

### Watching it learn

With `--watch`, training opens a window that shows 100 cubes being solved by the newest network. It's a separate program that shares one file with training, so a slow or closed window doesn't hold training up.

![The training program writes live.pt. The window program checks it every second and solves cubes with the newest network.](docs/diagrams/watching.svg)

## The network

![54 colours pass through four circle blocks and a fully connected layer, and come out as one number. Inside a block: slide, merge and add.](docs/diagrams/network.svg)

Each dot is one sticker, and every dot sits on two circles. A turn slides dots along a circle, so dots that are neighbours on a circle belong together. That's why the filters slide round the circles and not over a flat picture of the cube.

### What a circle filter does

A filter looks at three neighbouring dots on a circle. It has a number for each colour in each of the three slots: above 0 means it likes that colour there, below 0 means it doesn't. At each dot it adds up the numbers for the colours it finds, plus one for the place, and turns negative results into 0.

![A three-dot window steps round a circle of 12 dots. At each step, three numbers from the filter's table are added up and the result fills in one dot of the output.](docs/diagrams/conv.svg)

Nobody chose these numbers. This filter, number 55, taught itself to look for a run of green.

## Looking inside the network

**[Open the page](https://azuriieal.github.io/cube-rl/look_inside.html)**. It looks inside the trained network with five simple experiments, and explains each one for someone new to neural networks:

1. **Read the weights**: which colours each of the 64 filters likes, with one filter's sum worked out by hand.
2. **Activation maps**: shows where each filter fires on a real cube.
3. **What excites each filter**: from 20,000 cubes, the ones where each filter fires hardest.
4. **Switch it off**: silences filters and counts the cubes the network no longer solves.
5. **Are its guesses any good?** Checks them against the true distance of all 105,046 cubes within 5 turns of solved.

It solved 87% of the test scrambles (6 to 10 turns, no search). Switching off any one filter cost at most 1 percentage point, but whole blocks matter: without block 2 it still solved 79%, and without block 4 only 0.4%. So what it knows is spread across many filters, but it does depend on the circles.

The page is [docs/look_inside.html](docs/look_inside.html), published with GitHub Pages from the `docs/` folder, along with a [front page](https://azuriieal.github.io/cube-rl/). To redraw the page from your own trained network:

```
python -m rl.look_inside --out docs/look_inside.html
```

The first run takes about 3 minutes on an RTX 3050. The results are saved in `models/`, so later runs redraw the page in seconds.

## Circle CNN or MLP?

The baseline is an MLP: plain fully connected layers that know nothing about circles. Both trained for one hour on the same GPU, on scrambles of up to 10 turns:

| | Circle CNN | MLP |
|---|---|---|
| Weights | 1.9 million | 3.8 million |
| Cubes trained on | 36 million | 215 million |
| Solves 8-turn scrambles, no search | 84.2% | **90.8%** |
| Solves 10-turn scrambles, no search | 46.8% | **54.2%** |
| Solves full scrambles, with search | **400 of 400** | 395 of 400 |
| Average solution, 1,000-turn scrambles | **26.1 turns** | 27.3 turns |
| Thinking time per cube, with search | 3.1 s | **0.55 s** |

The CNN learns about as much from each cube with half the weights, and with the same search it finds shorter solutions. The MLP is much faster, so in an hour it sees six times more cubes, and it scores higher without search. It can also afford a wider search: with 10,000 positions it solved 100 of 100 cubes in 24.5 turns on average, taking 2.1 seconds each. That was on a different set of cubes.

The CNN is the main network because its circles are what this project is about, and it's the one that trained for four more hours. These are single runs, so small differences may be luck.

## Making it better

Two things were tried on the CNN after its first hour. Average solutions on the same 200 cubes of 100 random turns, all solved:

| Network | Training | Average solution |
|---|---|---|
| First hour | 1 hour, up to 10 turns | 25.9 turns |
| Longer scrambles | + 3 hours, up to 26 turns | 24.4 turns |
| Normal settings again (main) | + 1 more hour | **24.2 turns** |
| Genetic algorithm's settings | + 1 more hour | **24.2 turns** |

**More training on longer scrambles helped.** Both changed at once, so this doesn't show which one mattered.

**The genetic algorithm didn't help.** It trained 26 networks with different learning rates, scramble lengths and refresh intervals, and bred the best ones. Its winner did no better than a control that trained for the same extra hour with the normal settings: on 300 other cubes, the averages were 23.8 and 23.6 turns. See [how it works](rl/README.md#tuning-with-a-genetic-algorithm).

## Code structure

```
game/              the game; see game/README.md
  rules.py         cube logic
  view.py          the window
  view_circles.py  the nine circles
  view_cube.py     the 3D cube
  view_grid.py     100 small cubes, for watching training
  style.py         colours and sizes
  play.py          play it or watch a bot
rl/                learning; see rl/README.md
  env.py           scrambles and turns thousands of cubes at once
  network.py       the circle CNN and the MLP
  train.py         trains a network
  watch.py         shows 100 cubes being solved while it trains
  evaluate.py      scores a network without search
  search.py        beam search
  live.py          saved networks
  look_inside.py   experiments on what the filters learned
  export_web.py    prepares the network and rules for the web page
  brain_page.py    draws the page that shows them
  tune.py          a genetic algorithm that tunes the training settings
configs/tuning/    settings for rl.tune
docs/              pictures and pages
  make_diagrams.py   redraws the animated diagrams
  diagram_data.json  the real examples they show
  look_inside.html   a guided look inside the trained network
  index.html         front page
  play.html, play/   the web page where the network solves your scrambles
  PLAN.md            the plan, and what has been done
tests/             run with python -m pytest; GitHub also runs them on every push
models/            saved networks (from training or the release, not in git)
results/           what rl.tune tried and how each one scored (not in git)
```

### What depends on what

![Eight programs on the left light up in turn, with the files each one needs. All of them use rules.py.](docs/diagrams/dependencies.svg)

`rules.py` imports nothing from the rest of the project.

To redraw the diagrams, run `python docs/make_diagrams.py`. Add `--refresh` to collect new examples from your own trained network first.

## Design principles

| Principle | In this project | Why |
|---|---|---|
| One source of truth | Both views, training and scoring all use the turns in `rules.py` | The network trains on the same cube you watch |
| One state, two views | The circles and the 3D cube draw the same 54 colours | They can't disagree |
| Rules separate from graphics | `rules.py` doesn't know about pygame | Training runs fast, with no window |
| Load only what's needed | `play.py` imports PyTorch only for the AI | Playing it yourself starts quickly |
| Keep the window smooth | The AI searches in the background | You can look around while it thinks |
| Safe saves | Networks are saved under a temporary name, then swapped in | A crash can't corrupt a saved network |
| Fair scoring | Networks are scored on the same cubes, made from a fixed seed | Scores can be compared |

### Design patterns

| Pattern | Where | What it does |
|---|---|---|
| Model-View-Controller | `rules.py`, the views, `play.py` | Splits the game into logic, graphics and control |
| Strategy | `make_player()` in `play.py` | Each bot is a function from game to turn, so they're interchangeable |
| Strategy | `CirclesView` and `CubeView` | Both offer `draw`, `pick` and `drag`, so the controller treats them alike |
| Registry | `NETWORKS` in `network.py` | Networks are picked by name with `--net` |

[game/README.md](game/README.md) covers the game's own design in more detail, and [rl/README.md](rl/README.md) covers training.

## Licence

[MIT](LICENSE)
