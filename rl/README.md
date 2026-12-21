# Training

A network learns to estimate how many turns a cube is from solved. To solve a cube, try all 12 turns and take the one that leads to the lowest estimate. For full scrambles, beam search keeps the 2,000 best positions open at each turn.

The [main README](../README.md) explains how it learns, with animated diagrams. This page covers the commands and the code.

```
python -m rl.train --run full-circles --max-turns 10 --minutes 60     train the main network: one hour on short scrambles,
python -m rl.train --run full-circles --resume --max-turns 26 --minutes 300     then four more on scrambles of up to 26 turns
python -m rl.train --watch                        a short run: scrambles of up to 5 turns
python -m rl.train --net mlp                      train the baseline
python -m rl.train --resume --minutes 30          carry on until 30 minutes in total
python -m rl.watch                                open the window at any time
python -m rl.evaluate                             score a network on 1,000 cubes per scramble length
python -m rl.search                               score it on full scrambles, with beam search
python -m rl.look_inside                          draw a page about what its filters learned
python -m rl.tune                                 tune the training settings with a genetic algorithm
```

Ctrl+C stops training and saves it in `models/<run>/`. All commands except `rl.train` use the run `full-circles` unless you add `--run name`. To change that, edit `MAIN_RUN` in `live.py`.

## Watching

The window shows 100 test cubes being solved by the newest network. Each row has its own scramble length. Green cubes are solved, red ones ran out of turns, and the number is the network's guess of turns left.

| Key | Action |
|---|---|
| Click a cube | See it large, as circles and in 3D |
| C | Switch the small pictures between cubes and circles |
| V | Turn the view off or on. While it's off, no cubes are solved and only the numbers update |
| `+` / `-` | Change speed |
| Esc | Back to all cubes, or close |

The window is a separate program, so you can close it and open it again without affecting training.

These are new scrambles, not the training batches. Training scores thousands of cubes per step once each and throws them away, so there's nothing in them to watch.

## How it learns

Each step:

1. Scramble 2,048 solved cubes by 1 to `--max-turns` random turns.
2. Try all 12 turns on each, and score the results with an older copy of the network.
3. Set each cube's target to 1 + the lowest of those scores. A solved cube scores 0, and any other cube at least 1.
4. Move the network's estimates towards the targets (mean squared error, Adam).

The older copy is refreshed every 200 steps. Correct estimates spread outwards from the solved cube, about one turn per refresh.

## Files

| File | Job |
|---|---|
| `network.py` | The circle CNN and the MLP |
| `env.py` | Scrambles and turns thousands of cubes at once |
| `train.py` | The learning loop, and saving |
| `evaluate.py` | Solves cubes with a network, and counts how many it gets |
| `search.py` | Beam search: keeps the 2,000 best positions open at each turn. `game.play --player ai` uses it |
| `live.py` | Saved networks, and the snapshots the window reads |
| `look_inside.py` | Experiments on what the circle CNN's filters learned |
| `export_web.py` | Prepares the network and the rules for the web page in `docs/play/` |
| `brain_page.py` | Draws the page that shows them |
| `tune.py` | A genetic algorithm that tunes the training settings. See below |
| `watch.py` | The window. It's drawn by `game/view_grid.py` |

## Tuning with a genetic algorithm

`python -m rl.tune` looks for better training settings: the learning rate, the longest scramble, and how often the older copy is refreshed. Its own settings are in [configs/tuning/ga.toml](../configs/tuning/ga.toml).

1. Every member of the population starts from the same trained network and trains on for 8 minutes with its own settings.
2. Each member is scored by how short its solutions are: 200 full scrambles, a narrow beam search of 200 positions, and 40 turns for a cube it can't solve.
3. The best 2 carry over unchanged. The rest of the next generation are children of two parents, each picked by a tournament (the best of 3 members chosen at random). A child takes each setting from one parent or the other, then every setting is nudged by about 30%.
4. After 4 generations of 8, the best settings train for an hour. So does a **control**, with the normal settings, for the same hour. Both are then scored on 300 new cubes with the full search.

The control matters because any extra training helps. The search has only found something if the tuned network beats the control.

**Result (2026-12-21):** it didn't. The best settings (learning rate 0.000235, up to 23 turns, refresh every 168 steps) averaged 23.81 turns, the control 23.62, and the starting network 23.95. All three solved 300 of 300. The control is now the main network, `full-circles`.

Every result is saved in `results/<study>/` as soon as it's ready. If the search stops, run the same command and it carries on from there.

## The circle CNN

| Step | Shape |
|---|---|
| 54 colours, each turned into 64 features, plus which position it is | `(B, 54, 64)` |
| 4 blocks: slide 3-wide filters round all nine circles, then each dot merges its two circles | `(B, 54, 64)` |
| Flatten, then Linear + ReLU | `(B, 512)` |
| Estimated turns left | `(B,)` |

It has about 1.9 million weights. The MLP baseline has about 3.8 million.
