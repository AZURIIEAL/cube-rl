import os

os.environ["SDL_VIDEODRIVER"] = "dummy"

import sys
import time

import pygame
import pytest
import torch
from torch.nn import functional as F

import rl.live
import rl.search
import rl.train
import rl.tune
from game.play import THINKING
from game.rules import ACTIONS, CIRCLE_DOTS, CubeGame
from rl.env import Cubes, relative
from rl.evaluate import best_actions, exam, solve
from rl.look_inside import PLACES, hear, read_weights
from rl.network import NETWORKS, CircleBlock, CircleCNN, build, score
from rl.search import beam_search
from rl.train import targets
from rl.tune import GeneticAlgorithm, Study


class Oracle(torch.nn.Module):
    """Knows the true distance of every cube up to 3 turns from solved, and says 9 for the rest."""

    def __init__(self):
        super().__init__()
        cubes = Cubes("cpu")
        self.known, layer = {tuple(cubes.goal.tolist()): 0.0}, cubes.goal[None]
        for distance in (1.0, 2.0, 3.0):
            found = []
            for state in cubes.expand(layer).flatten(0, 1).tolist():
                if tuple(state) not in self.known:
                    self.known[tuple(state)] = distance
                    found.append(state)
            layer = torch.tensor(found, dtype=torch.uint8)

    def forward(self, states):
        return torch.tensor([self.known.get(tuple(state), 9.0) for state in states.tolist()])


@pytest.fixture(scope="module")
def oracle():
    return Oracle()


def test_batches_match_the_game():
    cubes = Cubes("cpu", seed=0)
    states, games = cubes.goal.repeat(30, 1), [CubeGame() for _ in range(30)]
    for _ in range(15):
        actions = torch.randint(12, (30,))
        assert (cubes.expand(states)[torch.arange(30), actions] == cubes.step(states, actions)).all()
        states = cubes.step(states, actions)
        for game, action in zip(games, actions.tolist()):
            game.step(action)
    assert states.tolist() == [game.state for game in games]
    assert all((a ^ 1) == ACTIONS.index((circle, 1 - direction)) for a, (circle, direction) in enumerate(ACTIONS))


def test_scramble_lengths(oracle):
    cubes = Cubes("cpu", seed=0)
    for length in (0, 1, 2, 3):
        distances = oracle(cubes.scrambled(torch.full((200,), length)))
        assert distances.max() == length  # never further than asked
    assert (oracle(cubes.scrambled(torch.full((200,), 2))) == 2).all()  # a turn is never undone straight away


def test_moved_centres_are_renamed():
    game = CubeGame()
    game.turn(1, 0)  # all three slices of one group: the whole cube has turned
    game.turn(0, 0)
    game.turn(2, 0)
    assert Cubes("cpu").solved(relative(torch.tensor([game.state], dtype=torch.uint8))).all()


def test_filters_are_a_circular_convolution():
    block, x = CircleBlock(8), torch.randn(5, 54, 8)
    weight = block.filters.weight.view(3, 8, 8).permute(1, 2, 0)
    bias = block.filters.bias.view(3, 8).sum(0)
    ours, seen = block.slide(x), [0] * 54
    for dots in CIRCLE_DOTS:
        ring = F.pad(x[:, dots].transpose(1, 2), (1, 1), mode="circular")
        # `slide` adds the middle and both neighbours' biases, which is the same as one bias
        expected = F.conv1d(ring, weight, bias).transpose(1, 2)
        for i, dot in enumerate(dots):
            assert torch.allclose(ours[:, dot, seen[dot]], expected[:, i], atol=1e-5)
            seen[dot] += 1


@pytest.mark.parametrize("name", NETWORKS)
def test_networks_give_one_number_per_cube(name):
    states = Cubes("cpu", 0).training_batch(7, 5)
    network = build(name).eval()
    assert score(network, states).shape == (7,)
    assert torch.allclose(score(network, states), score(network, states, chunk=2), atol=1e-5)


def test_targets_are_one_more_than_the_best_next_cube(oracle):
    cubes = Cubes("cpu", seed=0)
    states = torch.cat([cubes.goal[None], cubes.training_batch(50, 3)])
    assert torch.equal(targets(oracle, cubes, states), oracle(states))


def test_solving_with_perfect_scores_takes_the_shortest_way(oracle):
    cubes = Cubes("cpu", seed=0)
    states = torch.cat([cubes.goal[None], cubes.training_batch(50, 3)])
    assert torch.equal(solve(oracle, cubes, states, 10).float(), oracle(states))
    assert [share for _, share, _ in exam(oracle, 3, 20, "cpu")] == [1.0, 1.0, 1.0]
    last = cubes.step(cubes.goal[None], torch.tensor([6]))
    assert best_actions(oracle, cubes, last).item() == 7


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(rl.live, "ROOT", tmp_path)
    return tmp_path / "models"


def train(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["train", "--net", "mlp", "--run", "t", "--batch", "32", "--check-every", "10", *args])
    rl.train.main()


def test_train_resume_and_watch(models, monkeypatch):
    train(monkeypatch, "--steps", "10", "--max-turns", "2")
    with pytest.raises(SystemExit):
        train(monkeypatch, "--steps", "20")  # won't overwrite a run
    train(monkeypatch, "--steps", "20", "--resume")
    network, saved = rl.live.load_network("t")
    assert saved["stats"]["step"] == 20 and saved["stats"]["cubes"] == 640
    assert saved["stats"]["max_turns"] == 2 and len(saved["stats"]["history"]) == 2

    from rl.watch import Watcher
    pygame.init()
    key = lambda k: watcher.handle(pygame.event.Event(pygame.KEYDOWN, key=k))
    waiting = Watcher(rl.live.LiveNetwork("nothing"))
    waiting.update(0.1)
    waiting.draw()
    assert waiting.show.states is None  # no training yet: it waits

    watcher = Watcher(rl.live.LiveNetwork("t"), speed=20, seed=0)

    def run(seconds, until=lambda: False):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not until():
            watcher.update(0.05)
            watcher.draw()
    run(60, until=lambda: watcher.show.states is not None and watcher.show.taken.max() > 0)  # slow computers need a while
    assert watcher.show.taken.max() > 0 and len(watcher.show.cells()) == 100
    assert watcher.show.rows == [1] * 5 + [2] * 5

    key(pygame.K_v)  # view off: nothing is solved
    before = watcher.show.states
    run(0.2)
    assert watcher.show.states is before
    key(pygame.K_v)
    key(pygame.K_c)
    run(0.2)

    watcher.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(100, 100)))
    assert watcher.focus == 0
    run(0.2)
    assert key(pygame.K_ESCAPE) and watcher.focus is None  # back to the grid
    assert not key(pygame.K_ESCAPE)                        # then close


@pytest.mark.parametrize("middle_turns", [[], [(1, 0), (4, 1)]])
def test_beam_search_solutions_work_in_the_game(middle_turns):
    """Also when middle circles have moved the centres."""
    game = CubeGame(seed=5)
    game.scramble(middle_turns + game.scramble_turns(5))
    plan = beam_search(Oracle(), Cubes("cpu"), game.state, width=2000)
    assert 0 < len(plan) <= 5 + 2 * len(middle_turns)      # a middle turn takes two outer turns to undo
    for action in plan:
        game.step(action)
    assert game.solved


def test_beam_search_gives_up_at_the_limit():
    game = CubeGame(seed=5)
    game.scramble(game.scramble_turns(20))
    assert beam_search(Oracle(), Cubes("cpu"), game.state, width=10, max_turns=3) is None


def test_search_player_thinks_then_solves(monkeypatch):
    monkeypatch.setattr(rl.search, "load_network", lambda run, device: (Oracle().to(device), None))
    player, game = rl.search.SearchPlayer("any"), CubeGame(seed=5)
    for _ in range(2):                                  # the second cube needs a new search
        game.reset()
        game.scramble(game.scramble_turns(5))
        deadline = time.monotonic() + 60
        while not game.solved and time.monotonic() < deadline:
            choice = player(game)
            assert choice is not None
            if choice == THINKING:
                time.sleep(0.01)
            else:
                game.turn(*choice)
        assert game.solved and game.moves <= 5


def test_read_weights_matches_the_network():
    """The brain page's sums by hand give what the first block's filters really output."""
    network, game, heard = CircleCNN(), CubeGame(seed=3), []
    game.scramble(game.scramble_turns(25))
    colours, places = read_weights(network)
    handle = hear(network, 0, heard)
    network(torch.tensor([game.state]))
    handle.remove()
    for dot, options in enumerate(PLACES):
        for side, (_, before, after) in enumerate(options):
            total = places[:, dot, side] + sum(colours[:, slot, game.state[at]] for slot, at in enumerate((before, dot, after)))
            assert torch.allclose(torch.tensor(total).relu(), heard[0][0, dot, side], atol=1e-4)


def test_genetic_algorithm_carries_on_where_it_stopped(models, monkeypatch, tmp_path):
    train(monkeypatch, "--steps", "10", "--max-turns", "2")
    config = {"start_from": "t", "net": "mlp", "population": 4, "generations": 2, "minutes": 0.001, "elites": 1, "tournament": 2,
              "mutation": 0.3, "seed": 0, "cubes": 2, "width": 5, "batch": 16,
              "settings": {"lr": 5e-4, "max_turns": 5, "sync_every": 200},
              "ranges": {"lr": [1e-5, 1e-3], "max_turns": [2, 8], "sync_every": [50, 400]}}
    best = GeneticAlgorithm(config, Study(tmp_path / "study", config)).run()
    again = Study(tmp_path / "study", config)
    assert len(again.records) == 4 + 3                  # one elite isn't trained twice
    for record in again.records.values():
        assert all(low <= record["settings"][name] <= high for name, (low, high) in config["ranges"].items())
    monkeypatch.setattr(rl.tune, "train", None)         # nothing is left to train
    assert GeneticAlgorithm(config, again).run() == best
    with pytest.raises(SystemExit):
        Study(tmp_path / "study", {**config, "seed": 1})


def test_a_new_run_can_start_from_another(models, monkeypatch):
    train(monkeypatch, "--steps", "10", "--max-turns", "2")
    monkeypatch.setattr(sys, "argv", ["train", "--run", "u", "--from", "t", "--steps", "10", "--batch", "32",
                                      "--check-every", "10", "--max-turns", "3", "--lr", "1e-12"])
    rl.train.main()
    (old, _), (new, saved) = rl.live.load_network("t"), rl.live.load_network("u")
    assert saved["net"] == "mlp" and saved["stats"]["step"] == 10 and saved["stats"]["max_turns"] == 3
    states = Cubes("cpu", 1).scrambled(torch.full((8,), 5))
    assert torch.allclose(score(old, states), score(new, states), atol=1e-3)
