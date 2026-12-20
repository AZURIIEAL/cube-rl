"""Train a network to estimate how many turns a cube is from solved.

    python -m rl.train                      circle CNN, scrambles of up to 5 turns
    python -m rl.train --net mlp            the baseline
    python -m rl.train --watch              same, with a window showing 100 cubes being solved
    python -m rl.watch                      open that window later, or again after closing it
    python -m rl.train --resume --steps 20000     continue a run
    python -m rl.train --run long --max-turns 10 --minutes 60     train for a set time
    python -m rl.train --run longer --from long --max-turns 26    a new run that starts from another one's network

Press Ctrl+C to stop; progress is saved.
"""

import argparse
import copy
import math
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from rl.env import ACTIONS, Cubes
from rl.evaluate import exam
from rl.live import ROOT, folder, read, write
from rl.network import NETWORKS, build, score

SNAPSHOT_SECONDS = 5   # how often a window gets a newer network
SAVE_SECONDS = 60


def targets(network, cubes, states):
    """What each cube's score should have been: 1 + the best score after one more turn."""
    children = cubes.expand(states)
    # A turn can't be worth less than 0 more turns if it solves the cube, or 1 if it doesn't
    scores = score(network, children.flatten(0, 1)).view(-1, ACTIONS).clamp(min=1.0)
    best = scores.masked_fill(cubes.solved(children), 0.0).amin(1)
    return (1.0 + best).masked_fill(cubes.solved(states), 0.0)


class Trainer:
    def __init__(self, run, args, device):
        self.run, self.args, self.device = run, args, device
        torch.manual_seed(args.seed)
        self.network = build(args.net).to(device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=args.lr, fused=device == "cuda")
        self.step, self.trained_for, self.trained_cubes = 0, 0.0, 0
        self.loss, self.exam, self.history = None, [], []  # history: [step, loss, average share solved]
        if args.resume:
            self._load(read(folder(run) / "latest.pt"))
        elif args.start_from:
            self._load(read(folder(args.start_from) / "latest.pt"), progress=False)
        # Targets come from an older copy, so the network isn't chasing its own changing answers
        self.older = copy.deepcopy(self.network).requires_grad_(False)
        self.cubes = Cubes(device, args.seed + self.step)

    def _load(self, saved, progress=True):
        """Take over a saved network, and also its progress if this is the same run."""
        self.network.load_state_dict(saved["weights"])
        self.optimizer.load_state_dict(saved["optimizer"])
        for group in self.optimizer.param_groups:
            group["lr"] = self.args.lr
        if not progress:
            return
        stats = saved["stats"]
        self.step, self.trained_for, self.trained_cubes = stats["step"], stats["seconds"], stats["cubes"]
        self.history = stats["history"]

    def stats(self, status):
        return {"status": status, "run": self.run, "step": self.step, "steps": self.args.steps,
                "minutes": self.args.minutes, "cubes": self.trained_cubes, "seconds": self.trained_for,
                "max_turns": self.args.max_turns, "loss": self.loss, "exam": self.exam, "history": self.history}

    def save(self, name, status):
        contents = {"net": self.args.net, "weights": {k: v.cpu() for k, v in self.network.state_dict().items()},
                    "stats": self.stats(status)}
        if name == "latest.pt":
            contents["optimizer"] = self.optimizer.state_dict()
        write(folder(self.run) / name, contents)

    def learn(self):
        """One training step. Returns the loss, still on the GPU."""
        states = self.cubes.training_batch(self.args.batch, self.args.max_turns)
        goal = targets(self.older, self.cubes, states)
        with torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):
            guess = self.network(states)
        loss = F.mse_loss(guess.float(), goal)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
        self.optimizer.step()
        self.step += 1
        self.trained_cubes += self.args.batch
        if self.step % self.args.sync_every == 0:
            self.older.load_state_dict(self.network.state_dict())
        return loss.detach()

    def practise(self):
        """Ten training steps, timed."""
        started = time.monotonic()
        losses = [self.learn() for _ in range(10)]
        self.loss = torch.stack(losses).mean().item()   # waits for the GPU, so the timing is right
        self.trained_for += time.monotonic() - started  # tests and saves aren't counted

    def check(self):
        """Test the network, and print how it's doing."""
        self.exam = exam(self.network, self.args.max_turns, 200, self.device)
        average = sum(share for _, share, _ in self.exam) / len(self.exam)
        self.history.append([self.step, self.loss, average])
        shares = "  ".join(f"{length}:{share:4.0%}" for length, share, _ in self.exam)
        print(f"step {self.step:>7,}  {self.trained_for / 60:5.1f} min  loss {self.loss:.4f}  "
              f"solved by scramble length  {shares}", flush=True)

    def done(self):
        if self.args.minutes:
            return self.trained_for >= self.args.minutes * 60
        return self.step >= self.args.steps

    def train(self):
        last_snapshot, last_save = -math.inf, time.monotonic()
        while not self.done():
            self.practise()
            if not math.isfinite(self.loss):
                raise SystemExit("The loss is no longer a number. Try a lower --lr.")
            if self.step % self.args.check_every == 0 or self.done():
                self.check()
            now = time.monotonic()
            if now - last_snapshot >= SNAPSHOT_SECONDS:
                last_snapshot = now
                self.save("live.pt", "running")
            if now - last_save >= SAVE_SECONDS:
                last_save = now
                self.save("latest.pt", "running")


def open_window(run):
    """Opens the live window. It stays open if training is stopped with Ctrl+C."""
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([sys.executable, "-m", "rl.watch", "--run", run], cwd=ROOT, creationflags=flags)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", choices=list(NETWORKS), help="default: circles")
    parser.add_argument("--run", help="name for this run (default: the network's name)")
    parser.add_argument("--from", dest="start_from", metavar="RUN", help="start a new run from this run's network")
    parser.add_argument("--max-turns", type=int, help="longest training scramble (default 5)")
    parser.add_argument("--steps", type=int, default=5000, help="total steps to reach")
    parser.add_argument("--minutes", type=float, help="train for this long instead of counting steps")
    parser.add_argument("--batch", type=int, default=2048, help="cubes per step")
    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    parser.add_argument("--sync-every", type=int, default=200, help="steps between refreshes of the older copy")
    parser.add_argument("--check-every", type=int, default=250, help="steps between tests (a multiple of 10)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--watch", action="store_true", help="open a window showing 100 cubes being solved")
    args = parser.parse_args()
    if min(args.max_turns or 1, args.steps, args.batch, args.sync_every) < 1 or args.lr <= 0:
        parser.error("the numbers must be above 0")
    if args.check_every < 10 or args.check_every % 10:
        parser.error("--check-every must be a multiple of 10")

    run = args.run or args.net or "circles"
    saved = read(folder(run) / "latest.pt")
    if saved and not args.resume:
        parser.error(f"run '{run}' already exists: add --resume, or pick another --run name")
    if args.resume and not saved:
        parser.error(f"nothing saved for run '{run}'")
    if saved and args.net and args.net != saved["net"]:
        parser.error(f"run '{run}' uses the {saved['net']} network")
    if args.start_from:
        start = read(folder(args.start_from) / "latest.pt")
        if args.resume or not start:
            parser.error("--from needs a saved run, and can't be combined with --resume")
        if args.net and args.net != start["net"]:
            parser.error(f"run '{args.start_from}' uses the {start['net']} network")
        args.net = start["net"]
    args.net = saved["net"] if saved else args.net or "circles"
    args.max_turns = args.max_turns or (saved["stats"]["max_turns"] if saved else 5)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = Trainer(run, args, device)
    if trainer.done():
        print(f"Already at step {trainer.step:,}, {trainer.trained_for / 60:.1f} minutes. "
              "Ask for more --steps or --minutes.")
        return
    weights = sum(p.numel() for p in trainer.network.parameters())
    print(f"Run '{run}': {args.net} network, {weights:,} weights, scrambles of 1 to {args.max_turns} turns, on {device}")
    (folder(run) / "live.pt").unlink(missing_ok=True)
    if args.watch:
        open_window(run)
    status = "stopped"
    try:
        trainer.train()
        status = "finished"
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if trainer.loss is None or math.isfinite(trainer.loss):
            trainer.save("latest.pt", status)
            trainer.save("live.pt", status)
            print(f"Saved run '{run}' at step {trainer.step:,}")


if __name__ == "__main__":
    main()
