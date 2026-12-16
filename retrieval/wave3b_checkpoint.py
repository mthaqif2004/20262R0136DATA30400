"""Wave 3B stop handling and atomic optimizer checkpoints."""

import os
import random
import signal
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .data import atomic_write
from .wave3a import BudgetReached, Sprint, require


CHECKPOINT_INTERVAL = 1000
SAVE_RESERVE_SECONDS = 60


class Wave3BSprint(Sprint):
    stop_reason = None
    run_name = "Wave 3B"

    def check(self):
        if self.stop_reason is not None:
            raise BudgetReached(self.stop_reason)
        if perf_counter() >= self.deadline - min(SAVE_RESERVE_SECONDS, self.minutes * 15):
            raise BudgetReached(f"Reached the {self.run_name} budget boundary")

    @contextmanager
    def stop_signals(self):
        def request_stop(signum, frame):
            # Signals only set a flag. An optimizer update or atomic save cannot
            # be interrupted half way through by the budget or a graceful stop.
            self.stop_reason = f"{self.run_name} received {signal.Signals(signum).name}"

        previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            yield
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def capture_rng(torch, device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, keys.tolist(), pos, gaussian, cached),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(torch, device, state):
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_checkpoint(torch, path, model, optimizer, schedule, recipe, progress, device):
    record = {"format": 1, "recipe": recipe, "progress": progress, "model": model.state_dict(),
              "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
              "rng": capture_rng(torch, device)}

    def write(stream):
        torch.save(record, stream)
        stream.flush()
        os.fsync(stream.fileno())

    atomic_write(path, write)


def load_checkpoint(torch, path, model, optimizer, schedule, recipe, device, *, valid_groups=(1, 2, 4),
                    run_name="Wave 3B"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved["format"] == 1 and saved["recipe"] == recipe,
            f"Checkpoint does not match the {run_name} data, model, runtime or training recipe")
    progress = saved["progress"]
    step = progress["step"]
    require(type(step) is int and 0 <= step <= recipe["updates"]
            and step == saved["scheduler"]["last_epoch"], "Checkpoint has an invalid optimizer boundary")
    require(progress["groups_per_batch"] in valid_groups
            and type(progress["gradient_checkpointing"]) is bool, "Invalid checkpoint microbatch configuration")
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    schedule.load_state_dict(saved["scheduler"])
    restore_rng(torch, device, saved["rng"])
    return progress
