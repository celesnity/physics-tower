"""Batches drawn by several processes, in the order and with the numbers of one.

Every batch starts from the state in which the batch before it left the random numbers. A
worker first goes through its batch without reading any data (``dry``), which takes a few
milliseconds and gives that state to the next worker; then it draws the batch in full and checks
that both ends agree. So the work runs side by side and the run is still the one of its seed.

The arrays travel in memory shared by the processes (no ``/dev/shm``, which is 64 MB in the
containers). A thread of the trainer copies them out and starts their way to the card.
"""

import gc
import mmap
import multiprocessing as mp
import os
import queue
import threading
import time
import traceback
from collections.abc import Callable

import numpy as np
import torch

ROOM = 64 << 20  # bytes of a place for one batch; only what is written takes memory
PLACES = 2  # per worker
AHEAD = 2  # batches that wait on the card


def _put(batch: dict, room: mmap.mmap) -> tuple[list, dict]:
    """Write the tensors one after the other; return where each lies, and everything else."""
    table, rest, at = [], {}, 0
    for k, x in batch.items():
        if not torch.is_tensor(x):
            rest[k] = x
            continue
        y = x.contiguous().numpy()
        if at + y.nbytes > len(room):
            rest[k] = x.numpy().copy()  # too big for the place: through the pipe
            continue
        np.frombuffer(room, y.dtype, y.size, at)[:] = y.ravel()
        table.append((k, x.dtype, tuple(x.shape), at, y.size))
        at += (y.nbytes + 63) // 64 * 64
    return table, rest


def _work(  # noqa: PLR0913
    make: Callable[[dict, bool], tuple[dict | None, dict]], states_in, states_out, out, free, rooms: list,  # noqa: ANN001
) -> None:  # fmt: skip
    """Draw every n-th batch until the trainer ends."""
    torch.set_num_threads(1)
    turn = 0
    try:
        while True:
            before = states_in.recv()
            _, after = make(before, True)
            states_out.send(after)
            free.acquire()
            batch, end = make(before, False)
            if end != after:
                raise RuntimeError("the drawing without data ends in another state than the drawing itself")
            out.send((turn, *_put(batch, rooms[turn]), end))
            turn = (turn + 1) % len(rooms)
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except BaseException:  # noqa: BLE001 (told to the trainer, which stops)
        out.send((-1, traceback.format_exc(), None, None))
    os._exit(0)  # nothing of the trainer's end is run here


class Feed:
    """An endless iterator over the batches after ``state``."""

    def __init__(self, make: Callable, state: dict, workers: int, device: torch.device, places: int = 1) -> None:  # noqa: PLR0913
        """Start the processes; ``make(state, dry)`` returns a batch and the state after it. ``places``: how many times ``ROOM`` a batch may take."""
        self.device, self.waited, self.stop = device, 0.0, threading.Event()
        gc.collect()
        gc.freeze()  # the processes share the data as long as nobody counts through it
        fork = mp.get_context("fork")
        ring = [fork.Pipe(False) for _ in range(workers)]  # (read, write) of the state for each
        self.rooms = [[mmap.mmap(-1, ROOM * places) for _ in range(PLACES)] for _ in range(workers)]
        self.free = [fork.Semaphore(PLACES) for _ in range(workers)]
        self.outs, self.jobs = [], []
        for i in range(workers):
            read, write = fork.Pipe(False)
            job = fork.Process(target=_work, daemon=True, args=(make, ring[i][0], ring[(i + 1) % workers][1], write, self.free[i], self.rooms[i]))  # fmt: skip
            job.start()
            write.close()
            self.outs.append(read)
            self.jobs.append(job)
        gc.unfreeze()
        self.first = ring[0][1]
        self.first.send(state)
        self.ready: queue.Queue = queue.Queue(AHEAD)
        self.thread = threading.Thread(target=self._bring, daemon=True)
        self.thread.start()

    def _next(self, i: int) -> tuple:
        try:
            while not self.outs[i].poll(2):
                if self.stop.is_set():
                    raise EOFError
            return self.outs[i].recv()
        except EOFError:
            if self.stop.is_set():
                raise
            self.jobs[i].join(5)
            code = self.jobs[i].exitcode
            raise RuntimeError(f"the process that draws batches ended with {code}; -9: out of memory") from None

    def _bring(self) -> None:
        i, card = 0, self.device.type == "cuda"
        try:
            while not self.stop.is_set():
                turn, table, rest, state = self._next(i)
                if turn < 0:
                    raise RuntimeError(f"drawing a batch failed:\n{table}")
                batch = {k: torch.as_tensor(x).to(self.device) if isinstance(x, np.ndarray) else x for k, x in rest.items()}
                for k, dtype, shape, at, size in table:
                    x = torch.empty(shape, dtype=dtype, pin_memory=card)
                    if size:
                        x.view(-1).copy_(torch.frombuffer(self.rooms[i][turn], dtype=dtype, count=size, offset=at))
                    batch[k] = x.to(self.device, non_blocking=True) if card else x
                self.free[i].release()
                self._hand(batch | {"rng": state})
                i = (i + 1) % len(self.jobs)
        except EOFError:
            self._hand(EOFError("the feed is closed"))
        except BaseException as e:  # noqa: BLE001 (raised where the batch is asked for)
            self._hand(e)

    def _hand(self, x: object) -> None:
        while not self.stop.is_set():
            try:
                return self.ready.put(x, timeout=1)
            except queue.Full:
                continue

    def __iter__(self) -> "Feed":
        """Return itself."""
        return self

    def __next__(self) -> dict:
        """Return the next batch; the time spent waiting is added to ``waited``."""
        t = time.perf_counter()
        x = self.ready.get()
        self.waited += time.perf_counter() - t
        if isinstance(x, BaseException):
            self.close()
            raise x
        return x

    def close(self) -> None:
        """End thread and processes."""
        self.stop.set()
        for job in self.jobs:
            job.terminate()
        for job in self.jobs:
            job.join(5)
        self.thread.join(5)
