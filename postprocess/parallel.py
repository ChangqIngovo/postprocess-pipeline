"""Run array kernels in a bounded thread pool and reduce in input order."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np


def check_cores(ncores):
    """Validate the worker budget before opening the snapshot."""
    if not isinstance(ncores, int) or not 1 <= ncores <= 32:
        raise ValueError("--ncores must be an integer between 1 and 32")


def map_batches(func, jobs, ncores):
    """Share read-only inputs and queue at most two batches per worker."""
    check_cores(ncores)
    if ncores == 1:
        yield from map(func, jobs)
        return

    errors = np.geterr()

    def evaluate(job):
        """Propagate the caller's floating point checks into each thread."""
        with np.errstate(**errors):
            return func(job)

    jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=ncores, thread_name_prefix="observe") as pool:
        pending = deque(pool.submit(evaluate, job) for job in islice(jobs, 2 * ncores))
        while pending:
            yield pending.popleft().result()  # fixed summation order at every worker count
            pending.extend(pool.submit(evaluate, job) for job in islice(jobs, 1))
