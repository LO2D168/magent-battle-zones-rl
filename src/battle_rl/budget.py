"""Share one monotonic training clock between settings and leave a stop margin."""

import math
import time


class TrainingBudget:
    def __init__(self, *, total_seconds=3600, reserve_seconds=30, clock=time.monotonic):
        if not math.isfinite(total_seconds) or not 0 < total_seconds <= 3600:
            raise ValueError("Training budget must be greater than 0 and at most 3600 seconds")
        if not math.isfinite(reserve_seconds) or not 0 <= reserve_seconds < total_seconds:
            raise ValueError("Reserve must be smaller than the total training budget")
        self.total_seconds = total_seconds
        self.work_seconds = total_seconds - reserve_seconds
        self.clock = clock
        self.started = clock()

    @property
    def elapsed(self):
        return self.clock() - self.started

    def can_start(self, duration, *, until=None):
        """Test a conservative estimate before starting a bounded work unit."""
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Provide a positive finite work-unit estimate")
        if until is not None and (not math.isfinite(until) or until <= 0):
            raise ValueError("Provide a positive finite cumulative phase deadline")
        deadline = self.work_seconds if until is None else min(until, self.work_seconds)
        return self.elapsed + duration <= deadline

    def finish(self):
        """Reject over-budget runs even when a work unit exceeds its estimate."""
        elapsed = self.elapsed
        if elapsed > self.total_seconds:
            raise TimeoutError(f"Training exceeded {self.total_seconds:g}s ({elapsed:.3f}s)")
        return elapsed
