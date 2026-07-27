from collections import defaultdict
from functools import wraps
import time

class Profiler:
    def __init__(self):
        self.times = defaultdict(float)
        self.calls = defaultdict(int)

    def track(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()

            result = func(*args, **kwargs)

            self.times[func.__name__] += time.perf_counter() - start
            self.calls[func.__name__] += 1

            return result

        return wrapper

    def report(self):
        for name in self.times:
            total = self.times[name]
            n = self.calls[name]

            print(
                f"{name:30s}"
                f"{total:10.3f}s "
                f"{total/n:12.6e}s/call"
            )