"""Shared settings and safety limits for all scenarios (see docs/scope.md)."""
import argparse
import random
import time

import requests

TARGET_HOST = "target"  # the only authorized destination, deliberately not configurable
BASE_URL = f"http://{TARGET_HOST}:3000"
MAX_HTTP_RATE = 5.0  # requests per second
MAX_PACKET_RATE = 200  # nmap packets per second
MAX_DURATION = 300  # seconds per run


class Client:
    """HTTP client that enforces the request rate and duration limits."""

    def __init__(self, rng):
        self.rng = rng
        self.session = requests.Session()
        self.started = time.monotonic()
        self.last = 0.0
        # Share of requests that open a new connection; varies by run in every scenario,
        # so connection reuse alone does not give the label away.
        self.fresh = rng.uniform(0.4, 1.0)

    def request(self, method, path, rate, **kwargs):
        if time.monotonic() - self.started > MAX_DURATION:
            raise SystemExit("Stopped: maximum run duration reached")
        gap = 1 / min(rate, MAX_HTTP_RATE) * self.rng.uniform(1.0, 1.6)
        time.sleep(max(0.0, self.last + gap - time.monotonic()))
        self.last = time.monotonic()
        if self.rng.random() < self.fresh:
            kwargs["headers"] = {**kwargs.get("headers", {}), "Connection": "close"}
        response = self.session.request(method, BASE_URL + path, timeout=10, allow_redirects=False, **kwargs)
        print(f"{method} {path} -> {response.status_code}", flush=True)
        return response


def setup(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=1, help="changes order, timing and volume")
    rng = random.Random(parser.parse_args().seed)
    return rng, Client(rng)
