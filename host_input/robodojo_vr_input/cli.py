import argparse
import json
import math
import signal
import sys
import threading
import time

from .bridge import log, run_source
from .mock import Receiver
from .sources import MockSource, RealSource


def main(argv=None):
    parser = argparse.ArgumentParser(description="Host-only VR input; does not execute robot actions")
    parser.add_argument("command", choices=("monitor", "bridge", "mock"))
    parser.add_argument("--source", choices=("real", "mock"), default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--config", help="JSON config; CLI flags take precedence")
    parser.add_argument("--duration", type=float, default=None, help="Seconds, 0 means until interrupted")
    parser.add_argument("--capture", help="Mock receiver raw-input JSONL output")
    parser.add_argument("--reset-every", type=float, default=0, help="Mock episode reset interval, seconds")
    args = parser.parse_args(argv)
    config = {}
    if args.config:
        with open(args.config, encoding="utf-8") as stream:
            config = json.load(stream)
    for key, default in (("source", "real"), ("host", "127.0.0.1"), ("port", 60062), ("duration", 0)):
        if getattr(args, key) is None:
            setattr(args, key, config.get(key, default))
    if args.source not in ("real", "mock") or not isinstance(args.host, str) or type(args.port) is not int or not 0 <= args.port <= 65535:
        parser.error("Invalid source, host, or port configuration")
    if type(args.duration) not in (int, float) or not math.isfinite(args.duration) or args.duration < 0 or not math.isfinite(args.reset_every) or args.reset_every < 0:
        parser.error("Durations must be non-negative")
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        if args.command == "mock":
            with Receiver(args.host, args.port, args.capture) as receiver:
                started = last_reset = time.monotonic()
                next_report = started
                while not stop.is_set() and (not args.duration or time.monotonic() - started < args.duration):
                    now = time.monotonic()
                    if args.reset_every and now - last_reset >= args.reset_every:
                        receiver.reset()
                        last_reset = now
                    if now >= next_report:
                        log("mock_status", **receiver.state())
                        next_report = now + 1
                    stop.wait(0.05)
                log("mock_summary", **receiver.state())
        else:
            source = RealSource() if args.source == "real" else MockSource()
            run_source(source, host=args.host, port=args.port, monitor=args.command == "monitor",
                       duration=args.duration, stop=stop)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        log("fatal", reason=str(exc))
        sys.exit(1)
