"""Local operator CLI; explicit episode-scoped commands."""

import argparse
import json
import socket
import time
import uuid
from .protocol import JsonLines, encode


def command(host, port, name, *, human_accept=True, timeout=120, fields=None):
    with socket.create_connection((host, port), timeout=3) as sock:
        sock.settimeout(1)
        sock.sendall(encode({"version": 1, "type": "operator_hello"}))
        reader = JsonLines()
        request_id = str(uuid.uuid4())
        sent = False
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                data = sock.recv(8192)
            except socket.timeout:
                continue
            if not data:
                raise ConnectionError("Simulation closed the operator connection")
            for message in reader.feed(data):
                if message["type"] == "capabilities" and not sent:
                    payload = {"version": 1, "type": "command", "request_id": request_id,
                               "episode_id": message["episode_id"], "command": name,
                               "human_accept": human_accept}
                    if fields:
                        payload.update(fields)
                    sock.sendall(encode(payload))
                    sent = True
                elif message["type"] == "command_result" and message.get("request_id") == request_id:
                    return message
                elif message["type"] == "error":
                    raise RuntimeError(message["reason"])
        raise TimeoutError("Simulation did not complete the command")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["resume", "pause", "save", "discard", "reset", "next", "quit",
                                       "status", "select", "record_start", "record_end",
                                       "return_home", "return_home_left", "return_home_right"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=60063)
    p.add_argument("--task")
    p.add_argument("--seed", type=int)
    p.add_argument("--layout", type=int)
    p.add_argument("--reject", action="store_true", help="Save with human_accept=false; official label remains unchanged")
    args = p.parse_args()
    fields = {key: getattr(args, key) for key in ("task", "seed", "layout") if getattr(args, key) is not None}
    result = command(args.host, args.port, args.command, human_accept=not args.reject, fields=fields)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
