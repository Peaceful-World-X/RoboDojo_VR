"""Nonblocking input listener: no simulator calls on the network thread."""

import collections
import copy
import selectors
import socket
import threading
import time

from .protocol import JsonLines, ProtocolError, encode, validate_input
from .buttons import ButtonCommands

COMMANDS = {"resume", "pause", "save", "discard", "reset", "next", "quit", "status",
            "select", "record_start", "record_end", "return_home",
            "return_home_left", "return_home_right"}


class InputServer:
    def __init__(self, episode_id, host="0.0.0.0", port=60062):
        self.episode_id = episode_id
        self.host, self.port = host, port
        self.lock = threading.Lock()
        self.latest = None
        self.active = None
        self.input_connected = False
        self.input_fault = None
        self.fault_counter = 0
        self.commands = collections.deque()
        self.replies = collections.deque()
        self.clients = {}
        self.state = {"version": 1, "type": "state", "episode_id": episode_id, "phase": "starting"}
        self.accepted = self.rejected = 0
        self.stop = threading.Event()
        self.drained = threading.Event()
        self.drained.set()
        self.thread = threading.Thread(target=self._run, name="vr-input-receiver", daemon=True)

    def start(self):
        self.selector = selectors.DefaultSelector()
        self.listener = socket.socket()
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((self.host, self.port))
        self.port = self.listener.getsockname()[1]
        self.listener.listen(8)
        self.listener.setblocking(False)
        self.selector.register(self.listener, selectors.EVENT_READ)
        self.thread.start()

    def close(self):
        if self.thread.ident is None:
            if hasattr(self, "listener"):
                self.listener.close()
                self.selector.close()
            return
        self.drained.wait(timeout=0.5)
        self.stop.set()
        self.thread.join(timeout=3)
        if self.thread.is_alive():
            raise RuntimeError("Input receiver did not stop")

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.latest), self.input_connected, self.input_fault, self.fault_counter

    def drain_commands(self):
        with self.lock:
            result = list(self.commands)
            self.commands.clear()
            return result

    def reply(self, client, request_id, **values):
        with self.lock:
            self.drained.clear()
            self.replies.append((client, {"version": 1, "type": "command_result",
                                         "episode_id": self.episode_id,
                                         "request_id": request_id, **values}))

    def publish_state(self, **values):
        with self.lock:
            self.state = {"version": 1, "type": "state", "episode_id": self.episode_id,
                          "accepted_inputs": self.accepted, "rejected_inputs": self.rejected, **values}

    def new_episode(self, episode_id):
        with self.lock:
            self.episode_id = episode_id
            self.latest = None
            self.input_fault = None
            # Main thread queues notifications; network thread owns sockets.
            self.replies.append((None, self._capabilities()))

    def _capabilities(self):
        return {"version": 1, "type": "capabilities", "episode_id": self.episode_id,
                "mode": "simulation", "position_unit": "m", "quaternion_order": "wxyz",
                "pose_frame": "vr_tracking_origin", "control_hz": 25, "stale_ms": 800}

    def _queue(self, client, message):
        if id(client) not in self.clients:
            return
        client["output"].extend(encode(message))
        if len(client["output"]) > 131072:
            self._drop(client)
            return
        self.selector.modify(client["socket"], selectors.EVENT_READ | selectors.EVENT_WRITE, client)

    def _drop(self, client):
        sock = client["socket"]
        try:
            self.selector.unregister(sock)
        except (KeyError, ValueError):
            pass
        sock.close()
        self.clients.pop(id(client), None)
        with self.lock:
            if self.active is client:
                self.active = None
                self.input_connected = False
                self.input_fault = "input_transport_disconnected"
                self.fault_counter += 1
                self.latest = None

    def _message(self, client, message):
        kind = message["type"]
        if client["role"] is None:
            if kind == "operator_hello":
                client["role"] = "operator"
                self._queue(client, self._capabilities())
                return
            if kind != "hello" or message.get("source") not in ("real", "mock"):
                raise ProtocolError("Input hello or operator_hello required")
            if not isinstance(message.get("stream_id"), str) or not message["stream_id"]:
                raise ProtocolError("stream_id required")
            if (message.get("quaternion_order") != "wxyz" or message.get("position_unit") != "m"
                    or message.get("pose_frame") != "vr_tracking_origin"):
                raise ProtocolError("Coordinate convention mismatch")
            with self.lock:
                if self.active is not None:
                    raise ProtocolError("An input stream is already connected")
                self.active = client
                self.latest = None
                self.input_connected = True
                self.input_fault = "input_connection_changed"
                self.fault_counter += 1
            client.update(role="input", source=message["source"], stream=message["stream_id"], buttons=ButtonCommands())
            self._queue(client, self._capabilities())
            return
        if client["role"] == "operator":
            if kind != "command" or message.get("command") not in COMMANDS:
                raise ProtocolError("Unknown operator command")
            if not isinstance(message.get("request_id"), str) or not message["request_id"]:
                raise ProtocolError("request_id required")
            if message.get("episode_id") != self.episode_id:
                raise ProtocolError("Old episode command")
            if message["command"] == "save" and type(message.get("human_accept")) is not bool:
                raise ProtocolError("Save requires human_accept")
            with self.lock:
                if len(self.commands) >= 16:
                    raise ProtocolError("Operator command queue full")
                self.commands.append((client, message))
            return
        if kind not in ("input", "heartbeat"):
            raise ProtocolError("Unexpected input message")
        if message.get("stream_id") != client["stream"] or message.get("source") != client["source"]:
            raise ProtocolError("Input stream identity mismatch")
        if message.get("episode_id") != self.episode_id:
            raise ProtocolError("Old episode input")
        if kind == "heartbeat":
            # Heartbeats never refresh the pose clock. A late frame is not a
            # disconnect: clearing the last pose here made teleop flap off
            # whenever a heavy scene slowed tracking.
            with self.lock:
                if message.get("connected") is not True:
                    self.input_fault = "device_disconnected"
                    self.fault_counter += 1
                    self.latest = None
            return
        now = time.monotonic_ns()
        validate_input(message, self.episode_id, now)
        if message["sent_monotonic_ns"] < message["received_monotonic_ns"] or message["sent_monotonic_ns"] > now:
            raise ProtocolError("Invalid host clock ordering")
        generation, sequence = message["connection_generation"], message["sequence"]
        previous = client.get("last_key")
        key = generation, sequence
        if previous is not None and (generation < previous[0] or (generation == previous[0] and sequence <= previous[1])):
            raise ProtocolError("Old or duplicate input frame")
        if message["received_monotonic_ns"] <= client.get("last_received", 0):
            raise ProtocolError("Old receive timestamp")
        client["last_key"], client["last_received"] = key, message["received_monotonic_ns"]
        with self.lock:
            if not all(message[side]["valid"] for side in ("left", "right")):
                self.input_fault = "controller_tracking_invalid"
                self.fault_counter += 1
            elif self.latest and any(self.latest[k] != message[k]
                                     for k in ("device_id", "connection_generation")):
                self.input_fault = "device_identity_changed"
                self.fault_counter += 1
            self.latest = copy.deepcopy(message)
            self.accepted += 1
            for name in client["buttons"].update(message):
                if len(self.commands) < 16:
                    self.commands.append((None, {"command": name, "episode_id": self.episode_id,
                                                "human_accept": True, "origin": "vr_button"}))
        self._queue(client, {"version": 1, "type": "ack", "episode_id": self.episode_id,
                             "sequence": sequence, "status": "validated_and_queued",
                             "applied_sequence": None})

    def _run(self):
        next_state = 0
        try:
            while not self.stop.is_set():
                with self.lock:
                    replies = list(self.replies)
                    self.replies.clear()
                    state = copy.deepcopy(self.state)
                for target, message in replies:
                    for client in list(self.clients.values()) if target is None else [target]:
                        self._queue(client, message)
                if time.monotonic() >= next_state:
                    for client in list(self.clients.values()):
                        if client["role"] is not None:
                            self._queue(client, state)
                    next_state = time.monotonic() + 0.1
                for key, events in self.selector.select(timeout=0.02):
                    if key.fileobj is self.listener:
                        sock, _ = self.listener.accept()
                        sock.setblocking(False)
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        if len(self.clients) >= 8:
                            sock.close()
                            continue
                        client = {"socket": sock, "reader": JsonLines(), "role": None,
                                  "output": bytearray(), "connected_at": time.monotonic()}
                        self.clients[id(client)] = client
                        self.selector.register(sock, selectors.EVENT_READ, client)
                        continue
                    client = key.data
                    sock = client["socket"]
                    try:
                        if events & selectors.EVENT_READ:
                            data = sock.recv(8192)
                            if not data:
                                self._drop(client)
                                continue
                            for message in client["reader"].feed(data):
                                try:
                                    self._message(client, message)
                                except ProtocolError as exc:
                                    with self.lock:
                                        self.rejected += 1
                                        # A frame that was already in flight when a
                                        # reset created a new episode is a normal
                                        # transition, not an operator fault. Latching
                                        # it paused the session and made Resume fail
                                        # until the bridge resynced.
                                        if self.active is client and "Old episode input" not in str(exc):
                                            self.latest = None
                                            self.input_fault = "invalid_input:" + str(exc)
                                            self.fault_counter += 1
                                    self._queue(client, {"version": 1, "type": "error", "reason": str(exc),
                                                         "episode_id": self.episode_id})
                        if events & selectors.EVENT_WRITE and client["output"]:
                            sent = sock.send(client["output"])
                            del client["output"][:sent]
                            if not client["output"]:
                                self.selector.modify(sock, selectors.EVENT_READ, client)
                    except BlockingIOError:
                        pass
                    except (OSError, ProtocolError, KeyError, ValueError):
                        self._drop(client)
                for client in list(self.clients.values()):
                    if client["role"] is None and time.monotonic() - client["connected_at"] > 2:
                        self._drop(client)
                with self.lock:
                    if not self.replies and all(not c["output"] for c in self.clients.values()):
                        self.drained.set()
        finally:
            for client in list(self.clients.values()):
                self._drop(client)
            self.listener.close()
            self.selector.close()
