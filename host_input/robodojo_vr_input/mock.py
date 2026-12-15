"""Host-only receiver. Acknowledgements mean validation, never robot execution."""

import socket
import socketserver
import threading
import time
import uuid
from pathlib import Path

from .bridge import log
from .protocol import VERSION, STALE_NS, JsonLines, ProtocolError, encode, frame_age_ns, validate_input


class Receiver:
    def __init__(self, host="127.0.0.1", port=60062, capture=None, logger=log):
        self.lock = threading.Lock()
        self.log = logger
        self.episode_id = "mock-" + str(uuid.uuid4())
        self.accepted = 0
        self.rejected = 0
        self.latest = None
        self.heartbeat_connected = False
        self.heartbeat_stale = True
        self.capture = open(Path(capture), "a", encoding="utf-8") if capture else None
        receiver = self

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = False
            block_on_close = True

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.request.settimeout(0.1)
                reader = JsonLines()
                stream_id = None
                source = None
                episode = None
                last_generation = -1
                last_sequence = -1
                last_state = 0
                try:
                    while not receiver.stopping.is_set():
                        if stream_id and episode != receiver.current_episode():
                            episode = receiver.current_episode()
                            last_generation, last_sequence = -1, -1
                            self.request.sendall(encode(receiver.capabilities()))
                        try:
                            data = self.request.recv(8192)
                            if not data:
                                break
                        except socket.timeout:
                            data = None
                        for packet in reader.feed(data) if data else []:
                            kind = packet["type"]
                            if kind == "hello":
                                if stream_id is not None or packet.get("source") not in ("real", "mock"):
                                    raise ProtocolError("Invalid hello")
                                if not isinstance(packet.get("stream_id"), str) or not packet["stream_id"]:
                                    raise ProtocolError("Missing stream ID")
                                if packet.get("position_unit") != "m" or packet.get("quaternion_order") != "wxyz":
                                    raise ProtocolError("Coordinate convention mismatch")
                                stream_id, source = packet["stream_id"], packet["source"]
                                episode = receiver.current_episode()
                                self.request.sendall(encode(receiver.capabilities()))
                                receiver.log("mock_client_connected", source=source, stream_id=stream_id)
                            elif not stream_id:
                                raise ProtocolError("Handshake required")
                            elif kind == "input":
                                try:
                                    with receiver.lock:
                                        validate_input(packet, receiver.episode_id, time.monotonic_ns())
                                        if packet["stream_id"] != stream_id or packet["source"] != source:
                                            raise ProtocolError("Stream/source mismatch")
                                        generation, sequence = packet["connection_generation"], packet["sequence"]
                                        if generation < last_generation or (generation == last_generation and sequence <= last_sequence):
                                            raise ProtocolError("Old or duplicate SDK frame")
                                        last_generation, last_sequence = generation, sequence
                                        receiver.latest = packet
                                        receiver.heartbeat_connected = True
                                        receiver.heartbeat_stale = False
                                        receiver.accepted += 1
                                        if receiver.capture:
                                            receiver.capture.write(encode({**packet, "mock_received_monotonic_ns": time.monotonic_ns()}).decode())
                                            receiver.capture.flush()
                                    self.request.sendall(encode({
                                        "version": VERSION, "type": "ack", "episode_id": packet["episode_id"],
                                        "sequence": sequence, "result": "validated_only", "applied_sequence": None,
                                        "valid_hands": {s: packet[s]["valid"] for s in ("left", "right")},
                                    }))
                                except ProtocolError as exc:
                                    with receiver.lock:
                                        receiver.rejected += 1
                                    self.request.sendall(encode({"version": VERSION, "type": "error",
                                                                 "reason": str(exc),
                                                                 "episode_id": receiver.current_episode()}))
                            elif kind == "heartbeat":
                                if packet.get("stream_id") != stream_id or packet.get("source") != source:
                                    raise ProtocolError("Heartbeat stream/source mismatch")
                                with receiver.lock:
                                    if packet.get("episode_id") == receiver.episode_id:
                                        receiver.heartbeat_connected = packet.get("connected") is True
                                        receiver.heartbeat_stale = packet.get("stale") is not False
                            else:
                                raise ProtocolError("Unexpected message type")
                        if stream_id and time.monotonic() - last_state >= 0.1:
                            self.request.sendall(encode(receiver.state()))
                            last_state = time.monotonic()
                except (OSError, ProtocolError) as exc:
                    receiver.log("mock_client_closed", source=source, reason=str(exc))
                finally:
                    if stream_id:
                        with receiver.lock:
                            if receiver.latest and receiver.latest["stream_id"] == stream_id:
                                receiver.heartbeat_connected = False

        self.stopping = threading.Event()
        self.server = Server((host, port), Handler)
        self.host, self.port = self.server.server_address
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, name="mock-receiver", daemon=True)

    def current_episode(self):
        with self.lock:
            return self.episode_id

    def capabilities(self):
        return {"version": VERSION, "type": "capabilities", "mode": "mock",
                "episode_id": self.current_episode(), "position_unit": "m",
                "quaternion_order": "wxyz", "input_timeout_ms": 200,
                "robot_actions_supported": False}

    def state(self):
        with self.lock:
            age = frame_age_ns(self.latest or {}, time.monotonic_ns())
            usable = self.heartbeat_connected and not self.heartbeat_stale and age is not None and age <= STALE_NS
            return {"version": VERSION, "type": "state", "mode": "mock",
                    "episode_id": self.episode_id, "phase": "mock_ready",
                    "accepted": self.accepted, "rejected": self.rejected,
                    "connected": self.heartbeat_connected, "stale": not usable,
                    "last_received_sequence": self.latest["sequence"] if self.latest else None,
                    "frame_age_ms": None if age is None else round(age / 1e6, 3),
                    "applied_sequence": None, "robot_actions_executed": 0,
                    "latest": self.latest}

    def reset(self):
        with self.lock:
            self.episode_id = "mock-" + str(uuid.uuid4())
            self.latest = None
            self.heartbeat_stale = True
            episode = self.episode_id
        self.log("mock_reset", episode_id=episode)
        return episode

    def start(self):
        self.thread.start()
        self.log("mock_listening", host=self.host, port=self.port, robot_actions_supported=False)
        return self

    def close(self):
        self.stopping.set()
        if self.thread.is_alive():
            self.server.shutdown()
            self.thread.join(timeout=2)
        self.server.server_close()
        if self.capture:
            self.capture.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
