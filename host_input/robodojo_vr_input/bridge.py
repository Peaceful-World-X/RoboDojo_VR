"""One latest snapshot, independent device polling, and reconnecting transport."""

import copy
import json
import select
import socket
import threading
import time
import uuid

from .protocol import VERSION, STALE_NS, JsonLines, ProtocolError, encode, frame_age_ns, make_input


def log(event, **values):
    print(json.dumps({"event": event, **values}, allow_nan=False, ensure_ascii=False), flush=True)


class Mailbox:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest = {}

    def publish(self, snapshot):
        with self._lock:
            self._latest = copy.deepcopy(snapshot)

    def read(self):
        with self._lock:
            return copy.deepcopy(self._latest)


class Transport:
    def __init__(self, mailbox, source, host, port, stop, logger=log):
        self.mailbox, self.source, self.host, self.port = mailbox, source, host, port
        self.stop, self.log = stop, logger
        self.stream_id = str(uuid.uuid4())
        self.sent = 0
        self.accepted = 0
        self.rejected = 0
        self.connections = 0
        self.error = None
        self.episode_id = None
        self.thread = threading.Thread(target=self.run, name="vr-input-transport", daemon=True)

    def start(self):
        self.thread.start()

    def join(self):
        self.thread.join(timeout=3)
        if self.thread.is_alive():
            raise RuntimeError("Transport did not stop")

    def run(self):
        delay = 0.5
        while not self.stop.is_set():
            try:
                with socket.create_connection((self.host, self.port), timeout=0.5) as connection:
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    connection.settimeout(0.5)
                    connection.sendall(encode({
                        "version": VERSION, "type": "hello", "stream_id": self.stream_id,
                        "source": self.source, "position_unit": "m", "quaternion_order": "wxyz",
                        "pose_frame": "vr_tracking_origin",
                    }))
                    self.connections += 1
                    self.log("receiver_connected", source=self.source, host=self.host, port=self.port)
                    self._connected(connection)
            except (OSError, ProtocolError, TimeoutError) as exc:
                if self.episode_id is not None:
                    delay = 0.5
                self.episode_id = None
                self.log("receiver_unavailable", source=self.source, reason=str(exc), retry_s=delay)
                self.stop.wait(delay)
                delay = min(5.0, delay * 2)
            except Exception as exc:
                self.error = exc
                self.stop.set()
                self.log("transport_error", source=self.source, reason=str(exc))

    def _connected(self, connection):
        reader = JsonLines()
        last_key = None
        cutoff_ns = 0
        last_heartbeat = 0
        handshake_deadline = time.monotonic() + 2
        self.episode_id = None
        while not self.stop.is_set():
            readable, _, _ = select.select([connection], [], [], 0.01)
            if readable:
                data = connection.recv(8192)
                if not data:
                    raise ConnectionError("Receiver closed the connection")
                for response in reader.feed(data):
                    kind = response["type"]
                    if kind == "capabilities":
                        episode = response.get("episode_id")
                        if not isinstance(episode, str) or not episode:
                            raise ProtocolError("Receiver did not supply an episode ID")
                        if response.get("quaternion_order") != "wxyz" or response.get("position_unit") != "m":
                            raise ProtocolError("Receiver coordinate convention mismatch")
                        self.episode_id = episode
                        # Even a fresh cached frame from the previous episode is not replayed.
                        cutoff_ns = time.monotonic_ns()
                        last_key = None
                        self.log("receiver_ready", source=self.source, episode_id=episode, mode=response.get("mode"))
                    elif kind == "ack":
                        if response.get("episode_id") == self.episode_id:
                            self.accepted += 1
                    elif kind == "error":
                        self.rejected += 1
                        # The receiver is authoritative. A reset can create a new
                        # episode while a frame is in flight; adopting the episode
                        # from the error resyncs immediately instead of waiting for
                        # a capabilities message that may have raced the connection.
                        episode = response.get("episode_id")
                        if isinstance(episode, str) and episode and episode != self.episode_id:
                            self.episode_id = episode
                            cutoff_ns = time.monotonic_ns()
                            last_key = None
                            self.log("receiver_ready", source=self.source, episode_id=episode, mode="resync")
                        self.log("input_rejected", source=self.source, reason=response.get("reason"))
                    elif kind not in ("state",):
                        raise ProtocolError(f"Unexpected response: {kind}")
            now = time.monotonic_ns()
            if self.episode_id is None:
                if time.monotonic() > handshake_deadline:
                    raise TimeoutError("Receiver handshake timed out")
                continue
            snapshot = self.mailbox.read()
            key = (snapshot.get("connection_generation", 0), snapshot.get("frame_sequence", 0))
            age = frame_age_ns(snapshot, now)
            if key != last_key:
                last_key = key
                received = snapshot.get("received_monotonic_ns", 0)
                if snapshot.get("connected") is True and type(received) is int and received > cutoff_ns and age is not None and age <= STALE_NS:
                    connection.sendall(encode(make_input(snapshot, self.stream_id, self.episode_id, self.source, now)))
                    self.sent += 1
            if now - last_heartbeat >= 100_000_000:
                connection.sendall(encode({
                    "version": VERSION, "type": "heartbeat", "stream_id": self.stream_id,
                    "episode_id": self.episode_id, "source": self.source,
                    "connected": snapshot.get("connected") is True,
                    "connection_generation": snapshot.get("connection_generation", 0),
                    "latest_sequence": snapshot.get("frame_sequence", 0),
                    "frame_age_ns": age, "stale": age is None or age > STALE_NS,
                }))
                last_heartbeat = now


def run_source(source, *, host="127.0.0.1", port=60062, monitor=False, duration=0, poll_hz=100, stop=None, logger=log):
    stop = stop or threading.Event()
    mailbox = Mailbox()
    transport = None if monitor else Transport(mailbox, source.name, host, port, stop, logger)
    if transport:
        transport.start()
    started = time.monotonic()
    next_report = started
    last_key = None
    frames = 0
    previous_report = started
    report_frames = 0
    try:
        while not stop.is_set() and (not duration or time.monotonic() - started < duration):
            tick = time.monotonic()
            snapshot = source.snapshot()
            mailbox.publish(snapshot)
            key = (snapshot.get("connection_generation"), snapshot.get("frame_sequence"))
            if key != last_key:
                if snapshot.get("received_monotonic_ns", 0) > 0:
                    frames += 1
                last_key = key
            if tick >= next_report:
                elapsed = tick - previous_report
                packet = make_input(snapshot, "monitor", "monitor", source.name, time.monotonic_ns())
                age = frame_age_ns(snapshot, time.monotonic_ns())
                logger("input_status", source=source.name, connected=packet["connected"],
                       stale=packet["stale"], device_id=packet["device_id"],
                       generation=packet["connection_generation"], sequence=packet["sequence"],
                       frame_age_ms=None if age is None else round(age / 1e6, 3),
                       sdk_hz=round((frames - report_frames) / elapsed, 2) if elapsed > 0 else 0,
                       left=packet["left"], right=packet["right"],
                       sent=transport.sent if transport else 0,
                       accepted=transport.accepted if transport else 0)
                previous_report, report_frames, next_report = tick, frames, tick + 1
            stop.wait(max(0, 1 / poll_hz - (time.monotonic() - tick)))
    finally:
        stop.set()
        try:
            if transport:
                transport.join()
        finally:
            source.close()
    result = {"source": source.name, "sdk_frames": frames, "sent": transport.sent if transport else 0,
              "accepted": transport.accepted if transport else 0,
              "rejected": transport.rejected if transport else 0,
              "connections": transport.connections if transport else 0,
              "robot_actions_executed": 0}
    logger("input_summary", **result)
    if transport and transport.error:
        raise RuntimeError("Input transport failed") from transport.error
    return result
