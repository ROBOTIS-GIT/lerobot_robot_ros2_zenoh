"""Decoder and non-blocking receiver for NVIDIA's PICO packed ZMQ stream."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import zmq


HEADER_SIZE = 1280
MAX_MESSAGE_BYTES = 8 * 1024 * 1024
MAX_ARRAY_ELEMENTS = 2 * 1024 * 1024

DTYPES = {
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
    "i32": np.dtype("<i4"),
    "i64": np.dtype("<i8"),
    "u8": np.dtype("u1"),
    "bool": np.dtype("?"),
}


def decode_packed_message(
    message: bytes,
    topic: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Decode the fixed-header array protocol used by the official streamer."""
    if len(message) > MAX_MESSAGE_BYTES:
        raise ValueError(f"message size {len(message)} exceeds safety limit")

    topic_bytes = topic.encode("utf-8")
    if not message.startswith(topic_bytes):
        raise ValueError(f"message does not start with topic '{topic}'")

    header_start = len(topic_bytes)
    header_end = header_start + HEADER_SIZE
    if len(message) < header_end:
        raise ValueError("message is shorter than its topic and fixed header")

    raw_header = message[header_start:header_end].rstrip(b"\x00")
    if not raw_header:
        raise ValueError("message contains an empty header")
    header = json.loads(raw_header.decode("utf-8"))
    fields = header.get("fields", [])
    if not isinstance(fields, list) or len(fields) > 128:
        raise ValueError("header fields must be a list with at most 128 entries")

    payload = memoryview(message)[header_end:]
    cursor = 0
    arrays: dict[str, np.ndarray] = {}
    for field in fields:
        name = str(field["name"])
        if name in arrays:
            raise ValueError(f"duplicate field '{name}'")
        dtype_name = str(field["dtype"])
        if dtype_name not in DTYPES:
            raise ValueError(f"unsupported field dtype: {dtype_name}")
        dtype = DTYPES[dtype_name]
        shape = tuple(int(value) for value in field["shape"])
        if any(value < 0 for value in shape):
            raise ValueError(f"field '{name}' contains a negative dimension")
        count = int(np.prod(shape, dtype=np.int64))
        if count > MAX_ARRAY_ELEMENTS:
            raise ValueError(f"field '{name}' exceeds the element safety limit")
        byte_count = count * dtype.itemsize
        if cursor + byte_count > len(payload):
            raise ValueError(f"payload ended while decoding field '{name}'")
        arrays[name] = np.frombuffer(
            payload[cursor : cursor + byte_count],
            dtype=dtype,
            count=count,
        ).reshape(shape).copy()
        cursor += byte_count

    if cursor != len(payload):
        raise ValueError(f"message has {len(payload) - cursor} trailing payload bytes")
    return header, arrays


class PicoZMQReceiver:
    """Receive PICO manager topics without blocking the LeRobot loop."""

    TOPICS = ("command", "pose", "planner", "manager_state")

    def __init__(self, endpoint: str, *, auto_start: bool = False) -> None:
        self.context = zmq.Context()
        self.poller = zmq.Poller()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVHWM, 256)
        for topic in self.TOPICS:
            self.socket.setsockopt(zmq.SUBSCRIBE, topic.encode("utf-8"))
        self.socket.connect(endpoint)
        self.poller.register(self.socket, zmq.POLLIN)

        self.active = bool(auto_start)
        self.planner_mode = False
        self.stream_mode = 1 if auto_start else 0
        self.pose: dict[str, np.ndarray] | None = None
        self.last_pose_monotonic: float | None = None
        self.last_pose_wall_time_s: float | None = None
        self.pose_sequence = 0
        self.decode_errors = 0
        self.messages = {topic: 0 for topic in self.TOPICS}
        self.input_connected: bool | None = None
        self.input_tracking_frozen = False
        self.input_age_s: float | None = None

    def close(self) -> None:
        try:
            self.poller.unregister(self.socket)
        except KeyError:
            pass
        self.socket.close(linger=0)
        self.context.term()

    @staticmethod
    def _topic_for_message(message: bytes) -> str | None:
        for topic in PicoZMQReceiver.TOPICS:
            if message.startswith(topic.encode("utf-8")):
                return topic
        return None

    @staticmethod
    def _scalar(
        fields: dict[str, np.ndarray],
        name: str,
        default: int = 0,
    ) -> int:
        value = fields.get(name)
        return int(value.reshape(-1)[0]) if value is not None and value.size else default

    def poll(self, *, max_messages: int = 256) -> list[str]:
        """Drain available messages and return human-readable decode errors."""
        errors: list[str] = []
        ready = dict(self.poller.poll(timeout=0))
        if self.socket not in ready:
            return errors

        for _ in range(max_messages):
            try:
                message = self.socket.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                break

            topic = self._topic_for_message(message)
            if topic is None:
                self.decode_errors += 1
                errors.append("rejected message with an unknown topic")
                continue
            try:
                _, fields = decode_packed_message(message, topic)
                self._update(topic, fields)
                self.messages[topic] += 1
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                self.decode_errors += 1
                errors.append(f"rejected {topic} message: {error}")
        return errors

    def _update(self, topic: str, fields: dict[str, np.ndarray]) -> None:
        now = time.monotonic()
        if topic == "command":
            if self._scalar(fields, "stop"):
                self.active = False
            elif self._scalar(fields, "start"):
                self.active = True
            self.planner_mode = bool(self._scalar(fields, "planner"))
            return

        if topic == "pose":
            self.pose = fields
            self.last_pose_monotonic = now
            self.last_pose_wall_time_s = time.time()
            self.pose_sequence += 1
            return

        if topic != "manager_state":
            return

        self.stream_mode = self._scalar(fields, "stream_mode", self.stream_mode)
        self.active = self.stream_mode != 0
        self.planner_mode = self.stream_mode in (2, 3, 5)
        connected = fields.get("input_connected")
        frozen = fields.get("input_tracking_frozen")
        age = fields.get("input_age_s")
        if connected is not None and connected.size:
            self.input_connected = bool(connected.reshape(-1)[0])
        if frozen is not None and frozen.size:
            self.input_tracking_frozen = bool(frozen.reshape(-1)[0])
        if age is not None and age.size:
            value = float(age.reshape(-1)[0])
            self.input_age_s = value if np.isfinite(value) else None
