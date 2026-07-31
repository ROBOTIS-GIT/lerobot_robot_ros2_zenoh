import json

import numpy as np
import pytest


pytest.importorskip("zmq")

from lerobot_robot_ros2_zenoh.pico_protocol import (
    HEADER_SIZE,
    decode_packed_message,
)


def test_decodes_official_fixed_header_array_protocol():
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    header = {
        "fields": [
            {
                "name": "sample",
                "dtype": "f32",
                "shape": [3, 4],
            }
        ]
    }
    encoded_header = json.dumps(header).encode("utf-8")
    message = b"pose" + encoded_header.ljust(HEADER_SIZE, b"\x00") + array.tobytes()
    decoded_header, fields = decode_packed_message(message, "pose")
    assert decoded_header == header
    np.testing.assert_array_equal(fields["sample"], array)
