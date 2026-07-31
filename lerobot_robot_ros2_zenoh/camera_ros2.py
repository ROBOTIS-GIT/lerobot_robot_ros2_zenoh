"""
ROS2 topic-based camera implementation for LeRobot.

This camera subscribes to ROS2 image topics (both compressed and raw) via Zenoh.
"""
import logging
import threading
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from zenoh_ros2_sdk import ROS2Subscriber, load_message_type

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import ColorMode
try:
    from lerobot.utils.errors import (
        DeviceAlreadyConnectedError,
        DeviceNotConnectedError,
    )
except ImportError:
    from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.cameras.utils import get_cv2_rotation

from .config_ros2_camera import ROS2CameraConfig

logger = logging.getLogger(__name__)


class ROS2Camera(Camera):
    """
    Camera implementation that subscribes to ROS2 image topics via Zenoh.

    Supports both compressed (sensor_msgs/msg/CompressedImage) and raw
    (sensor_msgs/msg/Image) image messages.

    Example:
        ```python
        from lerobot_robot_ros2_zenoh import ROS2CameraConfig, ROS2Camera

        config = ROS2CameraConfig(
            topic="/zed/zed_node/left/image_rect_color/compressed",
            fps=30,
            width=640,
            height=480
        )
        camera = ROS2Camera(config)
        camera.connect()

        # Read frame synchronously
        frame = camera.read()

        # Read frame asynchronously
        frame = camera.async_read()

        camera.disconnect()
        ```
    """

    def __init__(self, config: ROS2CameraConfig):
        """
        Initialize the ROS2 camera.

        Args:
            config: ROS2 camera configuration
        """
        super().__init__(config)
        self.config = config

        # Determine message type based on topic name
        self.is_compressed = config.topic.rstrip("/").endswith("/compressed")
        self.msg_type = (
            "sensor_msgs/msg/CompressedImage" if self.is_compressed else "sensor_msgs/msg/Image"
        )

        # State management
        self._subscriber: ROS2Subscriber | None = None
        self._connected = False
        self._frame_lock = threading.Lock()
        self._latest_frame: NDArray[Any] | None = None
        self._new_frame_event = threading.Event()
        self._frame_received = False
        self._last_frame_error: str | None = None

        # Image processing settings
        self.color_mode = config.color_mode
        self.rotation: int | None = get_cv2_rotation(config.rotation)

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.config.topic})"

    @property
    def is_connected(self) -> bool:
        """Check if the camera is connected and receiving frames."""
        return self._connected and self._subscriber is not None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """
        Find available ROS2 camera topics.

        Note: This is a placeholder implementation. In practice, you would need
        to query ROS2 topics using ros2 topic list or similar methods.
        """
        # TODO: Implement topic discovery via ROS2 CLI or DDS introspection
        return []

    def connect(self, warmup: bool = True) -> None:
        """
        Connect to the ROS2 image topic and start receiving frames.

        Args:
            warmup: If True, waits for at least one frame before returning.
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")

        # Load required message types
        if not load_message_type(self.msg_type):
            raise RuntimeError(f"Failed to load message type: {self.msg_type}")

        # Load Header message type (dependency for Image messages)
        if not self.is_compressed:
            if not load_message_type("std_msgs/msg/Header"):
                raise RuntimeError("Failed to load std_msgs/msg/Header message type")

        try:
            self._new_frame_event.clear()
            self._frame_received = False
            self._last_frame_error = None

            # Create subscriber
            self._subscriber = ROS2Subscriber(
                topic=self.config.topic,
                msg_type=self.msg_type,
                callback=self._image_callback,
                domain_id=self.config.domain_id,
                router_ip=self.config.router_ip,
                router_port=self.config.router_port,
            )

            self._connected = True
            logger.info(f"{self} connected to topic {self.config.topic}")

            # Wait for first frame if warmup is enabled
            if warmup and not self._new_frame_event.wait(self.config.warmup_s):
                detail = (
                    f" Last frame error: {self._last_frame_error}"
                    if self._last_frame_error
                    else ""
                )
                raise TimeoutError(
                    f"{self} did not receive a valid frame within "
                    f"{self.config.warmup_s:.1f}s.{detail}"
                )

        except Exception as e:
            logger.error(f"Failed to connect {self}: {e}", exc_info=True)
            self.disconnect()
            raise

    def disconnect(self) -> None:
        """Disconnect from the ROS2 topic and cleanup resources."""
        try:
            if self._subscriber is not None:
                self._subscriber.close()
                self._subscriber = None

            with self._frame_lock:
                self._latest_frame = None
                self._frame_received = False
                self._last_frame_error = None
                self._new_frame_event.clear()

            self._connected = False
            logger.info(f"{self} disconnected")

        except Exception as e:
            logger.error(f"Error during disconnect of {self}: {e}", exc_info=True)
            self._connected = False

    def _image_callback(self, msg) -> None:
        """
        Callback function called when a new image message is received.

        Args:
            msg: ROS2 image message (CompressedImage or Image)
        """
        try:
            frame = None

            if self.is_compressed:
                # Handle compressed image
                if hasattr(msg, "data"):
                    # Decode compressed image
                    img_array = np.frombuffer(msg.data, np.uint8)
                    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                else:
                    raise ValueError("CompressedImage message is missing data")
            else:
                # Handle raw image
                if hasattr(msg, "data") and hasattr(msg, "encoding"):
                    # Decode raw image based on encoding
                    encoding = msg.encoding
                    img_array = np.frombuffer(msg.data, dtype=np.uint8)

                    # Get dimensions from message (required for raw images)
                    if not (hasattr(msg, "height") and hasattr(msg, "width")):
                        raise ValueError("Image message is missing height or width")

                    msg_height = msg.height
                    msg_width = msg.width

                    if msg_height <= 0 or msg_width <= 0:
                        raise ValueError(
                            f"Invalid image dimensions: {msg_width}x{msg_height}"
                        )

                    # Handle different encodings
                    if encoding == "rgb8":
                        frame = self._reshape_raw_image(
                            img_array, msg_height, msg_width, 3, msg
                        )
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    elif encoding == "bgr8":
                        frame = self._reshape_raw_image(
                            img_array, msg_height, msg_width, 3, msg
                        )
                    elif encoding in ["mono8", "8UC1"]:
                        frame = self._reshape_raw_image(
                            img_array, msg_height, msg_width, 1, msg
                        )
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    else:
                        raise ValueError(
                            f"Unsupported raw image encoding '{encoding}'. "
                            "Expected rgb8, bgr8, mono8, or 8UC1."
                        )
                else:
                    raise ValueError("Image message is missing data or encoding")

            if frame is None:
                raise ValueError("Failed to decode image")

            # Apply rotation if needed
            if self.rotation is not None:
                frame = cv2.rotate(frame, self.rotation)

            # Convert color mode if needed
            if self.color_mode == ColorMode.RGB:
                # OpenCV uses BGR by default, convert to RGB
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            self._validate_frame_shape(frame)

            # Store the latest frame
            with self._frame_lock:
                self._latest_frame = frame
                self._frame_received = True
                self._last_frame_error = None
                self._new_frame_event.set()

        except Exception as e:
            self._last_frame_error = str(e)
            logger.error(f"{self} Error processing image message: {e}", exc_info=True)

    @staticmethod
    def _reshape_raw_image(
        data: NDArray[np.uint8],
        height: int,
        width: int,
        channels: int,
        msg: Any,
    ) -> NDArray[np.uint8]:
        """Reshape a ROS Image while respecting optional row padding."""
        packed_row_bytes = width * channels
        step = int(getattr(msg, "step", packed_row_bytes) or packed_row_bytes)
        if step < packed_row_bytes:
            raise ValueError(
                f"Image step {step} is smaller than packed row size "
                f"{packed_row_bytes}"
            )
        required_bytes = height * step
        if data.size < required_bytes:
            raise ValueError(
                f"Image data has {data.size} bytes, expected at least "
                f"{required_bytes}"
            )
        rows = data[:required_bytes].reshape(height, step)
        packed = rows[:, :packed_row_bytes]
        if channels == 1:
            return packed.reshape(height, width)
        return packed.reshape(height, width, channels)

    def _validate_frame_shape(self, frame: NDArray[Any]) -> None:
        if frame.dtype != np.uint8:
            raise ValueError(f"Expected uint8 image, got {frame.dtype}")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected a 3-channel image, got shape {frame.shape}")

        actual_height, actual_width = frame.shape[:2]
        if self.config.height is not None and actual_height != self.config.height:
            raise ValueError(
                f"Frame height {actual_height} does not match configured "
                f"height {self.config.height}"
            )
        if self.config.width is not None and actual_width != self.config.width:
            raise ValueError(
                f"Frame width {actual_width} does not match configured "
                f"width {self.config.width}"
            )
        self.height = actual_height
        self.width = actual_width

    def read(self, color_mode: ColorMode | None = None) -> NDArray[Any]:
        """
        Read a single frame from the camera synchronously.

        Args:
            color_mode: Desired color mode (overrides config default if provided)

        Returns:
            np.ndarray: Captured frame as a numpy array (height, width, 3)

        Raises:
            DeviceNotConnectedError: If camera is not connected
            TimeoutError: If no frame is received within timeout
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Wait for a new frame with timeout
        timeout = self.config.frame_timeout_ms / 1000.0
        if not self._new_frame_event.wait(timeout):
            raise TimeoutError(f"{self} timeout waiting for frame after {timeout}s")

        with self._frame_lock:
            if self._latest_frame is None:
                raise RuntimeError(f"{self} no frame available")

            frame = self._latest_frame.copy()
            self._new_frame_event.clear()

        # Apply color mode conversion if requested
        if color_mode is not None and color_mode != self.color_mode:
            if color_mode == ColorMode.RGB and self.color_mode == ColorMode.BGR:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            elif color_mode == ColorMode.BGR and self.color_mode == ColorMode.RGB:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        return frame

    def async_read(self, timeout_ms: float | None = None) -> NDArray[Any]:
        """
        Asynchronously read a single frame from the camera.

        Args:
            timeout_ms: Maximum time to wait for a frame in milliseconds

        Returns:
            np.ndarray: Captured frame as a numpy array (height, width, 3)

        Raises:
            DeviceNotConnectedError: If camera is not connected
            TimeoutError: If no frame is received within timeout
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Wait for a new frame with timeout
        if timeout_ms is None:
            timeout_ms = self.config.frame_timeout_ms
        timeout_s = timeout_ms / 1000.0
        if not self._new_frame_event.wait(timeout_s):
            raise TimeoutError(f"{self} timeout waiting for frame after {timeout_ms}ms")

        with self._frame_lock:
            if self._latest_frame is None:
                raise RuntimeError(f"{self} no frame available")

            frame = self._latest_frame.copy()
            self._new_frame_event.clear()

        return frame
