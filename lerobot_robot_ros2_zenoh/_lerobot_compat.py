"""Compatibility imports for supported LeRobot releases."""

try:
    from lerobot.utils.errors import (
        DeviceAlreadyConnectedError,
        DeviceNotConnectedError,
    )
except ImportError:  # Compatibility with older LeRobot layouts.
    from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError


__all__ = ["DeviceAlreadyConnectedError", "DeviceNotConnectedError"]
