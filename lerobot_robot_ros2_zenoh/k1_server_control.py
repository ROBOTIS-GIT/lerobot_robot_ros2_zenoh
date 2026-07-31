"""Control and inspect the K1 LeRobot server over Zenoh."""

import argparse
import json
import threading

from zenoh_ros2_sdk import ROS2ServiceClient, ROS2Subscriber

from .k1_wbc_ros_types import service_definitions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("enable", "disable", "reset", "status"),
    )
    parser.add_argument("--domain-id", type=int, default=30)
    parser.add_argument("--router-ip", default="127.0.0.1")
    parser.add_argument("--router-port", type=int, default=7447)
    parser.add_argument("--timeout", type=float, default=2.0)
    return parser.parse_args()


def call_service(
    args: argparse.Namespace,
    name: str,
    service_type: str,
    **request,
) -> None:
    request_definition, response_definition = service_definitions(
        service_type
    )
    client = ROS2ServiceClient(
        service_name=name,
        srv_type=service_type,
        request_definition=request_definition,
        response_definition=response_definition,
        domain_id=args.domain_id,
        router_ip=args.router_ip,
        router_port=args.router_port,
        timeout=args.timeout,
    )
    try:
        response = client.call(**request)
    finally:
        client.close()
    if response is None:
        raise SystemExit(f"Service {name} timed out")
    print(
        json.dumps(
            {
                "success": bool(response.success),
                "message": str(response.message),
            },
            sort_keys=True,
        )
    )
    if not response.success:
        raise SystemExit(1)


def read_status(args: argparse.Namespace) -> None:
    event = threading.Event()
    result: dict[str, str] = {}

    def callback(message) -> None:
        result["data"] = str(message.data)
        event.set()

    subscriber = ROS2Subscriber(
        topic="/lerobot/k1/status",
        msg_type="std_msgs/msg/String",
        callback=callback,
        domain_id=args.domain_id,
        router_ip=args.router_ip,
        router_port=args.router_port,
    )
    try:
        if not event.wait(args.timeout):
            raise SystemExit("K1 LeRobot server status timed out")
    finally:
        subscriber.close()
    print(json.dumps(json.loads(result["data"]), indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    if args.command == "status":
        read_status(args)
    elif args.command == "reset":
        call_service(
            args,
            "/lerobot/k1/reset_fault",
            "std_srvs/srv/Trigger",
        )
    else:
        call_service(
            args,
            "/lerobot/k1/enable",
            "std_srvs/srv/SetBool",
            data=args.command == "enable",
        )


if __name__ == "__main__":
    main()
