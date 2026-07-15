"""Read-only connectivity and mapping test for the FFW A3 mini leader."""

import argparse
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Subscribe to the A3 leader through Zenoh and print raw leader "
            "positions plus mapped K1 targets. This script publishes no commands."
        )
    )
    parser.add_argument(
        "--topic", default="/leader/joint_states", help="A3 JointState topic"
    )
    parser.add_argument("--connect-timeout", type=float, default=5.0)
    parser.add_argument(
        "--elbow-offset-deg",
        type=float,
        default=90.0,
        help="Positive offset added to both mapped K1 elbow targets",
    )
    parser.add_argument("--rate", type=float, default=2.0, help="Print rate in Hz")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Test duration in seconds; zero runs until Ctrl+C",
    )
    parser.add_argument(
        "--once", action="store_true", help="Print one complete sample and exit"
    )
    parser.add_argument(
        "--display-rerun",
        action="store_true",
        help="Open Rerun and plot raw A3 positions, deltas, and mapped K1 targets",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rate <= 0.0:
        raise ValueError("--rate must be positive")
    if args.duration < 0.0:
        raise ValueError("--duration cannot be negative")

    from .config_ffw_minileader import FFWMiniLeaderConfig
    from .ffw_minileader import FFWMiniLeader

    rr = None
    if args.display_rerun:
        import rerun as rr
        import rerun.blueprint as rrb

        rr.init("ffw_minileader_test")
        rr.spawn()
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Vertical(
                    rrb.TimeSeriesView(
                        origin="/a3/raw",
                        name="A3 raw positions",
                    ),
                    rrb.TimeSeriesView(
                        origin="/k1/target",
                        name="K1 direct mapped targets",
                    ),
                )
            )
        )

    config = FFWMiniLeaderConfig(
        id="ffw_minileader_test",
        joint_states_topic=args.topic,
        connect_timeout_s=args.connect_timeout,
        elbow_offset_deg=args.elbow_offset_deg,
    )
    leader = FFWMiniLeader(config)

    print(f"Waiting for {args.topic} through Zenoh...")
    try:
        leader.connect()
        print(
            "Connected. K1 wrist-roll targets negate the mapped raw A3 "
            "positions; other non-elbow targets use the raw positions. "
            f"Both elbows add {args.elbow_offset_deg:.1f} degrees. "
            "No ROS 2 commands will be published."
        )

        period = 1.0 / args.rate
        start_time = time.monotonic()
        frame_index = 0
        while True:
            loop_start = time.monotonic()
            positions, sample_age = leader.get_leader_snapshot()
            action = leader.get_action()

            if rr is not None:
                rr.set_time_sequence("frame", frame_index)
            print(f"\nsample_age={sample_age:.3f}s")
            print(
                f"{'A3 SOURCE':<22} {'RAW':>9} "
                f"{'K1 TARGET':<32} {'COMMAND':>9}"
            )
            for source_joint, target_joint in config.joint_mapping.items():
                raw = positions[source_joint]
                command = action[f"{target_joint}.pos"]
                print(
                    f"{source_joint:<22} {raw:>9.4f} "
                    f"{target_joint:<32} "
                    f"{command:>9.4f}"
                )
                if rr is not None:
                    rr.log(f"a3/raw/{source_joint}", rr.Scalar(raw))
                    rr.log(
                        f"k1/target/{target_joint}",
                        rr.Scalar(command),
                    )
            frame_index += 1

            if args.once:
                break
            if (
                args.duration > 0.0
                and time.monotonic() - start_time >= args.duration
            ):
                break
            time.sleep(max(0.0, period - (time.monotonic() - loop_start)))
    except KeyboardInterrupt:
        pass
    finally:
        if leader.is_connected:
            leader.disconnect()
        if rr is not None:
            rr.rerun_shutdown()


if __name__ == "__main__":
    main()
