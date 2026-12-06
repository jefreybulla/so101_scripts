#!/usr/bin/env python3
"""
Forward-kinematics Cartesian error for a joint action chunk vs an IK export.

By default reads ``ACTIONS`` from ``play_vla_actions.py``, calls MoveIt
``/compute_fk`` for each row, and compares EE positions to ``waypoints_xyz`` in
the reference JSON (same targets used when building the dataset).

Requires MoveIt running, e.g.:
  ros2 launch so101_bringup so101_fake_moveit.launch.py

Example:
  python3 scripts/compute_cartesian_mse.py \\
    --reference-json experimental_results/circle_ik_chunk_50.json
  python3 scripts/compute_cartesian_mse.py \\
    --reference-json experimental_results/square_corner_ik_chunk_50.json \\
    --actions-json /tmp/predicted_chunk.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import rclpy
from moveit_msgs.msg import MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetPositionFK
from rclpy.node import Node
from sensor_msgs.msg import JointState

ARM_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
DEFAULT_GRIPPER_JOINT = "gripper"
DEFAULT_JOINT_NAMES = [*ARM_JOINTS, DEFAULT_GRIPPER_JOINT]

DEFAULT_FRAME = "base_link"
DEFAULT_TIP = "gripper_frame_link"
DEFAULT_PLAY_SCRIPT = Path(__file__).resolve().parent / "play_vla_actions.py"


def joints_dict_to_robot_state(merged: dict[str, float]) -> RobotState:
    state = RobotState()
    state.joint_state = JointState()
    state.joint_state.name = list(merged.keys())
    state.joint_state.position = [merged[n] for n in state.joint_state.name]
    state.is_diff = False
    return state


def load_play_vla_actions(path: Path) -> list[list[float]]:
    if not path.is_file():
        raise FileNotFoundError(f"play_vla_actions script not found: {path}")
    spec = importlib.util.spec_from_file_location("play_vla_actions", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    actions = getattr(mod, "ACTIONS", None)
    if not isinstance(actions, list) or not actions:
        raise ValueError(f"{path}: ACTIONS must be a non-empty list")
    return [[float(x) for x in row] for row in actions]


def load_actions_json(path: Path) -> list[list[float]]:
    payload = json.loads(path.read_text())
    if "joint_chunk" in payload:
        chunk = payload["joint_chunk"]
    elif "actions" in payload:
        chunk = payload["actions"]
    else:
        chunk = payload
    rows = [[float(x) for x in row] for row in chunk]
    if not rows:
        raise ValueError(f"{path}: no action rows found")
    return rows


def load_reference_waypoints(path: Path) -> tuple[list[str], list[tuple[float, float, float]]]:
    payload = json.loads(path.read_text())
    if "waypoints_xyz" not in payload:
        raise ValueError(f"{path}: missing 'waypoints_xyz'")
    names = list(payload.get("joint_names", DEFAULT_JOINT_NAMES))
    waypoints = [tuple(float(c) for c in pt) for pt in payload["waypoints_xyz"]]
    return names, waypoints


def row_to_joints(row: Sequence[float], names: list[str]) -> dict[str, float]:
    if len(row) != len(names):
        raise ValueError(f"row length {len(row)} != joint_names length {len(names)}")
    return {name: float(row[i]) for i, name in enumerate(names)}


def sq_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sum((a[k] - b[k]) ** 2 for k in range(3))


class CartesianFKClient(Node):
    def __init__(self, *, frame_id: str, tip_link: str, service_timeout: float) -> None:
        super().__init__("compute_cartesian_mse")
        self._frame = frame_id
        self._tip = tip_link
        self._fk = self.create_client(GetPositionFK, "/compute_fk")
        self._service_timeout = service_timeout

    def wait_for_services(self) -> None:
        if not self._fk.wait_for_service(timeout_sec=self._service_timeout):
            self.get_logger().error(
                "Service /compute_fk unavailable. Launch MoveIt first, e.g.\n"
                "  ros2 launch so101_bringup so101_fake_moveit.launch.py"
            )
            raise RuntimeError("/compute_fk not available")

    def fk_position(self, joints: dict[str, float]) -> tuple[float, float, float] | None:
        req = GetPositionFK.Request()
        req.header.frame_id = self._frame
        req.fk_link_names = [self._tip]
        req.robot_state = joints_dict_to_robot_state(joints)
        future = self._fk.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        if not future.done():
            return None
        res = future.result()
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS or not res.pose_stamped:
            return None
        p = res.pose_stamped[0].pose.position
        return (p.x, p.y, p.z)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference-json",
        type=Path,
        required=True,
        metavar="JSON",
        help="IK export with waypoints_xyz (e.g. circle_ik_chunk_50.json)",
    )
    p.add_argument(
        "--play-actions",
        type=Path,
        default=DEFAULT_PLAY_SCRIPT,
        help=f"Module defining ACTIONS (default: {DEFAULT_PLAY_SCRIPT.name})",
    )
    p.add_argument(
        "--actions-json",
        type=Path,
        default=None,
        metavar="JSON",
        help="Use joint_chunk/actions from this file instead of play_vla_actions.ACTIONS",
    )
    p.add_argument("--frame-id", default=DEFAULT_FRAME)
    p.add_argument("--tip-link", default=DEFAULT_TIP)
    p.add_argument("--service-timeout", type=float, default=30.0)
    p.add_argument(
        "--per-step",
        action="store_true",
        help="Print position error (m) for each compared index",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ref_path = args.reference_json.expanduser().resolve()
    joint_names, waypoints = load_reference_waypoints(ref_path)

    if args.actions_json is not None:
        actions = load_actions_json(args.actions_json.expanduser().resolve())
        action_source = str(args.actions_json)
    else:
        play_path = args.play_actions.expanduser().resolve()
        actions = load_play_vla_actions(play_path)
        action_source = f"{play_path} (ACTIONS)"

    n = min(len(actions), len(waypoints))
    if n == 0:
        print("No steps to compare", file=sys.stderr)
        return 1
    if len(actions) != len(waypoints):
        print(
            f"Warning: trimming to {n} steps "
            f"(actions={len(actions)}, waypoints={len(waypoints)})",
            file=sys.stderr,
        )

    rclpy.init()
    node = CartesianFKClient(
        frame_id=args.frame_id,
        tip_link=args.tip_link,
        service_timeout=args.service_timeout,
    )
    try:
        node.wait_for_services()
        sq_errors: list[float] = []
        failed = 0
        for i in range(n):
            joints = row_to_joints(actions[i], joint_names)
            fk = node.fk_position(joints)
            ref = waypoints[i]
            if fk is None:
                failed += 1
                node.get_logger().warn(f"FK failed at index {i}")
                continue
            err2 = sq_dist(fk, ref)
            sq_errors.append(err2)
            if args.per_step:
                rmse = math.sqrt(err2)
                node.get_logger().info(
                    f"  [{i:2d}] ref={ref} fk={fk} err={rmse:.5f} m"
                )

        if not sq_errors:
            node.get_logger().error("No successful FK calls")
            return 1

        mse = sum(sq_errors) / len(sq_errors)
        rmse = math.sqrt(mse)
        max_rmse = math.sqrt(max(sq_errors))
        mean_rmse = sum(math.sqrt(e) for e in sq_errors) / len(sq_errors)

        print(f"Action source: {action_source}")
        print(f"Reference: {ref_path}")
        print(f"frame_id={args.frame_id!r} tip_link={args.tip_link!r}")
        print(f"compare steps: {len(sq_errors)} (FK failures: {failed})")
        print(f"MSE (position, m^2): {mse:.8f}")
        print(f"RMSE (mean of per-step Euclidean, m): {mean_rmse:.6f}")
        print(f"RMSE (from MSE, m): {rmse:.6f}")
        print(f"max per-step position error (m): {max_rmse:.6f}")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())