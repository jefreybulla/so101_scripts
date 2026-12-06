#!/usr/bin/env python3
"""
Sample a square in the XZ plane (fixed y) and solve IK via MoveIt /compute_ik.

Uses position-only IK (any EE orientation). Requires move_group with
``position_only_ik: true`` on the ``arm`` group in kinematics.yaml — restart
MoveIt after changing that file.

Example:
  python3 scripts/square_ik_trajectory.py
  python3 scripts/square_ik_trajectory.py --verify-fk --output /tmp/square_50.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetPositionFK, GetPositionIK
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

ARM_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

DEFAULT_GRIPPER_JOINT = "gripper"

# Matches play_vla_actions.py: 5 arm joints + gripper (last dim always 0 in output).
ACTION_JOINTS = [*ARM_JOINTS, DEFAULT_GRIPPER_JOINT]
OUTPUT_GRIPPER_ACTION = 0.0

# Circle YZ defaults mapped to XZ: fixed y was circle's fixed x; center x/z match circle y/z.
DEFAULT_CENTER_X = 0.0
DEFAULT_CENTER_Z = 0.226
DEFAULT_PLANE_Y = 0.3
DEFAULT_SIDE_LENGTH = 0.1
DEFAULT_N_POINTS = 50

DEFAULT_FRAME = "base_link"
DEFAULT_TIP = "gripper_frame_link"
DEFAULT_GROUP = "arm"
DEFAULT_GRIPPER_POS = 0.0

# Reachable seed for workspace near y≈0.2.
DEFAULT_ARM_SEED = {
    "shoulder_pan": -1.57,
    "shoulder_lift": -0.8,
    "elbow_flex": 0.6,
    "wrist_flex": -0.3,
    "wrist_roll": 0.0,
}

def quat_from_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def orientation_fallback_grid(n_yaw: int = 12) -> list[tuple[float, float, float, float]]:
    """Hints used only if MoveIt still runs full 6D IK (old kinematics config)."""
    out: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)]
    for k in range(n_yaw):
        out.append(quat_from_rpy(0.0, 0.0, 2.0 * math.pi * k / n_yaw))
    for pitch in (0.0, math.pi / 2, math.pi, -math.pi / 2):
        out.append(quat_from_rpy(0.0, pitch, 0.0))
    for roll in (0.0, math.pi / 2, math.pi):
        out.append(quat_from_rpy(roll, 0.0, 0.0))
    return out


def square_waypoints_xz(
    plane_y: float,
    center_x: float,
    center_z: float,
    side_length: float,
    n_points: int,
    *,
    start_offset: float = 0.0,
) -> list[tuple[float, float, float]]:
    """
    Return (x, y, z) samples on a closed square in the plane y = plane_y.

    Axis-aligned in XZ, centered at (center_x, center_z). Walk CCW when viewed
    from +Y: +Z along right (x = +half), −X along top, −Z along left, +X along bottom.
    """
    if side_length <= 0.0:
        raise ValueError("side_length must be > 0")
    if n_points < 4:
        raise ValueError("n_points must be >= 4")

    half = side_length / 2.0
    cx, cz = center_x, center_z
    perimeter = 4.0 * side_length

    pts: list[tuple[float, float, float]] = []
    for i in range(n_points):
        d = (start_offset + (i / n_points) * perimeter) % perimeter
        if d < side_length:
            t = d / side_length
            x, z = cx + half, cz - half + t * side_length
        elif d < 2.0 * side_length:
            t = (d - side_length) / side_length
            x, z = cx + half - t * side_length, cz + half
        elif d < 3.0 * side_length:
            t = (d - 2.0 * side_length) / side_length
            x, z = cx - half, cz + half - t * side_length
        else:
            t = (d - 3.0 * side_length) / side_length
            x, z = cx - half + t * side_length, cz - half
        pts.append((x, plane_y, z))
    return pts


def joints_dict_to_robot_state(
    merged: dict[str, float], *, is_diff: bool = False
) -> RobotState:
    state = RobotState()
    state.joint_state = JointState()
    state.joint_state.name = list(merged.keys())
    state.joint_state.position = [merged[n] for n in state.joint_state.name]
    state.is_diff = is_diff
    return state


class SquareIKGenerator(Node):
    def __init__(
        self,
        *,
        frame_id: str,
        tip_link: str,
        group_name: str,
        gripper_position: float,
        position_only: bool,
        oriented_quat: tuple[float, float, float, float] | None,
        service_timeout: float,
    ) -> None:
        super().__init__("square_ik_trajectory")
        self._frame = frame_id
        self._tip = tip_link
        self._group = group_name
        self._gripper_pos = gripper_position
        self._position_only = position_only
        self._oriented_quat = oriented_quat
        self._ik = self.create_client(GetPositionIK, "/compute_ik")
        self._fk = self.create_client(GetPositionFK, "/compute_fk")
        self._move_group_params = self.create_client(
            GetParameters, "/move_group/get_parameters"
        )
        self._service_timeout = service_timeout

    def _move_group_position_only_enabled(self) -> bool | None:
        if not self._move_group_params.wait_for_service(timeout_sec=2.0):
            return None
        req = GetParameters.Request()
        req.names = ["robot_description_kinematics.arm.position_only_ik"]
        future = self._move_group_params.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        if not future.done():
            return None
        res = future.result()
        if res is None or not res.values:
            return None
        val = res.values[0]
        if val.type != ParameterType.PARAMETER_BOOL:
            return None
        return bool(val.bool_value)

    def wait_for_services(self) -> None:
        if not self._ik.wait_for_service(timeout_sec=self._service_timeout):
            self.get_logger().error(
                "Service /compute_ik unavailable. Launch MoveIt first, e.g.\n"
                "  ros2 launch so101_bringup so101_fake_moveit.launch.py"
            )
            raise RuntimeError("/compute_ik not available")
        self.get_logger().info("Connected to /compute_ik")
        if self._position_only:
            enabled = self._move_group_position_only_enabled()
            if enabled is False:
                raise RuntimeError(
                    "move_group has position_only_ik=false. Stop and relaunch MoveIt "
                    "after setting arm position_only_ik: true in "
                    "so101_moveit_config/config/so101/kinematics.yaml "
                    "(colcon build --packages-select so101_moveit_config if needed)."
                )
            if enabled is True:
                self.get_logger().info("move_group position_only_ik is enabled")
            else:
                self.get_logger().warn(
                    "Could not read move_group position_only_ik; ensure it is true"
                )

    def default_seed(self) -> dict[str, float]:
        seed = dict(DEFAULT_ARM_SEED)
        seed[DEFAULT_GRIPPER_JOINT] = self._gripper_pos
        return seed

    def _orientation_hints(self) -> list[tuple[float, float, float, float]]:
        if not self._position_only and self._oriented_quat is not None:
            return [self._oriented_quat]
        if self._position_only:
            return [(0.0, 0.0, 0.0, 1.0)]
        return orientation_fallback_grid()

    def _call_ik(
        self,
        xyz: tuple[float, float, float],
        seed: dict[str, float],
        quat_xyzw: tuple[float, float, float, float],
    ) -> dict[str, float] | None:
        req = GetPositionIK.Request()
        req.ik_request.group_name = self._group
        req.ik_request.ik_link_name = self._tip
        req.ik_request.avoid_collisions = False
        req.ik_request.robot_state = joints_dict_to_robot_state(seed, is_diff=False)

        req.ik_request.pose_stamped.header = Header()
        req.ik_request.pose_stamped.header.frame_id = self._frame
        req.ik_request.pose_stamped.pose = Pose()
        req.ik_request.pose_stamped.pose.position.x = xyz[0]
        req.ik_request.pose_stamped.pose.position.y = xyz[1]
        req.ik_request.pose_stamped.pose.position.z = xyz[2]
        q = req.ik_request.pose_stamped.pose.orientation
        q.x = float(quat_xyzw[0])
        q.y = float(quat_xyzw[1])
        q.z = float(quat_xyzw[2])
        q.w = float(quat_xyzw[3])

        future = self._ik.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        if not future.done():
            return None
        res = future.result()
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None

        out = dict(seed)
        js = res.solution.joint_state
        for name, pos in zip(js.name, js.position, strict=False):
            out[name] = pos
        return out

    def solve_ik(
        self, xyz: tuple[float, float, float], seed: dict[str, float]
    ) -> dict[str, float] | None:
        hints = self._orientation_hints()
        for qi, quat in enumerate(hints):
            solved = self._call_ik(xyz, seed, quat)
            if solved is not None:
                if qi > 0:
                    self.get_logger().debug(
                        f"IK at {xyz} succeeded with fallback orientation hint {qi}"
                    )
                return solved

        if self._position_only:
            for quat in orientation_fallback_grid()[1:]:
                solved = self._call_ik(xyz, seed, quat)
                if solved is not None:
                    self.get_logger().warn(
                        f"IK at {xyz} needed orientation fallback; reload MoveIt "
                        "with arm position_only_ik: true in kinematics.yaml"
                    )
                    return solved

        self.get_logger().warn(f"IK failed at {xyz}: error {MoveItErrorCodes.NO_IK_SOLUTION}")
        return None

    def fk_position(self, joints: dict[str, float]) -> tuple[float, float, float] | None:
        if not self._fk.service_is_ready():
            return None
        req = GetPositionFK.Request()
        req.header.frame_id = self._frame
        req.fk_link_names = [self._tip]
        req.robot_state = joints_dict_to_robot_state(joints, is_diff=False)
        future = self._fk.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        if not future.done():
            return None
        res = future.result()
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS or not res.pose_stamped:
            return None
        p = res.pose_stamped[0].pose.position
        return (p.x, p.y, p.z)

    def generate(
        self,
        waypoints: Sequence[tuple[float, float, float]],
        *,
        seed: dict[str, float] | None = None,
        bootstrap_center: tuple[float, float, float] | None = None,
    ) -> list[list[float]]:
        current = dict(seed if seed is not None else self.default_seed())
        if bootstrap_center is not None:
            boot = self.solve_ik(bootstrap_center, current)
            if boot is not None:
                current = boot
                self.get_logger().info(
                    f"IK bootstrap at square center {bootstrap_center}"
                )
            else:
                self.get_logger().warn(
                    f"IK bootstrap failed at center {bootstrap_center}; "
                    "continuing with default seed"
                )

        chunk: list[list[float]] = []

        for idx, xyz in enumerate(waypoints):
            solved = self.solve_ik(xyz, current)
            if solved is None:
                raise RuntimeError(
                    f"IK failed at waypoint {idx}/{len(waypoints)} position {xyz}"
                )
            arm_q = [solved[j] for j in ARM_JOINTS]
            chunk.append(arm_q + [OUTPUT_GRIPPER_ACTION])
            current = solved
            self.get_logger().info(
                f"  [{idx:2d}] pos={xyz} -> "
                + ", ".join(f"{j}={solved[j]:.4f}" for j in ARM_JOINTS)
                + f", {DEFAULT_GRIPPER_JOINT}={OUTPUT_GRIPPER_ACTION:.4f}"
            )
        return chunk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plane-y", type=float, default=DEFAULT_PLANE_Y)
    p.add_argument("--center-x", type=float, default=DEFAULT_CENTER_X)
    p.add_argument("--center-z", type=float, default=DEFAULT_CENTER_Z)
    p.add_argument("--side-length", type=float, default=DEFAULT_SIDE_LENGTH)
    p.add_argument("--n-points", type=int, default=DEFAULT_N_POINTS)
    p.add_argument(
        "--start-offset",
        type=float,
        default=0.0,
        help="Distance along perimeter (m) before first sample",
    )
    p.add_argument("--frame-id", default=DEFAULT_FRAME)
    p.add_argument("--tip-link", default=DEFAULT_TIP)
    p.add_argument("--group", default=DEFAULT_GROUP)
    p.add_argument(
        "--gripper",
        type=float,
        default=DEFAULT_GRIPPER_POS,
        help="Gripper value in IK robot_state seed only; printed actions use gripper=0",
    )
    p.add_argument(
        "--oriented-ik",
        action="store_true",
        help="6D IK with fixed tool orientation (see --quat)",
    )
    p.add_argument(
        "--quat",
        type=float,
        nargs=4,
        metavar=("X", "Y", "Z", "W"),
        default=(0.017, 0.707, 0.017, 0.707),
        help="Tool orientation (xyzw) when --oriented-ik is set",
    )
    p.add_argument("--service-timeout", type=float, default=30.0)
    p.add_argument(
        "--verify-fk",
        action="store_true",
        help="Call /compute_fk and print max position error vs targets",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write JSON: waypoints, joint chunk, metadata",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    position_only = not args.oriented_ik
    rclpy.init()
    node = SquareIKGenerator(
        frame_id=args.frame_id,
        tip_link=args.tip_link,
        group_name=args.group,
        gripper_position=args.gripper,
        position_only=position_only,
        oriented_quat=tuple(args.quat) if args.oriented_ik else None,
        service_timeout=args.service_timeout,
    )
    try:
        node.wait_for_services()
        waypoints = square_waypoints_xz(
            args.plane_y,
            args.center_x,
            args.center_z,
            args.side_length,
            args.n_points,
            start_offset=args.start_offset,
        )
        node.get_logger().info(
            f"Solving {len(waypoints)} IK targets: plane y={args.plane_y}, "
            f"center x={args.center_x} z={args.center_z}, side={args.side_length}"
        )
        center_xyz = (args.center_x, args.plane_y, args.center_z)
        chunk = node.generate(waypoints, bootstrap_center=center_xyz)

        print(f"\n# shape ({len(chunk)}, {len(ACTION_JOINTS)}) — paste into play_vla_actions.py")
        print(f"# joint order: {ACTION_JOINTS}")
        print("ACTIONS = [")
        for row in chunk:
            formatted = ", ".join(f"{v:8.4f}" for v in row)
            print(f"    [{formatted}],")
        print("]")

        if args.verify_fk:
            errors: list[float] = []
            for i, (xyz, row) in enumerate(zip(waypoints, chunk, strict=True)):
                joints = {name: row[j] for j, name in enumerate(ACTION_JOINTS)}
                fk = node.fk_position(joints)
                if fk is None:
                    node.get_logger().warn(f"FK failed at index {i}")
                    continue
                err = math.sqrt(sum((fk[k] - xyz[k]) ** 2 for k in range(3)))
                errors.append(err)
            if errors:
                node.get_logger().info(
                    f"FK verify: max err={max(errors):.5f} m, "
                    f"mean err={sum(errors) / len(errors):.5f} m"
                )

        if args.output is not None:
            payload = {
                "frame_id": args.frame_id,
                "tip_link": args.tip_link,
                "joint_names": ACTION_JOINTS,
                "plane_y": args.plane_y,
                "center_x": args.center_x,
                "center_z": args.center_z,
                "side_length": args.side_length,
                "start_offset": args.start_offset,
                "n_points": args.n_points,
                "waypoints_xyz": [list(w) for w in waypoints],
                "joint_chunk": chunk,
                "position_only_ik": position_only,
                "gripper_action": OUTPUT_GRIPPER_ACTION,
                "gripper_ik_seed": args.gripper,
            }
            if args.oriented_ik:
                payload["orientation_xyzw"] = list(args.quat)
            args.output.write_text(json.dumps(payload, indent=2) + "\n")
            node.get_logger().info(f"Wrote {args.output}")

        return 0
    except RuntimeError:
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())