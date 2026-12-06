#!/usr/bin/env python3
"""
Publish the SO-101 end-effector path as a LINE_STRIP marker in RViz.

Subscribes to:
  - /joint_states — live trail while the arm moves (e.g. VLA playback)
  - /display_planned_path — MoveIt planned paths (FK via /compute_fk)
  - /arm_controller/joint_trajectory — one-shot topic trajectories

RViz: Marker display on /so101/ee_trajectory_line (preconfigured in move_group.rviz).

Clear the live trail:
  ros2 service call /so101/clear_ee_trajectory std_srvs/srv/Empty
"""

from __future__ import annotations

import copy
import math

import rclpy
from geometry_msgs.msg import Point
from moveit_msgs.msg import DisplayTrajectory, MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetPositionFK
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import ColorRGBA, Header
from std_srvs.srv import Empty
from tf2_ros import Buffer, TransformListener, TransformException
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import Marker

DEFAULT_FRAME = "base_link"
DEFAULT_TIP = "gripper_frame_link"
MARKER_TOPIC = "/so101/ee_trajectory_line"


def _point_dist(a: Point, b: Point) -> float:
    return math.sqrt(
        (a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2
    )


class EETrajectoryLineViz(Node):
    def __init__(self) -> None:
        super().__init__("ee_trajectory_line_viz")

        self.declare_parameter("frame_id", DEFAULT_FRAME)
        self.declare_parameter("tip_link", DEFAULT_TIP)
        self.declare_parameter("marker_topic", MARKER_TOPIC)
        self.declare_parameter("live_min_step_m", 0.002)
        self.declare_parameter("line_width_m", 0.003)
        self.declare_parameter("track_joint_states", True)
        self.declare_parameter("track_planned_path", True)
        self.declare_parameter("track_arm_trajectory", True)

        self._frame = self.get_parameter("frame_id").value
        self._tip = self.get_parameter("tip_link").value
        self._min_step = float(self.get_parameter("live_min_step_m").value)
        self._line_width = float(self.get_parameter("line_width_m").value)

        self._latest_js: JointState | None = None
        self._live_points: list[Point] = []
        self._planned_points: list[Point] = []
        self._marker_id = 0
        self._live_reset = False

        self._marker_pub = self.create_publisher(
            Marker, self.get_parameter("marker_topic").value, 10
        )
        self._fk = self.create_client(GetPositionFK, "/compute_fk")
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        if self.get_parameter("track_joint_states").value:
            self.create_subscription(
                JointState, "/joint_states", self._on_joint_state, 50
            )
        if self.get_parameter("track_planned_path").value:
            qos = QoSProfile(depth=1)
            qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
            self.create_subscription(
                DisplayTrajectory,
                "/display_planned_path",
                self._on_display_path,
                qos,
            )
        if self.get_parameter("track_arm_trajectory").value:
            self.create_subscription(
                JointTrajectory,
                "/arm_controller/joint_trajectory",
                self._on_arm_trajectory,
                10,
            )

        self._clear_group = ReentrantCallbackGroup()
        self.create_service(
            Empty,
            "/so101/clear_ee_trajectory",
            self._on_clear,
            callback_group=self._clear_group,
        )
        self.get_logger().info(
            f"EE line on {self.get_parameter('marker_topic').value} "
            f"({self._frame} -> {self._tip})"
        )

    def _on_clear(self, _req, _res):
        self._live_points.clear()
        self._planned_points.clear()
        self._live_reset = True
        self._publish_delete()
        self.get_logger().info("Cleared EE trajectory line")
        return _res

    def _on_joint_state(self, msg: JointState) -> None:
        self._latest_js = msg
        pt = self._tip_position_from_tf()
        if pt is None:
            return
        if self._live_reset:
            self._live_points = [pt]
            self._live_reset = False
            return
        if self._live_points and _point_dist(self._live_points[-1], pt) < self._min_step:
            return
        self._live_points.append(pt)
        self._publish_line()

    def _on_display_path(self, msg: DisplayTrajectory) -> None:
        points = self._fk_display_trajectory(msg)
        if not points:
            return
        self._planned_points = points
        self._publish_line()
        self.get_logger().info(
            f"Planned path: {len(points)} EE points from /display_planned_path"
        )

    def _on_arm_trajectory(self, msg: JointTrajectory) -> None:
        points = self._fk_joint_trajectory(msg)
        if not points:
            return
        self._planned_points = points
        self._publish_line()
        self.get_logger().info(
            f"Arm trajectory: {len(points)} EE points from topic"
        )

    def _publish_line(self) -> None:
        points = self._planned_points + self._live_points
        if len(points) < 2:
            if len(points) == 1:
                points = [points[0], copy.deepcopy(points[0])]
                points[1].x += 1e-6
            else:
                self._publish_delete()
                return

        marker = Marker()
        marker.header = Header()
        marker.header.frame_id = self._frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "ee_trajectory"
        marker.id = self._marker_id
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = self._line_width
        marker.color = ColorRGBA(r=0.12, g=0.75, b=0.95, a=0.95)
        marker.points = points
        self._marker_pub.publish(marker)

    def _publish_delete(self) -> None:
        marker = Marker()
        marker.header.frame_id = self._frame
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "ee_trajectory"
        marker.action = Marker.DELETEALL
        self._marker_pub.publish(marker)

    def _tip_position_from_tf(self) -> Point | None:
        try:
            t = self._tf_buffer.lookup_transform(
                self._frame, self._tip, rclpy.time.Time()
            )
        except TransformException:
            return None
        pt = Point()
        pt.x = t.transform.translation.x
        pt.y = t.transform.translation.y
        pt.z = t.transform.translation.z
        return pt

    def _merge_joint_positions(
        self, base: dict[str, float], names: list[str], positions: list[float]
    ) -> JointState:
        merged = dict(base)
        for i, name in enumerate(names):
            if i < len(positions):
                merged[name] = positions[i]
        return self._dict_to_joint_state(merged)

    def _fk_joint_trajectory(self, traj: JointTrajectory) -> list[Point]:
        if not traj.joint_names or not traj.points:
            return []
        base = self._joint_dict()
        out: list[Point] = []
        for wp in traj.points:
            js = self._merge_joint_positions(
                base, traj.joint_names, list(wp.positions)
            )
            pt = self._fk_point(js)
            if pt is not None:
                out.append(pt)
        return out

    def _fk_display_trajectory(self, display: DisplayTrajectory) -> list[Point]:
        out: list[Point] = []
        base = self._joint_dict()
        base.update(self._joint_dict_from_robot_state(display.trajectory_start))
        for segment in display.trajectory:
            jt = segment.joint_trajectory
            if not jt.joint_names or not jt.points:
                continue
            merged = dict(base)
            for wp in jt.points:
                js = self._merge_joint_positions(
                    merged, jt.joint_names, list(wp.positions)
                )
                pt = self._fk_point(js)
                if pt is not None:
                    out.append(pt)
                merged = dict(zip(js.name, js.position, strict=False))
            mdf = segment.multi_dof_joint_trajectory.joint_names
            if mdf:
                self.get_logger().warn(
                    "Multi-DOF trajectory segments are not visualized"
                )
        return out

    def _joint_dict(self) -> dict[str, float]:
        if self._latest_js is None:
            return {}
        return self._joint_dict_from_joint_state(self._latest_js)

    @staticmethod
    def _joint_dict_from_joint_state(js: JointState) -> dict[str, float]:
        return dict(zip(js.name, js.position, strict=False))

    @staticmethod
    def _joint_dict_from_robot_state(state: RobotState) -> dict[str, float]:
        return EETrajectoryLineViz._joint_dict_from_joint_state(
            state.joint_state
        )

    @staticmethod
    def _dict_to_joint_state(merged: dict[str, float]) -> JointState:
        js = JointState()
        js.name = list(merged.keys())
        js.position = [merged[n] for n in js.name]
        return js

    def _fk_point(self, joint_state: JointState) -> Point | None:
        if not self._fk.wait_for_service(timeout_sec=0.0):
            return None

        req = GetPositionFK.Request()
        req.header.frame_id = self._frame
        req.fk_link_names = [self._tip]
        req.robot_state.joint_state = joint_state
        req.robot_state.is_diff = False

        try:
            res = self._fk.call(req)
        except Exception as exc:
            self.get_logger().warn(f"FK failed: {exc}")
            return None
        if res is None or res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        if not res.pose_stamped:
            return None
        pt = Point()
        p = res.pose_stamped[0].pose.position
        pt.x, pt.y, pt.z = p.x, p.y, p.z
        return pt


def main() -> None:
    rclpy.init()
    node = EETrajectoryLineViz()
    try:
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()