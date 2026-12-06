#!/usr/bin/env python3
"""
MoveIt pick-and-place simulation for the SO-101 arm.

Adds a soda-can-shaped cylinder and a small table to the planning scene, then
plans and executes pick, transport, and place motions. Grasp uses Cartesian
moves with collision checking disabled on the final approach (so the gripper
can reach the can). While the arm carries the can, it stays visible via the continuously
published RViz marker (no carry collision shape, so joint moves still plan).

In RViz, add **MarkerArray** and set topic to `/so101_pick_place/scene_markers`
if the Planning Scene view does not show objects reliably during motion.

Prerequisites (from the workspace root, after colcon build):

  ros2 launch so101_bringup so101_fake_moveit.launch.py use_rviz:=true

Then in another terminal:

  source install/setup.bash
  python3 scripts/so101_pick_place.py

Only one MoveIt stack should be running. If you see errors about multiple
/move_action servers, stop duplicate launches (e.g. pkill -f move_group) and
start a single bringup launch again.
"""

from __future__ import annotations

import copy
import re
import subprocess
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    Constraints,
    DisplayTrajectory,
    JointConstraint,
    MoveItErrorCodes,
    ObjectColor,
    PlanningScene,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformListener, TransformException
from trajectory_msgs.msg import JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

BASE = "base_link"
TIP = "gripper_frame_link"
ARM = "arm"
GRIPPER = "gripper"

# 12 oz soda can proportions (meters)
CAN_HEIGHT = 0.123
CAN_RADIUS = 0.033
CAN_ID = "soda_can"
TABLE_ID = "work_table"

# Under the SRDF "ready" tool pose (~0.187 m in X, ~0.08 m in Z).
PICK_X = 0.187
PICK_Y = 0.0
GRASP_EE_Z = 0.055

# Transport: same arm shape, rotate base to the side for place.
PLACE_SHOULDER_PAN = -0.25
TRANSPORT_EE_Z = 0.12

READY_ARM = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -0.7,
    "elbow_flex": 0.6,
    "wrist_flex": 1.4,
    "wrist_roll": 0.0,
}
HOME_ARM = {joint: 0.0 for joint in READY_ARM}
GRIPPER_OPEN = 1.5
GRIPPER_GRASP = 0.75  # SRDF half_closed — sized for the can diameter
# Cylinder center offset from TIP when the can is grasped (tool frame Z).
CAN_TOOL_OFFSET_Z = -0.04

MARKER_TOPIC = "/so101_pick_place/scene_markers"
MARKER_FRAME = BASE

SPEED = 0.25
CART_SPEED = 0.15
JOINT_TOL = 0.02
MOVEIT_CONTROL_FAILED = -4
EXPECTED_CONTROLLERS = (
    "joint_state_broadcaster",
    "arm_controller",
    "gripper_controller",
)


class PickPlaceSimulation(Node):
    def __init__(self) -> None:
        super().__init__("so101_pick_place")

        self._joint_state: JointState | None = None
        self.create_subscription(
            JointState, "/joint_states", self._on_joint_state, 10
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._apply_scene = self.create_client(
            ApplyPlanningScene, "/apply_planning_scene"
        )
        self._cartesian = self.create_client(
            GetCartesianPath, "/compute_cartesian_path"
        )
        self._move_group = ActionClient(self, MoveGroup, "/move_action")
        self._execute = ActionClient(
            self, ExecuteTrajectory, "/execute_trajectory"
        )
        self._gripper_traj = ActionClient(
            self,
            FollowJointTrajectory,
            "/gripper_controller/follow_joint_trajectory",
        )
        self._list_controllers = self.create_client(
            ListControllers, "/controller_manager/list_controllers"
        )

        qos = QoSProfile(depth=1)
        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self._display_path = self.create_publisher(
            DisplayTrajectory, "/display_planned_path", qos
        )
        self._placed_can_pose: Pose | None = None
        self._show_props = False
        self._can_carried = False
        self._can_world_pose = Pose()
        self._can_world_pose.position.x = PICK_X
        self._can_world_pose.position.y = PICK_Y
        self._can_world_pose.position.z = CAN_HEIGHT / 2.0
        self._can_world_pose.orientation.w = 1.0

        self._marker_pub = self.create_publisher(
            MarkerArray, MARKER_TOPIC, 10
        )
        self._applying_scene = False
        self._scene_refresh_timer = self.create_timer(
            0.05, self._publish_scene_markers
        )

    def _on_joint_state(self, msg: JointState) -> None:
        self._joint_state = msg

    def _spin_until(self, predicate, timeout_sec: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while not predicate():
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for robot interfaces")
            rclpy.spin_once(self, timeout_sec=0.1)

    def _wait_for_stack(self) -> None:
        print("Waiting for MoveIt and joint states...")
        self._spin_until(lambda: self._joint_state is not None)
        if not self._apply_scene.wait_for_service(timeout_sec=30.0):
            raise RuntimeError("/apply_planning_scene unavailable")
        if not self._cartesian.wait_for_service(timeout_sec=30.0):
            raise RuntimeError("/compute_cartesian_path unavailable")
        if not self._move_group.wait_for_server(timeout_sec=30.0):
            raise RuntimeError("/move_action unavailable")
        if not self._execute.wait_for_server(timeout_sec=30.0):
            raise RuntimeError("/execute_trajectory unavailable")
        if not self._gripper_traj.wait_for_server(timeout_sec=30.0):
            raise RuntimeError("/gripper_controller unavailable")
        self._ensure_single_move_action_server()
        self._wait_for_controllers_active()

    def _ensure_single_move_action_server(self) -> None:
        proc = subprocess.run(
            ["ros2", "action", "info", "/move_action"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        match = re.search(r"Action servers:\s*(\d+)", proc.stdout)
        count = int(match.group(1)) if match else 0
        if count > 1:
            raise RuntimeError(
                f"Found {count} servers on /move_action (expected 1). "
                "Stop duplicate MoveIt/RViz stacks, then launch once:\n"
                "  pkill -f move_group\n"
                "  ros2 launch so101_bringup so101_fake_moveit.launch.py "
                "use_rviz:=true"
            )

    def _wait_for_controllers_active(self, timeout_sec: float = 90.0) -> None:
        if not self._list_controllers.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("/controller_manager/list_controllers unavailable")
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            future = self._list_controllers.call_async(ListControllers.Request())
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
            response = future.result()
            if response is not None:
                states = {c.name: c.state for c in response.controller}
                if all(states.get(name) == "active" for name in EXPECTED_CONTROLLERS):
                    return
            time.sleep(0.5)
        raise RuntimeError("Controllers did not reach active state")

    def _arm_at_targets(self, targets: dict[str, float]) -> bool:
        if self._joint_state is None:
            return False
        positions = dict(
            zip(self._joint_state.name, self._joint_state.position, strict=False)
        )
        return all(
            abs(positions.get(joint, float("nan")) - value) <= JOINT_TOL
            for joint, value in targets.items()
        )

    def _lookup_tip_pose(self) -> Pose:
        for _ in range(100):
            rclpy.spin_once(self, timeout_sec=0.1)
            try:
                transform = self._tf_buffer.lookup_transform(
                    BASE, TIP, rclpy.time.Time()
                )
                pose = Pose()
                pose.position.x = transform.transform.translation.x
                pose.position.y = transform.transform.translation.y
                pose.position.z = transform.transform.translation.z
                pose.orientation = transform.transform.rotation
                return pose
            except TransformException:
                continue
        raise RuntimeError(f"TF {BASE} -> {TIP} unavailable")

    def _apply_planning_scene(
        self, scene: PlanningScene, strict: bool = True
    ) -> bool:
        if self._applying_scene:
            return False
        scene.is_diff = True
        future = self._apply_scene.call_async(
            ApplyPlanningScene.Request(scene=scene)
        )
        self._applying_scene = True
        try:
            deadline = time.monotonic() + 30.0
            while rclpy.ok() and not future.done():
                if time.monotonic() >= deadline:
                    break
                rclpy.spin_once(self, timeout_sec=0.05)
        finally:
            self._applying_scene = False
        response = future.result() if future.done() else None
        if response is None or not response.success:
            if strict:
                raise RuntimeError("Failed to update the planning scene")
            return False
        return True

    def _can_colors(self) -> list[ObjectColor]:
        return [
            ObjectColor(
                id=CAN_ID,
                color=ColorRGBA(r=0.85, g=0.15, b=0.1, a=1.0),
            )
        ]

    def _table_colors(self) -> list[ObjectColor]:
        return [
            ObjectColor(
                id=TABLE_ID,
                color=ColorRGBA(r=0.55, g=0.45, b=0.35, a=1.0),
            )
        ]

    def _make_table_primitive(self) -> SolidPrimitive:
        table = SolidPrimitive()
        table.type = SolidPrimitive.BOX
        table.dimensions = [0.28, 0.28, 0.01]
        return table

    def _make_can_primitive(self) -> SolidPrimitive:
        can = SolidPrimitive()
        can.type = SolidPrimitive.CYLINDER
        can.dimensions = [CAN_HEIGHT, CAN_RADIUS]
        return can

    def _table_pose(self) -> Pose:
        table_pose = Pose()
        table_pose.position.x = PICK_X
        table_pose.position.y = PICK_Y
        table_pose.position.z = 0.005
        table_pose.orientation.w = 1.0
        return table_pose

    def _can_pose_in_base(self) -> Pose | None:
        if self._can_carried:
            try:
                transform = self._tf_buffer.lookup_transform(
                    MARKER_FRAME, TIP, rclpy.time.Time()
                )
            except TransformException:
                return None
            pose = Pose()
            pose.position.x = transform.transform.translation.x
            pose.position.y = transform.transform.translation.y
            pose.position.z = (
                transform.transform.translation.z + CAN_TOOL_OFFSET_Z
            )
            pose.orientation = transform.transform.rotation
            return pose
        return copy.deepcopy(self._can_world_pose)

    def _publish_scene_markers(self) -> None:
        markers = MarkerArray()

        if self._show_props:
            table = Marker()
            table.header.frame_id = MARKER_FRAME
            table.ns = "so101_pick_place"
            table.id = 0
            table.type = Marker.CUBE
            table.action = Marker.ADD
            table.pose = self._table_pose()
            table.scale.x = 0.28
            table.scale.y = 0.28
            table.scale.z = 0.01
            table.color = ColorRGBA(r=0.55, g=0.45, b=0.35, a=1.0)
            markers.markers.append(table)

            can_pose = self._can_pose_in_base()
            if can_pose is not None:
                can = Marker()
                can.header.frame_id = MARKER_FRAME
                can.ns = "so101_pick_place"
                can.id = 1
                can.type = Marker.CYLINDER
                can.action = Marker.ADD
                can.pose = can_pose
                can.scale.x = CAN_RADIUS * 2.0
                can.scale.y = CAN_RADIUS * 2.0
                can.scale.z = CAN_HEIGHT
                can.color = ColorRGBA(r=0.85, g=0.15, b=0.1, a=1.0)
                markers.markers.append(can)
        else:
            for marker_id in (0, 1):
                clear = Marker()
                clear.header.frame_id = MARKER_FRAME
                clear.ns = "so101_pick_place"
                clear.id = marker_id
                clear.action = Marker.DELETE
                markers.markers.append(clear)

        self._marker_pub.publish(markers)

    def _refresh_planning_scene_visuals(self) -> None:
        if not self._show_props or self._applying_scene:
            return

        scene = PlanningScene()
        scene.world.collision_objects = [
            self._collision_object(
                TABLE_ID,
                self._make_table_primitive(),
                self._table_pose(),
            )
        ]
        colors = self._table_colors()

        if self._can_carried:
            remove = CollisionObject()
            remove.header.frame_id = BASE
            remove.id = CAN_ID
            remove.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(remove)
            detach = AttachedCollisionObject()
            detach.object.id = CAN_ID
            detach.object.operation = CollisionObject.REMOVE
            scene.robot_state.attached_collision_objects = [detach]
            scene.robot_state.is_diff = True
        else:
            can_pose = self._can_pose_in_base()
            if can_pose is not None:
                scene.world.collision_objects.append(
                    self._collision_object(
                        CAN_ID, self._make_can_primitive(), can_pose
                    )
                )
                colors.extend(self._can_colors())

        scene.object_colors = colors
        self._apply_planning_scene(scene, strict=False)

    def _collision_object(
        self,
        obj_id: str,
        primitive: SolidPrimitive,
        pose: Pose,
        operation: int = CollisionObject.ADD,
    ) -> CollisionObject:
        obj = CollisionObject()
        obj.header.frame_id = BASE
        obj.id = obj_id
        obj.operation = operation
        obj.primitives = [primitive]
        obj.primitive_poses = [pose]
        return obj

    def _remove_collision_object(self, obj_id: str) -> None:
        obj = CollisionObject()
        obj.header.frame_id = BASE
        obj.id = obj_id
        obj.operation = CollisionObject.REMOVE
        scene = PlanningScene()
        scene.world.collision_objects = [obj]
        self._apply_planning_scene(scene, strict=False)

    def clear_environment(self) -> None:
        """Remove demo objects and attached bodies from any prior run."""
        scene = PlanningScene()
        scene.world.collision_objects = []
        for obj_id in (CAN_ID, TABLE_ID):
            obj = CollisionObject()
            obj.header.frame_id = BASE
            obj.id = obj_id
            obj.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(obj)
        detach = AttachedCollisionObject()
        detach.object.id = CAN_ID
        detach.object.operation = CollisionObject.REMOVE
        scene.robot_state.attached_collision_objects = [detach]
        scene.robot_state.is_diff = True
        self._apply_planning_scene(scene, strict=False)

    def add_environment(self) -> None:
        """Table plus upright soda can (cylinder) in the pick pose."""
        self._show_props = True
        self._can_carried = False
        self._can_world_pose.position.x = PICK_X
        self._can_world_pose.position.y = PICK_Y
        self._can_world_pose.position.z = CAN_HEIGHT / 2.0
        self._refresh_planning_scene_visuals()
        self._publish_scene_markers()
        print("Planning scene: table and soda can added.")

    def _move_group_joints(
        self,
        group: str,
        targets: dict[str, float],
        label: str,
        *,
        skip_if_close: bool = False,
    ) -> None:
        if group == ARM and skip_if_close and self._arm_at_targets(targets):
            print(f"Already at target, skipping: {label}")
            self._refresh_planning_scene_visuals()
            return

        goal = MoveGroup.Goal()
        request = goal.request
        request.group_name = group
        request.num_planning_attempts = 5
        request.allowed_planning_time = 8.0
        request.max_velocity_scaling_factor = SPEED
        request.max_acceleration_scaling_factor = SPEED
        request.start_state.is_diff = True
        request.goal_constraints = [
            Constraints(
                joint_constraints=[
                    JointConstraint(
                        joint_name=name,
                        position=float(position),
                        tolerance_above=1e-3,
                        tolerance_below=1e-3,
                        weight=1.0,
                    )
                    for name, position in targets.items()
                ]
            )
        ]
        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 3

        last_code: int | None = None
        for attempt in range(1, 4):
            print(f"Planning and executing: {label}...")
            future = self._move_group.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, future, timeout_sec=120.0)
            handle = future.result()
            if handle is None or not handle.accepted:
                raise RuntimeError(f"MoveIt rejected goal: {label}")

            result_future = handle.get_result_async()
            rclpy.spin_until_future_complete(
                self, result_future, timeout_sec=120.0
            )
            last_code = result_future.result().result.error_code.val
            if last_code == MoveItErrorCodes.SUCCESS:
                self._refresh_planning_scene_visuals()
                return
            if last_code != MOVEIT_CONTROL_FAILED or attempt == 3:
                break
            print(
                f"Control failed for {label} (code {last_code}); "
                f"retrying ({attempt}/3)..."
            )
            time.sleep(1.0)

        if group == ARM and skip_if_close and self._arm_at_targets(targets):
            print(f"Target reached despite error code {last_code}: {label}")
            return

        raise RuntimeError(
            f"MoveIt failed for {label}: error code {last_code}"
        )

    def _move_gripper(self, position: float, label: str) -> None:
        """Command the gripper joint, bypassing scene collision checks."""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ["gripper"]
        goal.trajectory.points = [
            JointTrajectoryPoint(
                positions=[float(position)],
                time_from_start=Duration(sec=1),
            )
        ]
        print(f"Gripper: {label}...")
        future = self._gripper_traj.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=30.0)
        handle = future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError(f"Gripper motion rejected: {label}")
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result_future, timeout_sec=30.0
        )
        if result_future.result().result.error_code != 0:
            raise RuntimeError(f"Gripper motion failed: {label}")

    def _plan_cartesian(
        self,
        waypoints: list[Pose],
        avoid_collisions: bool,
        label: str,
    ) -> GetCartesianPath.Response:
        assert self._joint_state is not None
        request = GetCartesianPath.Request()
        request.header.frame_id = BASE
        request.group_name = ARM
        request.link_name = TIP
        request.start_state.joint_state = self._joint_state
        request.start_state.is_diff = True
        request.waypoints = waypoints
        request.max_step = 0.002
        request.revolute_jump_threshold = 0.25
        request.avoid_collisions = avoid_collisions
        request.max_velocity_scaling_factor = CART_SPEED
        request.max_acceleration_scaling_factor = CART_SPEED

        future = self._cartesian.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=60.0)
        response = future.result()
        if response is None:
            raise RuntimeError(f"Cartesian planning failed: {label}")
        print(
            f"{label}: path {response.fraction * 100:.1f}% "
            f"(avoid_collisions={avoid_collisions})"
        )
        return response

    def _publish_display(self, response: GetCartesianPath.Response) -> None:
        display = DisplayTrajectory()
        display.model_id = "so101"
        display.trajectory_start = response.start_state
        display.trajectory = [response.solution]
        self._display_path.publish(display)

    def _execute_cartesian(
        self,
        waypoints: list[Pose],
        avoid_collisions: bool,
        label: str,
    ) -> None:
        response = self._plan_cartesian(waypoints, avoid_collisions, label)
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"Cartesian planner error for {label}")
        if response.fraction < 0.99:
            raise RuntimeError(
                f"Incomplete Cartesian path for {label} "
                f"({response.fraction * 100:.1f}%)"
            )
        self._publish_display(response)

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = response.solution
        future = self._execute.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=30.0)
        handle = future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError(f"Execution rejected: {label}")
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result_future, timeout_sec=180.0
        )
        code = result_future.result().result.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"Execution failed for {label}: code {code}")
        self._refresh_planning_scene_visuals()

    def attach_can(self) -> None:
        """Grasp: markers track the can; omit collision geometry while carrying."""
        self._can_carried = True
        self._refresh_planning_scene_visuals()
        print("Can grasped (markers follow gripper; no carry collision shape).")

    def detach_can_at_place(self) -> None:
        """Spawn the can cylinder at the current tool XY (simulated release)."""
        tip = self._lookup_tip_pose()
        place_pose = Pose()
        place_pose.position.x = tip.position.x
        place_pose.position.y = tip.position.y
        place_pose.position.z = CAN_HEIGHT / 2.0
        place_pose.orientation.w = 1.0

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.CYLINDER
        primitive.dimensions = [CAN_HEIGHT, CAN_RADIUS]

        self._can_carried = False
        self._can_world_pose = copy.deepcopy(place_pose)

        detach = AttachedCollisionObject()
        detach.object.id = CAN_ID
        detach.object.operation = CollisionObject.REMOVE

        scene = PlanningScene()
        scene.robot_state.attached_collision_objects = [detach]
        scene.robot_state.is_diff = True
        scene.world.collision_objects = [
            self._collision_object(CAN_ID, primitive, place_pose),
            self._collision_object(
                TABLE_ID,
                self._make_table_primitive(),
                self._table_pose(),
            ),
        ]
        scene.object_colors = self._can_colors() + self._table_colors()
        self._apply_planning_scene(scene)
        self._placed_can_pose = place_pose
        print(
            "Can placed at "
            f"({place_pose.position.x:.3f}, {place_pose.position.y:.3f})."
        )

    def run(self, interactive: bool = True) -> None:
        self._wait_for_stack()
        self.clear_environment()

        self._move_group_joints(
            ARM, HOME_ARM, "arm home", skip_if_close=True
        )
        self._move_gripper(GRIPPER_OPEN, "open")
        self._move_group_joints(ARM, READY_ARM, "arm ready")

        if interactive:
            input("Environment will be added. Press Enter to continue...")

        self.add_environment()

        hover = self._lookup_tip_pose()
        grasp = copy.deepcopy(hover)
        grasp.position.z = GRASP_EE_Z

        if interactive:
            input("Press Enter to approach and grasp the can...")

        # Retreat moves keep collision avoidance on; approach reaches through the can volume.
        self._execute_cartesian([grasp], False, "approach grasp")
        self._move_gripper(GRIPPER_GRASP, "grasp can")
        self.attach_can()
        self._execute_cartesian([hover], False, "retreat with can")
        lift = copy.deepcopy(hover)
        lift.position.z = TRANSPORT_EE_Z
        self._execute_cartesian([lift], False, "lift can for transport")

        place_arm = dict(READY_ARM)
        place_arm["shoulder_pan"] = PLACE_SHOULDER_PAN

        if interactive:
            input("Press Enter to move to the place station...")

        self._move_group_joints(ARM, place_arm, "arm to place pose")

        hover_place = self._lookup_tip_pose()
        if hover_place.position.z < TRANSPORT_EE_Z - 0.02:
            transport_hover = copy.deepcopy(hover_place)
            transport_hover.position.z = TRANSPORT_EE_Z
            self._execute_cartesian(
                [transport_hover], False, "raise at place station"
            )
            hover_place = self._lookup_tip_pose()
        grasp_place = copy.deepcopy(hover_place)
        grasp_place.position.z = GRASP_EE_Z

        if interactive:
            input("Press Enter to place the can...")

        self._execute_cartesian([grasp_place], False, "lower at place")
        self._move_gripper(GRIPPER_OPEN, "release can")
        self.detach_can_at_place()
        self._execute_cartesian([hover_place], False, "retreat after place")

        # Re-add the placed can only for collision-free homing; markers stay live.
        if self._placed_can_pose is not None:
            self._remove_collision_object(CAN_ID)
        self._move_group_joints(
            ARM, HOME_ARM, "arm home", skip_if_close=True
        )
        if self._placed_can_pose is not None:
            self._can_world_pose = copy.deepcopy(self._placed_can_pose)
            self._refresh_planning_scene_visuals()
        print("Pick and place simulation complete.")


def main() -> None:
    interactive = "--yes" not in sys.argv
    rclpy.init()
    node = PickPlaceSimulation()
    try:
        node.run(interactive=interactive)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
