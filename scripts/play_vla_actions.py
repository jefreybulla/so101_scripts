#!/usr/bin/env python3
"""Play 50 VLA joint targets via FollowJointTrajectory (arm + gripper)."""

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

ARM_JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
GRIPPER_JOINTS = ["gripper"]

LIMITS = {
    "shoulder_pan": (-1.92, 1.92),
    "shoulder_lift": (-1.75, 1.75),
    "elbow_flex": (-1.69, 1.69),
    "wrist_flex": (-1.66, 1.66),
    "wrist_roll": (-2.74, 2.84),
    "gripper": (-0.17, 1.75),
}

# policy output: tensor shape (1, 50, 6) — joint order matches ALL_JOINTS in leader_bridge
ACTIONS = [
    [ -0.3209,  -1.6812,   0.9183,   0.7364,   0.4394,   0.0000],
    [ -0.3187,  -1.6710,   0.9050,   0.7094,   0.4400,   0.0000],
    [ -0.3121,  -1.6613,   0.8914,   0.6839,   0.4408,   0.0000],
    [ -0.3011,  -1.6524,   0.8777,   0.6604,   0.4418,   0.0000],
    [ -0.2859,  -1.6443,   0.8642,   0.6389,   0.4429,   0.0000],
    [ -0.2665,  -1.6371,   0.8514,   0.6196,   0.4441,   0.0000],
    [ -0.2432,  -1.6310,   0.8395,   0.6026,   0.4454,   0.0000],
    [ -0.2162,  -1.6258,   0.8287,   0.5880,   0.4469,   0.0000],
    [ -0.1859,  -1.6216,   0.8193,   0.5758,   0.4485,   0.0000],
    [ -0.1527,  -1.6184,   0.8115,   0.5660,   0.4502,   0.0000],
    [ -0.1171,  -1.6160,   0.8055,   0.5586,   0.4519,   0.0000],
    [ -0.0797,  -1.6144,   0.8014,   0.5538,   0.4536,   0.0000],
    [ -0.0412,  -1.6137,   0.7993,   0.5513,   0.4554,   0.0000],
    [ -0.0023,  -1.6137,   0.7994,   0.5513,   0.4571,   0.0000],
    [  0.0362,  -1.6145,   0.8014,   0.5538,   0.4588,   0.0000],
    [  0.0737,  -1.6160,   0.8056,   0.5587,   0.4604,   0.0000],
    [  0.1095,  -1.6185,   0.8116,   0.5661,   0.4618,   0.0000],
    [  0.1430,  -1.6218,   0.8195,   0.5758,   0.4631,   0.0000],
    [  0.1735,  -1.6261,   0.8290,   0.5880,   0.4641,   0.0000],
    [  0.2008,  -1.6314,   0.8400,   0.6025,   0.4650,   0.0000],
    [  0.2244,  -1.6377,   0.8522,   0.6194,   0.4657,   0.0000],
    [  0.2440,  -1.6450,   0.8653,   0.6384,   0.4661,   0.0000],
    [  0.2595,  -1.6534,   0.8790,   0.6597,   0.4663,   0.0000],
    [  0.2706,  -1.6627,   0.8931,   0.6829,   0.4663,   0.0000],
    [  0.2774,  -1.6729,   0.9072,   0.7080,   0.4661,   0.0000],
    [  0.2796,  -1.6836,   0.9210,   0.7347,   0.4656,   0.0000],
    [  0.2774,  -1.6948,   0.9343,   0.7627,   0.4649,   0.0000],
    [  0.2707,  -1.7061,   0.9467,   0.7916,   0.4640,   0.0000],
    [  0.2596,  -1.7173,   0.9580,   0.8208,   0.4629,   0.0000],
    [  0.2442,  -1.7281,   0.9681,   0.8498,   0.4616,   0.0000],
    [  0.2246,  -1.7381,   0.9769,   0.8781,   0.4602,   0.0000],
    [  0.2011,  -1.7453,   0.9827,   0.9058,   0.4586,   0.0000],
    [  0.1739,  -1.7453,   0.9821,   0.9343,   0.4568,   0.0000],
    [  0.1433,  -1.7453,   0.9816,   0.9587,   0.4550,   0.0000],
    [  0.1099,  -1.7453,   0.9813,   0.9788,   0.4531,   0.0000],
    [  0.0741,  -1.7453,   0.9811,   0.9942,   0.4512,   0.0000],
    [  0.0366,  -1.7453,   0.9810,   1.0045,   0.4493,   0.0000],
    [ -0.0019,  -1.7453,   0.9809,   1.0098,   0.4475,   0.0000],
    [ -0.0408,  -1.7453,   0.9809,   1.0097,   0.4457,   0.0000],
    [ -0.0793,  -1.7441,   0.9800,   1.0049,   0.4441,   0.0000],
    [ -0.1166,  -1.7416,   0.9781,   0.9956,   0.4426,   0.0000],
    [ -0.1523,  -1.7379,   0.9753,   0.9819,   0.4413,   0.0000],
    [ -0.1855,  -1.7330,   0.9714,   0.9643,   0.4402,   0.0000],
    [ -0.2159,  -1.7270,   0.9664,   0.9433,   0.4393,   0.0000],
    [ -0.2429,  -1.7198,   0.9602,   0.9195,   0.4386,   0.0000],
    [ -0.2662,  -1.7118,   0.9528,   0.8934,   0.4381,   0.0000],
    [ -0.2857,  -1.7029,   0.9442,   0.8659,   0.4378,   0.0000],
    [ -0.3010,  -1.6935,   0.9343,   0.8374,   0.4377,   0.0000],
    [ -0.3120,  -1.6836,   0.9233,   0.8087,   0.4378,   0.0000],
    [ -0.3186,  -1.6736,   0.9113,   0.7803,   0.4381,   0.0000]
]


def clamp(name: str, val: float) -> float:
    lo, hi = LIMITS[name]
    return max(lo, min(hi, val))


def duration_from_sec(sec: float) -> Duration:
    d = Duration()
    d.sec = int(sec)
    d.nanosec = int(round((sec - d.sec) * 1e9))
    return d


def make_goal(joint_names, positions, move_sec: float) -> FollowJointTrajectory.Goal:
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = JointTrajectory()
    goal.trajectory.joint_names = list(joint_names)
    pt = JointTrajectoryPoint()
    pt.positions = list(positions)
    pt.time_from_start = duration_from_sec(move_sec)
    goal.trajectory.points = [pt]
    return goal


class VLAPlayback(Node):
    def __init__(self):
        super().__init__("vla_playback")
        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory",
        )
        self.gripper_client = ActionClient(
            self,
            FollowJointTrajectory,
            "/gripper_controller/follow_joint_trajectory",
        )
        # Robot control frequency: 30 Hz to match SmollVLA evaluation frequency
        self.declare_parameter("arm_duration_sec", 0.033)
        self.declare_parameter("gripper_duration_sec", 0.033)
        self.declare_parameter("wait_for_result", True)

    def send_goal(self, client, goal, label: str, move_sec: float) -> bool:
        if not client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(f"{label}: action server not available")
            return False

        send_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().warn(f"{label}: goal rejected")
            return False

        if not self.get_parameter("wait_for_result").value:
            return True

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result_future, timeout_sec=move_sec + 5.0
        )
        return True

    def play(self, actions):
        arm_dt = float(self.get_parameter("arm_duration_sec").value)
        grip_dt = float(self.get_parameter("gripper_duration_sec").value)

        for i, row in enumerate(actions):
            arm_pos = [clamp(ARM_JOINTS[j], row[j]) for j in range(5)]
            grip_pos = clamp("gripper", row[5])
            self.get_logger().info(f"step {i + 1}/{len(actions)}")

            arm_goal = make_goal(ARM_JOINTS, arm_pos, arm_dt)
            grip_goal = make_goal(GRIPPER_JOINTS, [grip_pos], grip_dt)

            self.send_goal(self.arm_client, arm_goal, "arm", arm_dt)
            self.send_goal(self.gripper_client, grip_goal, "gripper", grip_dt)


def main():
    rclpy.init()
    node = VLAPlayback()
    try:
        node.play(ACTIONS)
        node.get_logger().info("playback finished")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()