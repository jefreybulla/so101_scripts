# So101 robotic Arm in ROS 2

## Clone

Clone this workspace, then add the robot packages (not tracked in this repo):

```bash
git clone https://github.com/jefreybulla/so101_ws.git
cd so101_ws
git clone https://github.com/adoodevv/so101_ros2.git src/so101_ros2
```

## Prerequisites (ROS 2 Jazzy)

Install [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation.html) on your system, then in each new shell (and before the steps below):

```bash
source /opt/ros/jazzy/setup.bash
```

Initialize `rosdep` once per machine, then refresh its rules:

```bash
sudo rosdep init
rosdep update
```

## Set up

From the root of this workspace (with ROS sourced):

```bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

## Launch RViz model
```bash
ros2 launch so101_description robot_state_publisher.launch.py
```

<img width="413" height="405" alt="image" src="https://github.com/user-attachments/assets/04ff6ef3-be7d-4280-9964-66660d6da5f6" />


## Command joint configuration
```bash
ros2 launch so101_bringup so101_fake_moveit.launch.py use_rviz:=true
```

In another terminal:
```bash
ros2 topic pub --once /arm_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory "{
  joint_names: ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll'],
  points: [{positions: [0.3, -0.8, 0.6, -0.3, 0.5], time_from_start: {sec: 3, nanosec: 0}}]
}"

# same via action
ros2 action send_goal /arm_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{
  trajectory: {
    joint_names: ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll'],
    points: [{positions: [0.3, -0.8, 0.6, -0.3, 0.5], time_from_start: {sec: 3, nanosec: 0}}]
  }
}"
```

To command chunks of actions defined in [Play actions](./scripts/play_vla_actions.py)
```bash
python3 ./scripts/play_vla_actions.py
```

Command gripper (-0.17 closed … 1.75 open):
```bash
ros2 action send_goal /gripper_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "{
  trajectory: {
    joint_names: ['gripper'],
    points: [{positions: [0.1], time_from_start: {sec: 1, nanosec: 0}}]
  }
}"
```

**End-effector path line in RViz** (cyan `LINE_STRIP` on `gripper_frame_link`):
In another terminal
```bash
python3 scripts/ee_trajectory_line_viz.py
```

To clear trajectory line, in another terminal
```bash
ros2 service call /so101/clear_ee_trajectory std_srvs/srv/Empty {}
```

**Generate circle reference trajectory (IK, 50 joints)** — YZ plane at `x=0.2`, center `[0.2, 0, 0.226]`, radius `0.05` in `base_link` (requires MoveIt running):

```bash
python3 scripts/circle_ik_trajectory.py --verify-fk \
  --output experimental_results/circle_ik_chunk_50.json
```

Prints an `ACTIONS` list (50×6: arm joints + gripper `0.0`) for `play_vla_actions.py`, using **position-only IK** (any EE orientation).

<img width="365" height="349" alt="Screenshot from 2026-11-25 21-14-54" src="https://github.com/user-attachments/assets/aece7691-2ddf-4233-953a-b6f437f047a5" />

**Generate square reference trajectory (IK, 50 joints)**
```bash
python3 scripts/square_ik_trajectory.py --verify-fk \
  --output experimental_results/square_ik_chunk_50.json
```