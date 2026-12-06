
import copy
import rclpy

from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose
from tf2_ros import Buffer, TransformListener, TransformException
from moveit_msgs.srv import GetCartesianPath
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import DisplayTrajectory, MoveItErrorCodes

BASE = "base_link"
TIP = "gripper_frame_link"
DISTANCE = 0.02  # meters: 2 cm


def main():
    rclpy.init()
    node = Node("so101_line_demo")

    latest_state = [None]

    def joint_callback(msg):
        latest_state[0] = msg

    sub = node.create_subscription(
        JointState, "/joint_states", joint_callback, 10
    )

    tf_buffer = Buffer()
    tf_listener = TransformListener(tf_buffer, node)

    # 1. Read the current robot state and end-effector pose
    print("Waiting for robot state and TF...")
    transform = None

    for _ in range(150):
        rclpy.spin_once(node, timeout_sec=0.1)
        try:
            transform = tf_buffer.lookup_transform(
                BASE, TIP, rclpy.time.Time()
            )
        except TransformException:
            continue
        if latest_state[0] is not None:
            break

    if transform is None or latest_state[0] is None:
        raise RuntimeError("Joint states or TF unavailable")

    start = Pose()
    start.position.x = transform.transform.translation.x
    start.position.y = transform.transform.translation.y
    start.position.z = transform.transform.translation.z
    start.orientation = transform.transform.rotation

    # 2. Define the straight-line destination
    target = copy.deepcopy(start)
    target.position.x += DISTANCE

    # 3. Request Cartesian IK/path interpolation
    client = node.create_client(
        GetCartesianPath, "/compute_cartesian_path"
    )
    if not client.wait_for_service(timeout_sec=10.0):
        raise RuntimeError("MoveIt Cartesian service unavailable")

    req = GetCartesianPath.Request()
    req.header.frame_id = BASE
    req.group_name = "arm"
    req.link_name = TIP

    req.start_state.joint_state = latest_state[0]
    req.start_state.is_diff = True

    req.waypoints = [target]
    req.max_step = 0.002  # 2 mm interpolation steps
    req.revolute_jump_threshold = 0.25
    req.avoid_collisions = True
    req.max_velocity_scaling_factor = 0.1
    req.max_acceleration_scaling_factor = 0.1

    future = client.call_async(req)
    rclpy.spin_until_future_complete(node, future)
    result = future.result()

    if result is None:
        raise RuntimeError("Cartesian planning request failed")

    print(f"Path achieved: {result.fraction * 100:.1f}%")

    if (result.error_code.val != MoveItErrorCodes.SUCCESS
            or result.fraction < 0.999):
        print("Full line unavailable; not executing.")
        return

    # 4. Send planned trajectory to RViz
    qos = QoSProfile(depth=1)
    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

    publisher = node.create_publisher(
        DisplayTrajectory, "/display_planned_path", qos
    )

    display = DisplayTrajectory()
    display.model_id = "so101"
    display.trajectory_start = result.start_state
    display.trajectory = [result.solution]
    publisher.publish(display)

    print("Cartesian trajectory published to RViz.")

    # 5. Execute only after confirmation
    input("Press Enter to execute, or Ctrl+C to cancel...")

    action = ActionClient(
        node, ExecuteTrajectory, "/execute_trajectory"
    )
    if not action.wait_for_server(timeout_sec=10.0):
        raise RuntimeError("MoveIt execution action unavailable")

    goal = ExecuteTrajectory.Goal()
    goal.trajectory = result.solution

    future = action.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, future)
    handle = future.result()

    if handle is None or not handle.accepted:
        print("Execution goal rejected")
        return

    future = handle.get_result_async()
    rclpy.spin_until_future_complete(node, future)

    code = future.result().result.error_code.val
    print("Execution succeeded" if code == MoveItErrorCodes.SUCCESS
          else f"Execution failed: {code}")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
