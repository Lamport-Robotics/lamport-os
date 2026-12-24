"""A robot whose servos sit behind a ROS 2 controller, and a depth camera or two on stands.

    pip install -e ".[ros,iphone]"            # or realsense, or oak, for the camera you have
    lamportos learn examples.behind_ros:connect -o robot.npz

On the robot, the controller that owns the servos has to be running, and
rosbridge next to it: ros2 launch rosbridge_server rosbridge_websocket_launch.xml
Nothing of ROS is needed on this computer.

lamportos find prints the address and the servos that answer there.

Start with one limb, on a robot that cannot fall: an arm, with the body
resting on something. On a real robot this has got as far as moving an
arm's servos. No camera has looked at one yet. The first time, keep a hand
on the power switch.

If the robot carries the depth camera itself, see camera_on_the_arm.py.
"""
from lamportos import bridged, plugged

ROBOT = "ws://192.168.1.50:9090"  # where rosbridge listens on the robot
SERVOS = [19, 20, 21, 22]  # the servos to learn, by the numbers the controller knows them by
SAFE = {}  # for any of them whose safe range is known: {19: (200, 800)}


def connect():
    motors = bridged.Servos(ROBOT, ids=SERVOS, limits=SAFE)
    return plugged.connect("cameras.npz", say=print, motors=motors)
