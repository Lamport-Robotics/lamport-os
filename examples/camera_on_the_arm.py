"""A robot that carries its depth camera, with its servos and the camera behind ROS 2.

    pip install -e ".[ros]"
    lamportos learn examples.camera_on_the_arm:connect -o robot.npz

No camera has to stand anywhere. The robot moves the joints under its camera
and works itself out from how the room goes by, so it needs a room: put it
where there are things to see a metre or two off, not in front of a bare
wall, and keep still yourself while it learns.

On the robot, the controller that owns the servos, the camera's own node and
rosbridge have to be running. `ros2 topic list` there gives the name of the
depth picture. This has run on simulated arms and on no real one yet. The
first time, keep a hand on the power switch.
"""
from lamportos import bridged
from lamportos.aboard import Aboard

ROBOT = "ws://192.168.1.50:9090"  # where rosbridge listens on the robot
SERVOS = [19, 20, 21, 22]  # the servos between the body and the camera, by the numbers the controller knows them by
SAFE = {}  # for any of them whose safe range is known: {19: (200, 800)}
DEPTH = "/depth_cam/depth/image_raw"


def connect():
    motors = bridged.Servos(ROBOT, ids=SERVOS, limits=SAFE)
    return Aboard(motors, bridged.Eye(ROBOT, DEPTH).look)
