# cone_e.py
import functools
import time
import numpy as np
import atexit
from pathlib import Path

# Import Base from either package layout (robot/base.py) or flat (base.py)
try:
    from robot.base import Base  # preferred
except ImportError:  # fallback if your new Base lives as base.py next to this file
    from base import Base

from robot.arm.arm import ArmNode
from robot.rpc import RPCServer


def require_initialization(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        if not self._initialized:
            print(f"Warning: {func.__name__} called before ConeE was initialized")
            return None
        return func(self, *args, **kwargs)

    return wrapper


class ConeE:
    def __init__(
        self,
        base_max_vel=np.array((1.0, 1.0, 1.57)),
        base_max_accel=np.array((1.0, 1.0, 1.57)),
        no_arms: bool = False,  # default to True since Base is independent now
    ):
        self._initialized = False

        # New Base uses SparkFlex drive (IDs 1–4) + rotation (IDs 5–8)
        self.base = Base(max_vel=base_max_vel, max_accel=base_max_accel)
        self.no_arms = no_arms
        if not self.no_arms:
            _HERE = Path(__file__).parent
            self.left_arm = ArmNode(
                can_port="can_left",
                mjcf_path=(_HERE / "cone-e-description/robot-welded-base-and-lift.mjcf").as_posix(),
            )
            self.right_arm = ArmNode(
                can_port="can_right",
                mjcf_path=(_HERE / "cone-e-description/robot-welded-base-and-lift.mjcf").as_posix(),
                is_left_arm=False,
            )

    def init(self):
        if self._initialized:
            print("Warning: ConeE already initialized")
            return

        # Start the SparkFlex control loop
        self.base.start_control()
        time.sleep(0.5)

        # No homing needed for Pico lift; ignore if present
        time.sleep(0.5)

        # Arms remain optional
        if not self.no_arms:
            self.left_arm.init()
            self.right_arm.init()

        self._initialized = True

    # Base and lift (lift uses Pico serial up/down/stop)
    @require_initialization
    def set_base_velocity(self, velocity: np.ndarray):
        self.base.set_target_base_velocity(velocity)

    @require_initialization
    def set_base_position(self, position: np.ndarray):
        # If you implement position control later, pass it through
        if hasattr(self.base, "set_target_base_position"):
            self.base.set_target_base_position(position)
        else:
            print("set_base_position: not implemented on Base; ignoring")

    # Lift controls
    @require_initialization
    def lift_up(self) -> None:
        if hasattr(self.base, "lift_up"):
            self.base.lift_up()

    @require_initialization
    def lift_down(self) -> None:
        if hasattr(self.base, "lift_down"):
            self.base.lift_down()

    @require_initialization
    def lift_stop(self) -> None:
        if hasattr(self.base, "lift_stop"):
            self.base.lift_stop()

    # Left arm
    @require_initialization
    def set_left_joint_target(self, ee_target, gripper_target: float | None = None, preview_time: float = 0.1):
        if self.no_arms:
            print("left arm disabled")
            return
        self.left_arm.set_joint_target(ee_target, gripper_target, preview_time)

    @require_initialization
    def set_left_ee_target(self, ee_target, gripper_target: float | None = None, preview_time: float = 0.1):
        if self.no_arms:
            print("left arm disabled")
            return
        self.left_arm.set_ee_target(ee_target, gripper_target, preview_time)

    @require_initialization
    def set_left_gain(self, kp: np.ndarray, kd: np.ndarray):
        if self.no_arms:
            print("left arm disabled")
            return
        self.left_arm.set_gain(kp, kd)

    @require_initialization
    def home_left_arm(self, gripper_target: float = 1.0):
        if self.no_arms:
            print("left arm disabled")
            return
        # Delegate to ArmNode if it provides homing; ignore if not available
        if hasattr(self.left_arm, "home"):
            self.left_arm.home(gripper_target)
        else:
            print("left arm: home() not available")

    @require_initialization
    def get_left_ee_pose(self):
        if self.no_arms:
            print("left arm disabled")
            return None
        if hasattr(self.left_arm, "get_ee_pose"):
            return self.left_arm.get_ee_pose()
        print("left arm: get_ee_pose() not available")
        return None

    # Right arm
    @require_initialization
    def set_right_joint_target(self, ee_target, gripper_target: float | None = None, preview_time: float = 0.1):
        if self.no_arms:
            print("right arm disabled")
            return
        self.right_arm.set_joint_target(ee_target, gripper_target, preview_time)

    @require_initialization
    def set_right_ee_target(self, ee_target, gripper_target: float | None = None, preview_time: float = 0.1):
        if self.no_arms:
            print("right arm disabled")
            return
        self.right_arm.set_ee_target(ee_target, gripper_target, preview_time)

    @require_initialization
    def set_right_gain(self, kp: np.ndarray, kd: np.ndarray):
        if self.no_arms:
            print("right arm disabled")
            return
        self.right_arm.set_gain(kp, kd)

    @require_initialization
    def home_right_arm(self):
        if self.no_arms:
            print("right arm disabled")
            return
        if hasattr(self.right_arm, "home"):
            self.right_arm.home()
        else:
            print("right arm: home() not available")

    @require_initialization
    def get_right_ee_pose(self):
        if self.no_arms:
            print("right arm disabled")
            return None
        if hasattr(self.right_arm, "get_ee_pose"):
            return self.right_arm.get_ee_pose()
        print("right arm: get_ee_pose() not available")
        return None


def main():
    server = RPCServer(ConeE(), host="0.0.0.0", port=8081)
    atexit.register(server.stop)
    server.start()


if __name__ == "__main__":
    main()
