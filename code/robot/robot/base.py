import os
import time
import math
from typing import Tuple, cast, Any, Union
import numpy as np
from queue import Queue
import threading
from enum import IntEnum
from loop_rate_limiters import RateLimiter

# --- New motor API ---
from sparkcan_py import SparkFlex

# Optional enums if your binding exposes them (safe to ignore if not present)
try:
    from sparkcan_py import IdleMode, CtrlType, MotorType, SensorType
except Exception:
    IdleMode = CtrlType = MotorType = SensorType = None  # type: ignore

# Pico lift (serial)
try:
    import serial  # type: ignore
except Exception:
    serial = None  # type: ignore


drivetrain_can = "can0"

# policy
POLICY_CONTROL_FREQ = 10
POLICY_CONTROL_PERIOD_NS = int(1e9 / POLICY_CONTROL_FREQ)

# Vehicle
CONTROL_FREQ = 250  # Hz control loop
CONTROL_PERIOD = 1.0 / CONTROL_FREQ
NUM_SWERVES = 4
LENGTH = 0.106  # m
WIDTH = 0.152   # m
TIRE_RADIUS = 0.0381  # m

# Encoder offsets (as FRACTIONS of a full turn) for rotation motors (IDs 5..8), from the C++ joystick code
# ROTATION_OFFSETS = np.array([0.75, 0.5, 0.75, 0.5], dtype=float)

# Module order we use internally: [FL, FR, RR, RL]
MODULE_ORDER = ("FL", "FR", "RR", "RL")

# CAN IDs from your diagram (green = drive, black = rotation), ordered [FL, FR, RR, RL]
CAN_IDS_DRIVE = (1, 4, 3, 2)   # 1@FL, 4@FR, 3@RR, 2@RL
CAN_IDS_ROT   = (5, 8, 7, 6)   # 5@FL, 8@FR, 7@RR, 6@RL

# Absolute-encoder offsets (fractions of a turn) for rotation motors [FL, FR, RR, RL]
ROTATION_OFFSETS = np.array([0.75, 0.00, 0.25, 0.50], dtype=float)

# --- steer-angle wiring/geometry rules ---
# 1) swap steer angles across diagonals: [FL, FR, RR, RL] -> [RR, RL, FL, FR]
# ROT_DIAG_SWAP_PERM = np.array([2, 3, 0, 1], dtype=int)
ROT_DIAG_SWAP_PERM = np.array([1,0,3,2], dtype=int)
# 2) translation: adjacent wheels must be opposite; flip FR and RL by π
TRANS_OPPOSITE_MASK = np.array([False, False, False, False], dtype=bool)

def wrap_pi(a: np.ndarray) -> np.ndarray:
    return ((a + math.pi) % (2 * math.pi)) - math.pi



# Internal math constants
TWO_PI = 2.0 * math.pi

# --- Optional feedback usage ---
# If True, we will read steer angles back (via absolute encoder) to do cosine-scaling
# and “shortest-turn” optimization. If False, we assume commanded angles as current.
USE_FEEDBACK_FOR_STEER = False  # per your request, PID is good enough — keep monitoring optional

# Scale from m/s (wheel linear) to SparkFlex SetVelocity units.
# If your Spark velocity units are rotations/second, set: DRIVE_VEL_SCALE = wheel_rot_per_m / (2πR)
# Since your C++ joystick example used values in [-4, 4], start with a conservative scale of 1.0
DRIVE_VEL_SCALE = 3.0


class PicoLift:
    def __init__(self, device_path: str = "/dev/ttyACM0", baud: int = 115200, timeout: float = 0.2):
        self.device_path = device_path
        self.baud = baud
        self.timeout = timeout
        self._ser = None
        self._lock = threading.Lock()
        self._last_cmd = None
        self._last_send_ts = 0.0
        self._min_repeat_interval = 0.05  # seconds; throttle repeats
        self._drain_thread = None
        self._drain_stop = threading.Event()
        self._ensure_open()
        self._ensure_drain()

    def _ensure_open(self) -> None:
        if serial is None:
            print("[PicoLift] pyserial not installed; lift disabled")
            return
        if self._ser is not None and getattr(self._ser, "is_open", False):
            return
        try:
            print(f"[PicoLift] Opening serial {self.device_path} @ {self.baud}...")
            # Keep read timeout small; set write_timeout to avoid blocking
            self._ser = serial.Serial(
                self.device_path,
                self.baud,
                timeout=self.timeout,
                write_timeout=0.02,
                rtscts=False,
                dsrdtr=False,
                xonxoff=False,
            )
            # Clear any stale buffered bytes
            try:
                self._ser.reset_input_buffer()
                self._ser.reset_output_buffer()
            except Exception:
                pass
            print("[PicoLift] Serial open OK")
        except Exception as e:
            print(f"[PicoLift] Failed to open {self.device_path}: {e}")
            self._ser = None

    def _ensure_drain(self) -> None:
        if serial is None:
            return
        if self._drain_thread is not None and self._drain_thread.is_alive():
            return
        self._drain_stop.clear()
        self._drain_thread = threading.Thread(target=self._drain_loop, daemon=True)
        self._drain_thread.start()

    def _drain_loop(self) -> None:
        while not self._drain_stop.is_set():
            try:
                if self._ser is None or not getattr(self._ser, "is_open", False):
                    # try reconnect occasionally
                    self._ensure_open()
                    time.sleep(0.1)
                    continue
                # Read and discard to prevent device TX backpressure
                try:
                    _ = self._ser.readline()
                except Exception:
                    # On read error, close and retry
                    try:
                        if self._ser:
                            self._ser.close()
                    except Exception:
                        pass
                    self._ser = None
                    time.sleep(0.1)
            except Exception:
                time.sleep(0.1)

    def _send(self, cmd: str) -> None:
        if serial is None:
            return
        now = time.monotonic()
        with self._lock:
            self._ensure_open()
            if self._ser is None:
                print(f"[PicoLift] Not connected; drop cmd '{cmd}'")
                return
            # Throttle duplicate commands except 'stop' (always send stop immediately)
            if cmd != "stop" and cmd == self._last_cmd and (now - self._last_send_ts) < self._min_repeat_interval:
                return
            try:
                # Non-blocking-ish write; default newline terminator
                payload = (cmd + "\n").encode()
                # For stop, be extra explicit: CRLF and short flush to push immediately
                if cmd == "stop":
                    try:
                        # Attempt to terminate any partial reads on device
                        self._ser.write(b"\r\n")
                    except Exception:
                        pass
                    payload = (cmd + "\r\n").encode()
                self._ser.write(payload)
                if cmd == "stop":
                    try:
                        self._ser.flush()  # short flush; write_timeout bounds this
                    except Exception:
                        pass
                self._last_cmd = cmd
                self._last_send_ts = now
                print(f"[PicoLift] sent '{cmd}'")
            except Exception as e:
                print(f"[PicoLift] write error: {e}")
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None

    def up(self) -> None:
        self._send("up")

    def down(self) -> None:
        self._send("down")

    def stop(self) -> None:
        # Reset last_cmd so future up/down after stop are not throttled
        self._last_cmd = None
        self._send("stop")



def diff_angle(a: np.ndarray, b: Union[np.ndarray, float]) -> np.ndarray:
    return ((a - b) + math.pi) % (2 * math.pi) - math.pi



def frac_to_rad(f: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert a 0..1 fractional turn to radians in (-π, π]."""
    return ((np.array(f) + 0.5) % 1.0 - 0.5) * TWO_PI



def rad_to_frac(rad: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert radians (any) to 0..1 fractional turn (wrap)."""
    return (np.array(rad) / TWO_PI) % 1.0


class CommandType(IntEnum):
    BASE_VELOCITY = 1
    BASE_POSITION = 2  # not implemented
    LIFT_POSITION = 3  # unchanged (if you still use your Lift class)


# ----------------------------
# New motor wrappers (SparkFlex)
# ----------------------------

class RotationMotor:  # steer
    """Rotation motor driven by SparkFlex position setpoint (fraction 0..1)."""
    def __init__(self, can_if: str, can_id: int, offset_frac: float = 0.0):
        self.dev = SparkFlex(can_if, can_id)
        self.offset = float(offset_frac)
        self.last_cmd_frac = 0.0  # remember last commanded angle fraction (for no-feedback mode)

        # Optional config if exposed
        try:
            if IdleMode and hasattr(self.dev, "SetIdleMode"):
                self.dev.SetIdleMode(IdleMode.kCoast)
        except Exception:
            pass

    def heartbeat(self) -> None:
        self.dev.Heartbeat()

    def set_position_fraction(self, frac_0_1: float) -> None:
        """Command rotation as fraction of turn (0..1), adds offset and wraps."""
        f = (frac_0_1 + self.offset) % 1.0
        self.last_cmd_frac = f
        self.dev.SetPosition(float(f))

    def get_position_rad(self) -> float:
        """Read current absolute encoder angle as radians in (-π, π], if available.
        Falls back to last commanded angle (no feedback mode)."""
        if not USE_FEEDBACK_FOR_STEER:
            return float(frac_to_rad(self.last_cmd_frac))
        # If the device exposes absolute position (degrees), convert → fraction → radians
        try:
            deg = float(self.dev.GetAbsoluteEncoderPosition())
            frac = (deg / 360.0) % 1.0
            # remove offset so we return the module’s logical angle (not the raw encoder)
            frac_no_off = (frac - self.offset) % 1.0
            return float(frac_to_rad(frac_no_off))
        except Exception:
            # fallback
            return float(frac_to_rad(self.last_cmd_frac))


class DriveMotor:  # drive (PID on device)
    """Drive motor driven by SparkFlex velocity setpoint (PID on controller)."""
    def __init__(self, can_if: str, can_id: int):
        self.dev = SparkFlex(can_if, can_id)

        # Optional config if exposed
        try:
            if IdleMode and hasattr(self.dev, "SetIdleMode"):
                self.dev.SetIdleMode(IdleMode.kCoast)
            if CtrlType and hasattr(self.dev, "SetCtrlType"):
                self.dev.SetCtrlType(CtrlType.kVelocity)
        except Exception:
            pass

    def heartbeat(self) -> None:
        self.dev.Heartbeat()

    def set_velocity_mps(self, v_mps: float) -> None:
        """Command wheel linear speed in m/s → mapped to Spark velocity units."""
        self.dev.SetVelocity(float(v_mps * DRIVE_VEL_SCALE))

    def get_velocity_raw(self) -> float:
        """Optional: return device velocity units (for logging only)."""
        try:
            return float(self.dev.GetVelocity())
        except Exception:
            return float("nan")


# ----------------------------
# Base class (swerve control)
# ----------------------------

class Base:
    def __init__(self,
                 max_vel=np.array((1.0, 1.0, 1.57)),
                 max_accel=np.array((1.0, 1.0, 1.57))):
        self.max_vel = max_vel
        self.max_accel = max_accel

        # Kinematic coupling (same as your original)
        self.C = np.array([
            [1, 0, WIDTH],
            [1, 0, -WIDTH],
            [1, 0, -WIDTH],
            [1, 0, WIDTH],
            [0, 1, LENGTH],
            [0, 1, LENGTH],
            [0, 1, -LENGTH],
            [0, 1, -LENGTH],
        ])

        # New motor mapping:
        # Drive (PID) motors: CAN IDs 1..4
        # Rotation motors: CAN IDs 5..8, with offsets from the C++ joystick code
        # self.rotation_motors = [
        #     RotationMotor(drivetrain_can, 5, ROTATION_OFFSETS[0]),
        #     RotationMotor(drivetrain_can, 6, ROTATION_OFFSETS[1]),
        #     RotationMotor(drivetrain_can, 7, ROTATION_OFFSETS[2]),
        #     RotationMotor(drivetrain_can, 8, ROTATION_OFFSETS[3]),
        # ]
        # self.drive_motors = [
        #     DriveMotor(drivetrain_can, 1),
        #     DriveMotor(drivetrain_can, 2),
        #     DriveMotor(drivetrain_can, 3),
        #     DriveMotor(drivetrain_can, 4),
        # ]

        # Rotation motors (SparkFlex position), ordered [FL, FR, RR, RL]
        self.rotation_motors = [
            RotationMotor(drivetrain_can, CAN_IDS_ROT[i], ROTATION_OFFSETS[i]) for i in range(NUM_SWERVES)
        ]

        # Drive motors (SparkFlex velocity/PID on device), ordered [FL, FR, RR, RL]
        self.drive_motors = [
            DriveMotor(drivetrain_can, CAN_IDS_DRIVE[i]) for i in range(NUM_SWERVES)
]

        # Pico lift controller (serial) — optional if pyserial is present
        self._pico_lift = PicoLift()


        # State
        self.steer_pos = np.zeros(NUM_SWERVES)  # radians
        self.drive_vel = np.zeros(NUM_SWERVES)  # raw units or m/s (we don't strictly need it)
        self.x = np.zeros(3)   # x, y, θ
        self.dx = np.zeros(3)  # vx, vy, ω

        self._command_queue: Queue[dict[str, Any]] = Queue(3)
        self.base_target = np.zeros(3)  # [vx, vy, ω] in vehicle frame (m/s, m/s, rad/s)

        self.control_loop_thread: Union[threading.Thread, None] = threading.Thread(
            target=self.control_loop, daemon=True
        )
        self.control_loop_running = False

        # Timing
        self._last_loop_time = time.monotonic()

    # --- Lift controls (Pico serial) ---
    def lift_up(self) -> None:
        if self._pico_lift:
            self._pico_lift.up()

    def lift_down(self) -> None:
        if self._pico_lift:
            self._pico_lift.down()

    def lift_stop(self) -> None:
        if self._pico_lift:
            self._pico_lift.stop()

    # --- public API kept the same where sensible ---

    def start_control(self):
        if self.control_loop_thread is None:
            print("To initiate a new control loop, create a new Base() instance first")
            return
        self.control_loop_running = True
        self.control_loop_thread.start()

    def stop_control(self):
        if self.control_loop_thread is None:
            print("Control loop not running")
            return
        self.control_loop_running = False
        self.control_loop_thread.join()
        self.control_loop_thread = None

    def set_target_base_velocity(self, target: np.ndarray):
        """target: np.array([vx, vy, omega]) in vehicle frame (m/s, m/s, rad/s)"""
        self._enqueue_command(CommandType.BASE_VELOCITY, target)

    # ---------------- control loop ----------------

    def control_loop(self):
        rate_limiter = RateLimiter(CONTROL_FREQ, name="base-controller")
        disable_motors = True
        last_command_time_ns = time.perf_counter_ns()

        while self.control_loop_running:
            # Pull latest command
            if not self._command_queue.empty():
                cmd = self._command_queue.get()
                print(cmd)
                last_command_time_ns = time.perf_counter_ns()
                if cmd["type"] == CommandType.BASE_VELOCITY:
                    self.base_target = np.array(cmd["target"], dtype=float)
                    disable_motors = False

            # Safety timeout like before
            if (time.perf_counter_ns() - last_command_time_ns) > 2.5 * POLICY_CONTROL_PERIOD_NS:
                disable_motors = True

            # Heartbeat all devices
            for m in self.drive_motors:
                m.heartbeat()
            for m in self.rotation_motors:
                m.heartbeat()

            # Update estimation (steer_pos) if feedback enabled
            self._update_state()

            if disable_motors:
                # Stop wheels (you could also set CtrlType to duty=0 if you prefer)
                for d in self.drive_motors:
                    d.set_velocity_mps(0.0)
                # Hold last angles; no need to send continuously unless you want to
            else:
                # wheel_speeds, wheel_angles = self._vehicle_velocity_to_angle_and_speed(self.base_target,
                #                                                                        cos_error_scaling=USE_FEEDBACK_FOR_STEER)

                # wheel_angles_cmd = self._map_steer_angles(wheel_angles)
                # target_fracs = rad_to_frac(wheel_angles_cmd)

                # # Command rotation motors: convert radians → fraction, apply offsets in class
                # target_fracs = rad_to_frac(wheel_angles)
                # for i, rm in enumerate(self.rotation_motors):
                #     rm.set_position_fraction(float(target_fracs[i]))

                # # Command drive motors: m/s → Spark units
                # for i, dm in enumerate(self.drive_motors):
                #     dm.set_velocity_mps(float(wheel_speeds[i]))
                wheel_speeds, wheel_angles = self._vehicle_velocity_to_angle_and_speed(
                    self.base_target, cos_error_scaling=USE_FEEDBACK_FOR_STEER
                )

                # angles → 0..1 fractions; RotationMotor adds its own per-wheel offset
                target_fracs = rad_to_frac(wheel_angles)
                for i, rm in enumerate(self.rotation_motors):
                    rm.set_position_fraction(float(target_fracs[i]))

                # drive setpoints (PID on controller)
                for i, dm in enumerate(self.drive_motors):
                    dm.set_velocity_mps(float(wheel_speeds[i]))


            rate_limiter.sleep()

    # -------------- helpers --------------

    def _update_state(self) -> None:
        """Refresh internal state. If feedback is disabled, we just assume
        steer_pos equals the last commanded angles (RotationMotor stores that)."""
        now = time.monotonic()
        dt = now - self._last_loop_time
        self._last_loop_time = now

        # Steering angles
        for i, rm in enumerate(self.rotation_motors):
            self.steer_pos[i] = rm.get_position_rad()

        # Drive velocities (optional; mostly unused if PID is on-device)
        for i, dm in enumerate(self.drive_motors):
            self.drive_vel[i] = dm.get_velocity_raw()

        # Dead-reckoning (optional; uses current steer_pos and drive_vel if meaningful)
        # Here we leave dx/x untouched unless you want to compute a pose estimate.

    def _angle_and_speed_to_vehicle_velocity(self,
                                             wheel_speeds: np.ndarray,
                                             wheel_angles: np.ndarray) -> np.ndarray:
        vx, vy = wheel_speeds * np.cos(wheel_angles), wheel_speeds * np.sin(wheel_angles)
        return np.linalg.lstsq(self.C, np.concatenate((vx, vy)), rcond=None)[0]

    # def _vehicle_velocity_to_angle_and_speed(self,
    #                                          u_3dof: np.ndarray,
    #                                          cos_error_scaling: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    #     # Same kinematics as before
    #     wheel_vel_dir = self.C @ u_3dof
    #     vx, vy = wheel_vel_dir[:4], wheel_vel_dir[4:]
    #     wheel_speeds = np.sqrt(vx**2 + vy**2)
    #     wheel_speed = wheel_speeds
    #     wheel_speeds[0] = wheel_speed[1]
    #     wheel_speeds[1] = -1.0*wheel_speed[0]
    #     wheel_speeds[2] = wheel_speed[3]
    #     wheel_speeds[3] = -1.0*wheel_speed[2]
    #     wheel_angles = np.arctan2(vy, vx)
    #     wheel_angle = wheel_angles
    #     wheel_angles[0] = wheel_angle[1]
    #     wheel_angles[1] = wheel_angle[0]
    #     wheel_angles[2] = wheel_angle[3]
    #     wheel_angles[3] = wheel_angle[2]

    #     # Flip wheels to minimize rotation if we know current angles
    #     if cos_error_scaling and USE_FEEDBACK_FOR_STEER:
    #         error = diff_angle(wheel_angles, self.steer_pos)
    #         big_err = np.abs(error) > (math.pi / 2)
    #         wheel_angles = np.where(big_err, diff_angle(wheel_angles, math.pi), wheel_angles)
    #         wheel_speeds = np.where(big_err, -wheel_speeds, wheel_speeds)
    #         wheel_speeds *= np.cos(diff_angle(wheel_angles, self.steer_pos))

    #     return wheel_speeds, wheel_angles

    def _vehicle_velocity_to_angle_and_speed(
    self, u_3dof: np.ndarray, cos_error_scaling: bool = True
        ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Combine translation and rotation like the old code (linear sum), but apply
        your wiring/geometry rules to each component *before* summing:

          - Translation (vx, vy): flip adjacent wheels (FR, RL) by π → multiply by -1
          - Rotation (ω): swap the diagonal wheels (FL<->RR, FR<->RL)

        Returns per-wheel (speed, angle) in the order [FL, FR, RR, RL].
        """
        vx, vy, omega = float(u_3dof[0]), float(u_3dof[1]), float(u_3dof[2])

        # --- translation component (same vector on all wheels) ---
        vx_t = np.array([vx, vx, vx, vx], dtype=float)
        vy_t = np.array([vy, vy, vy, vy], dtype=float)
        # flip adjacent wheels by π => multiply those vectors by -1
        sign = np.where(TRANS_OPPOSITE_MASK, -1.0, 1.0)
        vx_t *= sign
        vy_t *= sign

        # --- rotation component (classic swerve kinematics) ---
        # before mapping:
        vx_r = np.array([ +WIDTH*omega, -WIDTH*omega, -WIDTH*omega, +WIDTH*omega ], dtype=float)
        vy_r = np.array([ +LENGTH*omega, +LENGTH*omega, -LENGTH*omega, -LENGTH*omega ], dtype=float)
        # swap diagonals per your hardware
        vx_r = vx_r[ROT_DIAG_SWAP_PERM]
        vy_r = vy_r[ROT_DIAG_SWAP_PERM]

        # --- combine exactly like old code: per-wheel vector sum ---
        vx_w = vx_t + vx_r
        vy_w = vy_t + vy_r

        wheel_speeds = np.hypot(vx_w, vy_w)
        wheel_angles = np.arctan2(vy_w, vx_w)

        # optional: same shortest-turn + cosine-scaling as before (only if you enable feedback)
        if cos_error_scaling and USE_FEEDBACK_FOR_STEER:
            error = diff_angle(wheel_angles, self.steer_pos)
            big = np.abs(error) > (math.pi / 2)
            wheel_angles = np.where(big, diff_angle(wheel_angles, math.pi), wheel_angles)
            wheel_speeds = np.where(big, -wheel_speeds, wheel_speeds)
            wheel_speeds *= np.cos(diff_angle(wheel_angles, self.steer_pos))

        return wheel_speeds, wheel_angles


    def _map_steer_angles(self, wheel_angles: np.ndarray) -> np.ndarray:
        """
        Apply mechanical/wiring mapping to steer angles (radians), in order:
          (a) flip adjacent wheels (FR, RL) by π so translation is opposite for neighbors
          (b) swap across diagonals so rotation commands line up with hardware
        """
        ang = wheel_angles.copy()
        ang[TRANS_OPPOSITE_MASK] = ang[TRANS_OPPOSITE_MASK] + math.pi  # (a) opposite for adjacent
        ang = ang[ROT_DIAG_SWAP_PERM]                                    # (b) diagonal swap
        return wrap_pi(ang)


    # def _vehicle_velocity_to_angle_and_speed(self,
    #                                      u_3dof: np.ndarray,
    #                                      cos_error_scaling: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    #     """
    #     Map chassis command [vx, vy, omega] -> per-wheel speeds and steer angles (radians).
    #     Translation angles are used as-is. For rotation-dominant commands, steer angles are
    #     swapped across diagonals (0<->2 and 1<->3) to match the hardware behavior.
    #     """
    #     # Decompose desired chassis velocity into per-wheel planar vectors
    #     wheel_vel_dir = self.C @ u_3dof
    #     vx, vy = wheel_vel_dir[:4], wheel_vel_dir[4:]

    #     wheel_speeds = np.sqrt(vx**2 + vy**2)
    #     wheel_angles = np.arctan2(vy, vx)

    #     # Optional: shortest-turn + cosine scaling when feedback is enabled
    #     if cos_error_scaling and USE_FEEDBACK_FOR_STEER:
    #         error = diff_angle(wheel_angles, self.steer_pos)
    #         flip = np.abs(error) > (math.pi / 2)
    #         wheel_angles = np.where(flip, diff_angle(wheel_angles, math.pi), wheel_angles)
    #         wheel_speeds = np.where(flip, -wheel_speeds, wheel_speeds)
    #         wheel_speeds *= np.cos(diff_angle(wheel_angles, self.steer_pos))

    #     # --- NEW: diagonal swap for rotation-dominant commands ---
    #     if SWAP_DIAGONAL_ON_ROTATION:
    #         rot_mag = abs(float(u_3dof[2]))
    #         trans_mag = float(np.linalg.norm(u_3dof[:2]))
    #         # trigger when rotation clearly dominates (or pure rotation)
    #         if rot_mag > ROTATION_SWAP_RATIO * trans_mag + 1e-6:
    #             # swap angles across diagonals: (0 <-> 2) and (1 <-> 3)
    #             a = wheel_angles.copy()
    #             wheel_angles[0], wheel_angles[2] = a[2], a[0]
    #             wheel_angles[1], wheel_angles[3] = a[3], a[1]
    #             # (keep speeds as-is; only the steer orientation needs remapping)

    #     return wheel_speeds, wheel_angles

    def _enqueue_command(self, command_type: CommandType, target: np.ndarray):
        if self._command_queue.full():
            print("warning: command queue is full")
        self._command_queue.put({"type": command_type, "target": target}, block=False)


# ---------------- Example usage ----------------
if __name__ == "__main__":
    base = Base()

    # Example: command a gentle rotation-in-place for 5 seconds
    base.start_control()
    rate = RateLimiter(50)
    t0 = time.time()
    try:
        while time.time() - t0 < 5.0:
            # vx, vy, omega (m/s, m/s, rad/s)
            base.set_target_base_velocity(np.array([0.0, 0.0, 0.5]))
            rate.sleep()
    except KeyboardInterrupt:
        pass
    finally:
        base.stop_control()
