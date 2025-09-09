#!/usr/bin/env python3

import argparse
import json
import sys
import threading
import time
from typing import Optional, Tuple

import serial
from serial import Serial
from serial.tools import list_ports


STATUS_MAP = {
    0: "ready (idle)",
    1: "max height reached",
    2: "min height reached",
    3: "moving",
    4: "homing",
}


def find_pico_port(preferred: Optional[str] = None) -> Optional[str]:
    """
    Scan for Raspberry Pi Pico boards on serial.
    Returns a device path like /dev/ttyACM0 if found, else None.
    Detection strategy:
      1) If a preferred path is given and exists in the port list, return it
      2) Match by known VID/PID pairs frequently used by Pico
      3) Fallback: name/manufacturer contains 'Pico' or 'Raspberry'
    """
    try:
        ports = list(list_ports.comports())
    except Exception:
        return None

    if preferred:
        for p in ports:
            if p.device == preferred:
                return p.device

    pico_vid_pid = {
        # Raspberry Pi Foundation USB VID: 0x2E8A
        (0x2E8A, 0x000A),  # CDC ACM (often)
        (0x2E8A, 0x0005),  # USB Serial
    }

    for p in ports:
        if p.vid is not None and p.pid is not None:
            if (p.vid, p.pid) in pico_vid_pid:
                return p.device

    for p in ports:
        ident = " ".join(filter(None, [p.manufacturer, p.product, p.description])).lower()
        if "pico" in ident or "raspberry" in ident:
            return p.device

    # last resort: pick the first ACM/USB serial
    for p in ports:
        if p.device and ("ttyACM" in p.device or "ttyUSB" in p.device):
            return p.device

    return None


def parse_status_line(line: str) -> Optional[Tuple[int, float]]:
    s = line.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        status = obj.get("status", obj.get("Status"))
        height = obj.get("height", obj.get("Height"))
        if status is not None and height is not None:
            return int(status), float(height)
    except Exception:
        pass

    # Fallback: extract two numbers in order
    import re
    nums = re.findall(r"[-+]?\d*\.?\d+", s)
    if len(nums) >= 2:
        try:
            return int(float(nums[0])), float(nums[1])
        except Exception:
            return None
    return None


class PicoLiftAgent:
    def __init__(self, baud: int = 115200, preferred_port: Optional[str] = None, reconnect_delay: float = 1.0):
        self.baud = baud
        self.preferred_port = preferred_port
        self.reconnect_delay = reconnect_delay
        self.ser: Optional[Serial] = None
        self.stop_event = threading.Event()
        self.reader_thread: Optional[threading.Thread] = None

    def connect(self) -> Optional[str]:
        dev = find_pico_port(self.preferred_port)
        if not dev:
            return None
        try:
            self.ser = serial.Serial(dev, self.baud, timeout=0.2)
            return dev
        except Exception:
            self.ser = None
            return None

    def ensure_connected(self) -> Optional[str]:
        if self.ser and self.ser.is_open:
            return self.ser.port
        return self.connect()

    def start_reader(self) -> None:
        if self.reader_thread and self.reader_thread.is_alive():
            return
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()

    def _reader_loop(self) -> None:
        last_dev = None
        while not self.stop_event.is_set():
            if not self.ser or not self.ser.is_open:
                dev = self.ensure_connected()
                if dev and dev != last_dev:
                    print(f"[agent] connected to {dev}")
                    last_dev = dev
                elif not dev:
                    print("[agent] waiting for Pico...")
                    time.sleep(self.reconnect_delay)
                    continue

            assert self.ser is not None
            try:
                raw = self.ser.readline().decode(errors="ignore").strip()
                if not raw:
                    continue
                parsed = parse_status_line(raw)
                if parsed:
                    status, height_val = parsed  # expected in millimeters
                    print(f"[pico] status={status} ({STATUS_MAP.get(status,'?')}), height={height_val:.2f} mm")
                else:
                    print(f"[pico] raw: {raw}")
            except Exception as e:
                print(f"[agent] read error: {e}")
                try:
                    if self.ser:
                        self.ser.close()
                except Exception:
                    pass
                self.ser = None
                time.sleep(self.reconnect_delay)

    def send_command(self, cmd: str) -> bool:
        if cmd not in ("0", "1", "2"):
            print("[agent] invalid command; use 0=down, 1=up, 2=home")
            return False
        dev = self.ensure_connected()
        if not dev:
            print("[agent] no Pico connected")
            return False
        try:
            assert self.ser is not None
            self.ser.write((cmd + "\n").encode())
            print(f"[agent] sent {cmd}")
            return True
        except Exception as e:
            print(f"[agent] write error: {e}")
            try:
                if self.ser:
                    self.ser.close()
            except Exception:
                pass
            self.ser = None
            return False

    def stop(self) -> None:
        self.stop_event.set()
        if self.reader_thread:
            self.reader_thread.join(timeout=1.0)
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Pico Lift Serial Agent (auto-detect)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--port", type=str, default=None, help="Preferred serial device (optional)")
    parser.add_argument("--probe", action="store_true", help="Run non-interactive probe and exit")
    parser.add_argument("--probe-seconds", type=float, default=3.0, help="Probe duration in seconds")
    args = parser.parse_args()

    agent = PicoLiftAgent(baud=args.baud, preferred_port=args.port)
    if args.probe:
        agent.start_reader()
        t0 = time.time()
        try:
            while time.time() - t0 < args.probe_seconds:
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            agent.stop()
        return

    agent.start_reader()

    print("Commands: 0=down, 1=up, 2=home, q=quit")
    try:
        while True:
            cmd = input("> ").strip().lower()
            if cmd == "q":
                break
            elif cmd in ("0", "1", "2"):
                agent.send_command(cmd)
            else:
                print("enter 0, 1, 2 or q")
    except KeyboardInterrupt:
        pass
    finally:
        agent.stop()


if __name__ == "__main__":
    main()


