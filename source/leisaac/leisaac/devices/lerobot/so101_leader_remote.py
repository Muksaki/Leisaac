"""SO101 leader whose joint state arrives over TCP instead of a local serial port.

The leader arm stays on another machine (reading a local serial port) and sends
one JSON object per line. This process applies those normalized joint values to
the simulated follower.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import weakref
from collections.abc import Callable

from leisaac.assets.robots.lerobot import SO101_FOLLOWER_MOTOR_LIMITS

from ..device_base import Device

try:
    from pynput.keyboard import Listener
except ImportError:
    Listener = None

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class SO101LeaderRemote(Device):
    """Same action interface as SO101Leader, fed by a remote joint bridge."""

    def __init__(self, env, listen_host: str = "0.0.0.0", listen_port: int = 8765):
        super().__init__(env)
        self._listen_host = listen_host
        self._listen_port = int(listen_port)
        self._motor_limits = SO101_FOLLOWER_MOTOR_LIMITS
        self._joints = {name: 0.0 for name in JOINTS}
        self._lock = threading.Lock()
        self._started = False
        self._reset_state = False
        self._additional_callbacks = {}
        self._last_control = ""
        self._last_control_t = 0.0
        self._logged_packet = False
        self._thread = threading.Thread(target=self._serve, name="so101-leader-remote", daemon=True)
        self._thread.start()
        self._start_control_keys()
        print(
            f"[SO101Leader] remote bridge listening on {self._listen_host}:{self._listen_port}. "
            "Move the leader only after it prints 'connected'.",
            flush=True,
        )

    def __str__(self) -> str:
        return (
            "SO101-Leader remote bridge.\n"
            f"\tWaiting for joint packets on {self._listen_host}:{self._listen_port}\n"
            "\tB start, R fail+reset, N success+reset, Ctrl+C quit\n"
        )

    def _serve(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._listen_host, self._listen_port))
        srv.listen(1)
        srv.settimeout(1.0)
        while True:
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            print(f"[SO101Leader] leader bridge connected from {addr[0]}:{addr[1]}", flush=True)
            conn.settimeout(1.0)
            buf = b""
            try:
                while True:
                    try:
                        data = conn.recv(4096)
                    except socket.timeout:
                        continue
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        self._apply_line(line)
            finally:
                conn.close()
                print("[SO101Leader] leader bridge disconnected; waiting for a new connection.", flush=True)

    def _apply_line(self, line: bytes) -> None:
        text = line.decode("utf-8", errors="replace").strip()
        if not text:
            return
        msg = json.loads(text)
        payload = msg.get("joints", msg)
        updated = {}
        for name in JOINTS:
            if name in payload:
                updated[name] = float(payload[name])
            elif f"{name}.pos" in payload:
                updated[name] = float(payload[f"{name}.pos"])
        if not updated:
            return
        with self._lock:
            self._joints.update(updated)
        if not self._logged_packet:
            self._logged_packet = True
            print(f"[SO101Leader] first joint packet: {updated}", flush=True)

    def _handle_control_key(self, char: str) -> None:
        char = char.lower()
        if char not in ("b", "r", "n"):
            return
        now = time.monotonic()
        if char == self._last_control and now - self._last_control_t < 0.25:
            return
        self._last_control = char
        self._last_control_t = now
        if char == "b":
            self._started = True
            self._reset_state = False
        elif char == "r":
            self._started = False
            self._reset_state = True
            self._additional_callbacks["R"]()
        elif char == "n":
            callback = self._additional_callbacks.get("N")
            if callback is None:
                return
            self._started = False
            self._reset_state = True
            callback()

    def _start_control_keys(self) -> None:
        self.listener = None
        if Listener is not None:
            try:
                self.listener = Listener(on_press=lambda key: None, on_release=self._on_pynput_release)
                self.listener.start()
            except Exception as exc:
                print(f"[SO101Leader] pynput listener unavailable ({exc}); B/R/N come from the sim window.", flush=True)
        try:
            import carb
            import omni

            keyboard = omni.appwindow.get_default_app_window().get_keyboard()
            self._carb_input = carb.input.acquire_input_interface()
            self._carb_keyboard_sub = self._carb_input.subscribe_to_keyboard_events(
                keyboard,
                lambda event, *args, obj=weakref.proxy(self): obj._on_carb_key(event, *args),
            )
        except Exception as exc:
            self._carb_keyboard_sub = None
            print(f"[SO101Leader] sim-window keys unavailable ({exc}).", flush=True)

    def _on_pynput_release(self, key) -> None:
        try:
            self._handle_control_key(key.char)
        except AttributeError:
            pass

    def _on_carb_key(self, event, *args, **kwargs):
        import carb

        if event.type == carb.input.KeyboardEventType.KEY_RELEASE and event.input.name in ("B", "R", "N"):
            self._handle_control_key(event.input.name)
        return True

    def get_device_state(self):
        with self._lock:
            return dict(self._joints)

    def input2action(self):
        reset = self._reset_state
        if reset:
            self._reset_state = False
            return {"reset": True, "started": self._started, "so101_leader": True}
        state = {
            "reset": False,
            "started": self._started,
            "so101_leader": True,
            "joint_state": self.get_device_state(),
            "motor_limits": self._motor_limits,
        }
        return state

    def reset(self):
        pass

    def add_callback(self, key: str, func: Callable):
        self._additional_callbacks[key] = func
