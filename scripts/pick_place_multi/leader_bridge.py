#!/usr/bin/env python3
"""Run this on the machine that has the physical SO101 leader connected.

The Isaac Sim streaming client only carries video and keyboard. This process
reads the local serial port and sends normalized joint positions to the Isaac
server over TCP.

    python leader_bridge.py --port <SERIAL_PORT> --id <LEADER_ID> --host <SERVER_IP> --tcp-port 8765

Uses the calibration already stored for that id. Requires the same lerobot
environment you used to calibrate the leader.
"""

from __future__ import annotations

import argparse
import importlib
import json
import socket
import time

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# SO101LeaderConfig carries TeleoperatorConfig.id. SOLeaderConfig does not, and the
# base class then crashes on config.id. Prefer the teleop config.
CANDIDATES = (
    ("lerobot.teleoperators.so_leader", "SO101LeaderConfig", "SO101Leader"),
    ("lerobot.teleoperators.so_leader.config_so_leader", "SO101LeaderConfig", "SO101Leader"),
    ("lerobot.teleoperators.so_leader.so_leader", "SO101LeaderConfig", "SO101Leader"),
    ("lerobot.teleoperators.so101_leader", "SO101LeaderConfig", "SO101Leader"),
    ("lerobot.teleoperators.so100_leader", "SO100LeaderConfig", "SO100Leader"),
)


def _make_config(cfg_cls, port: str, leader_id: str):
    """Build a config whose id is set and whose arm readings are normalized, not degrees."""
    attempts = (
        {"port": port, "id": leader_id, "use_degrees": False},
        {"port": port, "id": leader_id},
        {"port": port, "use_degrees": False},
        {"port": port},
    )
    last_error = None
    cfg = None
    for kwargs in attempts:
        try:
            cfg = cfg_cls(**kwargs)
            break
        except TypeError as exc:
            last_error = exc
    if cfg is None:
        raise last_error
    try:
        cfg.id = leader_id
    except Exception:
        object.__setattr__(cfg, "id", leader_id)
    if hasattr(cfg, "use_degrees"):
        try:
            cfg.use_degrees = False
        except Exception:
            object.__setattr__(cfg, "use_degrees", False)
    return cfg


def connect_leader(port: str, leader_id: str):
    errors = []
    for mod_name, cfg_name, cls_name in CANDIDATES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            errors.append(f"{mod_name}: {exc}")
            continue
        cfg_cls = getattr(mod, cfg_name, None)
        leader_cls = getattr(mod, cls_name, None)
        if cfg_cls is None or leader_cls is None:
            errors.append(f"{mod_name}: missing {cfg_name} or {cls_name}")
            continue
        cfg = _make_config(cfg_cls, port, leader_id)
        leader = leader_cls(cfg)
        leader.connect(calibrate=False)
        print(f"Connected via {mod_name}.{cls_name} port={port} id={leader_id}", flush=True)
        print(f"Calibration file: {leader.calibration_fpath}", flush=True)
        return leader
    raise SystemExit("Could not open the leader with the installed lerobot:\n" + "\n".join(errors))


def read_joints(leader) -> dict[str, float]:
    if hasattr(leader, "get_action"):
        raw = leader.get_action()
    else:
        raw = leader.bus.sync_read("Present_Position")
    joints = {}
    for name in JOINTS:
        if name in raw:
            joints[name] = float(raw[name])
        elif f"{name}.pos" in raw:
            joints[name] = float(raw[f"{name}.pos"])
    if len(joints) != len(JOINTS):
        raise KeyError(f"Joint packet is missing names. Got keys: {list(raw)}")
    return joints


def main() -> None:
    parser = argparse.ArgumentParser(description="Forward a local SO101 leader to the Isaac server.")
    parser.add_argument("--port", required=True, help="Local serial port (e.g. /dev/ttyACM0 or COM3).")
    parser.add_argument("--id", default="so101_leader", help="LeRobot calibration id.")
    parser.add_argument("--host", required=True, help="Isaac server address, e.g. <SERVER_IP>")
    parser.add_argument("--tcp-port", type=int, default=8765)
    parser.add_argument("--hz", type=float, default=30.0)
    args = parser.parse_args()

    leader = connect_leader(args.port, args.id)
    period = 1.0 / args.hz
    print(f"Sending joints to {args.host}:{args.tcp_port} at {args.hz:.0f} Hz. Ctrl+C to stop.", flush=True)
    while True:
        try:
            sock = socket.create_connection((args.host, args.tcp_port), timeout=10)
        except OSError as exc:
            print(f"Waiting for the server ({exc}). Retrying...", flush=True)
            time.sleep(2.0)
            continue
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("Server accepted the leader stream.", flush=True)
        try:
            while True:
                t0 = time.perf_counter()
                packet = json.dumps(read_joints(leader)) + "\n"
                sock.sendall(packet.encode("utf-8"))
                delay = period - (time.perf_counter() - t0)
                if delay > 0:
                    time.sleep(delay)
        except (OSError, KeyError, RuntimeError) as exc:
            print(f"Stream interrupted ({exc}). Reconnecting...", flush=True)
            try:
                sock.close()
            except OSError:
                pass
            time.sleep(1.0)


if __name__ == "__main__":
    main()
