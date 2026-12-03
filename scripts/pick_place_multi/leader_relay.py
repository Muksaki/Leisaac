#!/usr/bin/env python3
"""Relay SO101 leader packets from this machine to the Isaac server.

The leader stays on another machine and runs leader_bridge.py. That process
cannot reach the Isaac server directly, so it sends newline-delimited JSON
joint packets to this Windows machine. This process listens for that stream
and forwards the bytes unchanged.

    # On the machine that has the leader:
    python leader_bridge.py --port <SERIAL_PORT> --id <LEADER_ID> --host <RELAY_IP> --tcp-port 8765

    # On this relay machine:
    python leader_relay.py --host <SERVER_IP> --tcp-port 8765

The Isaac server still listens on 8765 (SO101LeaderRemote). This relay does
not parse or rewrite packets.
"""

from __future__ import annotations

import argparse
import socket
import time


def _serve(listen_host: str, listen_port: int) -> socket.socket:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((listen_host, listen_port))
    srv.listen(1)
    return srv


def _connect_server(host: str, port: int) -> socket.socket:
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=10)
        except OSError as exc:
            print(f"Waiting for the Isaac server {host}:{port} ({exc}). Retrying...", flush=True)
            time.sleep(2.0)
            continue
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(None)
        return sock


def _relay(client: socket.socket, server: socket.socket, status_interval: float) -> None:
    """Copy the leader byte stream to the server until either side closes."""
    client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    client.settimeout(None)
    packets = 0
    nbytes = 0
    window = 0
    started = time.perf_counter()
    window_t = started
    tail = b""
    logged = False
    while True:
        data = client.recv(65536)
        if not data:
            elapsed = time.perf_counter() - started
            if nbytes == 0:
                print(
                    f"Leader closed after {elapsed:.2f}s without sending a joint packet. "
                    "The remote leader_bridge log should show Stream interrupted. Still listening.",
                    flush=True,
                )
            else:
                print(f"Leader disconnected after {nbytes} bytes, {packets} packets.", flush=True)
            return
        nbytes += len(data)
        server.sendall(data)
        packets += data.count(b"\n")
        window += data.count(b"\n")
        if not logged:
            tail = (tail + data)[-4096:]
            if b"\n" in tail:
                line = tail.split(b"\n", 1)[0]
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    print(f"First packet: {text}", flush=True)
                    logged = True
                    tail = b""
        now = time.perf_counter()
        if status_interval > 0 and now - window_t >= status_interval:
            rate = window / (now - window_t)
            print(f"Forwarding {rate:.1f} packets/s ({packets} total).", flush=True)
            window = 0
            window_t = now


def main() -> None:
    parser = argparse.ArgumentParser(description="Forward an incoming SO101 leader stream to the Isaac server.")
    parser.add_argument("--listen-host", default="0.0.0.0", help="Address to receive the leader stream on.")
    parser.add_argument("--listen-port", type=int, default=8765, help="Port leader_bridge.py connects to.")
    parser.add_argument("--host", required=True, help="Isaac server address, e.g. <SERVER_IP>")
    parser.add_argument("--tcp-port", type=int, default=8765, help="Port the Isaac server listens on.")
    parser.add_argument("--status-interval", type=float, default=5.0, help="Seconds between rate logs. 0 disables them.")
    args = parser.parse_args()

    srv = _serve(args.listen_host, args.listen_port)
    print(
        f"Listening on {args.listen_host}:{args.listen_port}. "
        f"Forwarding to {args.host}:{args.tcp_port}. Ctrl+C to stop.",
        flush=True,
    )
    try:
        while True:
            client, addr = srv.accept()
            print(f"Leader connected from {addr[0]}:{addr[1]}.", flush=True)
            server = None
            try:
                server = _connect_server(args.host, args.tcp_port)
                print(f"Connected to Isaac server {args.host}:{args.tcp_port}.", flush=True)
                _relay(client, server, args.status_interval)
            except (OSError, ConnectionError) as exc:
                print(f"Stream interrupted ({exc}). Waiting for the leader to reconnect.", flush=True)
            finally:
                for sock in (server, client):
                    if sock is None:
                        continue
                    try:
                        sock.close()
                    except OSError:
                        pass
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    main()
