"""Take one action in the environment.

    python play.py ACTION3
    python play.py ACTION6 <x> <y>        # x = column, y = row, both 0-63

Every call spends one scored action, RESET included. There is no dry run.
"""
import json
import socket
import sys
from pathlib import Path


def main() -> int:
    args = [a for a in sys.argv[1:] if a.strip()]
    if not args:
        print("usage: python play.py ACTION3   |   python play.py ACTION6 <x> <y>")
        return 2

    req = {"op": "act", "action": args[0]}
    if len(args) >= 3:
        try:
            req["x"], req["y"] = int(args[1]), int(args[2])
        except ValueError:
            print("x and y must be integers 0-63")
            return 2

    cfg = json.loads((Path(__file__).parent / ".avo_rpc.json").read_text(encoding="utf-8"))
    req["token"] = cfg["token"]

    with socket.create_connection(("127.0.0.1", cfg["port"]), timeout=cfg.get("timeout", 120)) as sock:
        sock.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf += chunk

    resp = json.loads(buf.decode("utf-8"))
    print(resp.get("text", ""))
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
