"""Run the Qwen3-VL model server so another computer can use it for OCR.

Run this on the PC with the strong GPU (after setup_local_vlm.py):

    python backend\\serve_vlm.py

It loads the best model in the models folder, listens on the network and
prints what to set on the other computer. Requests need an access key, which is
created on first run and kept in models\\vlm-server-key.txt.
"""

from __future__ import annotations

import argparse
import secrets
import socket
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import local_vlm  # noqa: E402

KEY_FILE = local_vlm.MODELS_DIR / "vlm-server-key.txt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="0.0.0.0", help="Address to listen on (default: all networks)")
    parser.add_argument("--context", type=int, default=8192, help="Context size in tokens")
    parser.add_argument("--gpu-layers", default="auto",
                        help="Layers on the GPU: auto (fit to free GPU memory), all, or a number")
    args = parser.parse_args()

    paths = local_vlm.model_paths()
    if not (paths["llm"].is_file() and paths["mmproj"].is_file()):
        print("No complete model found. Run: python backend\\setup_local_vlm.py", file=sys.stderr)
        return 1
    if paths["server"] is None:
        print("llama-server was not found. Run: python backend\\setup_local_vlm.py", file=sys.stderr)
        return 1

    key = _access_key()
    command = [
        str(paths["server"]),
        "-m", str(paths["llm"]),
        "--mmproj", str(paths["mmproj"]),
        "-ngl", str(args.gpu_layers),
        "--fit-target", "512",  # leave 512 MB of GPU memory free when fitting
        "-c", str(args.context),
        "-np", "1",
        "--host", args.host,
        "--port", str(args.port),
        "--api-key", key,
        "--no-ui",
    ]

    print(f"Model: {paths['name']} ({paths['llm'].name})")
    print("On the other computer, set these before starting the app:\n")
    for address in _lan_addresses():
        print(f'    $env:MATH_OCR_VLM_URL = "http://{address}:{args.port}"')
    print(f'    $env:MATH_OCR_VLM_KEY = "{key}"\n')
    print("(Use the address of the network both computers share; a Tailscale address also works.)")
    print("Stop the server with Ctrl+C.\n", flush=True)
    try:
        return subprocess.call(command, cwd=str(paths["server"].parent))
    except KeyboardInterrupt:
        return 0


def _access_key() -> str:
    if KEY_FILE.is_file():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
        if key:
            return key
    key = secrets.token_urlsafe(24)
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(key, encoding="utf-8")
    return key


def _lan_addresses() -> list[str]:
    addresses: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in addresses:
                addresses.append(ip)
    except OSError:
        pass
    return addresses or [socket.gethostname()]


if __name__ == "__main__":
    raise SystemExit(main())
