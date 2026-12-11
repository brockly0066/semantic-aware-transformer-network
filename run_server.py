"""Uvicorn launcher for the SATN Studio FastAPI server and custom Web UI."""

import os
import socket
import uvicorn


def _find_open_port(host: str, preferred: int, attempts: int = 50) -> int:
    for candidate in range(preferred, preferred + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    host = os.getenv("SATN_HOST", "127.0.0.1")
    preferred_port = int(os.getenv("SATN_PORT", "8088"))
    port = _find_open_port(host, preferred_port)
    if port != preferred_port:
        print(f"Port {preferred_port} is already in use; starting SATN Studio on http://{host}:{port}")
    else:
        print(f"Starting SATN Studio on http://{host}:{port}")
    uvicorn.run(
        "app.api.server:app",
        host=host,
        port=port,
        reload=False,
        limit_concurrency=32,
    )
