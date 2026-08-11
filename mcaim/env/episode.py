"""Round lifecycle: control plane only.

RCON issues reset commands to the server plugin (teleport fighters, heal,
refill, start the round). This is *control*, not observation -- the agent never
reads anything sent or received here. Keeping the distinction explicit is why
this lives in its own module rather than inside the env.

Paper ships RCON, so no custom protocol is needed. The 4-byte little-endian
packet format is small enough to implement directly and avoids a dependency.
"""

from __future__ import annotations

import socket
import struct
from abc import ABC, abstractmethod

from ..config import ServerConfig

SERVERDATA_AUTH = 3
SERVERDATA_EXECCOMMAND = 2


class RoundController(ABC):
    """Starts rounds and reports when one has ended."""

    @abstractmethod
    def reset_round(self) -> None: ...

    def close(self) -> None:
        return None


class NullRoundController(RoundController):
    """No server. Rounds are managed by the synthetic world or by hand."""

    def __init__(self) -> None:
        self.resets = 0

    def reset_round(self) -> None:
        self.resets += 1


class RconRoundController(RoundController):
    """Minimal RCON client. Lazily connects so construction never blocks."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self._sock: socket.socket | None = None
        self._req_id = 0

    def _connect(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        sock = socket.create_connection((self.cfg.host, self.cfg.rcon_port), timeout=5.0)
        self._sock = sock
        self._send(SERVERDATA_AUTH, self.cfg.rcon_password)
        resp_id, _ = self._recv()
        if resp_id == -1:
            self.close()
            raise PermissionError("RCON authentication failed (check rcon_password)")
        return sock

    def _send(self, packet_type: int, body: str) -> int:
        assert self._sock is not None
        self._req_id += 1
        payload = struct.pack("<ii", self._req_id, packet_type) + body.encode("utf8") + b"\x00\x00"
        self._sock.sendall(struct.pack("<i", len(payload)) + payload)
        return self._req_id

    def _recv(self) -> tuple[int, str]:
        assert self._sock is not None
        raw_len = self._read_exactly(4)
        (length,) = struct.unpack("<i", raw_len)
        data = self._read_exactly(length)
        req_id, _ = struct.unpack("<ii", data[:8])
        return req_id, data[8:-2].decode("utf8", errors="replace")

    def _read_exactly(self, n: int) -> bytes:
        assert self._sock is not None
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("RCON connection closed by server")
            buf += chunk
        return buf

    def command(self, cmd: str) -> str:
        self._connect()
        self._send(SERVERDATA_EXECCOMMAND, cmd)
        _, body = self._recv()
        return body

    def reset_round(self) -> None:
        self.command(self.cfg.reset_command)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


def build_round_controller(cfg: ServerConfig) -> RoundController:
    return RconRoundController(cfg) if cfg.enabled else NullRoundController()
