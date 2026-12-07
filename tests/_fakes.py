"""Fakes shared by the server tests (no network, no API keys)."""

from __future__ import annotations

import asyncio
import json
import struct
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from starlette.datastructures import Headers

FAKE_AUDIO = b"ID3fake-mp3-bytes" + b"\x00" * 48


def unpack_audio_frame(data: bytes) -> Tuple[dict, bytes]:
    """Split a server.pack_audio_frame frame into its JSON header and the audio bytes."""
    header_len = struct.unpack(">I", data[:4])[0]
    return json.loads(data[4:4 + header_len].decode("utf-8")), data[4 + header_len:]


class FakeSocket:
    """Stands in for a Starlette WebSocket on the server side and records every message sent to it.

    dead=True fails every send like a dropped connection. close() records its code, and like Starlette,
    a send after close() raises. Tests that drive an endpoint feed receive() through `incoming`.
    """

    def __init__(self, name: str, *, dead: bool = False, ip: str = "203.0.113.9") -> None:
        self.name = name
        self.dead = dead
        self.frames: List[Dict[str, Any]] = []
        self.send_attempts = 0
        self.close_codes: List[int] = []
        self.closed = False
        self.headers = Headers(raw=[])
        self.client = SimpleNamespace(host=ip, port=1234)
        self.incoming: asyncio.Queue = asyncio.Queue()

    def _record(self, kind: str, payload: dict, audio: Optional[bytes] = None) -> None:
        self.send_attempts += 1
        if self.dead:
            raise ConnectionError(f"{self.name}: socket closed")
        if self.closed:
            raise RuntimeError('Cannot call "send" once a close message has been sent.')
        self.frames.append({"at": time.monotonic(), "kind": kind, "payload": payload, "audio": audio})

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict:
        return await self.incoming.get()

    async def send_bytes(self, data: bytes) -> None:
        meta, audio = unpack_audio_frame(data)
        self._record("bytes", meta, audio)

    async def send_text(self, data: str) -> None:
        self._record("text", json.loads(data))

    async def send_json(self, data: dict) -> None:
        self._record("json", data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_codes.append(code)

    def messages(self, msg_type: str) -> List[dict]:
        return [f["payload"] for f in self.frames if f["payload"].get("type") == msg_type]

    def types(self) -> List[str]:
        return [f["payload"].get("type") for f in self.frames]

    def raw(self) -> str:
        return json.dumps([f["payload"] for f in self.frames], ensure_ascii=False)
