"""Lossless, session-scoped image references for the local TRON2 gateway."""
from __future__ import annotations

from hashlib import sha256
from secrets import token_hex


class ImageDelta:
    """Keep the canonical conversation intact, including all JPEG bytes."""

    def __init__(self) -> None:
        self.session = token_hex(32)
        self._known: set[str] = set()
        self._pending: set[str] = set()

    def encode(self, body: dict, *, refresh: bool = False) -> dict:
        pending = set()
        messages = []
        for message in body["messages"]:
            parts = message.get("content")
            if isinstance(parts, list):
                copy = []
                for part in parts:
                    if part.get("type") == "image_url":
                        image = part["image_url"]
                        url = image["url"]
                        if not url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
                            return body
                        key = sha256(url.encode("ascii")).hexdigest()
                        if not refresh and key in self._known:
                            part = dict(part, image_url=dict(image, url="rua:sha256:" + key))
                        pending.add(key)
                    copy.append(part)
                message = dict(message, content=copy)
            messages.append(message)
        self._pending = pending
        return dict(body, messages=messages, rua_image_session=self.session) if pending else body

    def confirm(self) -> None:
        self._known = self._pending
