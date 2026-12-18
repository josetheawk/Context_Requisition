"""Eyes: a vision model describes the pictures a command made, so a text-only model learns what it drew.

Without eyes, a model that writes a renderer sees only the exit code and the printed text: a black or broken image
looks like success. With --eyes, after each command run code looks in the arm's folder for picture files (ppm, pgm,
png, bmp, tga) that are new or changed since the last look, converts the newest to a PNG at most 1024 px wide
(Pillow), and asks the eyes model through Ollama's /api/chat to describe it. The description goes into the
computer's message, so the arm's model and its simulated user both read it. Ollama loads and unloads the models on
the card by itself."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import httpx

SUFFIXES = {".ppm", ".pgm", ".png", ".bmp", ".tga"}
WIDTH = 1024        # pixels, the widest picture sent
PROMPT = ("Describe what this picture shows: the shapes, the colors, the objects, and whether it reads as a 3D "
          "scene. Use at most 4 sentences. If it looks broken or empty, say so plainly.")

Seen = dict[str, tuple[int, int]]   # a picture's path in the folder -> (modification time in ns, size in bytes)


def pictures(root: Path) -> Seen:
    """The picture files in a folder and its subfolders, outside .requisition, that really are inside it."""
    found: Seen = {}
    for path in root.rglob("*"):
        if (path.suffix.lower() in SUFFIXES and ".requisition" not in path.relative_to(root).parts
                and path.is_file() and path.resolve().is_relative_to(root.resolve())):
            stat = path.stat()
            found[str(path.relative_to(root))] = (stat.st_mtime_ns, stat.st_size)
    return found


def changed(before: Seen, after: Seen) -> list[str]:
    """The pictures that are new or changed since `before`, newest first."""
    return sorted((name for name, stat in after.items() if before.get(name) != stat),
                  key=lambda name: after[name][0], reverse=True)


def png(path: Path, width: int = WIDTH) -> bytes:
    """The picture as PNG bytes, scaled down to `width` if it is wider. Raises if it cannot be read."""
    from PIL import Image             # in the tui extra; checked at start when --eyes is given

    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > width:
            image = image.resize((width, max(1, round(image.height * width / image.width))))
        out = io.BytesIO()
        image.save(out, "PNG")
        return out.getvalue()


class Eyes:
    """The vision model, one picture per call. `transport` is for tests."""

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", timeout: float = 300.0,
                 transport: httpx.BaseTransport | None = None):
        self.model = model
        self.client = httpx.Client(base_url=url, timeout=timeout, transport=transport)

    def describe(self, picture: bytes) -> str:
        body = {"model": self.model, "stream": False, "think": False, "options": {"temperature": 0},
                "messages": [{"role": "user", "content": PROMPT, "images": [base64.b64encode(picture).decode()]}]}
        response = self.client.post("/api/chat", json=body)
        response.raise_for_status()
        return (response.json()["message"].get("content") or "").strip()
