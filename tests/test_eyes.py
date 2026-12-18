"""Eyes, with a fake vision model: the pictures a command makes are found, converted and described in the computer's
message, and a failure is said, not raised. No server, no GPU."""
import asyncio
import base64
import io
import json

import httpx
import pytest

pytest.importorskip("PIL")
pytest.importorskip("textual")

from PIL import Image  # noqa: E402

from conftest import FakeBackend  # noqa: E402

from requisition.eyes import PROMPT, Eyes, changed, pictures, png  # noqa: E402
from requisition.jail import Ran  # noqa: E402
from requisition.session import make_side, summary_text  # noqa: E402
from requisition.tui import ChatApp  # noqa: E402

SEA = "A green island in a blue sea, drawn as flat 3D polygons."


class FakeEyes:
    def __init__(self, *replies):
        self.replies, self.pictures = list(replies), []

    def describe(self, picture):
        self.pictures.append(picture)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def ppm(path, width=8, height=4, color=(0, 128, 0)):
    """A binary PPM, the kind a C++ renderer writes."""
    path.write_bytes(f"P6 {width} {height} 255\n".encode() + bytes(color) * (width * height))


def drawing(color=(0, 128, 0)):
    """A fake jail: each command 'draws' island.ppm in the folder."""
    def runner(root, command, timeout, stop):
        ppm(root / "island.ppm", color=color)
        return Ran(command, 0, "wrote island.ppm\n", 0.1)
    return runner


def test_a_wide_picture_becomes_a_png_at_most_1024_wide(tmp_path):
    ppm(tmp_path / "wide.ppm", 2048, 100)
    with Image.open(io.BytesIO(png(tmp_path / "wide.ppm"))) as image:
        assert image.format == "PNG" and image.size == (1024, 50)
    Image.new("L", (10, 10)).save(tmp_path / "grey.pgm")
    assert png(tmp_path / "grey.pgm").startswith(b"\x89PNG")


def test_only_new_or_changed_pictures_count_newest_first(tmp_path):
    ppm(tmp_path / "a.ppm")
    (tmp_path / "notes.txt").write_text("not a picture")
    (tmp_path / ".requisition").mkdir()
    ppm(tmp_path / ".requisition/old.ppm")
    before = pictures(tmp_path)
    assert list(before) == ["a.ppm"] and changed(before, before) == []
    ppm(tmp_path / "b.ppm")
    ppm(tmp_path / "a.ppm", 9, 4)
    assert set(changed(before, pictures(tmp_path))) == {"a.ppm", "b.ppm"}


def test_the_eyes_call_is_ollama_chat_with_the_image_temperature_0_and_no_thinking():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": f" {SEA} "}, "done": True})
    eyes = Eyes("glm-4.6v-flash:q4_k_m", transport=httpx.MockTransport(handler))
    assert eyes.describe(b"\x89PNG fake") == SEA
    [message] = seen["messages"]
    assert seen["model"] == "glm-4.6v-flash:q4_k_m" and seen["stream"] is False and seen["think"] is False
    assert seen["options"] == {"temperature": 0} and message["content"] == PROMPT
    assert base64.b64decode(message["images"][0]) == b"\x89PNG fake"


def run_app(app):
    async def drive():
        async with app.run_test(size=(160, 50)) as pilot:
            for _ in range(300):
                await pilot.pause(0.02)
                if not app.busy:
                    break
            await pilot.press("ctrl+q")
    asyncio.run(drive())


def test_the_model_and_the_simulated_user_read_what_the_picture_shows(tmp_path):
    fake = FakeBackend({"done": False, "message": "Draw the island."}, "```run\n./island\n```\n", "It is drawn.",
                       {"done": True, "message": ""})
    eyes = FakeEyes(SEA)
    side = make_side("art", fake, tmp_path, False, 32768, 2048, runner=drawing(), eyes=eyes)
    run_app(ChatApp([side], "fake", tmp_path / "summary.json", goal="Draw an island."))
    computer = fake.calls[2]["messages"][-1]["content"]
    assert computer.startswith("(The computer ran") and f"The picture island.ppm shows: {SEA}" in computer
    assert f"The picture island.ppm shows: {SEA}" in fake.calls[3]["messages"][-1]["content"]   # the simulated user
    assert eyes.pictures[0].startswith(b"\x89PNG") and side.eyes_calls == 1 and side.goal_done
    summary = json.loads((tmp_path / "summary.json").read_text())["sides"]["art"]
    assert summary["pictures_made"] == 1 and summary["newest_picture"] == str(tmp_path / "island.ppm")
    assert summary["eyes_calls"] == 1 and summary["eyes_seconds"] >= 0
    assert "island.ppm" in summary_text({"sides": {"art": summary}})


def test_a_failed_look_is_said_and_the_run_goes_on(tmp_path):
    side = make_side("off", FakeBackend(), tmp_path, False, 32768, 2048, runner=drawing(),
                     eyes=FakeEyes(httpx.ConnectError("refused")))
    side.run("./island")
    assert "could not be described: the eyes model did not answer (refused)" in side.look()
    assert side.look() == "" and side.eyes_calls == 1                 # unchanged: not looked at again
    (tmp_path / "broken.ppm").write_bytes(b"P6 garbage")
    assert "broken.ppm could not be read as a picture" in side.look() and side.eyes_calls == 1


def test_without_eyes_pictures_are_counted_and_nothing_is_said(tmp_path):
    side = make_side("on", FakeBackend(), tmp_path, True, 32768, 2048, runner=drawing())
    side.run("./island")
    assert side.look() == "" and side.pictures_made == 1 and side.summary()["eyes_calls"] is None
