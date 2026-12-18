"""The terminal chat, run headless with Textual's pilot and the scripted fake model: no server, no GPU."""
import asyncio
import json
import re
import shutil

import pytest

pytest.importorskip("textual")

from conftest import FIRST, FIRST_ANSWER, MERGE_SCRIPT, MERGED, REFINE, FakeBackend, verdict  # noqa: E402

from requisition import Reply  # noqa: E402
from requisition.jail import available  # noqa: E402
from requisition.meter import Stopped  # noqa: E402
from requisition.tui import (ChatApp, Composer, LiveView, Pane, TextModal, TurnView, check_folder,  # noqa: E402
                            make_arm, make_side, system_prompt)


def counted(reply, prompt, output):
    """A scripted reply with the server's own token counts."""
    text = json.dumps(reply) if isinstance(reply, dict) else reply
    return Reply(text, prompt_tokens=prompt, output_tokens=output)


def run(app, steps):
    """Drive the app headless: `steps(pilot, send)`, where `send(text, key)` types, sends and waits for the answers."""
    async def drive():
        async with app.run_test(size=(160, 50)) as pilot:
            async def send(text, key="enter"):
                app.query_one(Composer).text = text
                await pilot.press(key)
                for _ in range(200):                 # the worker thread answers, then the UI catches up
                    if not app.busy:
                        break
                    await pilot.pause(0.02)
                await pilot.pause()
            await steps(pilot, send)
    asyncio.run(drive())


def views(app, side):
    return list(app.query_one(f"#pane-{side.name}", Pane).query(TurnView))


def text_of(app, side, selector):
    return str(app.query_one(f"#pane-{side.name}", Pane).query_one(selector).render())


def test_split_one_message_reaches_both_sides_and_the_tracker_adds_up(tmp_path):
    off_fake = FakeBackend(counted("```file:a.txt\noff\n```\n", 100, 10), counted("Simpler: a phone book.", 130, 8))
    on_fake = FakeBackend(counted(FIRST_ANSWER, 100, 10), *[counted(r, 120, 20) for r in MERGE_SCRIPT],
                          counted("```file:a.txt\non\n```\n", 125, 9))
    off = make_side("off", off_fake, tmp_path / "off", False, 1000, 100)
    on = make_side("on", on_fake, tmp_path / "on", True, 1000, 100)
    app = ChatApp([off, on], "fake", tmp_path / "summary.json")

    async def steps(pilot, send):
        await send(FIRST)
        assert len(off_fake.calls) == 1 and len(on_fake.calls) == 1
        await send(REFINE)
        assert len(views(app, off)) == 4 and len(views(app, on)) == 2       # on: the merged pair only
        assert "MERGED" in text_of(app, on, ".decision") and MERGED in text_of(app, on, ".decision")
        assert "merging is off" in text_of(app, off, ".decision")
        # every call counted, the side calls included; context = the last answer call's prompt + output
        assert (off.meter.tokens, off.meter.side_calls, off.meter.context) == (110 + 138, 0, 138)
        assert (on.meter.tokens, on.meter.side_calls, on.meter.context) == (110 + 3 * 140 + 134, 3, 134)
        tracker = str(app.query_one("#tracker").render())
        assert "248 tokens processed, 0 side calls" in tracker and "664 tokens processed, 3 side calls" in tracker
        assert "2 typed, 4 in context" in tracker and "2 typed, 2 in context, 3 on the road" in tracker
        assert "14%" in tracker and "13%" in tracker                         # 138 and 134 of 1,000
        # each side wrote in its own folder only
        assert (tmp_path / "off/a.txt").read_text() == "off\n" and (tmp_path / "on/a.txt").read_text() == "on\n"
        await pilot.press("ctrl+t")
        assert isinstance(app.screen, TextModal) and len(app.screen.query("TextArea")) == 2
        await pilot.press("escape")
        await pilot.press("ctrl+q")

    run(app, steps)
    summary = json.loads((tmp_path / "summary.json").read_text())["sides"]
    assert summary["on"]["side_calls"] == 3 and summary["on"]["turns_merged_away"] == 3
    assert summary["off"]["messages_in_context"] == 4 and summary["off"]["out_of_context_at_message"] is None


def test_out_of_context_stops_one_side_and_the_other_goes_on(tmp_path):
    # no server counts here, so characters / 4: the plain side's long answers fill 1,000 tokens by message 5
    off_fake = FakeBackend(*["x" * 800] * 6)
    on_fake = FakeBackend("ok", *[verdict("", "new"), "ok"] * 6)
    off = make_side("off", off_fake, tmp_path / "off", False, 1000, 200)
    on = make_side("on", on_fake, tmp_path / "on", True, 1000, 200)
    app = ChatApp([off, on], "fake", tmp_path / "summary.json")

    async def steps(pilot, send):
        for n in range(1, 7):
            await send(f"q{n}")
        assert off.out_at == 5 and len(off_fake.calls) == 4                  # never sent past the window
        assert on.out_at is None and on.typed == 6
        assert "OUT OF CONTEXT at message 5" in text_of(app, off, ".status")
        await pilot.press("ctrl+s")
        assert isinstance(app.screen, TextModal)

    run(app, steps)
    summary = json.loads((tmp_path / "summary.json").read_text())["sides"]
    assert summary["off"]["out_of_context_at_message"] == 5 and summary["off"]["messages_typed"] == 4
    assert summary["on"]["messages_typed"] == 6 and summary["on"]["token_counts"].startswith("estimated")


def test_four_arms_take_turns_and_one_running_out_does_not_stop_the_others(tmp_path):
    fakes = {"off": FakeBackend(*["```file:a.cpp\n" + "x" * 800 + "\n```"] * 6),
             "on": FakeBackend("ok", *[verdict("", "new"), "ok"] * 6),
             "art": FakeBackend(*["```file:a.cpp\n" + "x" * 800 + "\n```"] * 6),
             "both": FakeBackend("ok", *[verdict("", "new"), "ok"] * 6)}
    arms = [make_arm(name, fake, tmp_path, 1000, 200) for name, fake in fakes.items()]
    off, on, art, both = arms
    app = ChatApp(arms, "fake", tmp_path / "summary.json")
    assert app.main is both

    async def steps(pilot, send):
        for n in range(1, 7):
            await send(f"q{n}")
        assert off.out_at == 5 and len(fakes["off"].calls) == 4
        assert [s.typed for s in (on, art, both)] == [6, 6, 6] and art.out_at is None    # stubs keep art going
        for arm in arms:
            assert text_of(app, arm, ".status").startswith(arm.name.upper() + " · ")
        assert "artifacts" in text_of(app, art, ".status") and "artifacts" not in text_of(app, on, ".status")
        lines = str(app.query_one("#tracker").render()).splitlines()
        for arm, line in zip(arms, lines):
            assert re.match(rf"{arm.name} +[█░]{{10}} +\d+% ", line), line
        assert "OUT OF CONTEXT at message 5" in lines[0]
        assert {p.name for p in tmp_path.iterdir()} >= {"off", "on", "art", "both"}
        await pilot.press("ctrl+q")

    run(app, steps)
    summary = json.loads((tmp_path / "summary.json").read_text())["sides"]
    assert summary["art"]["file_bytes_not_sent"] > 0 and summary["off"]["file_bytes_not_sent"] is None


def test_a_full_window_reported_by_the_server_stops_the_side(tmp_path):
    side = make_side("chat", FakeBackend(counted("long answer", 300, 250), "never sent"), tmp_path, True, 500, 0)
    app = ChatApp([side])

    async def steps(pilot, send):
        await send("q1")
        await send("q2")
        assert side.out_at == 1 and side.typed == 1
        assert app.query_one(Composer).text == "q2"                           # nobody took it: given back

    run(app, steps)


def test_single_chat_merges_writes_and_undoes(tmp_path):
    fake = FakeBackend("Here.\n```file:notes/dns.md\n# DNS\n```\n", *MERGE_SCRIPT, "DNS is a phone book.")
    side = make_side("chat", fake, tmp_path, True, 32768, 2048)
    app = ChatApp([side], "fake")

    async def steps(pilot, send):
        await send(FIRST)
        assert (tmp_path / "notes/dns.md").read_text() == "# DNS\n"
        assert "+ notes/dns.md: new" in text_of(app, side, ".files")
        await send(REFINE)
        assert [v.border_title for v in views(app, side)] == ["you · merged request", "model"]
        assert len(side.merges) == 1
        await pilot.press("ctrl+b")
        assert side.conv.messages()[1]["content"] == FIRST and side.merges == [] and side.typed == 1
        assert app.query_one(Composer).text == REFINE
        await pilot.press("ctrl+o")
        assert side.conv.merging is False

    run(app, steps)


def test_answers_stream_the_side_calls_do_not_and_thinking_stays_out(tmp_path):
    fake = FakeBackend(Reply(FIRST_ANSWER, thinking="I should be brief."), *MERGE_SCRIPT,
                       Reply("A phone book.", thinking="simpler"))
    side = make_side("chat", fake, tmp_path, True, 32768, 2048)
    steps_seen = []
    side.meter.on_step = lambda name: steps_seen.append(name)   # what the pane shows as the status
    app = ChatApp([side])

    async def steps(pilot, send):
        await send(FIRST)
        await send(REFINE)
        assert [c["streamed"] for c in fake.calls] == [True, False, False, False, True]
        assert not app.query(LiveView)                                  # replaced by the finished answer
        assert all("brief" not in m["content"] and "simpler" not in m["content"] for m in side.conv.messages())

    run(app, steps)
    assert steps_seen == ["answering…", "deciding keep or merge…", "listing what still stands…",
                          "checking the merge…", "answering…"]


def test_stop_cuts_the_answer_off_and_changes_nothing(tmp_path):
    side = make_side("chat", FakeBackend(FIRST_ANSWER), tmp_path, True, 32768, 2048)
    side.meter.on_stream = lambda kind, text: side.meter.stop.set()     # stop as soon as text comes
    with pytest.raises(Stopped):
        side.conv.send(FIRST)
    assert side.conv.turns == [] and side.meter.stop.is_set()
    with pytest.raises(Stopped):                                        # and no call is made until it is cleared
        side.conv.send(FIRST)


def test_the_start_folder_check(tmp_path, capsys):
    assert check_folder(tmp_path, ["off", "on"], ask=lambda q: "q") and "Clean folder" in capsys.readouterr().out
    (tmp_path / "notes.txt").write_text("x")
    assert not check_folder(tmp_path, ["off", "on"], ask=lambda q: "q")
    assert "1 files and 0 folders (notes.txt)" in capsys.readouterr().out
    (tmp_path / "on").mkdir()
    (tmp_path / "on/a.cpp").write_text("int main(){}")
    assert check_folder(tmp_path, ["off", "on"], ask=lambda q: "f")
    [old] = (tmp_path / ".requisition").glob("old-*")
    assert (old / "on/a.cpp").exists() and not (tmp_path / "on").exists()


# ---- commands, auto mode, CR.md ------------------------------------------------------------------------------------
def wait_idle(app, pilot):
    async def waiter():
        for _ in range(500):
            await pilot.pause(0.02)
            if not app.busy:
                break
        await pilot.pause()
    return waiter()


BAD = "```file:main.cpp\nint main() { return nope; }\n```\n```run\ng++ -o main main.cpp && ./main\n```\n"
GOOD = "Fixed.\n```file:main.cpp\n#include <cstdio>\nint main() { std::puts(\"hello\"); }\n```\n" \
       "```run\ng++ -o main main.cpp && ./main\n```\n"


@pytest.mark.skipif(not (shutil.which("g++") and available()), reason="needs g++ and a working jail")
def test_the_model_compiles_reads_the_error_fixes_and_runs_in_the_jail(tmp_path):
    from requisition.jail import run as jail_run
    fake = FakeBackend(BAD, verdict("", "new"), GOOD, verdict("", "new"), "It prints hello.")
    side = make_side("chat", fake, tmp_path, True, 32768, 2048, system=system_prompt(True, 30), runner=jail_run)
    app = ChatApp([side])

    async def steps(pilot, send):
        await send("Write a C++ hello world and run it")
        assert side.steps == 2 and len(fake.calls) == 5
        first, second = (t.content for t in side.conv.turns if side.labels.get(t.id) == "the computer")
        assert "exit code 1" in first and "nope" in first and "```" not in first and len(first) < 1500
        assert "exit code 0" in second and "hello" in second
        assert [v.border_title for v in views(app, side)].count("the computer") == 2

    run(app, steps)
    assert "hello" in (tmp_path / "main.cpp").read_text()


def test_the_run_loop_stops_at_max_steps(tmp_path):
    from requisition.jail import Ran
    ran = []
    fake = FakeBackend(*["```run\necho again\n```\n"] * 4)
    side = make_side("chat", fake, tmp_path, False, 32768, 2048,
                     runner=lambda root, command, **kw: ran.append(command) or Ran(command, 0, "again\n", 0.1))
    app = ChatApp([side], max_steps=2)

    async def steps(pilot, send):
        await send("loop")
        assert side.steps == 2 and len(ran) == 2 and len(fake.calls) == 3

    run(app, steps)


def test_auto_mode_each_side_gets_its_own_simulated_user(tmp_path):
    def script():
        return FakeBackend({"done": False, "message": "Say hi."}, "hi", {"done": True, "message": ""})
    off = make_side("off", script(), tmp_path / "off", False, 32768, 2048)
    on = make_side("on", script(), tmp_path / "on", True, 32768, 2048)
    app = ChatApp([off, on], "fake", tmp_path / "summary.json", goal="Get the assistant to say hi.")

    async def steps(pilot, send):
        await pilot.pause(0.1)
        await wait_idle(app, pilot)
        for side in (off, on):
            assert side.goal_done and side.typed == 1 and side.meter.calls == 1 and side.auto_meter.calls == 2
            assert [v.border_title for v in views(app, side)] == ["you (auto)", "model"]
        assert "simulated user, counted apart" in str(app.query_one("#tracker").render())
        await pilot.press("ctrl+q")

    run(app, steps)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["goal"].startswith("Get the") and summary["sides"]["on"]["goal_reported_done"] is True
    assert summary["sides"]["off"]["auto_calls"] == 2 and summary["sides"]["off"]["finished_at_minute"] is not None


def test_cr_md_goes_into_every_system_prompt_and_the_panel(tmp_path):
    system = system_prompt(False, 30, "Use C++20.\nNo exceptions.\n")
    fake = FakeBackend({"done": True, "message": ""})
    side = make_side("chat", fake, tmp_path, True, 32768, 2048, system=system)
    assert "Use C++20." in side.conv.messages()[0]["content"]
    side.next_auto("a goal")                                            # the simulated user sees it too
    assert "Use C++20." in fake.calls[0]["messages"][0]["content"]
    app = ChatApp([side], notes=["CR.md loaded (2 lines)"])

    async def steps(pilot, send):
        assert "CR.md loaded (2 lines)" in text_of(app, side, ".notes")

    run(app, steps)
