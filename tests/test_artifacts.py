"""The artifacts arm: file blocks in past answers are sent as stubs, the current files once with the newest message."""
import re

import pytest

from conftest import FIRST, MERGE_SCRIPT, MERGED, REFINE, FakeBackend

from requisition import Conversation
from requisition.artifacts import Artifacts, stub
from requisition.sandbox import Sandbox

V1 = "int main() { return 1; }\n" * 20
V2 = "int main() { return 2; }\n" * 20


def wrote(body, path="island.cpp", text="Here it is."):
    return f"{text}\n```file:{path}\n{body}```\nBuild it with g++."


def arm(tmp_path, *replies, merging=False, cap=10_000):
    """A conversation with artifacts on; each answer's files are written as the app would write them."""
    box = Sandbox(tmp_path)
    fake = FakeBackend(*replies)
    conv = Conversation(fake, system="Be brief.", merging=merging, files=Artifacts(box, cap))

    def send(text, **kwargs):
        answer, decision = conv.send(text, **kwargs)
        box.write_all(answer)
        return decision
    return conv, fake, send


def sent(call):
    return "".join(m["content"] for m in call["messages"])


def test_a_stub_replaces_each_file_block_and_nothing_else():
    answer = "Intro.\n```file:a.cpp\nint x;\n```\nMiddle.\n```bash\nls\n```\n````file:b.md\n```\n````\nEnd.\n"
    assert stub(answer) == ('Intro.\n[wrote a.cpp, 7 bytes; its current version is under "Current files"]\nMiddle.\n'
                            '```bash\nls\n```\n[wrote b.md, 4 bytes; its current version is under "Current files"]\n'
                            'End.\n')
    assert "cut off" in stub("```file:c.cpp\nint y;\n") and "int y" not in stub("```file:c.cpp\nint y;\n")


def test_file_blocks_in_history_are_stubbed_and_the_stored_turns_stay_whole(tmp_path):
    conv, fake, send = arm(tmp_path, wrote(V1), "Looks fine.")
    send("Write island.cpp")
    send("Thanks")
    history = fake.calls[1]["messages"][:-1]
    assert history[2]["content"] == ('Here it is.\n[wrote island.cpp, 500 bytes; its current version is under '
                                     '"Current files"]\nBuild it with g++.')
    assert conv.turns[1].content == wrote(V1)                       # stored whole
    assert "stub in place of each file" not in history[0]["content"]  # the system prompt is the caller's
    assert conv.unsent == len(wrote(V1)) - len(history[2]["content"])


def test_current_files_are_sent_once_with_the_newest_message_and_are_current_after_an_overwrite(tmp_path):
    conv, fake, send = arm(tmp_path, wrote(V1), wrote(V2, text="Changed."), "ok")
    send("Write island.cpp")
    assert "Current files" not in sent(fake.calls[0])               # nothing written yet
    send("Make it return 2")
    second = fake.calls[1]["messages"]
    assert sent(fake.calls[1]).count(V1.rstrip()) == 1 and V1.rstrip() in second[-1]["content"]
    assert second[-1]["content"].startswith("Make it return 2\n\nCurrent files")
    send("Good")
    third = sent(fake.calls[2])
    assert third.count(V2.rstrip()) == 1 and V1.rstrip() not in third and third.count("Current files:") == 1
    assert conv.turns[-2].content == "Good"                         # the files are never stored in a turn


def test_the_cap_lists_the_largest_files_by_name_and_size(tmp_path):
    big, small = "x = 1\n" * 2000, "y = 2\n"
    answer = wrote(big, "big.py") + "\n" + wrote(small, "small.py")
    conv, fake, send = arm(tmp_path, answer, "ok", cap=500)          # 500 tokens: 2,000 characters
    send("Write both")
    send("Next")
    tail = fake.calls[1]["messages"][-1]["content"]
    assert small.rstrip() in tail and "x = 1" not in tail
    assert re.search(r"big\.py \(12,000 bytes\): not shown", tail)
    assert len(tail) < 2000 + 200


def test_both_stubs_and_merges(tmp_path):
    conv, fake, send = arm(tmp_path, wrote(V1), *MERGE_SCRIPT, wrote(V2, text="Simpler."), merging=True)
    send(FIRST)
    decision = send(REFINE)
    assert decision.action == "merge" and conv.turns[0].content == MERGED and conv.turns[0].merged
    for call in fake.calls[1:]:                                     # the side calls and the answer: stubs only
        assert "[wrote island.cpp, 500 bytes" in sent(call)
    answer_call = fake.calls[-1]["messages"]
    assert answer_call[-1]["content"].count(V1.rstrip()) == 1 and sent(fake.calls[-1]).count(V1.rstrip()) == 1
    assert (tmp_path / "island.cpp").read_text() == V2
    assert [t.content for t in conv.road(conv.turns[0].id)][1] == wrote(V1)   # the road keeps the whole answer


def test_a_file_moved_away_by_a_command_is_left_out(tmp_path):
    conv, fake, send = arm(tmp_path, wrote(V1), "ok")
    send("Write it")
    (tmp_path / "island.cpp").unlink()
    send("Next")
    assert "Current files" not in fake.calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize("name, merging, files", [("off", False, False), ("on", True, False), ("art", False, True),
                                                  ("both", True, True)])
def test_each_arm_has_its_switches(tmp_path, name, merging, files):
    from requisition.session import make_arm
    side = make_arm(name, FakeBackend(), tmp_path, 32768, 2048)
    assert side.sandbox.root == tmp_path / name and side.conv.merging is merging
    assert (side.conv.files is not None) is files
    assert ("stub in place of each file" in side.conv.system) is files
