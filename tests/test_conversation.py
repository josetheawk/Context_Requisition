import pytest
from conftest import (FIRST, FIRST_ANSWER, MERGE_SCRIPT, MERGED, REFINE, FakeBackend, covered, listed, verdict)

from requisition import KEEP, MERGE, Conversation, Reply
from requisition.core import ANSWER
from requisition.decide import FORCED

SYSTEM = {"role": "system", "content": "Be brief."}


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


# ---- KEEP ---------------------------------------------------------------------------------------------------------
def test_keep_sends_the_messages_unchanged(started):
    conv, fake = started(verdict("", "new"), "TLS encrypts a connection.")
    before = conv.messages()
    answer, decision = conv.send("Now explain TLS")
    assert decision.action == KEEP and "something new" in decision.why
    assert fake.calls[-1]["messages"] == before + [user("Now explain TLS")]
    assert fake.calls[-1]["json_schema"] is None
    # the side call starts with the chat's exact messages, so it reuses the cached prefix
    assert fake.calls[1]["messages"][:len(before)] == before
    assert conv.messages() == before + [user("Now explain TLS"), assistant(answer)]


def test_merging_off_is_a_plain_chat():
    fake = FakeBackend("one", "two")
    conv = Conversation(fake, merging=False)
    conv.send("a")
    _, decision = conv.send("b")
    assert decision.why == "merging is off"
    assert [c["messages"] for c in fake.calls] == [[user("a")], [user("a"), assistant("one"), user("b")]]


# ---- MERGE and commit -----------------------------------------------------------------------------------------------
def test_merge_commits_on_a_finished_answer(started):
    conv, fake = started(*MERGE_SCRIPT, "DNS is the internet's phone book.")
    answer, decision = conv.send(REFINE)
    assert decision.action == MERGE and decision.tries == 1
    # the answer call: the chat through the old pair (already cached), then the merged request
    assert fake.calls[-1]["messages"] == [SYSTEM, user(FIRST), assistant(FIRST_ANSWER),
                                          user(ANSWER.format(request=MERGED))]
    assert conv.messages() == [SYSTEM, user(MERGED), assistant(answer)]
    assert [t.content for t in conv.road(conv.turns[-2].id)] == [FIRST, FIRST_ANSWER, REFINE]


@pytest.mark.parametrize("cut", [Reply("DNS is the inter", "length"), Reply("", "stop")])
def test_unfinished_answer_does_not_merge(started, cut):
    conv, fake = started(*MERGE_SCRIPT, cut)
    old_pair = list(conv.turns)
    _, decision = conv.send(REFINE)
    assert decision.action == KEEP and "did not finish" in decision.why
    assert conv.turns[:2] == old_pair
    assert conv.messages()[-2:] == [user(REFINE), assistant(cut.text)]
    assert conv.road(conv.turns[-2].id) == []
    assert not conv.turns[-1].finished


def test_answer_error_changes_nothing(started):
    conv, fake = started(*MERGE_SCRIPT, RuntimeError("server down"))
    before = list(conv.turns)
    with pytest.raises(RuntimeError):
        conv.send(REFINE)
    assert conv.turns == before


# ---- the checks -----------------------------------------------------------------------------------------------------
def test_check_catches_a_dropped_requirement(started):
    conv, fake = started(
        verdict("Explain DNS"),                       # the rewrite dropped "for a child"
        MERGE_SCRIPT[1],
        covered("Explain DNS", "for a child"),        # the cover call claims it, but those words are not there
        verdict(MERGED),                              # the retry puts it back
        covered("Explain DNS", "for a child"),
        "DNS is the internet's phone book.")
    _, decision = conv.send(REFINE)
    assert decision.action == MERGE and decision.tries == 2
    retry = fake.calls[4]["messages"][-1]["content"]
    assert retry.startswith("Your rewrite left out") and "simple, for a child" in retry
    assert conv.messages()[-2] == user(MERGED)


def test_second_miss_falls_back_to_keep(started):
    conv, fake = started(verdict("Explain DNS"), MERGE_SCRIPT[1], covered("Explain DNS", ""),
                         verdict("Explain DNS briefly"), covered("Explain DNS", ""),
                         "A simpler version.")
    _, decision = conv.send(REFINE)
    assert decision.action == KEEP and decision.tries == 2
    assert [m["need"] for m in decision.missed] == ["simple, for a child"]
    assert fake.calls[-1]["messages"][-1] == user(REFINE)     # answered as a plain turn
    assert len(conv.turns) == 4


def test_invented_quote_is_not_a_requirement(started):
    conv, fake = started(verdict(MERGED), listed(("explain DNS", 1, "Explain the DNS protocol")), "answer")
    _, decision = conv.send(REFINE)
    assert decision.action == KEEP and "quoted none" in decision.why


@pytest.mark.parametrize("bad", ["not json", verdict("", "new"), {"verdict": "maybe", "request": "x"},
                                 verdict(""), RuntimeError("timeout")])
def test_unsure_malformed_or_failed_means_keep(started, bad):
    conv, fake = started(bad, "answer")
    _, decision = conv.send(REFINE)
    assert decision.action == KEEP
    assert fake.calls[-1]["messages"][-1] == user(REFINE)


def test_forced_merge_is_still_checked(started):
    conv, fake = started(verdict(MERGED, "new"), *MERGE_SCRIPT[1:], "phone book")
    _, decision = conv.send(REFINE, send_as=MERGE)
    assert fake.calls[1]["messages"][-1]["content"].endswith(FORCED)
    assert decision.action == MERGE


def test_chain_is_checked_against_the_original_words(started):
    conv, fake = started(*MERGE_SCRIPT, "phone book",
                         verdict(MERGED + ", in three sentences"),
                         listed(("explain DNS", 1, "Explain DNS"), ("for a child", 2, "for a child"),
                                ("three sentences", 3, "three sentences")),
                         covered("Explain DNS", "for a child", "three sentences"),
                         "Three sentences.")
    conv.send(REFINE)
    _, decision = conv.send("Keep it to three sentences")
    assert decision.action == MERGE and len(conv.turns) == 2
    blind_list = fake.calls[-3]["messages"][-1]["content"]
    assert f"[1] {FIRST}\n[2] {REFINE}\n[3] Keep it to three sentences" in blind_list
    assert conv.road(conv.turns[0].id)[0].merged     # the earlier merge is on the road, its own road kept


# ---- structure rules: code keeps without asking the model ----------------------------------------------------------
@pytest.mark.parametrize("first, first_answer, new, why", [
    ("Explain DNS", "ok", "x" * 1501, "over 1500 characters"),
    ("Explain DNS", "ok", "Fix this:\n```\nprint(1)\n```", "holds code"),
    ("Fix this:\n```\nprint(1)\n```", "ok", "shorter, please", "holds code"),
    ("Explain DNS", Reply("DNS is", "length"), "go on", "did not finish"),
])
def test_structure_keeps_without_asking(first, first_answer, new, why):
    fake = FakeBackend(first_answer, "answer")
    conv = Conversation(fake)
    assert conv.send(first)[1].why == "the first message"
    _, decision = conv.send(new)
    assert decision.action == KEEP and why in decision.why
    assert all(c["json_schema"] is None for c in fake.calls)    # no side call was made


def test_sent_as_new_asks_nothing(started):
    conv, fake = started("answer")
    _, decision = conv.send(REFINE, send_as=KEEP)
    assert decision.why == "sent as new" and len(fake.calls) == 2


# ---- undo -----------------------------------------------------------------------------------------------------------
def test_undo_restores_exactly(started):
    conv, fake = started(*MERGE_SCRIPT, "phone book")
    turns, messages = list(conv.turns), conv.messages()
    conv.send(REFINE)
    merged_id = conv.turns[-2].id
    assert conv.undo() == REFINE                     # the typed message goes back to the composer
    assert conv.turns == turns and conv.messages() == messages
    assert conv.road(merged_id) == []
    with pytest.raises(ValueError):
        conv.undo()
