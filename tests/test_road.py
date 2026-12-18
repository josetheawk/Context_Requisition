from conftest import FIRST, FIRST_ANSWER, MERGE_SCRIPT, MERGED, REFINE

from requisition import Road


def test_road_and_log_survive_reopening(started, tmp_path):
    path = str(tmp_path / "road.db")
    conv, fake = started(*MERGE_SCRIPT, "phone book", road=Road(path))
    conv.send(REFINE)
    merged_id = conv.turns[-2].id
    conv.store.close()

    road = Road(path)
    assert [(t.role, t.content) for t in road.turns("chat", merged_id)] == [
        ("user", FIRST), ("assistant", FIRST_ANSWER), ("user", REFINE)]
    log = road.decisions("chat")
    assert [d["kind"] for d in log] == ["keep", "merge"]
    assert log[1]["request"] == MERGED
    assert [c["call"] for c in log[1]["calls"]] == ["decide", "list", "cover"]


def test_undo_is_logged_and_clears_the_road(started):
    conv, fake = started(*MERGE_SCRIPT, "phone book")
    conv.send(REFINE)
    merged_id = conv.turns[-2].id
    conv.undo()
    assert conv.store.turns("chat", merged_id) == []
    assert conv.store.decisions("chat")[-1]["kind"] == "undo"
