from requisition.checks import lost, pieces
from requisition.decide import quoted, standing

OLD = """Steps:
- open the file
- read it
- close it

```python
def f():
    return 1
```

| a | b |
|---|---|
| 1 | 2 |
| 3 | 4 |
"""


def test_pieces_are_counted():
    found = pieces(OLD)
    assert len(found["code"]) == 1
    assert found["list"] == ["- open the file", "- read it", "- close it"]
    assert found["table"] == ["| a | b |", "| 1 | 2 |", "| 3 | 4 |"]     # the |---| rule is not a row


def test_list_inside_code_is_not_a_list_item():
    assert pieces("```\n- x\n```")["list"] == []


def test_lost_names_the_dropped_pieces():
    new = OLD.replace("- read it\n", "").replace("| 3 | 4 |\n", "")
    assert lost(OLD, new) == [
        {"kind": "list", "old": 3, "new": 2, "missing": ["- read it"]},
        {"kind": "table", "old": 3, "new": 2, "missing": ["| 3 | 4 |"]},
    ]


def test_lost_code_block():
    out = lost(OLD, OLD.split("```python")[0])
    assert [(x["kind"], x["old"], x["new"]) for x in out] == [("code", 1, 0), ("table", 3, 0)]


def test_nothing_lost_when_counts_hold():
    assert lost(OLD, OLD + "\n- one more\n") == []


def test_quotes_are_checked_letter_for_letter():
    assert quoted('"for a\n child."', "Make it simpler, for a child")
    assert not quoted("for children", "Make it simpler, for a child")
    assert not quoted("", "anything")


def test_standing_drops_bad_message_numbers():
    got = {"items": [{"need": "a", "from": 0, "quote": "x"}, {"need": "b", "from": True, "quote": "x"},
                     {"need": "c", "from": 1, "quote": "x"}]}
    assert [i["need"] for i in standing(got, ["x"])] == ["c"]
