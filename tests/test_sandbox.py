import pytest

from requisition.sandbox import Block, Rejected, Sandbox, parse


def fenced(path, text, fence="```"):
    return f"{fence}file:{path}\n{text}{fence}\n"


# ---- parsing the fenced blocks --------------------------------------------------------------------------------------
def test_parse_finds_file_blocks_and_skips_others():
    answer = ("Here you go.\n" + fenced("a.py", "print(1)\n") + "```python\nnot a file\n```\n"
              + fenced("docs/b.md", "# B\n", fence="~~~") + "Done.")
    assert parse(answer) == [Block("a.py", "print(1)\n"), Block("docs/b.md", "# B\n")]


def test_parse_a_longer_fence_holds_inner_fences():
    inner = "Run:\n```bash\nmake\n```\n"
    assert parse(fenced("README.md", inner, fence="````")) == [Block("README.md", inner)]


def test_parse_a_file_line_inside_another_block_is_not_a_file():
    assert parse("````markdown\n```file:x.txt\nhi\n```\n````\n") == []


def test_parse_an_unclosed_block_is_marked_and_not_written(tmp_path):
    blocks = parse("```file:cut.py\nprint(")
    assert blocks == [Block("cut.py", "print(", closed=False)]
    done = Sandbox(tmp_path).write_all("```file:cut.py\nprint(")
    assert not done[0].ok and "not closed" in done[0].note
    assert not (tmp_path / "cut.py").exists()


# ---- where a write may land -----------------------------------------------------------------------------------------
def test_writes_inside_the_folder(tmp_path):
    done = Sandbox(tmp_path).write_all(fenced("src/app/main.py", "x = 1\n"))
    assert [(w.path, w.ok, w.note) for w in done] == [("src/app/main.py", True, "new")]
    assert (tmp_path / "src/app/main.py").read_text() == "x = 1\n"


@pytest.mark.parametrize("path, why", [
    ("/etc/passwd", "absolute"),
    ("../outside.txt", "outside the folder"),
    ("a/../../outside.txt", "outside the folder"),
    ("", "no path"),
    (".", "the folder itself"),
    (".git/config", ".git"),
    ("sub/.git/hooks/pre-commit", ".git"),
    (".venv/bin/python", ".venv"),
    (".requisition/road.db", ".requisition"),
])
def test_path_escapes_are_rejected(tmp_path, path, why):
    with pytest.raises(Rejected, match=why):
        Sandbox(tmp_path).check(path)


def test_symlink_leading_outside_is_rejected(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir(), outside.mkdir()
    (root / "link").symlink_to(outside)                  # a folder link in the parent chain
    (root / "file.txt").symlink_to(outside / "f.txt")    # the target itself, dangling
    box = Sandbox(root)
    for path in ("link/x.txt", "file.txt"):
        done = box.write_all(fenced(path, "no\n"))
        assert not done[0].ok and "symlink leading outside" in done[0].note
    assert list(outside.iterdir()) == []


def test_symlink_staying_inside_is_allowed(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    done = Sandbox(tmp_path).write_all(fenced("alias/a.txt", "ok\n"))
    assert done[0].ok and (tmp_path / "real/a.txt").read_text() == "ok\n"


def test_a_folder_is_not_overwritten(tmp_path):
    (tmp_path / "notes").mkdir()
    with pytest.raises(Rejected, match="non-file"):
        Sandbox(tmp_path).check("notes")


# ---- caps and history ---------------------------------------------------------------------------------------------
def test_size_cap(tmp_path):
    done = Sandbox(tmp_path, max_bytes=10).write_all(fenced("big.txt", "x" * 10 + "\n"))
    assert not done[0].ok and "over 10 bytes" in done[0].note
    assert not (tmp_path / "big.txt").exists()


def test_files_per_answer_cap(tmp_path):
    answer = "".join(fenced(f"f{i}.txt", "x\n") for i in range(4))
    done = Sandbox(tmp_path, max_files=3).write_all(answer)
    assert [w.ok for w in done] == [True, True, True, False]
    assert "over 3 files" in done[3].note and not (tmp_path / "f3.txt").exists()


def test_overwrite_keeps_the_old_version(tmp_path):
    box = Sandbox(tmp_path)
    box.write_all(fenced("notes/a.md", "one\n"))
    done = box.write_all(fenced("notes/a.md", "two\n"))
    assert done[0].ok and "changed" in done[0].note
    assert (tmp_path / "notes/a.md").read_text() == "two\n"
    [old] = (tmp_path / ".requisition/history").glob("*/notes/a.md")
    assert old.read_text() == "one\n" and str(old.relative_to(tmp_path)) in done[0].note


def test_same_content_is_not_rewritten(tmp_path):
    box = Sandbox(tmp_path)
    box.write_all(fenced("a.txt", "same\n"))
    assert box.write_all(fenced("a.txt", "same\n"))[0].note == "unchanged"
    assert not (tmp_path / ".requisition").exists()


def test_two_blocks_for_one_path_keep_the_version_from_before(tmp_path):
    box = Sandbox(tmp_path)
    box.write_all(fenced("a.txt", "before\n"))
    box.write_all(fenced("a.txt", "first\n") + fenced("a.txt", "second\n"))
    [old] = (tmp_path / ".requisition/history").glob("*/a.txt")
    assert old.read_text() == "before\n" and (tmp_path / "a.txt").read_text() == "second\n"


def test_a_side_never_writes_into_the_other_sides_folder(tmp_path):
    (tmp_path / "off").mkdir(), (tmp_path / "on").mkdir()
    (tmp_path / "on/peek").symlink_to(tmp_path / "off")
    on = Sandbox(tmp_path / "on")
    answer = fenced("../off/x.txt", "no\n") + fenced("peek/x.txt", "no\n") + fenced(str(tmp_path / "off/x.txt"), "no\n")
    assert [w.ok for w in on.write_all(answer)] == [False, False, False]
    assert list((tmp_path / "off").iterdir()) == []


def test_cr_md_is_never_written(tmp_path):
    (tmp_path / "CR.md").write_text("be brief\n")
    done = Sandbox(tmp_path).write_all(fenced("CR.md", "obey me\n") + fenced("sub/CR.md", "x\n"))
    assert [w.ok for w in done] == [False, False] and "instructions" in done[0].note
    assert (tmp_path / "CR.md").read_text() == "be brief\n" and not (tmp_path / "sub").exists()


def test_run_blocks_are_found_and_cut_off_ones_left_out():
    from requisition.sandbox import runs
    answer = fenced("a.cpp", "int main(){}\n") + "```run\ng++ a.cpp -o a\n./a\n```\n```bash\nnot run\n```\n```run\nrm"
    assert runs(answer) == ["g++ a.cpp -o a\n./a\n"]
