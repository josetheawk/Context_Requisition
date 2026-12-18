"""The jail, run for real: bubblewrap and g++ on the CPU. No model is involved."""
import os
import shutil
from pathlib import Path

import pytest

from requisition.jail import available, run

pytestmark = pytest.mark.skipif(not (shutil.which("g++") and available()),
                                reason="needs g++ and a working jail (bwrap, prlimit, systemd-run --user)")


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    return root


def test_hello_world_compiles_and_runs(work):
    (work / "hello.cpp").write_text('#include <iostream>\nint main() { std::cout << "hello\\n"; }\n')
    ran = run(work, "g++ hello.cpp -o hello && ./hello")
    assert ran.code == 0 and ran.output == "hello\n"
    assert (work / "hello").exists()                     # what it builds stays in the folder


def test_a_compile_error_comes_back_with_its_text(work):
    (work / "bad.cpp").write_text("int main() { return nope; }\n")
    ran = run(work, "g++ bad.cpp -o bad")
    assert ran.code != 0 and "nope" in ran.output and "error" in ran.output


def test_an_endless_loop_is_killed_at_the_timeout(work):
    ran = run(work, "while :; do :; done", timeout=1)
    assert ran.code is None and "timed out" in ran.note and ran.seconds < 5


def test_no_network(work):
    ran = run(work, "curl -sS -m 3 http://1.1.1.1/")
    assert ran.code != 0


def test_nothing_outside_the_folder_is_visible(work, tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    ssh = Path.home() / ".ssh"
    ran = run(work, f"cat {tmp_path / 'secret.txt'}; ls {ssh}; ls {Path.home()}; cat ../secret.txt")
    assert "secret" not in ran.output.replace("secret.txt", "") and ran.code != 0


def test_nothing_outside_the_folder_is_written(work, tmp_path):
    ran = run(work, f"touch /usr/x; echo x > {tmp_path / 'out.txt'}; echo x > ../out.txt; ls /")
    assert not (tmp_path / "out.txt").exists() and "Read-only" in ran.output


def test_the_road_and_cr_md_are_read_only(work):
    (work / "CR.md").write_text("rules\n")
    (work / ".requisition").mkdir()
    ran = run(work, "echo x >> CR.md; touch .requisition/x; rm -f CR.md")
    assert (work / "CR.md").read_text() == "rules\n" and not (work / ".requisition/x").exists()
    assert ran.code != 0


def test_a_fork_bomb_is_contained(work):
    ran = run(work, ":(){ :|:& };:", timeout=3)
    assert ran.seconds < 10                               # it came back; the scope capped the processes


def test_huge_output_keeps_its_head_and_tail(work):
    ran = run(work, "echo FIRST; head -c 50000000 /dev/zero | tr '\\0' 'x'; echo; echo LAST", max_output=1000)
    assert ran.output.startswith("FIRST") and ran.output.rstrip().endswith("LAST")
    assert len(ran.output) < 1200 and "bytes cut" in ran.output and "output cut" in ran.note


@pytest.mark.skipif(os.environ.get("CR_TEST_OOM") != "1",
                    reason="set CR_TEST_OOM=1: hitting the cap shows a desktop notice (systemd-oomd)")
def test_memory_is_capped(work):
    ran = run(work, "python3 -c 'x = bytearray(3 * 1024**3)'", timeout=20)
    assert ran.code != 0
