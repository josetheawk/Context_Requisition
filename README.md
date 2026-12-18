# Context Requisition

A chat kept as state, not history.

First posted: https://x.com/awkandtea/status/2133118420442861838

Status: early draft. Tested against a scripted fake model; one real demo so far (see "What it costs").

## What it is

Most chat programs send the model the whole log on every turn. When you refine one thing over several turns
("Explain DNS", "what about recursive resolvers?", "simpler, please"), the model rereads every version and has to
work out what you want now from a pile of corrections. Small local models do this badly, and every old version
costs tokens.

Context Requisition rewrites a run of refinements into one request and one answer: the request as it now stands
and the answer as it now stands. The turns it replaces are kept on disk ("the road"), so nothing is lost. They are
only kept out of the context.

Only the tail ever changes. Each new message either **KEEPs** the last pair (it asks for something new, so the pair
stays as it is) or **MERGEs** with it (it refines the same thing, so the two requests become one and one new answer
takes the place of the old). The merge is decided before the answer is written, so everything before the last
pair stays byte for byte the same and the model's cached prefix stays valid.

The model decides what words mean. Code checks only what it can check exactly: that quoted words are really
there, and counts. When anything is in doubt, it keeps.

The rules: [docs/idea.md](docs/idea.md). How it works and how it fails: [docs/design.md](docs/design.md).

## Quick start

```bash
git clone https://github.com/josetheawk/Context_Requisition
cd Context_Requisition
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

```python
from requisition import Conversation, OllamaBackend, Road

chat = Conversation(OllamaBackend("your-model", options={"num_ctx": 8192}), road=Road("chat.db"))

answer, decision = chat.send("Explain DNS")
answer, decision = chat.send("Make it simpler, for a child")
print(decision.action, decision.why)   # "merge", or "keep" and why
print(chat.messages())                 # what the model gets on the next turn
print(chat.road(chat.turns[-2].id))    # the turns the last merge replaced
chat.undo()                            # put the last pair back; returns the typed message
```

`chat.send(text, send_as="keep")` or `send_as="merge"` overrides the model's verdict. A forced merge is still
written and checked.

Any server with an OpenAI-compatible API works too:

```python
from requisition import OpenAICompatBackend

backend = OpenAICompatBackend("your-model", url="http://127.0.0.1:8080/v1")
```

"OpenAI-compatible" means the common chat API format that Ollama, llama.cpp and others speak; nothing is sent to
OpenAI.

## Try it

A full-screen terminal chat that runs the same chat in up to four arms side by side (`--arms`, default
`off,on,art`):

| Arm | What is sent to the model |
|---|---|
| `off` | a plain chat: every message is a new turn |
| `on` | merging: a follow-up that refines the last request is merged with it into one request and one answer |
| `art` | artifacts: code lives in files, not in the chat (below) |
| `both` | merging and artifacts |

Each message goes to every arm, one after the other, never at once. Each arm has its own folder (`off/`, `on/`,
`art/`, `both/`), its own jail and, in auto mode, its own simulated user.

```bash
pip install -e ".[tui]"
ln -s "$PWD/.venv/bin/requisition-chat" ~/.local/bin/cr  # a short name (check first that `type cr` finds nothing)
mkdir -p ~/scratch/cr-demo && cd ~/scratch/cr-demo
cr                                                       # off, on and art: files go in ./off, ./on, ./art
cr --arms off,on,art,both --eyes glm-4.6v-flash:q4_k_m   # four arms, and a vision model looks at the pictures
cr --single                                              # one chat, merging on (--off to start with it off)
python -m requisition.tui --help                         # the same program
```

Options: `--model` (default `qwen4-gsq:q3_k`), `--url`, `--openai`, `--ctx` (default 32768, fixed for the whole
chat), `--reserve` (default 2048 tokens kept for each answer), `--dir` (default: the folder you start in),
`--arms` (default `off,on,art`), `--single`, `--off`, `--road`, `--think on|off` (default on), `--no-run`,
`--run-timeout` (default 30 s), `--max-steps` (default 8), `--auto GOAL`, `--minutes` (default 60), `--eyes MODEL`
(default none).

On start it looks at the folder: an empty one is used as it is; one with other files gets a warning with their
count and first names (continue or quit); arm folders left from an earlier session can be continued, or moved
to `.requisition/old-<time>/` to start fresh. Nothing is deleted.

Answers stream in as they are written: the model's thinking in dim text, folded once the answer starts (it is
never put into the chat), then the answer. While the side calls run, the pane says which step is running
("deciding keep or merge…", "checking the merge…").

Across the top, one line per arm, starting with its name and a 10-character bar (`art  ████░░░░░░  41% …`): the
context used now (% of `--ctx`, tokens), the messages (typed, in the context, on the road), the tokens processed
(the side calls included), the side calls, the seconds, the runs, and OUT OF CONTEXT or GOAL DONE when they
happen. The arms take turns on one model, so each pushes the others' cached prefix out and all pay full prompt
processing: compare tokens, not seconds.

**Out of context.** Before each send, code estimates the prompt: the chat as it now stands plus the new message, at
the server's own tokens per character from the last answer (never less than characters / 4), plus `--reserve`. If
that would pass `--ctx`, the arm does not send: it shows OUT OF CONTEXT at message N and takes no more messages,
and the other arms carry on. An arm is also stopped when the server's own counts for a call reach `--ctx`.
This is checked in code because Ollama drops the oldest messages without saying so when a prompt is too long.

**Summary.** Quitting, or Ctrl+S, prints per arm the messages typed, the messages in the final context, the turns
merged away, the peak context, the tokens processed, the side calls, the seconds, where it ran out of context, the
file bytes the stubs kept out (artifact arms), the pictures made, the newest picture and the eyes calls. It is
saved as `<dir>/summary.json`, the newest picture with its full path.

**Artifacts.** In a plain chat every old answer is sent again on every call, so a file the model rewrote five times
is in the context five times. On `art` and `both`, each `file:` block in a past answer is sent as one line,
`[wrote island.cpp, 23,920 bytes; its current version is under "Current files"]`, and the newest message (yours or
the computer's) carries the current contents of the files the model wrote, once, under "Current files". That
message is the tail, so the prefix the server has cached stays the same. The files get at most 40% of `--ctx`; over
that, the largest are listed by name and size only. Only what is sent changes: the stored turns and the road keep
the whole answers, and merging (on `both`) works on the stubbed text (`src/requisition/artifacts.py`).

**Eyes.** The models tried so far are text-only, so a model cannot see the pictures its program draws: a black or
broken image looks like success. With `--eyes MODEL`, after each command run code finds the picture files (ppm,
pgm, png, bmp, tga) in the arm's folder that are new or changed, converts the newest to a PNG at most 1024 px wide
(Pillow), and asks that vision model, in the same Ollama, to describe it in at most 4 sentences and to say if it
looks broken or empty. The computer's message then says `The picture island.ppm shows: …`, and the simulated user
reads it too, so every arm gets the same feedback. A failed look is said in the message and the run goes on. Eyes
calls and seconds are counted apart from each arm's tokens. Ollama swaps the models on the card by itself.

**What it costs.** The first real demo (a C++ low-poly island, 32K context, thinking off, two arms): the plain arm
ran out of context at its 2nd message (minute 23); the merging arm merged 3 turns and peaked at 89%, but processed
4 times the tokens (366K against 92K) through 15 side calls. Merging is not free: each decision is a side call
that rereads the chat. In both arms most of the context was copies of one 24 KB C++ file in old answers, which is
what the artifacts arm is for.

| Key | What it does |
|---|---|
| Enter | send (on the merging arms the model decides: keep or merge) |
| Shift+Enter, or Ctrl+J | a new line (Shift+Enter only in terminals that report it, such as kitty, foot, WezTerm) |
| Ctrl+N | send as a new turn (merging arms; the others always keep) |
| Ctrl+R | send as a refinement (merging arms) |
| Ctrl+B | undo the last merge (the last merging arm); the message goes back to the input and the next send goes to that arm alone |
| Ctrl+T | show what the model gets, for each arm (the history; the current files are added to the next message) |
| Ctrl+O | merging on or off from the next send (the last merging arm) |
| Ctrl+S | the summary |
| Ctrl+X | stop: the answer being written is dropped, a running command is killed, auto mode ends; nothing in the chat changes |
| Ctrl+G | auto mode: asks for the goal |
| Ctrl+Q | quit, with the summary |

In the road box, Enter on a merge shows the turns it took out.

**Files.** The model may write files: it answers with a fenced block whose info string is `file:` and a relative
path. Code writes it (`src/requisition/sandbox.py`) and never runs anything. The rules, enforced in code:

- only inside the arm's folder (`--dir`, or `<dir>/<arm>`) and its subfolders; an arm never writes into another
  arm's folder;
- no absolute paths; the path is resolved and must stay inside; a symlink anywhere on the way that leads outside
  is rejected;
- nothing inside `.git`, `.venv` or `.requisition`;
- at most 1 MB per file and 20 files per answer; a block cut off before its closing fence is not written;
- before a file is overwritten, the old one is copied to `<folder>/.requisition/history/<time>/<path>`.

- `CR.md` is never written, at any depth.

A rejected write is listed under "Files written" with the reason. The merged-away turns are kept in
`<folder>/.requisition/road.db`.

**Commands.** The model may also put shell commands in a fenced block whose info string is `run`, after its `file:`
blocks. Code writes the files, then runs each `run` block as a shell script in a jail (`src/requisition/jail.py`):

```
systemd-run --user --scope --quiet -p MemoryMax=2G -p MemorySwapMax=0 -p TasksMax=128 --
  prlimit --fsize=100000000 --
  bwrap --unshare-all --die-with-parent --new-session --ro-bind /usr /usr
    --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/sbin /sbin
    --ro-bind /etc/ld.so.cache ... --ro-bind /etc/alternatives ... --ro-bind /etc/localtime ...
    --proc /proc --dev /dev --tmpfs /tmp --bind <folder> /work
    --ro-bind <folder>/.requisition /work/.requisition   (and CR.md, .git, .venv when there)
    --chdir /work --clearenv --setenv PATH /usr/bin --setenv HOME /work --setenv TMPDIR /tmp --setenv LANG C.UTF-8
    /bin/sh -c <the block>
```

The jail sees its folder at /work and nothing else of the home folder, has no network, and is killed (the whole
process group) after `--run-timeout`. Output is kept to 8 KB, its head and its tail. Memory is capped at 2 GB, the
processes at 128 (a fork bomb stops there), a file at 100 MB. A program that hits the memory cap may show a
"Memory Shortage Avoided" notice on the desktop (systemd-oomd); that is the cap working. The jail's tests run it for
real (g++, curl, ~/.ssh, a fork bomb, huge output); the memory one runs only with `CR_TEST_OOM=1`, for that notice.

The results (each command, its exit code, its output) go back to the model as a message from "the computer", and
it goes round again until it answers with no `run` block, after `--max-steps`, or on Ctrl+X. The message is cut to
fit under 1,400 characters (the picture's description included) and holds no ``` fence, so on the merging arms it
goes through the normal keep-or-merge
decision: a compile error after a request is a refinement of it, and the failure becomes a constraint of the merged
request.

**Auto mode.** `--auto "goal"`, a `GOAL.md` in the folder, or Ctrl+G. Each arm gets a simulated user: the same
model, with a fresh context each turn, that sees only the goal, that arm's files, its last answer, its last run
results and what the eyes saw, and answers `{"done": ..., "message": ...}`. The arms take turns until all are done
or out of context, after `--minutes`, or on Ctrl+X. Its calls and tokens are counted on their own tracker line,
apart from each arm's context, and the summary adds the runs, when each arm finished or ran out, and whether the
goal was reported done.

**CR.md.** Standing instructions, like CLAUDE.md. If the start folder has a `CR.md`, its text is added to the
system prompt of every arm and of the simulated users, and each pane shows "CR.md loaded (N lines)". For example:

```markdown
## Results so far

Two tests on one local model (qwen4-gsq, a 3-bit Qwen4 35B-A3B, 32K context, thinking off), every arm driven by
a simulated user toward the same goal. One run per arm, so differences of a point or two are noise.

**The island (C++, 4 arms, 12-18).** Goal: a low-poly 3D island in C++ with a waterfall, a house, a palm tree and
seagulls; the program saves a picture and a vision model describes it back.

| Arm | Ran out of context | Build-and-run steps | Pictures | Last picture |
|---|---|---|---|---|
| plain | minute 12 | 3 | 1 | small island, house, palm, gulls |
| merging | minute 28 | 3 | 2 | broken: pieces floating |
| files kept current | minute 113 | 6 | 5 | two islands, palms, house, gulls |
| both | minute 145 | 19 | 9 | island with beach, palms, house, gulls, a boat |

None drew a waterfall. "Both" lasted 12 times as long as plain and processed 9 times the tokens (710K against
77K). Merging alone barely helped, because each reply carried the whole C++ file; keeping files current is what
frees that room.

![The four arms' last pictures: plain, merging, files kept current, both](docs/results/2026-12-18-island-four-arms.png)

**The thesis (reading, 4 arms, 12-18).** Goal: a thesis on why some JWST "little red dots" are nitrogen-rich, from
30 arXiv papers of Sept-Dec 2026 (2.9 MB, about 25 times the window), read through commands that show about 1,400
characters a turn. Run B added one paper that answers the question (arXiv 2612.08195); a control had no papers.
Graded blind by a separate model that checked 8 cited claims per thesis against the papers. Marks were written
before the runs.

| Arm | Quality, without / with the answer paper (of 10) | Found and used the answer paper |
|---|---|---|
| plain | 6 / 8 | yes |
| merging | 5 / 8 | yes |
| files kept current | 6 / 3 | no: wrote the thesis before reading, cited 5 papers it did not have |
| both | 6 / 7 | yes |
| no papers | 3 | never names the answer |

Here the features did not help. Each turn added little text, so the plain chat filled slowly; the merging arms
spent 3 to 4 times the tokens on side calls and ran out of context first. The pre-registered marks failed ("plain
runs out first") or were killed ("both scores 2 points above plain"). The "files kept current" failure in run B is
an open fault.

So far: merging plus files kept current helps when replies carry big files (code), and costs more than it saves
when the work is reading in small pieces. Full numbers: [docs/results/2026-12-18-thesis.md](docs/results/2026-12-18-thesis.md).

# Project rules
- C++20, one file per class, no exceptions.
- Build with: g++ -std=c++20 -Wall -Wextra -O2
- Every program prints a one-line summary of what it did.
```

## Layout

| File | What it does |
|---|---|
| `src/requisition/core.py` | `Conversation`: structure rules, KEEP or MERGE, the answer call, commit, undo |
| `src/requisition/decide.py` | The three side calls (decide and merge, blind list, cover) and their code checks |
| `src/requisition/checks.py` | Text compared as text; what a new answer dropped (code blocks, list items, table rows) |
| `src/requisition/road.py` | SQLite: the replaced turns and a log of every decision |
| `src/requisition/backends/` | Ollama (`/api/chat`) and OpenAI-compatible (`/v1/chat/completions`), plain httpx |
| `src/requisition/meter.py` | Counts every call to the model, side calls included: tokens, seconds, context used |
| `src/requisition/sandbox.py` | Finds the `file:` blocks in an answer and writes them, only inside one folder |
| `src/requisition/artifacts.py` | The artifacts arm: file blocks sent as stubs, the current files at the tail |
| `src/requisition/jail.py` | Runs the model's commands in bubblewrap inside a systemd scope |
| `src/requisition/eyes.py` | Finds the pictures a run made and has a vision model describe the newest |
| `src/requisition/session.py` | One arm without the screen: its chat, folder, runs, simulated user, tracker line |
| `src/requisition/tui.py` | The terminal chat (`requisition-chat`), arms side by side or single, built on Textual |
| `tests/` | pytest with a scripted fake model and fake eyes: no network, no GPU; the jail tests run it for real and skip where it cannot run |

In this draft the chat itself lives in memory; the road and the decisions log are on disk.

## Next

- An OpenAI-compatible proxy, so any chat app can use this by changing its base URL.
- A benchmark: two runs of one hour each with a local Qwen model, the feature on and off, 3 runs per arm. The task
  is a simulator of a web service under load (arrivals, queues, timeouts, retries with backoff, a circuit breaker,
  p50/p99 latency, autoscaling). A model plays the user from a fixed goal list and sees only which goals fail;
  hidden tests check the simulator against queueing theory (Little's law, the single-server mean wait, request
  conservation). Scored on goals met over time, tokens in context and time.

## License

MIT
