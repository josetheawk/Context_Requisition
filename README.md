# Context Requisition

A chat kept as state, not history.

First posted: https://x.com/awkandtea/status/2133118420442861838

Status: early draft. Tested only against a scripted fake model; not yet measured on a real one.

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

A full-screen terminal chat. By default it is split in two: on the left merging is off (a plain chat), on the
right it is on. Each message goes to both, the left first, then the right, never at once.

```bash
pip install -e ".[tui]"
ln -s "$PWD/.venv/bin/requisition-chat" ~/.local/bin/cr  # a short name (check first that `type cr` finds nothing)
mkdir -p ~/scratch/cr-demo && cd ~/scratch/cr-demo
cr                                                       # split: files go in ./off and ./on
cr --single                                              # one chat, merging on (--off to start with it off)
python -m requisition.tui --help                         # the same program
```

Options: `--model` (default `qwen4-gsq:q3_k`), `--url`, `--openai`, `--ctx` (default 32768, fixed for the whole
chat), `--reserve` (default 2048 tokens kept for each answer), `--dir` (default: the folder you start in),
`--single`, `--off`, `--road`, `--think on|off` (default on).

On start it looks at the folder: an empty one is used as it is; one with other files gets a warning with their
count and first names (continue or quit); `off/` and `on/` left from an earlier session can be continued, or moved
to `.requisition/old-<time>/` to start fresh. Nothing is deleted.

Answers stream in as they are written: the model's thinking in dim text, folded once the answer starts (it is
never put into the chat), then the answer. While the side calls run, the pane says which step is running
("deciding keep or merge…", "checking the merge…").

Across the top, for each side: the context used now (tokens, % of `--ctx`, a bar), the messages (typed, in the
context, on the road), the tokens processed (the side calls included) and the seconds. Both sides take turns on
one model, so each pushes the other's cached prefix out and both pay full prompt processing: compare tokens, not
seconds.

**Out of context.** Before each send, code estimates the prompt: the chat as it now stands plus the new message, at
the server's own tokens per character from the last answer (never less than characters / 4), plus `--reserve`. If
that would pass `--ctx`, the side does not send: it shows OUT OF CONTEXT at message N and takes no more messages,
and the other side carries on alone. A side is also stopped when the server's own counts for a call reach `--ctx`.
This is checked in code because Ollama drops the oldest messages without saying so when a prompt is too long.

**Summary.** Quitting, or Ctrl+S, prints per side the messages typed, the messages in the final context, the turns
merged away, the peak context, the tokens processed, the side calls, the seconds and where it ran out of context.
It is saved as `<dir>/summary.json`.

| Key | What it does |
|---|---|
| Enter | send (on the merging side the model decides: keep or merge) |
| Shift+Enter, or Ctrl+J | a new line (Shift+Enter only in terminals that report it, such as kitty, foot, WezTerm) |
| Ctrl+N | send as a new turn (merging side; the plain side always keeps) |
| Ctrl+R | send as a refinement (merging side) |
| Ctrl+B | undo the last merge (merging side); the message goes back to the input and the next send goes to that side alone |
| Ctrl+T | show exactly what the model gets, for each side |
| Ctrl+O | merging on or off from the next send (merging side) |
| Ctrl+S | the summary |
| Ctrl+X | stop: the answer being written is dropped, and nothing in the chat changes |
| Ctrl+Q | quit, with the summary |

In the road box, Enter on a merge shows the turns it took out.

**Files.** The model may write files: it answers with a fenced block whose info string is `file:` and a relative
path. Code writes it (`src/requisition/sandbox.py`) and never runs anything. The rules, enforced in code:

- only inside the side's folder (`--dir`, or `<dir>/off` and `<dir>/on`) and its subfolders; a side never writes
  into the other side's folder;
- no absolute paths; the path is resolved and must stay inside; a symlink anywhere on the way that leads outside
  is rejected;
- nothing inside `.git`, `.venv` or `.requisition`;
- at most 1 MB per file and 20 files per answer; a block cut off before its closing fence is not written;
- before a file is overwritten, the old one is copied to `<folder>/.requisition/history/<time>/<path>`.

A rejected write is listed under "Files written" with the reason. The merged-away turns are kept in
`<folder>/.requisition/road.db`.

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
| `src/requisition/tui.py` | The terminal chat (`requisition-chat`), split or single, built on Textual |
| `tests/` | pytest with a scripted fake model: no network, no GPU |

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
