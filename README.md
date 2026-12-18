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

## Layout

| File | What it does |
|---|---|
| `src/requisition/core.py` | `Conversation`: structure rules, KEEP or MERGE, the answer call, commit, undo |
| `src/requisition/decide.py` | The three side calls (decide and merge, blind list, cover) and their code checks |
| `src/requisition/checks.py` | Text compared as text; what a new answer dropped (code blocks, list items, table rows) |
| `src/requisition/road.py` | SQLite: the replaced turns and a log of every decision |
| `src/requisition/backends/` | Ollama (`/api/chat`) and OpenAI-compatible (`/v1/chat/completions`), plain httpx |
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
