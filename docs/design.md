# Design

## The tail merge, step by step

Each call to `Conversation.send(text)` goes through these steps. "The old pair" is the last request and its answer.

0. **Structure rules, by code.** KEEP without asking the model when: merging is off; the message is sent as new;
   it is the first message; the old answer did not finish; the old request or the new message is over 1,500
   characters or holds a code fence. Retyping long text or code into a merged request is slow and corrupts
   silently, so that is left to a later step ("each artifact once").
1. **Decide and merge** (side call 1). The chat's exact messages through the old pair, then one task message:
   is the new message a refinement ("refine") or something else ("new")? If it refines, write both requests as one,
   in the user's voice. Temperature 0, capped length, JSON forced by the server. An unsure or unreadable reply
   means KEEP.
2. **Blind list** (side call 2, without the merged request). From the user's original turns, list each requirement
   that still stands after the new message, each with the exact words that say it. Code keeps only the items whose
   quote is really in the message they name. No items left means KEEP.
3. **Cover** (side call 3). For each requirement: is it in the merged request, and where (exact words)? Code checks
   that those words are there. A miss sends call 1 again with "your rewrite left out: ..."; a second miss means
   KEEP. Words in the merged request that no requirement asks for are counted, not rejected.
4. **Answer.** The chat through the old pair, which the model has already read, plus one message: "My request as
   it now stands: ... Write the complete answer; it replaces your previous one. Keep unchanged everything in it the
   request still wants." The model sees its old answer, so a working program is edited, not rewritten from nothing.
5. **Commit, only on a finished answer.** If the answer ended by itself with some text, the old pair and the typed
   message go to the road and the chat holds the merged request and the new answer, in one transaction. If it was
   cut off, stopped or empty, nothing is merged: the old pair stays and the partial is kept as a plain answer to
   the typed message. If the call fails, nothing changes.
6. **Lost content, by code.** Code blocks, list items and table rows are counted in the old and new answers. A drop
   is reported with the missing pieces, so they can be shown and put back. It is never a reject: the request may
   have asked for less.
7. **The road.** SQLite holds each merge's replaced turns, keyed by the merged request's id, and a log of every
   decision (keep, merge, abandoned, undo) with the side calls' raw answers. The log is labelled data from real use.
   The blind list always reads the original turns, opened through the road all the way down, never an earlier
   merge, so losses cannot add up over a chain.
8. **Undo, tail only.** Put the old pair back exactly, with its own ids, and return the typed message. Older merges
   are not undone; their road can still be read.

## Why tail-only keeps the prompt cache

Local servers such as llama.cpp and Ollama keep the model's reading (the KV cache) of the last prompt. A new
request that starts with the same tokens reuses that reading and only evaluates what is new.

A summarizer that rewrites the start or the middle of a chat changes that prefix, so the next call rereads the
whole chat. Here only the last pair ever changes:

- the three side calls send the chat through the old pair, then a short task, so they share the cached prefix;
- the answer call sends the same prefix, then the merged request;
- after the commit, the next call differs from the cache only from the merged pair onward, which is short.

The cost of a merge is the side calls plus rereading one short pair, not the whole chat. One more rule protects
the cache: keep the context size (`num_ctx` in Ollama) fixed for a chat, because changing it reloads the model.

## Failure modes and their fixes

| Failure | Fix |
|---|---|
| The merged request drops a requirement | Blind list and cover check, one retry, then KEEP |
| The model invents a requirement or a quote | Code drops any item whose quote is not in the message it names |
| The cover call says "covered" when it is not | Its `where` must be found, word for word, in the merged request |
| Losses add up over a chain of merges | The blind list reads the original turns through the road, never a merge |
| The merged answer drops code, a list item or a table row | Lost-content count; reported with the missing pieces |
| The answer is stopped or cut off | No commit; the old pair stays; the partial is a plain answer |
| Long text or code is retyped wrong | Structure rule: over 1,500 characters or a code fence means KEEP |
| Unreadable JSON, an unsure verdict or a failed side call | KEEP |
| A wrong merge | Undo (tail only), or send the message as new |
| A wrong KEEP | Costs tokens only; send the message as a refinement |
| The cache is lost | Side calls and the answer call share the prefix; the context size never changes |

## Artifacts: files at the tail, stubs in the history

The first real demo showed where the context goes: most of it was copies of one 24 KB C++ file, repeated in every
old answer. Merging does not help with that (it replaces a request and its answer, and the answer still holds the
file), and it costs side calls: the merging arm processed 4 times the tokens of the plain one.

The artifacts arm sends each `file:` block in a past answer as a one-line stub, made from the stored text alone, so
a stub never changes once sent and the cached prefix holds. The current files ride on the newest message, once.
That message is the tail and is never cached anyway. What can go wrong:

| Failure | What happens |
|---|---|
| The files outgrow the room | Over 40% of `--ctx`, the largest files are listed by name and size only; the model can `cat` them in a run |
| A command deletes or moves a file | It is left out of "Current files"; its stubs stay, as history |
| A merge drops a file from the answer | On `both`, the file is no longer listed, though it is still on disk; the road keeps the old answer |
| The model copies a stub instead of a file | Nothing is written: a stub is not a `file:` block |

Eyes are separate: a text-only model cannot see what its program drew, so a vision model describes the newest new
or changed picture after each run. Its words go into the computer's message like any output, and a failed look is
said there, never raised.

## What a real test must show

Marks set before any run, on labelled turns (refinements, new requests, chains, planted bad merges):

- at most 5% of new requests are merged, and at least 80% of refinements are;
- no merged request misses a labelled standing requirement, and the check catches at least 18 of 20 planted bad
  merges;
- the next answer, graded blind, is as good or better merged than with the full chat in at least 90% of cases;
- at least 30% fewer tokens in context on refinement runs, and a KEEP sends exactly the bytes a plain chat sends;
- the time a KEEP and a merge add before the first token, reported per model.
