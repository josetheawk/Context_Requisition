# The idea

A chat is not a log. A run of turns that refine one thing is two messages: the request as it now stands and the
answer as it now stands.

"Explain DNS" + "what about recursive resolvers?" + "explain that more simply" becomes "Explain DNS and recursive
resolvers, simply" and one simple answer that covers both. The turns are not glued together. They are rewritten,
so what each side is getting at is kept whole and only the road there goes.

**Why.** A local model has a small context window and rereads every token of the chat on a cold start. A chat
that refines one program four times carries the program four times. Condensing keeps the window for what
matters, and the model answers the request as it now stands instead of rebuilding it from a history of
corrections, which small models do badly.

## The rules

1. **Failures become constraints**, so nothing learned is lost. "Explain it more simply" becomes "simply" in the
   request; "v1 ran too slowly" becomes "must run fast".
2. **The road is kept outside the context.** The replaced turns go to disk, shown when asked, for either side or
   both.
3. **A new direction is a new message**, not an edit ("forget DNS, explain TLS"). Whether a message refines or
   starts something new is the model's call.
4. **The merge is checked by reading, not by word lists.** A blind reader lists what the original turns asked for,
   with quotes, and the merged request must hold each item. A missing requirement means the merge is redone once,
   then dropped.
5. **Tail only.** On every turn, the last pair and the new message are either kept (the pair is frozen and a new
   pair starts) or merged. Only the last pair ever changes, so the model's cached reading of everything before it
   stays good.
6. **Decided before the answer is written**, so the model writes the merged answer once, with no rewrite pass.
7. **When in doubt, keep.** A wrong keep costs some tokens. A wrong merge loses what the user asked for.

## Later

**Each artifact once.** Code, an essay or a pasted log is kept in context only at its latest version. Older
messages keep a one-line stand-in ("game.py v2, replaced by v4 below: sound added"); every version stays on disk,
so "go back to v2" loads it again.
