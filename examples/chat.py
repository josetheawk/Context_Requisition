"""Try Context Requisition in a terminal: a plain chat with a local model that shows, after every answer, whether
your message was kept as a new turn or merged into the last one, and how much context that saved.

    python examples/chat.py --model qwen4-gsq:q3_k            # merging on
    python examples/chat.py --model qwen4-gsq:q3_k --off      # the same chat with merging off, to compare

Commands: /new <text> sends as a new turn; /merge <text> sends as a refinement; /undo puts the last merge back;
/state prints exactly what the model sees; /quit. Needs a model server (Ollama by default) on --url.
"""
import argparse
import sys

from requisition import MERGE, Conversation, OllamaBackend, OpenAICompatBackend, Road

DIM, BOLD, END = "\033[2m", "\033[1m", "\033[0m"


def tokens(chars: int) -> int:
    return chars // 4                     # a rough guide; the model's own count differs a little


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--openai", action="store_true", help="the server speaks the OpenAI chat API (llama.cpp, vLLM, ...)")
    ap.add_argument("--ctx", type=int, default=32768, help="context size, kept fixed for the whole chat")
    ap.add_argument("--off", action="store_true", help="merging off: every message is a new turn")
    ap.add_argument("--road", default=":memory:", help="a file to keep the merged-away turns in")
    a = ap.parse_args()

    backend = (OpenAICompatBackend(a.model, a.url) if a.openai
               else OllamaBackend(a.model, a.url, options={"num_ctx": a.ctx}))
    conv = Conversation(backend, road=Road(a.road), merging=not a.off)
    typed = 0                             # everything you typed and every answer, as if nothing were merged
    print(f"{DIM}Chatting with {a.model}; merging {'off' if a.off else 'on'}. /new, /merge, /undo, /state, /quit{END}")
    while True:
        try:
            text = input(f"{BOLD}you>{END} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/state":
            for m in conv.messages():
                print(f"{DIM}[{m['role']}]{END} {m['content']}\n")
            continue
        if text == "/undo":
            try:
                back = conv.undo()
                print(f"{DIM}Merge undone; your message was: {back}{END}")
            except Exception as e:
                print(f"{DIM}Nothing to undo: {e}{END}")
            continue
        send_as = None
        for cmd, how in (("/new ", "keep"), ("/merge ", "merge")):
            if text.startswith(cmd):
                send_as, text = how, text[len(cmd):]
        print(f"{DIM}...{END}", end="\r", flush=True)
        try:
            answer, d = conv.send(text, send_as=send_as)
        except Exception as e:
            print(f"{DIM}The model server did not answer: {e}{END}")
            continue
        typed += len(text) + len(answer)
        print(f"{BOLD}ai>{END} {answer}\n")
        if d.action == MERGE:
            print(f"{DIM}MERGED into one request: {d.request}{END}")
            if d.lost:
                print(f"{DIM}The new answer dropped: {d.lost} (the earlier answer is in the road){END}")
        else:
            print(f"{DIM}KEPT as a new turn: {d.why}{END}")
        sent = sum(len(m["content"]) for m in conv.messages())
        print(f"{DIM}Context now about {tokens(sent):,} tokens; the full history would be about {tokens(typed):,}.{END}\n")


if __name__ == "__main__":
    sys.exit(main())
