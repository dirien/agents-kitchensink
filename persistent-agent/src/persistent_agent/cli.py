"""Command line surface.

The CLI calls ``AgentService`` directly, not the HTTP app. It shares thread
state with the webhook through the same data directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from persistent_agent.config import Settings
from persistent_agent.context import ThreadType
from persistent_agent.service import AgentService, ThreadMessage
from persistent_agent.tracing import Step

SURFACE = "cli"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="persistent-agent", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    thread = commands.add_parser("thread", help="Create, list, and show threads.")
    thread_commands = thread.add_subparsers(dest="action", required=True)
    create = thread_commands.add_parser("create", help="Create a thread.")
    create.add_argument("--type", choices=[t.value for t in ThreadType], default="shared")
    create.add_argument("--owner", help="Owner of a direct thread.")
    create.add_argument("--title")
    create.add_argument("--id", dest="thread_id", help="Optional thread id.")
    thread_commands.add_parser("list", help="List threads.")
    show = thread_commands.add_parser("show", help="Print the history of a thread.")
    show.add_argument("thread_id")
    show.add_argument("--tools", action="store_true", help="Include tool calls and results.")

    send = commands.add_parser("send", help="Send one message and print the reply.")
    send.add_argument("thread_id")
    send.add_argument("--as", dest="sender", required=True, help="Sender user id.")
    send.add_argument("text", nargs="+")

    chat = commands.add_parser("chat", help="Chat interactively in a thread.")
    chat.add_argument("thread_id")
    chat.add_argument("--as", dest="sender", required=True, help="Sender user id.")

    trace = commands.add_parser("trace", help="Inspect traces and attach feedback.")
    trace_commands = trace.add_subparsers(dest="action", required=True)
    trace_list = trace_commands.add_parser("list", help="List traces, newest first.")
    trace_list.add_argument("--thread", dest="thread_id")
    trace_show = trace_commands.add_parser("show", help="Print the trajectory of a trace.")
    trace_show.add_argument("trace_id")
    trace_show.add_argument("--json", action="store_true", help="Print raw spans as JSON.")
    feedback = trace_commands.add_parser("feedback", help="Attach feedback to a trace.")
    feedback.add_argument("trace_id")
    feedback.add_argument("--key", required=True, help="Feedback name, e.g. correctness.")
    feedback.add_argument("--score", type=float)
    feedback.add_argument("--comment")

    serve = commands.add_parser("serve", help="Run the webhook HTTP server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    evals = commands.add_parser("eval", help="Run the offline eval suite.")
    evals.add_argument("--dataset", type=Path, default=Path("evals/dataset"))
    evals.add_argument("--langsmith", action="store_true", help="Also run on a LangSmith dataset.")
    return parser


def main(argv: Sequence[str] | None = None, service: AgentService | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "eval":
        return _run_eval(args)

    service = service or AgentService(Settings.from_env())
    try:
        return _dispatch(args, service)
    except (KeyError, PermissionError, ValueError) as error:
        message = error.args[0] if error.args else error
        print(f"error: {type(error).__name__}: {message}", file=sys.stderr)
        return 1


def _dispatch(args: argparse.Namespace, service: AgentService) -> int:
    if args.command == "thread" and args.action == "create":
        info = service.create_thread(args.type, args.owner, args.title, args.thread_id)
        print(info.id)
        return 0
    if args.command == "thread" and args.action == "list":
        for info in service.list_threads():
            owner = f" owner={info.owner}" if info.owner else ""
            print(f"{info.id}\t{info.type.value}{owner}\t{info.title or ''}")
        return 0
    if args.command == "thread" and args.action == "show":
        for message in service.history(args.thread_id):
            line = _format_message(message, include_tools=args.tools)
            if line:
                print(line)
        return 0
    if args.command == "send":
        result = service.post_message(args.thread_id, args.sender, " ".join(args.text), SURFACE)
        print(result.reply)
        print(f"(trace {result.trace_id})", file=sys.stderr)
        return 0
    if args.command == "chat":
        return _chat(service, args.thread_id, args.sender)
    if args.command == "trace":
        return _trace(args, service)
    if args.command == "serve":
        import uvicorn

        from persistent_agent.webhook import create_app

        uvicorn.run(create_app(service), host=args.host, port=args.port)
        return 0
    raise ValueError(f"Unknown command {args.command}")


def _trace(args: argparse.Namespace, service: AgentService) -> int:
    store = service.traces
    if args.action == "list":
        for root in store.list_traces(args.thread_id):
            meta = root.metadata
            print(
                f"{root.trace_id}\t{root.start_time}\tthread={meta.get('thread_id')}"
                f"\tsender={meta.get('sender_id')}\tsurface={meta.get('surface')}"
            )
        return 0
    if args.action == "show":
        trace = store.load(args.trace_id)
        if args.json:
            print(json.dumps([asdict(span) for span in trace.spans], indent=2, default=str))
            return 0
        for step in store.trajectory(args.trace_id):
            print(format_step(step))
        for item in trace.feedback:
            print(f"feedback {item.key}={item.score} {item.comment or ''} ({item.source})")
        return 0
    feedback = store.add_feedback(args.trace_id, args.key, args.score, args.comment, SURFACE)
    print(f"stored feedback {feedback.key} on trace {feedback.trace_id}")
    return 0


def format_step(step: Step) -> str:
    indent = "  " * step.depth
    status = f" ERROR {step.error}" if step.error else ""
    summary = step.summary.replace("\n", " ")
    return f"{step.index:>3}. {indent}[{step.kind}] {step.name}: {summary}{status}"


def _format_message(message: ThreadMessage, include_tools: bool) -> str | None:
    if message.role == "user":
        surface = f" via {message.surface}" if message.surface else ""
        return f"{message.author}{surface}: {message.content}"
    if message.role == "tool":
        return f"    <- {message.author}: {message.content}" if include_tools else None
    if message.tool_calls:
        return f"    -> calls {', '.join(message.tool_calls)}" if include_tools else None
    return f"agent: {message.content}"


def _chat(service: AgentService, thread_id: str, sender: str) -> int:
    print(f"Chatting in {thread_id} as {sender}. Send an empty line to quit.")
    while True:
        try:
            text = input(f"{sender}> ").strip()
        except EOFError:
            return 0
        if not text:
            return 0
        result = service.post_message(thread_id, sender, text, SURFACE)
        print(f"agent> {result.reply}")


def _run_eval(args: argparse.Namespace) -> int:
    from persistent_agent.evals.runner import format_report, run_suite
    from persistent_agent.models import resolve_model

    model = Settings.from_env().model
    report = run_suite(args.dataset, model_factory=lambda: resolve_model(model))
    print(format_report(report))
    if args.langsmith:
        from persistent_agent.evals.langsmith_eval import run_langsmith_eval

        run_langsmith_eval(args.dataset, model_factory=lambda: resolve_model(model))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
