# Persistent agent

A small, runnable reference implementation of the core persistent agent from the
LangChain white paper [Building Persistent Agents](https://www.langchain.com/blog/building-persistent-agents).

The agent remembers across runs, serves several people in one thread, and can be
reached from a CLI and an HTTP webhook that share the same thread state. Every run
writes a trace. An offline eval suite scores its behavior. All of it runs offline
with a deterministic model. A real model and LangSmith are optional.

```mermaid
flowchart LR
  CLI[CLI surface] --> SVC[AgentService]
  HOOK[Webhook surface] --> SVC
  SVC --> ST[(SQLite: checkpoints + thread registry)]
  ST --> AG[deepagents harness]
  AG --> MW[Per-sender permission middleware]
  AG --> MEM[Memory files: org, agent, user]
  AG --> TR[Tracer: local JSONL, optional LangSmith]
  TR --> EV[Offline evals]
```

## Quick start

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
cd persistent-agent
uv sync
uv run pytest          # offline, no API keys; prints a score per evaluator
uv run ruff check
```

### Demo

The default model, `scripted`, is deterministic and offline. Data goes to `.data/`
(set `PERSISTENT_AGENT_HOME` to change it).

```sh
# Two threads: a shared team thread and a direct thread for alice.
uv run persistent-agent thread create --type shared --id team --title "Team"
uv run persistent-agent thread create --type direct --owner alice --id alice-dm

# Multiplayer: two people in one thread. The personal calendar tool is off here.
uv run persistent-agent send team --as alice "hello everyone"
uv run persistent-agent send team --as bob "what is on my calendar?"

# In a direct thread the personal tool is on, and private memory is mounted.
uv run persistent-agent send alice-dm --as alice "what is on my calendar?"
uv run persistent-agent send alice-dm --as alice "remember: I prefer morning meetings"
uv run persistent-agent send alice-dm --as alice "what do you remember about me?"

# Shared agent memory, and read-only org memory.
uv run persistent-agent send team --as bob "team note: we deploy on Tuesdays"
uv run persistent-agent send team --as bob "org note: everyone gets Fridays off"   # denied

# Subagent: research goes through the researcher subagent.
uv run persistent-agent send team --as alice "research tracing"
# stderr prints: (trace <TRACE_ID>)

# Traces: trajectory view and feedback attached later.
uv run persistent-agent trace list --thread team
uv run persistent-agent trace show <TRACE_ID>
uv run persistent-agent trace feedback <TRACE_ID> --key correctness --score 1 --comment "Good"

# Multi-surface: post through the webhook, read through the CLI.
uv run persistent-agent serve --port 8000 &
curl -s -X POST localhost:8000/threads/team/messages \
  -H 'content-type: application/json' \
  -d '{"sender_id": "carol", "text": "weather in Lisbon"}'
uv run persistent-agent thread show team --tools

# Offline evals.
uv run persistent-agent eval
```

The scripted model understands a few fixed phrases: `remember: ...`, `team note: ...`,
`org note: ...`, `what do you remember`, `read /path`, `research ...`, `search ...`,
`weather in <city>`, and anything about a calendar or schedule. With a real model
(`PERSISTENT_AGENT_MODEL=anthropic:claude-sonnet-4-6` plus its API key) you can ask
in your own words.

## Deploy and test

[DEPLOY.md](DEPLOY.md) covers local testing, a real model, the Docker image, Daytona
(recommended), and Modal. `deploy/smoke_test.py` checks any deployment over HTTP.

## Pillars and where they map in the white paper

| Pillar | White paper section | Code |
| --- | --- | --- |
| Agent harness | Designed behavior: The harness | `agent.py` |
| Memory (org, agent, user) | Improves over time: Memory infrastructure | `memory.py` |
| Multiplayer permissions | Multiplayer and multi-surface: Multiplayer | `permissions.py`, `tools.py` |
| Multi-surface | Multiplayer and multi-surface: Multi-surface; The runtime: Durable execution and state | `service.py`, `threads.py`, `cli.py`, `webhook.py` |
| Traces, feedback, trajectory view | Observed behavior: Traces | `tracing.py` |
| Offline evals | Observed behavior: Evals | `evals/dataset/`, `src/persistent_agent/evals/` |
| "Verify who an agent is acting for" (partial) | Governed behavior | `context.py`, `permissions.py` |

### Agent harness

`build_agent` calls `deepagents.create_deep_agent` once. The compiled LangGraph graph
is shared by all threads and all senders. Per-run behavior comes from an
`AgentContext` (sender id, thread id, thread type) that travels as the LangGraph
runtime context. The demo tools are `get_weather`, `search_docs`, and the personal
tool `read_my_calendar`. A `researcher` subagent answers research questions.

### Memory

Memory is Markdown files, exposed through the deepagents filesystem backend:

| Agent path | On disk | Access |
| --- | --- | --- |
| `/memory/org/` | `<home>/memory/org/` | Read-only. A permission rule denies writes, and the backend refuses them too. |
| `/memory/agent/` | `<home>/memory/agent/` | Shared by everyone. The agent records team learnings here. |
| `/memory/user/` | `<home>/memory/users/<sender>/` | Private. Mounted only in a direct thread, and only to the sender's own folder. |

Other paths are scratch files in the thread state. Each `AGENTS.md` is put into the
system prompt on every model call. The deepagents `MemoryMiddleware` caches memory
in thread state, which would leak one user's notes to the next sender in a shared
thread, so `ScopedMemoryMiddleware` reads memory fresh and stores nothing.

### Multiplayer

One thread can get messages from many people. Each human message keeps its sender
(`name` and metadata), and the model sees it as `[alice] ...`. On every model call,
`SenderPermissionMiddleware` removes tools the current sender may not use: personal
tools are off in shared threads and on in a direct thread. If a model asks for a
hidden tool anyway, the middleware blocks the call. Subagents get the same
middleware, and the default `general-purpose` subagent is replaced so it does not
bypass it. Only the owner can post in a direct thread.

### Multi-surface

The CLI and the webhook both call `AgentService`. Neither holds state. Thread
messages live in a LangGraph SQLite checkpointer and the thread registry lives in the
same SQLite file, so a conversation can start in one surface and continue in another,
also across process restarts. Each user message records the surface it came from.

Webhook endpoints: `POST /threads`, `GET /threads`, `GET /threads/{id}`,
`POST /threads/{id}/messages`, `GET /traces/{id}`, `POST /traces/{id}/feedback`,
`GET /healthz`. Set `PERSISTENT_AGENT_WEBHOOK_SECRET` to require an
`X-Webhook-Secret` header.

### Traces

A LangChain callback handler writes one span per model call, tool call, and subagent
run to `<home>/traces/<trace_id>.jsonl`. The trace id is the LangChain root run id,
so the same id works in LangSmith. Model spans record the messages the model saw and
the tools it was offered, which makes permission checks auditable. Feedback can be
attached later from the CLI, the webhook, or code, and is stored on the same trace.
`trace show` prints the trajectory view: the tree flattened into one ordered
timeline, with subagent steps indented.

When `LANGSMITH_API_KEY` is set, LangSmith tracing turns on through its standard
environment variables (`LANGSMITH_TRACING`, `LANGSMITH_PROJECT`), and feedback is
also sent to LangSmith. Set `LANGSMITH_TRACING=false` to keep tracing local.

### Evals

`evals/dataset/` holds one JSON case per file. A case declares threads, turns (sender,
text, and expectations), and private strings per user. The runner plays each case
against a fresh agent in a temporary directory and reads each turn back from its
trace. Code evaluators:

- `final_answer`: required and forbidden text in the reply.
- `required_tools`, `forbidden_tools`: tool calls, including those made by subagents.
- `trajectory`: expected tool calls appear in order.
- `step_budget`: model, tool, and subagent steps stay within `max_steps`.
- `permission_leak`: one user's private strings never reach another user's reply or
  model input.
- `llm_judge` (optional): grades turns with `judge_criteria`. It runs only when
  `PERSISTENT_AGENT_JUDGE_MODEL` and the provider key are set. Otherwise it is skipped.

`uv run pytest` and `uv run persistent-agent eval` print a score per evaluator.
`uv run persistent-agent eval --langsmith` also uploads the dataset to LangSmith and
runs the same evaluators as a LangSmith experiment. `eval` uses
`PERSISTENT_AGENT_MODEL`, so it can score a real model too.

## Configuration

See `.env.example`. Never commit real keys.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PERSISTENT_AGENT_MODEL` | `scripted` | `scripted` or a `provider:model` string for `init_chat_model`. |
| `PERSISTENT_AGENT_HOME` | `.data` | Thread state, memory, and traces. |
| `PERSISTENT_AGENT_WEBHOOK_SECRET` | unset | Shared secret for the webhook. |
| `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | unset, `persistent-agent` | Optional LangSmith tracing, feedback, and evals. |
| `PERSISTENT_AGENT_JUDGE_MODEL` | unset | Optional LLM-as-judge model. |

## Deferred to later work

These parts of the white paper are not implemented here, not even partly:

- Goal-oriented: goals, alignment, and progress metrics.
- Always-on: heartbeat, schedules and agent-created schedules, background workers,
  queues and steering, and restart-and-resume tests for durable execution.
- Improves over time: the dreaming job that compacts memory from recent traces.
- Governed behavior: policy, kill switch, and audit log.
- Online evals, and turning production traces into dataset cases.
- LangSmith Managed Agents and Agent Server deployment, a real Slack app, OAuth,
  hosted sandboxes, LLM Gateway, Engine, Insights, AI Search, and a web UI.

## Known limits

- The offline tests prove the wiring with a scripted model. They do not prove the
  quality of a real model or a real LangSmith upload. Run the demo and
  `persistent-agent eval` with keys to check those.
- Thread runs are serialized per thread inside one process. Two processes that post
  to the same thread at the same moment rely on SQLite locking.
