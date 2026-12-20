# Deploy and test

This guide takes the agent from a local test run to a hosted webhook, and checks
each step with the same smoke test. All commands run from the `persistent-agent`
directory.

## Which platform?

The agent is one long-running process that keeps its state on local disk: a SQLite
file (thread checkpoints and the thread registry), Markdown memory files, and JSONL
traces under `PERSISTENT_AGENT_HOME`. A host must give it a persistent disk and run
exactly one replica.

| Platform | Fit | Why |
| --- | --- | --- |
| Daytona (recommended) | Good | A persistent sandbox keeps its disk and its running process across pause and resume, has a private preview URL with a token, and wakes up on the next request. `deploy/daytona_deploy.py` |
| Modal | Works, with limits | Scales to zero and gives a stable HTTPS URL. State sits on a Modal Volume, which is a network file system and not a local disk, so the app runs in one container and commits the volume after each write. A cold start takes a few seconds. `deploy/modal_app.py` |
| AgentRun or any other container platform | Use the Dockerfile | Run `Dockerfile` with a persistent volume at `/data`, one replica, port 8000, and the variables below. This repository has no platform-specific script for AgentRun. |

Whatever you choose, `deploy/smoke_test.py` checks the deployment over HTTP.

## 1. Test locally, offline

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/). No API keys.

```sh
uv sync
uv run pytest           # unit, multiplayer, surface, tracing, eval, and smoke tests
uv run ruff check
uv run persistent-agent eval
```

`pytest` ends with a score per evaluator. Every evaluator should be `1.00`. Only
`llm_judge` is skipped without a judge model.

Then run the webhook and the smoke test against it, as you will after a deploy:

```sh
export PERSISTENT_AGENT_WEBHOOK_SECRET=local-secret
uv run persistent-agent serve --port 8000 &
python deploy/smoke_test.py --url http://127.0.0.1:8000
kill %1
```

Expected output:

```text
PASS  health
PASS  webhook secret enforced
PASS  create shared and direct threads
PASS  shared tool in shared thread
PASS  personal tool hidden in shared thread
PASS  personal tool allowed in direct thread
PASS  only the owner posts in a direct thread
PASS  private user memory round trip
PASS  thread history keeps sender and surface
PASS  trace feedback
10/10 checks passed
```

The smoke test uses new thread ids on every run, so you can run it again against the
same deployment. It exits with status 1 if a check fails. Permission checks read the
trace of each run, not the wording of the reply, so they also work with a real model.
The README demo walks through the same features by hand from the CLI.

## 2. Test locally with a real model

```sh
export PERSISTENT_AGENT_MODEL=anthropic:claude-sonnet-4-6
export ANTHROPIC_API_KEY=...
export PERSISTENT_AGENT_HOME=.data-real     # keep real-model state apart
uv run persistent-agent thread create --type direct --owner alice --id alice-dm
uv run persistent-agent chat alice-dm --as alice
uv run persistent-agent eval                # scores the real model on the dataset
```

`langchain-anthropic` is already in the lockfile. For OpenAI, run
`uv add langchain-openai` first and set `OPENAI_API_KEY`.

Optional extras:

- LangSmith: set `LANGSMITH_API_KEY` (and `LANGSMITH_PROJECT`). Traces and feedback go
  to LangSmith as well as to local JSONL. `uv run persistent-agent eval --langsmith`
  runs the dataset as a LangSmith experiment.
- LLM judge: set `PERSISTENT_AGENT_JUDGE_MODEL=anthropic:claude-sonnet-4-6`.

## 3. Build and run the container

```sh
docker build -t persistent-agent .
docker run --rm -p 8000:8000 -v persistent-agent-data:/data \
  -e PERSISTENT_AGENT_WEBHOOK_SECRET=local-secret \
  persistent-agent
python deploy/smoke_test.py --url http://127.0.0.1:8000 --secret local-secret
```

Add `-e PERSISTENT_AGENT_MODEL=... -e ANTHROPIC_API_KEY=...` for a real model. The
named volume keeps state across container restarts. Use the CLI inside the
container with the same state:

```sh
docker exec <container> persistent-agent thread list
docker exec <container> persistent-agent trace list
```

## 4. Deploy to Daytona (recommended)

1. Create an API key in the Daytona dashboard and export it:
   `export DAYTONA_API_KEY=...`
2. Optionally export the model and keys to forward: `PERSISTENT_AGENT_MODEL`,
   `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`,
   `LANGSMITH_TRACING`, `PERSISTENT_AGENT_JUDGE_MODEL`. Without them the sandbox runs
   the offline `scripted` model.
3. Optionally export `PERSISTENT_AGENT_WEBHOOK_SECRET`. If it is not set, the script
   generates one and prints it.
4. Deploy:

   ```sh
   uv run --with daytona python deploy/daytona_deploy.py deploy
   ```

   The script builds an image from this project (the first build takes a few
   minutes), creates a persistent sandbox, starts `persistent-agent serve`, waits
   for `/healthz`, and prints the sandbox id, the preview URL, the preview token,
   the webhook secret, and a ready-to-run smoke test command.
5. Run the printed smoke test command. It looks like this:

   ```sh
   python deploy/smoke_test.py --url https://8000-<id>.<daytona-proxy> \
     --header "x-daytona-preview-token: <token>" --secret <secret>
   ```

Every request needs two credentials: the Daytona preview token
(`x-daytona-preview-token`), which gets through the private preview proxy, and the
webhook secret (`x-webhook-secret`), which the app checks.

Operate it:

```sh
uv run --with daytona python deploy/daytona_deploy.py url <sandbox-id>     # fresh URL and token
uv run --with daytona python deploy/daytona_deploy.py delete <sandbox-id>  # removes all state
```

The sandbox pauses after `--pause-after` seconds (default 3600) and resumes on the
next authenticated preview request, together with the webhook process and its data.
To read traces or threads with the CLI, open a terminal on the sandbox from the
Daytona dashboard and run `persistent-agent trace list` in `/app`.

`deploy/daytona_deploy.py` is written against the Daytona Python SDK 2.x
(`daytona.v2`). It needs a Daytona account, so the repository tests do not run it.
Its image build is checked offline with `ImageBuilder.to_dockerfile()`.

## 5. Deploy to Modal

1. `uv run --with modal modal setup` (one-time login).
2. Create the secret the app reads. Add model and LangSmith keys if you use them:

   ```sh
   uv run --with modal modal secret create persistent-agent \
     PERSISTENT_AGENT_WEBHOOK_SECRET=<a long random string> \
     PERSISTENT_AGENT_MODEL=scripted
   ```

3. Try it on a temporary URL, then deploy:

   ```sh
   uv run --with modal modal serve deploy/modal_app.py    # prints a -dev URL, Ctrl-C stops it
   uv run --with modal modal deploy deploy/modal_app.py   # prints the stable URL
   ```

4. Smoke test:

   ```sh
   python deploy/smoke_test.py --url https://<workspace>--persistent-agent-web.modal.run \
     --secret <the secret>
   ```

   The first request after an idle period includes a cold start. If it times out,
   raise `--timeout`.

The volume `persistent-agent-data` holds `/data`. Inspect it with
`modal volume ls persistent-agent-data /traces`. Limits: `max_containers=1` must stay
at 1 because SQLite allows one writer, and the volume is committed after each
write request. Writes that a crash interrupts before the commit are lost. For
heavier use, choose Daytona or a container host with a real disk.

`deploy/modal_app.py` needs a Modal account, so the repository tests do not run it.
It was checked by loading the app definition with Modal 1.7.

## Configuration

| Variable | Needed | Purpose |
| --- | --- | --- |
| `PERSISTENT_AGENT_WEBHOOK_SECRET` | Yes, for any hosted deploy | Callers send it in `X-Webhook-Secret`. |
| `PERSISTENT_AGENT_HOME` | Set by the Dockerfile and scripts to `/data` | Thread state, memory, traces. Must be persistent. |
| `PERSISTENT_AGENT_MODEL` | No | `scripted` (default, offline) or `provider:model`. |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | With a real model | Provider key. |
| `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_TRACING` | No | LangSmith tracing and feedback. |
| `PERSISTENT_AGENT_JUDGE_MODEL` | No | LLM judge for evals. |

## Security notes

- Always set `PERSISTENT_AGENT_WEBHOOK_SECRET` on a hosted deploy. Without it the
  webhook accepts any request.
- The webhook trusts the `sender_id` in each request. Anyone with the secret can post
  as any user and read every thread. Treat the secret as an admin credential, and put
  a chat platform or a gateway that authenticates real users in front of it before
  real people use it.
- Pass keys through the platform's secret store or environment, never in the image or
  the repository. `.dockerignore` keeps `.env` and `.data/` out of the image.

## Troubleshooting

- `401 Invalid webhook secret.`: the `--secret` does not match the deployed value.
- 401 or a login page from Daytona: the preview token is missing or expired. Get a new
  one with `daytona_deploy.py url <sandbox-id>`.
- `403` on a direct thread: only the owner can post there. This is expected.
- `personal tool not used in direct thread` with a real model: the model answered
  without calling the calendar tool. Rerun once. If it repeats, check the model and
  its key with `persistent-agent chat`.
- `database is locked`: two processes or containers write the same state. Run one
  replica.
