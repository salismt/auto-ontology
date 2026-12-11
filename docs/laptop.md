# Run Auto Ontology on a laptop

This profile runs the full stack on one machine. Every model runs on the host, not in
containers: the embedding model in Ollama, the reranker in llama.cpp, and Claude through
`claude_bridge`, a small OpenAI-compatible server backed by the Claude Agent SDK. On a Mac
the host gets the GPU (Metal); the container VM does not.

| Role | Default model | Server | Port |
|---|---|---|---|
| Reasoning | Claude Sonnet 5.5 | `make bridge` | 4010 |
| Non-reasoning | Claude Haiku 5.5 | `make bridge` | 4010 |
| Embeddings | EmbeddingGemma-2 270M (768 dims) | Ollama | 11434 |
| Rerank | Qwen3-Reranker-0.6B Q8_0 | `make reranker` (llama.cpp) | 8090 |

## Before you start

- Docker or Podman with Compose v2. Give the VM at least 10 GB: the frontend build is
  killed at 4.7 GB.
- [Ollama](https://ollama.com), [llama.cpp](https://github.com/ggml-org/llama.cpp)
  (`llama-server`), and [uv](https://docs.astral.sh/uv/).
- Claude access, one of:
  - an Anthropic API key: export `ANTHROPIC_API_KEY` in the shell that runs `make bridge`.
    Use this if anyone but you will use the stack.
  - your own Claude Code login (`claude auth login`). Anthropic's terms cover you signing
    in with your own subscription; calls draw on that plan's usage windows. Do not offer
    your login to other people's use of the stack.

## Set up

1. Copy `.env.example` to `.env` and fill it in as the Quickstart in the README says.
   Then replace its model lines with the ones in `.env.laptop.example`, and set the three
   `*_API_KEY` values to one new local key:

   ```bash
   echo "bridge-$(openssl rand -hex 16)"
   ```

2. Fetch the models:

   ```bash
   make laptop-models
   ```

3. Start the two host servers, each in its own terminal:

   ```bash
   make bridge
   ```

   ```bash
   make reranker
   ```

4. Start the stack. It first checks that Ollama, the reranker and the bridge answer:

   ```bash
   make laptop-up
   ```

pgAdmin is off in this profile. Start it with `--profile admin` when you need it.

## How the bridge works

- It serves `POST /v1/chat/completions` (non-streaming, with `tools`) and `GET /health`,
  on `127.0.0.1` only, and requires the local key as a bearer token.
- Model names must start with `openai/` and contain `claude`. Auto Ontology then uses its
  OpenAI client and tool calling for structured output (`auto_ontology/utils/llm_invoke.py`).
  The bridge strips `openai/` before calling Claude.
- Each request is stateless: the conversation, including earlier tool calls and tool
  results, is rendered into one prompt. With `tools`, Claude answers with JSON constrained by
  a schema built from those tools, and the bridge returns it as OpenAI `tool_calls`.
- With `tools`, a reply must call one unless the request sends `tool_choice: "auto"`.
  Auto Ontology sends no `tool_choice` for Claude and its SQL agent gives up on text replies.
- Claude Code's own tools, user settings, hooks, plugins and MCP servers are off. The bridge
  refuses a request if any tool other than the SDK's `StructuredOutput` is live. It runs in
  an empty temporary folder.
- Errors are never empty successes: a missing login returns 401, a usage limit 429, a
  timeout 504.
- `BRIDGE_CONCURRENCY` (from `SEMANTIC_LLM_MAX_INFLIGHT` in `.env`, default 3) caps
  parallel Claude calls. `BRIDGE_TIMEOUT_S` (default 110) stays under the stack's
  `LLM_INVOKE_TIMEOUT_S` (120).

Tests: `uv run pytest claude_bridge -q` runs the contract tests against the stack's own
LangChain client. With a bridge running, set `BRIDGE_LIVE_URL=http://127.0.0.1:4010/v1`
and `BRIDGE_API_KEY` to also run two live checks against Claude.

## Why these local models

Measured on a 16-question table-retrieval test over a 14-table schema, with English and
Indonesian questions:

| Model | Size | Right table first |
|---|---|---|
| EmbeddingGemma-2 270M, `query:`/`passage:` prefixes | 303 MB | 13/16 |
| Nemotron-3.5-Embed-1B, prefixes | 1.7 GB | 13/16 |
| Qwen3-Reranker-0.6B | 610 MB | 14/16 |
| bge-reranker-v2-m3 | 606 MB | 13/16 |

EmbeddingGemma-2 matched the larger model at a fraction of the size. It outputs 768
dimensions, so `.env` sets `EMBED_DIMENSIONS=768` (the store defaulted to 2048). Change
the embedding model and you must re-embed everything.

The reranker runs on the host because in the container VM it was 5x slower (CPU only) and
used 1.5 GB of VM memory.

## What a compile costs

Measured on a 40-table Postgres schema (430 columns), Claude login, concurrency 3:

| Step | Time | Claude calls |
|---|---|---|
| Ingest and embed 470 rows | 8 s | 0 |
| Semantic compilation | 6.5 min | 151 |

Each call is about 1-4k input tokens. A rerun of an unchanged schema costs the same, so
leave the daily schedule on only if the schema changes.

## Limits

- Containers reach the host at `host.docker.internal`. On Linux, services bound to
  `127.0.0.1` are not reachable that way; bind them to the Docker bridge address instead.
- With a Claude login, compilation shares your plan's usage windows with your own Claude
  use. Large catalogs need an API key.
