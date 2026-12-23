# Which model for which work

What the apps (BookForge, Foundry, Content Studio, Claude Code through `claude --qwen`) should
ask Crucible for, and why. The numbers behind every line are in `docs/MEASUREMENTS.md`,
"2026-12-04/05 — Qwen4-35B-A3B against the 27B and the 9B". Who picks the model (the app,
per job) is `docs/MODEL-CHOICE.md`; this is what the measurements say to pick.

## The decision

Owen, 2026-12-05: "the 35b will replace most things that the 27b does now in bookforge and
elsewhere, but decide stays with the 9b". Before that, his rule for switching: "if 35b is at
least as fast as the 9b dense then we should switch because its smarter".

| work | model | why |
|---|---|---|
| Chat and generation (cleanup, translate, simplify, analysis verify, narration text, pronunciation guide, Ask) | **qwen4-35b-a3b**, by asking for the largest | 2× the 27B's and the 9B's speed one at a time (98 against 46–48 tok/s on the PC), faster up to about 4 at once, and the stronger model on Qwen's own benchmarks |
| Claude Code on a local model | **qwen4-35b-a3b** | the same, plus its context: 200K on the PC, 1M on the Mac |
| `decide` (cleanup triage, analysis ranking) | **qwen3.5-9b** | 11.3 questions/s against Qwen4's 3.5 and the 27B's 2.2; a decide question is prompt reading, and the 9B on vLLM answers a request's questions together |
| Big parallel batches (8–16 chats at once) | **qwen3.5-9b** until vLLM runs Qwen4 | at 16 at once the 9B on vLLM wrote 527 tok/s against Qwen4's 290 |
| Page reading (`pages`) | **dots-mocr** | Owen, 2026-12-22: "yes, replace current dots with the new one", after a 29-page test: fewer wrong characters than dots.ocr on German books and a 1932 newspaper, at the same speed (/v1/prompting/dots-mocr.md). Nobody has published Qwen4 document-parsing scores; general Qwen VLMs score far below dots.ocr and dots.mocr at separating running heads and footers (olmOCR-bench 34–49 against 94) |
| `embed`, `rerank` | Qwen3-Embedding-8B, Qwen3-Reranker-8B | unchanged; Qwen4 writes no embeddings |
| Machines that cannot hold Qwen4 (Victoria's 3070, Kylie's 1660) | the next largest that fits | the same 'largest' request falls through by size there; Qwen4 needs ~22.8 GB of a card or ~40 GB of a Mac at its served context |

## How an app asks (2.0.47)

Owen, 2026-12-05: "this sould be a shared method of request between bookforge, briefcase, and
all the other apps i run with models. it should be able to request the largest available
model, which is now the 35b. instead of defaulting to the 27b i want it to pull the 35b if it
requests the biggest".

- **Ask for the largest, don't name a size.** `generate` with no model and no ceiling picks the
  largest text model that fits the machine: Qwen4-35B-A3B on the PC and the Mac, the next
  largest that fits elsewhere. In the SDK that is `maxParamsB: 'largest'` (or nothing); raw
  HTTP sends no `max_params_b` (or `"largest"`). A number still caps the pick.
- **To read a page, ask for `ocr`, never a model.** `POST /v1/ocr` (`client.ocr({ image })`)
  is served by whatever page reader the server registered. Owen, 2026-12-22: "we should
  probably have an ocr verb that calls the model, whatever model happens to be the
  definitive ocr model. and, as usual, they can call models by name if they choose, but i
  dont want that to be normal practice in my apps". An app that builds the page chat itself
  takes the model from `GET /v1/info` `pages_engine.request.model`.
- **Read the context limit and size the work to it.** `GET /v1/resolve?verb=generate`
  (`client.resolve({ maxParamsB: 'largest' })`) answers the model it would pick and its
  `context`: `tokens` (the most you may use here), `starts_at`, `limited_by`, `basis`. Owen:
  "lets configure it to hand the context limit to the calling app so it knows". Measured
  figures: 204,800 on the PC, 1,048,576 on the Mac.
- **`decide` stays on the 9B.** Qwen4 is in decide's lineup, so it may be named there, but
  decide's goal stays 9B and its automatic pick stays `qwen3.5-9b`. Owen: "decide stays with
  the 9b. its much faster". Rerank keeps its dedicated model first.

## What to know about Qwen4

- **Four requests at once, one shared context** on the PC (`--parallel 4 --kv-unified`): apps
  get four together (187.6 tok/s in total measured), and one long conversation (Claude Code)
  still has all 204,800 tokens. The Mac runs one slot at 1,048,576 until four are measured
  there.
- **Thinking is on by default** (its template's reasoning effort is high, capped at 8,192
  thinking tokens per reply). Send `chat_template_kwargs: {"enable_thinking": false}` for
  cleanup and structured calls; a JSON schema needs thinking off.
- **It loads at its full served context:** ~22.8 GB of the PC's card (200K, four slots: it fits
  since the PC's desktop reserve went to 2.5 GiB), ~40 GB on the Mac (1M, the Mac's practical
  ceiling, not beside another big model).
- **Hold it for a run of calls.** A model stays loaded only while something holds it (a lease,
  `POST /v1/holds` or `holdModel()`, a queue session, or work in flight); otherwise every chat
  pays the ~20 s load.

## Every model's card

`docs/MODELS.md` is one table of every model, form (precision) and backend: dense or MoE,
parameters (and an MoE's active ones), bits, memory, KV per token, context, writing speed alone
and four at once, reading speed and long-context recall, each with its basis (measured,
computed or declared), and below it the machine and date of every speed. A dash is a figure
nobody has taken. Owen, 2026-12-06: "we should probably create a table of measured values for
every model, and we can compare that table of measured values (dense or moe? how much ram does
the 4 bit use? how much ram does the 8 bit use? etc) against what the user has available on
their gpu". It is generated from the manifests (`[model] architecture`, `active_params_b`,
and each block's or form's `[backends.<kind>.card]`) and `GET /v1/models` and
`GET /v1/resolve` carry the same fields.

## Open measurements

- The 27B batched, and Qwen4 against it at 8 at once (the pronunciation guide's width).
- Qwen4 `decide` with more slots (2.0.47 admits as many as `--parallel`).
- Qwen4 with four slots on the Mac.
- The PC above 204,800: Crucible's arithmetic says the card affords about 350K with one slot,
  unmeasured.
- Qwen4 on real book pages against dots.mocr, if page reading is ever reconsidered.
