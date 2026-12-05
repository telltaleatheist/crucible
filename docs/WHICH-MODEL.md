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
| Chat and generation (cleanup, translate, simplify, analysis verify, narration text, pronunciation guide, Ask) | **qwen4-35b-a3b** | 2× the 27B's and the 9B's speed one at a time (98 against 46–48 tok/s on the PC), faster up to about 4 at once, and the stronger model on Qwen's own benchmarks |
| Claude Code on a local model | **qwen4-35b-a3b** | the same, plus its context: 200K on the PC, 1M on the Mac |
| `decide` (cleanup triage, analysis ranking) | **qwen3.5-9b** | 11.3 questions/s against Qwen4's 3.5 and the 27B's 2.2; a decide question is prompt reading, and the 9B on vLLM answers a request's questions together |
| Big parallel batches (8–16 chats at once) | **qwen3.5-9b** until vLLM runs Qwen4 | at 16 at once the 9B on vLLM wrote 527 tok/s against Qwen4's 290 |
| Page reading (`pages`) | **dots-ocr** | Owen, 2026-12-05: "lets keep dots". Nobody has published Qwen4 document-parsing scores; general Qwen VLMs score far below dots.ocr at separating running heads and footers (olmOCR-bench 34–49 against 94) |
| `embed`, `rerank` | Qwen3-Embedding-8B, Qwen3-Reranker-8B | unchanged; Qwen4 writes no embeddings |
| Machines that cannot hold Qwen4 (Victoria's 3070, Kylie's 1660) | the 9B or smaller | Qwen4 needs ~22 GB of a card or ~40 GB of a Mac at its served context |

## What to know before switching to Qwen4

- **It is asked for by name.** Family `qwen4` is in no verb's lineup yet, so a verb's automatic
  pick does not choose it.
- **It runs one request at a time today.** Its shipped form is `--parallel 1` (Claude Code's one
  long conversation). A multi-slot form for app work comes with the verb work; until then a
  batch of N chats runs one after another.
- **Thinking is on by default** (its template's reasoning effort is high, capped at 8,192
  thinking tokens per reply). Send `chat_template_kwargs: {"enable_thinking": false}` for
  cleanup and structured calls; a JSON schema needs thinking off.
- **It loads at its full served context:** ~22 GB of the PC's card (200K), ~40 GB on the Mac
  (1M, the Mac's practical ceiling, not beside the 27B).
- **Hold it for a run of calls.** A model stays loaded only while something holds it (a lease,
  `POST /v1/holds` or `holdModel()`, a queue session, or work in flight); otherwise every chat
  pays the ~20 s load.

## Open measurements

- The 27B batched, and Qwen4 against it at 8 at once (the pronunciation guide's width).
- Qwen4 `decide` with 16 slots (needs 2.0.47's `--parallel` admission).
- Qwen4 on real book pages against dots.ocr, if page reading is ever reconsidered.
