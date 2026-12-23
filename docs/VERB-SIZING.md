# Every verb, sized to the card — the plan

Owen, 2026-10-09. Phase 1 (§3 item 1) BUILT and merged (§7). Decide's image form, the
9B marker's removal and the API-key recommendation BUILT on `feat/decide-vision-and-api-hint`,
not merged (§8). The embed and rerank verbs, with the request-level model and ceiling at their
doors, BUILT on `feat/embed-rerank`, not merged (§9). Phase 2's door, verb-addressed chat with a
size ceiling, BUILT on `feat/chat-verb-ceiling`, not merged (§11); the `lyrics` verb is not. The
rest NOT BUILT. This extends `MODEL-CHOICE.md` and `FITS-AND-THE-CARD.md`;
where it disagrees with them, it says so (§6).

> **2026-10-25: `clean`, `translate`, `simplify` and `analysis` are retired** (Owen). The apps
> (BookForge, Foundry) choose their own text models now: that work is plain chat (`generate`,
> 27B goal) or `decide` (9B), and sending a job to an API model is the app's choice per job
> (it names `anthropic/<id>` as the model). They are gone from `crucible/classnames.py`
> (`RETIRED_CLASSES` names them), from the capability record, `[local_models]`, `[routes]`
> and the chat door's `verb`; a server upgrading drops them from its config.toml on load and
> says so once. Where the text below names them, it is the record of how they were sized.

## 0. The ruling, in his words

> *"i think the goal behind crucible is to resize/pick the models the system is capable of
> running. … we'd have verbs, and crucible would pick whichever model it was capable of using
> by default. … OR the app can programmatically call specific models if they want. even
> models that are too big for the system … nothing should actually stop them … the decide
> verb pretty much universally calls the 9b … crucible should reconfigure its verbs and models
> to fit on the card its running. … b sides on her laptop still calls lyrics, as does the mac
> and the pc. they all use the same verb. its crucible who decides what fits on the card. …
> each job should have a goal - 9b 16 bit for decide, for example - but it uses whatever
> crucible has registered for that verb. and it registers when we download/set up the
> package, and can be configured directly in config files"*

> *"pretty much no matter what, we should always have access to every verb. even if that
> means we're running decide on an 0.8b 4 bit. crucible should decide on the biggest model
> size that works, prioritizing high parameters and low quant, and adding quant when there's
> more room. up to a limit. chat should shoot for 27b. decide shoots for 9b. lyrics is a set
> size already. we should have a measurement tool that determines the largest size that fits
> on that system. OR, the user can configure it manually by picking which models apply to
> which verbs. and that ui settings too, not just in a config file. 27b will never fit in an
> 8 gb card. thats obvious. have crucible use common sense about what will fit but dont
> undershoot it"*

> *"crucible should never assign a 27b to an 8 gb card. but if the user configures it
> directly, yes. try it. if it fails, give them the error why"*

## 1. The rules

1. **Every verb is always available.** A verb's lineup runs down to a model that fits any
   supported card (the 0.8B at 4-bit for the text verbs). Below its goal a verb is *smaller*,
   never *off*. (Only a card that cannot hold even the smallest is refused, by name.)
2. **Each verb has a goal**, the size it is meant to run at, and never auto-picks above it:
   | verb | goal | notes |
   |---|---|---|
   | `generate` (chat) | **the largest that fits** (27B until 2.0.47) | Owen, 2026-12-05: "it should be able to request the largest available model, which is now the 35b. instead of defaulting to the 27b i want it to pull the 35b if it requests the biggest". No size caps the pick: it ranks by size, then precision, and takes what fits (Qwen4-35B-A3B on the PC and the Mac). A request's `max_params_b` still caps it; `"largest"` (the SDK's `maxParamsB: 'largest'`) asks for no cap. `translate`, `simplify`, `analysis` shared the 27B goal until their retirement (2026-10-25) |
   | `decide` | 9B | today it auto-picks the 27B on the PC and the Mac; that ends |
   | ~~`clean`~~ | ~~9B~~ | retired to the apps 2026-10-25 |
   | `lyrics` (new) | qwen3.5-4b-bside | fixed size; only its precision steps down |
   | the media verbs | as today | `pages`, `asr`, `song`, `music`, ... keep their lineups |
3. **The automatic pick:** among the lineup's variants at or below the goal that FIT, take the
   most parameters, then the highest precision. So a 9B at 4-bit beats a 4B at 16-bit, and the
   27B at 8-bit beats the 27B at 4-bit when there is room. Precision floor: 4 bits.
4. **Fit is common sense and is measured, not guessed high.**
   - A size the card plainly cannot hold (a 27B on 8 GiB) is never auto-picked.
   - Declared estimates run high (YuE2 declared 16 GB, measured 8.7; Stable Audio declared
     8 GB, measured 6.2), and over-estimating is undershooting the card.
   - So `crucible ladder` grows from ASR to every verb: on the card itself it measures the
     largest variant of each lineup that actually loads and works. The pick reads measured
     figures where it has them, estimates where it doesn't.
5. **The registration happens at setup** (install, the card's first measure, `capability
   --write`), is recorded, and is re-made when the card or the catalog changes.
6. **The user can set it per verb**, in `config.toml` (`[routes]`, grown to cover every verb)
   and in the app's settings page: every variant is listed, with the ones that don't fit greyed
   out but selectable (`MODEL-CHOICE.md` §4).
7. **Configured by the user, Crucible tries.** A model the user set for a verb in Crucible's
   settings is loaded even when the estimate says it won't fit (narrowed by §1a.4: an app's
   named model is not, and the try has guards). If the load fails, the error says why, with the numbers (engine out of
   memory, the bytes it wanted, what the card had).
8. **Apps call verbs, and may narrow them per request.** Owen: *"any app can programmatically
   tell crucible which model OR which model maximum to use with a verb. so if 27b is more than
   necessary for a chat job, the app can programmatically request the 9b. or they can set the
   maximum model size programmatically, so if they request the 9b instead of the 27b but
   theyre on an 8 gb card, it wont automatically try to use the 9b, itll use the biggest
   available up to 9b."* A request may carry:
   - a **verb** alone, served by what this server registered for it;
   - a **model**: exactly that, when it fits; one the estimate says won't fit is refused
     with the verb's ceiling named (only a user's configured model is tried past it, §1a.4);
   - a **ceiling** (a size such as 9B): the automatic pick (rule 3) runs with the goal lowered
     to the ceiling, so on an 8 GiB card a 9B ceiling gets the biggest variant that fits up
     to 9B, never a 9B that doesn't fit. A ceiling above the verb's goal changes nothing.

   A chat request may name a verb instead of a model, and is served by whatever this server
   registered for it. B-Side calls `lyrics` and gets the bf16 model on the
   PC and the Mac and the 4-bit one on an 8 GiB laptop. Its own chooser (b-side 798c6bf) comes
   out.

## 1a. The holes, and Owen's answers (2026-10-09)

Five holes raised in review; Owen's answers, verbatim, then what they mean.

1. **One card, many verbs (swap churn).** *"i figured this would be on the calling app to use
   crucible efficiently, and on crucible to allow sessions to use the same model back-to-back,
   which it already does."* The pick does not trade quality for fewer swaps. A queue session
   keeps its model on the card between its items; an app that wants no churn batches its work
   by verb, or asks for one model across verbs (rule 8).
2. **Fit includes working room, not just weights.** *"i agree on the fix. maybe crucible
   dynamically decides which is the biggest model thatll fit based on the context being
   delivered. also, thats the purpose of the "maximum" setting, where a user can pick the max
   model parameters, for speed purposes or context purposes."* A model fits a verb only with
   room for the verb's working context and concurrency (FITS-AND-THE-CARD.md). Where a request
   states its context (`?context_tokens=`, or the prompt's own length), the pick is made
   against that, so a long request may get a smaller model than a short one. The per-verb and
   per-request maximum (rule 8) is how a person or an app chooses speed or context over size.
3. **Who wins when settings disagree.** *"i agree with your fix."* Precedence, first that
   applies: an exact model in the request, then a ceiling in the request, then the user's
   per-verb setting, then Crucible's own pick. Refined by Owen, 2026-10-11 (§11): the ceiling
   caps the server's own pick (the per-verb setting, else Crucible's) and never raises it.
4. **"Try it" hurting what's running.** *"only try this if the user directly configures a model
   in crucible settings. this is a kind of "dont stop the user from hitting themselves in the
   face" type of thing. but yes, we can put sensible guards/protections on it."* This narrows
   rule 7:
   - Only a model the USER configured in Crucible's settings is tried past the estimate. An app
     naming a model that the estimate says won't fit gets a refusal that names the verb's
     ceiling instead.
   - Guards on the try: only when the card is idle; never evicting a job, session or stream in
     progress; a load that fails stops cleanly, leaves the card as it was, and says why with
     the numbers.
5. **Measuring every size of every verb.** *"we dont need to measure every size of every verb.
   we just need to measure the highest model weights/quant it can handle, and we can assign
   every verb within that range. might only take one or two measurements total. and that
   measurement might just be "how much memory does this card have?" and downloading the right
   model for that, and seeing how much headroom is there when it runs. then setting the final
   maximum model size based on that single measurement"*
   - The ladder becomes ONE measurement per card: from the card's memory, pick the largest text
     variant the estimate says fits; download it; load it under its verb's working context;
     read the real headroom.
   - That headroom sets the card's CEILING in bytes, recorded with the card's facts.
   - Every verb is then assigned within it from the catalog's figures, with no further
     measurement. A second measurement runs only if the first variant didn't load, or left
     enough headroom for the next size up.

## 1b. How close to the wall (Owen, 2026-10-09)

> *"in most cases the os will start pushing things into swap if it needs more room for a
> model. we shouldnt plan to hit the 8 gb wall, but we can get pretty close in most cases"*

- Fit plans close to the card's real limit with a modest margin, never a large blanket
  reserve. A flat 3 GiB desktop allowance on an unmeasured 8 GiB card throws away most of the
  headroom (the low_vram agent's open question, 2026-10-09). Where the desktop's share hasn't
  been measured, the default allowance scales with the card instead of being a flat 3 GiB, and
  the measurement (§1a.5) replaces it as soon as it runs.
- Spilling into system memory is a safety net, not a plan. It's slower, and whether CUDA
  inside WSL2 spills at all (rather than failing) is unmeasured; measure it before relying on
  it. The pick never chooses a model that only fits by spilling.

## 2. What exists and what doesn't

Already there:
- Verbs: capability classes (`crucible/capabilityclasses.py`).
- Lineups: candidates per class.
- The recorded pick: the capability record, plus `[routes]` for the routable classes and a
  chosen model for the selectable ones.
- Variants as separate manifests: `qwen3.8-27b-4bit` / `-8bit`. (`qwen3.5-4b-bside-4bit` is
  gone: on cuda-linux `qwen3.5-4b-bside` is a Q8_0 GGUF on llama-server, about 5.4 GB at 16k,
  which an 8 GiB card holds.)
- The ladder, for ASR widths.
- Settings choices and a greyed-but-clickable list (`settings.local_model_choices`).

Missing:
1. A per-verb **goal** and a fit-gated pick against it (today the pick is the biggest that fits).
   **Built in phase 1 (§7).**
2. **Small variants**, so every verb reaches every card:
   - cuda-linux (vLLM): W4A16 and W8A16 checkpoints of the 9B, the 4B and the 0.8B, built the
     way `qwen3.5-4b-bside-w4a16` was (compressed-tensors, round-to-nearest; Marlin on Ampere).
   - mlx-darwin: mlx-community's 4- and 8-bit conversions.
3. The **`lyrics`** verb.
4. **Verb-addressed chat**: a request naming a verb, resolved to the registered model, optionally narrowed by a model or a size ceiling (rule 8).
   **Built 2026-10-11 on `feat/chat-verb-ceiling` (§11).**
5. The **ladder for every verb**: measure the largest fitting variant per lineup, record it.
6. **`[routes]` for every verb**, and a Settings page in the app.
7. **Named loads that try** instead of being refused upfront, with an error that says why when
   they fail.

## 3. Order of work

1. Goals + the pick + always-available lineups, on the variants that exist today. Then decide
   moves to the 9B on the PC and the Mac. **BUILT 2026-10-09 on `feat/verb-goals` (§7); not
   yet measured on a card.**
2. The `lyrics` verb and verb-addressed chat; B-Side calls `lyrics`, its chooser comes out.
   **Verb-addressed chat BUILT 2026-10-11 on `feat/chat-verb-ceiling` (§11); `lyrics` not built.**
3. Small variants: build, upload (private HF, like the bside 4-bit), measure, ship.
4. The ladder for every verb, so picks come from measurement.
5. `[routes]` for every verb and the Settings page.
6. Named loads that try, and their errors.

Each phase ships on its own and is measured on the PC (24 GiB), the Mac (unified memory) and
an 8 GiB card (Victoria's laptop, when it's awake) before the next.

## 4. Measured so far (2026-10-08 / 09)

- yue2-3b: 8.73 GiB whole, 6.4–6.6 GiB with `[audio] low_vram`.
- stable-audio-3-medium: 6.2 GB at 380 s (declared 8).
- qwen3.5-4b-bside-4bit: 3.11 GiB of weights, about 5.3 GB serving one request at 8k context.

## 5. Settled

- **The 9B floor (MODEL-CHOICE.md §0, 2026-09-16) is gone.** Owen, 2026-10-09: *"regarding
  translate and simplify - i think we should make them available. it will be low quality, but
  let it work anyway. rely on the user to know that some models are more powerful than others
  and theyll get bad results if they try weaker models"*. translate, simplify and analysis run
  down the same lineup as every verb; below the goal they are smaller, not refused. Crucible
  states which model served the request, as it does for every verb, and makes no
  quality judgement of its own.

## 6. What this reverses

- `decide` stops auto-picking the biggest model; its goal is 9B.
- A model the estimate says won't fit is no longer refused when named; it's tried.
- B-Side's own tag-model chooser (b-side 798c6bf) is replaced by the `lyrics` verb.
- The 9B floor for translate/simplify (MODEL-CHOICE.md §0) and the class floors
  (MODEL-CHOICE.md addendum 2026-09-23) no longer refuse a smaller model.

## 7. Phase 1, as built (2026-10-09, `feat/verb-goals`)

Built on the variants that exist today. Nothing was run on a card: every figure below is the
catalog's estimate against each card's budget, computed by the tests, not measured.

**Where each fact lives (one owner each).**

- **The goal** is the class's: `CapabilityClass.goal`, a `Goal(params_b, source)` in
  `crucible/capabilityclasses.py`. `CHAT_GOAL` (27) on `generate`, `translate`, `simplify`,
  `analysis`; `DECIDE_GOAL` (9) on `decide`; `CLEAN_GOAL` (9) on `clean`. The media classes
  have none and pick as before (the first that fits by declared size).
- **The pick order** is the class's too: `CapabilityClass.pick_order`. At or below the goal;
  most `[model] params_b`; then most bits; then a model's own form before its `weights_of`
  alias (the same weights with a vision tower to hold); the catalog's order (largest need
  first) settles the rest. `verdict._best_fit` takes the first of these that fits.
- **Bits are a stated manifest fact**: `bits` on each `[backends.<kind>]` block, stated on every
  qwen manifest. `precision.weight_bits` reads it first; the parse refuses a value under 4,
  over 32, or one that disagrees with what the block's GGUF file, repo name or `--dtype` implies
  (`precision.implied_bits`, the reading that was the only source before). `dots-mocr` states none
  (its class has no goal; its cuda-linux block's precision is not stated anywhere today).
- **The floors are gone**: `min_params_b`, `NINE_B_FLOOR`, `NINE_B_TEXT_MODELS` and every
  text class's `binary_note`. `clean` reads the qwen3.5 family down to the 0.8B; the other
  four chat-shaped classes and `decide` read qwen3.8 and qwen3.5 down to the 0.8B.
- **Fit** is unchanged (`Candidate.holds`, with the class's working context). It never counts
  system memory, so nothing is picked that fits only by spilling (§1b).
- **The unmeasured card reserve scales with the card** (§1b): `config.default_desktop_allowance_bytes`
  gives a card an eighth of its VRAM, between 1 GiB and 3 GiB (`CARD_DESKTOP_ALLOWANCE_FRACTION`).
  An eighth matches both cards measured: the 24 GiB PC at 3 GiB, Victoria's 8 GiB laptop at
  1 GiB. A measured or stated reserve is used as it is; a CPU build keeps the flat 3 GiB (its
  pool is system memory, shared with the OS); the Mac keeps 25%. It applies when a config is
  written (`crucible init`): an existing `declared` 3 GiB stays until
  `crucible capability --measure-desktop` or a fresh init.

**What the surfaces say.** The record's `reason` and `summary`, so `crucible capability`,
`/v1/capability`, doctor and the install plan all say it: *"can decide, using qwen3.5-9b (goal 9B;
bf16 fits with 2.2 GiB to spare)"*, and below the goal *"(goal 27B; the largest that fits this
card)"*. A fitting model above the goal is named in the reason (*"qwen3.8-27b-4bit also fits, and
is above the 9B goal, which the automatic pick never exceeds; Settings can still choose it."*).
`/v1/capability` rows carry `goal` (`params_b`, `source`); install-plan rows carry `goal`, and
their `best` is the best within the goal. `Decision.chosen` says a Settings choice decided it.
Doctor reports a record whose model differs from what this build decides (`capability_stale`),
since a deploy does not re-record by itself: **the PC and the Mac keep deciding on the 27B
until `crucible capability --write` runs on each.**

**Precedence (§1a.3).** Unchanged where it exists: a model chosen in settings (`local_models`)
wins over the automatic pick, above or below the goal; `[routes]` sends the class upstream. The
request-level model and ceiling are phase 2.

**What each card picks** (estimates; PC = 24 GiB cuda-linux with its stated 3 GiB reserve, Mac =
64 GiB unified with the 25% reserve, 8 GiB = cuda-linux):

| verb | PC before | PC now | Mac before | Mac now | 8 GiB before (3 GiB reserve) | 8 GiB now (1 GiB reserve) |
|---|---|---|---|---|---|---|
| decide | qwen3.8-27b-4bit | **qwen3.5-9b** | qwen3.8-27b-8bit | **qwen3.5-9b** | qwen3.5-0.8b | qwen3.5-0.8b |
| clean | qwen3.5-9b | qwen3.5-9b | qwen3.5-9b | qwen3.5-9b | off | **qwen3.5-0.8b** |
| translate, simplify, analysis | qwen3.8-27b-4bit | same | qwen3.8-27b-8bit | same | off | **qwen3.5-0.8b** |
| generate | qwen3.8-27b-4bit | same | qwen3.8-27b-8bit | same | off | **qwen3.5-0.8b** |
| sfx | small-sfx | same | small-sfx | same | small-sfx | small-sfx |
| music | stable-audio-3-medium | same | same | same | off (short 1.3 GiB) | **stable-audio-3-medium** |
| song | yue2-3b | same | same | same | off (short 1.8 GiB with low_vram) | **yue2-3b** with `[audio] low_vram` |

On the 8 GiB card the 2B and 4B do not fit even at 7 GiB: their cuda-linux estimates carry the
3.5 GB image reserve of a block that serves images (the 2B needs 7.8 GiB at decide's context).
So every text verb lands on the 0.8B there until the 4- and 8-bit variants of phase 3 exist.

**decide on the small models.** The small tiers were added for decide (history/PHASE22-DECIDE.md
2.9) and the door's reading is per engine, not per model: vLLM (`--logprobs-mode raw_logprobs`,
run live on the 0.8B, 8a), mlx-lm (the patched logprobs, a live 2B triage on the Mac, 2.10) and
llama-server. Nothing found blocks a small model from decide. Two things to know: on the Mac the
small tiers serve text only (an image decision needs `qwen3.5-9b-vl`), and on vLLM the prefix
cache's 544-token blocks are the 0.8B's own measurement.

**Left for later phases or for Owen.**
- Measure phase 1 on the three cards (§3's rule), and re-record the PC and the Mac.
- ~~`qwen3.5-9b`'s `[local] minimum_for = ["translate", "simplify"]` still marks it the
  Foundry lineup's floor.~~ Removed (§8b).
- On a tie of size and bits the pick takes a model's own form before its vision alias, so the
  Mac decides on `qwen3.5-9b` (mlx-lm, 16 wide), not `qwen3.5-9b-vl` (mlx-vlm, width 1), though
  both fit. PHASE22's picker note said "the vision form when it fits"; that was the app's rule,
  and this is Crucible's. A decision that carries images now switches by itself (§8a).

## 8. Decide with images, the 9B marker, and an API key below 4B (2026-10-09, `feat/decide-vision-and-api-hint`)

Two rulings of Owen's from 2026-10-09, built together. Nothing was run on a card; the picks
below are the catalog's estimates against each card's budget, computed by the tests.

### 8a. Decide switches to a vision form by itself when a request carries images

> *"we do use vision sometimes for decide, so thatll have to be an option at a bare minimum."*

The vision form is the same model, so no less capable, but it costs throughput: on a Mac
mlx-vlm serves one request at a time against mlx-lm's 16, and on a 24 GB PC card the tower and
image reserve leave about 1,700 tokens of KV. So decide stays on the text form, and:

- **The pick.** `CapabilityClass.takes_images` (true on `decide` only) makes the verdict
  record a second model per granted decision, `Decision.with_images` (`verdict._image_pick`):
  1. the vision form of the text pick, when this host has one and it fits: a candidate that
     serves `image` here and is the pick itself or a `weights_of` alias of it
     (`Candidate.form_of`; `Candidate` now carries `weights_of` and `serves_images`);
  2. else the first of the class's pick order (at or below the 9B goal, most parameters,
     then most bits) that serves `image` and fits;
  3. else nothing (`""`), and the reason names what was passed over and what the smallest
     image model would need, and says to send without images or to a bigger server.

  A choice made in Settings is served with images by its own vision form the same way.
- **What each card gets** (estimates):

  | card | decide | with images | why |
  |---|---|---|---|
  | PC, 24 GiB cuda-linux, 3 GiB reserve | qwen3.5-9b | **qwen3.5-4b** | qwen3.5-9b-vl needs 21.5 GiB at decide's working context; there are 21.0 |
  | Mac Studio, 64 GiB | qwen3.5-9b | qwen3.5-9b-vl | the vision form of the same weights fits |
  | 32 GiB cuda-linux | qwen3.5-9b | qwen3.5-9b-vl | fits |
  | 16 GiB llama-windows | qwen3.5-9b | qwen3.5-9b-vl | fits (Q8_0 with its projector) |
  | 8 GiB cuda-linux | qwen3.5-0.8b | qwen3.5-0.8b | its own cuda-linux block reads images |
  | 16 GiB Mac | qwen3.5-4b | **nothing** | the small tiers serve text only on mlx; the 9B vision form is the smallest that reads images there |

- **The record shows both.** A capability row carries `with_images` and
  `with_images_reason` (written together, only on decide's granted row; absent from records
  written before this). `/v1/capability` answers both on every row (null where a class takes no
  images); decide's summary reads *"can decide, using qwen3.5-9b (goal 9B; …); with images,
  qwen3.5-4b"*, its reason (and so the doctor line) adds *"With images: …"*, and the install
  plan's row and line name it. Doctor reports a record whose image model differs from this
  build's, or that has none, as `capability_stale`.
- **The door.** `POST /v1/decide`'s `model` is optional now (`crucible api decide --model`
  and the TS SDK's `decide`/`decideItems` follow). No `model`: the decide row's `selected`,
  or with images its `with_images`. A named `model` keeps today's rules (`400
  model_text_only` when it serves no images). Refusals by name: `503 capability_undecided`
  (no record, or one from before the image pick: run `crucible capability --write`), `409
  capability_disabled`, `409 no_image_model_fits` (with the record's reason). The answer's
  `model` already names which weights served it.
- **Residency.** The door already handled a model that is not resident: the decision waits
  in the server's line and the model is loaded for it when its turn comes (`"queue": false`
  refuses `409 model_not_resident` instead). One model is resident at a time, so switching
  between the text form and the vision form is a reload; `qwen3.5-9b-vl` is `weights_of =
  "qwen3.5-9b"`, so it is served from the 9B's one download (no second pull). The tests load
  the 9B, decide with images (the 4B is loaded), decide without (the 9B again), and on a
  32 GiB card serve `qwen3.5-9b-vl` from the 9B's stamped weights alone.

### 8b. The 9B floor marker is gone

> *"we can remove it, yes."*

`[local] minimum_for` is no longer a manifest key (a manifest that still carries it is
refused as an unknown key), and everything that read it went with it:
`foundry-lineup.json` drops `floors` and each row's `minimum` and `minimumFor` (schema 3);
`modules.resolve_class` no longer resolves a class to a floor, so a module that needs a class
with several candidates names its model, as `clean` already did; the operator page's
"minimum for" chip is gone. `GET /v1/catalog` still sends `floors`, always `[]`, because the
SDKs released before this demand the key (as `license` is always null).

### 8c. An API key recommended below 4B

> *"but it can recommend using an api key if the models are under a certain size."*

- When a routable text verb's automatic pick (`generate`, the one left since 2026-10-25;
  `clean`, `translate`, `simplify` and `analysis` were routable until then) has fewer than 4B
  parameters, its reason, summary, doctor line and install-plan
  line add one sentence: *"Models under 4B give weaker results, so for better ones add an API
  key for Anthropic or OpenAI in Settings, under "Accounts this engine may spend", and send
  generate to it in the same page (or set [upstreams] and [routes] in config.toml)."*
- The threshold has one owner: `API_KEY_ADVICE_BELOW_PARAMS_B = 4` in
  `crucible/capabilityclasses.py`, read by `CapabilityClass.advises_api_key`. 4B is the
  chosen default: the 0.8B and the 2B are what small cards get today.
- It never refuses and never changes the pick. `decide` is never advised (no upstream returns
  the logprobs it reads), and neither is a model a person chose in Settings.

## 9. embed and rerank (2026-10-10, `feat/embed-rerank`)

Owen's rulings, 2026-10-10: two verbs, `embed` and `rerank`, sized by this plan exactly
(always available where they are installed, the biggest that fits up to the goal,
precedence request model > request ceiling > Settings > auto), goals Qwen3-Embedding-8B
and Qwen3-Reranker-8B. Then, the same day, the scope: *the 8B models only, at full
precision (bf16), on the PC and the Mac; no ladder below the 8B for now ("if we do [need
smaller] we can pull them")*, and *embed and rerank are an OPTIONAL install package, like
the voice/Higgs package: a machine that doesn't install it (Victoria's 8 GiB laptop) never
gets these models*. Built on the branch, not merged; nothing run on a card.

- **The classes** (`crucible/capabilityclasses.py`): `embed` (goal 8B, the
  `qwen3-embedding` family) and `rerank` (goal 8B, the `qwen3-reranker` family AND every
  decide text model). Both `job_type` `llm`, working context 8192 tokens x 1 (the model
  cards' max_length; one request at a time on llama-server's one slot).
- **The rerank lineup**: `CapabilityClass.first_families` ranks the dedicated reranker
  before every decide model whatever its size, so the automatic pick is the reranker
  wherever it fits, and a decide model (Crucible's general template, crucible/rerank.py) is
  reached by naming it in a request or choosing it in Settings. Chosen so because a
  dedicated reranker is trained for the judgement and a general model of the same size is
  not, and because the two's scores are not comparable, so the pick never swaps one for the
  other by itself.
- **The ladder is the 8B alone for now.** One manifest per verb, bf16 on both backends:
  the PC a bf16 GGUF on llama-server (one form), the Mac Qwen's own safetensors on mlx-lm.
  The sizing code is general: a smaller model is a manifest added to the family, and the
  pick ranks it by this plan's rules with no other change.
- **The package** (`classnames.PACKAGE_NAMES`, `crucible/packages.py`): `retrieval`, whose
  models are those with an `[embed]` or `[rerank]` table. `crucible install retrieval`
  refuses a server without the llm engine or a card that cannot hold the models (by name,
  nothing pulled), pulls both, writes `[packages] retrieval = true` and decides the card
  again. Where it is not installed, the verdict refuses both classes by name (naming the
  command), and so do the doors, `load-model` and install-on-submit (`409
  package_not_installed`): a server without it never pulls the models. A decide model
  chosen for rerank in Settings, or named in a request, needs no package.
- **What each card picks** (estimates, the package installed): the PC (24 GiB, 3 GiB
  reserve) embeds on `qwen3-embedding-8b` (bf16, 15.9 GiB at 8192, 5.1 GiB to spare) and
  reranks on `qwen3-reranker-8b` (17.1 GiB, 3.9 to spare); the Mac (64 GiB) the same, with
  about 30 GiB to spare. **The two are about 16 GB each in bf16, so on the PC's card they do
  not stay loaded together: they swap like any two models**, and a client alternating the
  verbs pays a reload each time (§1a.1: batch by verb). An 8 GiB card holds neither
  (`crucible install retrieval` refuses there).
- **The request's precedence** is built at these doors (crucible/verbmodel.py): `model`
  (refused `model_does_not_fit` with the verb's pick named, unless it is the Settings
  choice), then `max_params_b` (the pick again with the goal lowered to it), then the
  registered row (the Settings choice or the automatic pick). It is the first door to do
  §1a.3 per request; chat's followed (§11), and changed what a ceiling does here too.

## 10. image: a small rung (2026-10-10, `feat/image-dreamshaper-rung`)

Owen, 2026-10-10: album covers need no text, *"just something that generates artistic
images"*, on Victoria's 8 GiB laptop too. Built on the branch, not merged; measured on the
PC's card held to a laptop card's room, not yet through the worker on a card
(docs/internals/image.md "The small rung").

- **The lineup.** `image` stays a media class with no goal: its pick is the first that fits
  in the catalog's order, largest need first. `qwen-image-2.1` (19 GB on CUDA, 17.2 on the
  Mac) and now `dreamshaper-xl-lightning` (SDXL, CUDA only, 7.3 GB). The PC and the Mac
  pick Qwen-Image; an 8 GiB CUDA card with its 1 GiB allowance (7 GiB for a model) picks
  DreamShaper; a 6 GiB card has no image model.
- **The request.** `model` is now optional on `image` and `load-image`: none is served by
  the registered row (`verbmodel.registered`, the Settings choice or the pick), refused by
  name when there is none (`capability_undecided`, `capability_disabled`). A named model is
  served or refused as before (`insufficient_memory` before anything loads). No ceiling:
  image models carry no parameter count.
- **What a client reads.** `GET /v1/playground` marks the registered model `registered`
  and lists it first among the image pages, so a client that takes the first ready image
  page (B-Sides) takes the verb's pick; each image page's `facts` give the model's native
  size, its quality floor, its defaults and what a negative prompt costs it.
- **Install.** An 8 GiB host pulls only DreamShaper (`crucible models pull
  dreamshaper-xl-lightning`, or install-on-submit for a job that names no model), never
  the 33 GB Qwen-Image.

## 11. Verb-addressed chat with a size ceiling (2026-10-11, `feat/chat-verb-ceiling`)

Phase 2's door (§3 item 2), without the `lyrics` verb. The case, Owen 2026-10-11: B-Sides
wants "the biggest chat model this server can run, at most 4B parameters", with a JSON schema.
Then, the same day, what a ceiling means:

> *"crucible servers will likely have designated 'biggest' chat models already configured.
> like victoria's is 8 bit 4b … that's the one chat will always use. the local crucible
> server (pc) has 27b … b sides doesnt need it that big, so itll call the maximum of 4b 16
> bit here."*

**The ceiling caps the server's own pick and never raises it.** The verb's registered model
(the Settings choice, else Crucible's pick: the capability record's row) is kept when its
`params_b` is at or below the ceiling. Only a pick above it is replaced, by rule 3 run with
the goal lowered to the ceiling: at or below it, the most parameters, then the most bits,
that fit this card. So no precision is ever asked for: 16-bit wins wherever it fits,
because bits are the second key of the pick order, and the 8-bit is reached only where the
16-bit does not fit. A server whose record is missing has no pick to cap
(`capability_undecided`); one whose row is off (rerank without the retrieval package) gets
the ceiling's pick. One owner: `crucible/verbmodel.py`, the same `resolve` embed and rerank
use, so their ceilings changed with it (a ceiling at or above their 8B keeps it).

**The wire.**

- Chat (`POST /v1/openai/chat/completions`, `/openai/v1/chat/completions`): `model` left out
  or null, with `verb` (`generate`, the default and since 2026-10-25 the only one:
  `classnames.CHAT_VERBS`; a retired verb is `unknown_verb` saying it was retired to the apps)
  and/or `max_params_b`. Both are taken off the body; the engine is
  sent exactly the body a chat naming the chosen model would send, and the reply's `model`
  is the chosen id. Residency is the chat door's own: it waits in the line and its model is
  loaded, or `"queue": false` is `409 model_not_resident` naming it. `verb` beside a `model`
  holds that model to the verb (`model_not_for_verb`, `model_does_not_fit` unless it is
  the Settings choice); a `model` with no verb is served as named, as before. The door has no
  identity block of its own to add to; `model` is the identity.

  ```json
  {"max_params_b": 4, "messages": [...],
   "response_format": {"type": "json_schema", "json_schema": {...}},
   "json_whitespace": "compact"}
  → 200 {"model": "qwen3.5-4b", "choices": [...]}
  ```
- Queue session (`POST /v1/queue/sessions`): `{"act": "generate", "max_params_b": 4}`; the
  verb is `act` (any class with a goal); the ticket's new `model` names the model it opens
  with, so an app learns which model to hold.
- `load-model`: `{"type": "load-model", "params": {"verb": "generate", "max_params_b": 4}}`
  (verb default `generate`, any class with a goal); the job's `model` is the chosen id. The
  job-type hook is now `choose_model(model, params)` (image's `registered_model()` folded in).
- Refused by name: `model_with_ceiling` (a model and a ceiling, at every door),
  `unknown_verb`, `verb_not_for_chat`, `verb_not_sized` (a class with no goal),
  `nothing_fits_ceiling`, `form_without_model`, `invalid_request` (a ceiling that is not a
  number above 0).
- Discovery: feature `chat.verbs`; `GET /v1/info` `verbs` lists the five chat verbs beside
  embed and rerank, their route the chat door, with `registered` and `models`.

**The preview: `GET /v1/resolve`** (Owen, 2026-10-11: *"we should have some way to tell
which model will be used before crucible picks it"*). Read-only: nothing is loaded, reserved,
pulled or queued. Its query is the request's own choosing fields, `verb` (default `generate`),
`model`, `max_params_b`, `form`, and `images` for decide, and it chooses by calling the very
function each door calls: the chat door's `verbmodel.chat_model` (and its `refuse_unservable`),
embed's and rerank's `verbmodel.resolve` (and rerank's `refuse_unscorable`), decide's
`decide_model`, the image job's `jobs.resolve_model`. The answer: `model`, `source` (`model`,
`max_params_b`, `settings`, `auto`), `params_b`, `bits`, `engine`, `form`, `installed`,
`resident`, `fit` (`need_bytes` against `available_bytes` at the verb's working context) and
`facts` (a text model's `GET /v1/models` row; an image model's playground facts, so an app can
size a picture to the model it will get: Qwen-Image paints well from 256, DreamShaper from
768). A request the door would refuse while choosing answers 200 with `refused`: the door's own
status, code, message and details. The tests send each lever to the door and to the preview
and compare. What a door refuses later, about the body itself (a schema, a prefill), the
preview does not read. `verb=decide` and `verb=image` refuse a ceiling, as their doors have no
such field (`invalid_request`; `verb_not_sized` for image). A disabled image job previews as
`job_type_disabled`, where a real submit may instead start an install (`installing`).

```text
GET /v1/resolve?max_params_b=4
→ {"verb": "generate", "door": "POST /v1/openai/chat/completions", "model": "qwen3.5-4b",
   "source": "max_params_b", "params_b": 4, "bits": 16, "engine": "vllm",
   "fit": {"fits": true, "need_bytes": ..., "available_bytes": ..., "context_tokens": 8192,
           "concurrency": 1}, "facts": {...the /v1/models row...}, "refused": null}
```

**Every chat says what served it.** The chat door prints one stderr line per completion,
streamed or not, as decide, embed and rerank do: `crucible: chat on 'qwen3.5-4b' (ceiling) for
b-sides: waited 3 ms, answered in 812 ms; 412 in (256 cached), 95 out; finish stop; max_tokens
1024; response_format json_schema`, `; streamed` on a stream. How it was chosen is `named`,
`ceiling`, `server pick, settings` or `server pick, auto`; a truncation reads `finish length`.
Never the messages, the answer or the schema.

**The B-Sides case** (`generate` at generate's 8192 tokens x 1; estimates, not measured):

| host | budget | registered | at most 4B | why |
|---|---|---|---|---|
| PC, 24 GiB cuda-linux, 3 GiB reserve | 21.0 GiB | qwen3.8-27b-4bit | **qwen3.5-4b** (vLLM bf16, 12.2 GiB) | 27B is above 4; the bf16 4B fits |
| Mac Studio, 64 GiB, 25% reserve | 48.0 GiB | qwen3.8-27b-8bit | **qwen3.5-4b** (mlx bf16, 10.0 GiB) | the same; the 8-bit 4B has no mlx block |
| Victoria, 8 GiB cuda-linux, 1 GiB reserve | 7.0 GiB | qwen3.5-4b-8bit | **qwen3.5-4b-8bit** (W8A16, 5.9 GiB) | its own pick is already 4B: kept |

**Not done here.**
- `decide` takes no ceiling: its door also picks a vision form for a request with images
  (§8a), and a ceiling would need its own image pick; a decide request names a model or
  takes the registered one, as before.
- `[routes]` is not read by the chat door: a verb-addressed chat is served locally, never
  sent upstream by a route (the door has never consulted `[routes]`; an app that wants an
  upstream names `<upstream>/<id>`).
- A request's own context (`?context_tokens=`, §1a.2) does not yet narrow the pick; the
  verb's working context does.
- A session opened with `act` alone still opens on whatever is resident; only
  `max_params_b` asks the server to choose.
