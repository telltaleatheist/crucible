from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .alignmodels import align_manifests_dir, load_all_align_manifests
from .asrmodels import asr_manifests_dir, load_all_asr_manifests
from .audiomodels import (
    audio_manifests_dir,
    load_music_manifests,
    load_sfx_manifests,
    load_song_manifests,
)
from .classnames import CLASS_NAMES, RETRIEVAL_PACKAGE, ROUTABLE_CLASSES, SELECTABLE_CLASSES
from .denoisemodels import denoise_manifests_dir, load_all_denoise_manifests
from .enginespec import UNSTATED_ENGINE_CONCURRENCY
from .fit import Candidate, CatalogCandidates, WorkingContext, cached_catalog
from .imagemodels import image_manifests_dir, load_all_image_manifests
from .manifests import BACKEND_ENGINES, load_all_manifests, manifests_dir
from .pages import PAGE_CONCURRENCY
from .rvcmodels import load_all_rvc_manifests, rvc_manifests_dir
from .scoremodels import load_all_score_manifests, score_manifests_dir
from .segmentmodels import (
    load_cutout_manifests,
    load_select_manifests,
    segment_manifests_dir,
)
from .videomodels import load_all_video_manifests, load_clip_manifests, video_manifests_dir
from .voicecatalog import load_all_voices

CATALOG_DIRECTORY: dict[Callable[..., dict[str, Any]], Callable[[], Path]] = {
    load_all_manifests: manifests_dir,
    load_all_asr_manifests: asr_manifests_dir,
    load_all_align_manifests: align_manifests_dir,
    load_all_rvc_manifests: rvc_manifests_dir,
    load_all_denoise_manifests: denoise_manifests_dir,
    load_all_image_manifests: image_manifests_dir,
    load_sfx_manifests: audio_manifests_dir,
    load_music_manifests: audio_manifests_dir,
    load_song_manifests: audio_manifests_dir,
    load_cutout_manifests: segment_manifests_dir,
    load_select_manifests: segment_manifests_dir,
    load_all_video_manifests: video_manifests_dir,
    load_clip_manifests: video_manifests_dir,
    load_all_score_manifests: score_manifests_dir,
}


def _from_catalog(
    load: Callable[..., dict[str, Any]],
    *families: str,
    aliases: bool = False,
) -> CatalogCandidates:
    return CatalogCandidates(load, families or None, aliases, CATALOG_DIRECTORY.get(load))


# How a goal of "the largest that fits" (Goal.params_b None) reads in sentences.
LARGEST_WORDS = "the largest that fits"


@dataclass(frozen=True)
class Goal:
    """The size a verb is meant to run at (docs/VERB-SIZING.md rule 2). The automatic pick
    never goes above it; below it the verb is smaller, never off. `params_b` None is the
    goal "the largest that fits": the pick still ranks by size, and nothing is above it."""

    params_b: float | None
    source: str

    @property
    def words(self) -> str:
        return LARGEST_WORDS if self.params_b is None else f"{self.params_b:g}B"

    def admits(self, params_b: float) -> bool:
        return self.params_b is None or params_b <= self.params_b

    def to_dict(self) -> dict[str, Any]:
        return {"params_b": self.params_b, "source": self.source}


# Below this many parameters, a routable text verb's automatic pick recommends an API key
# (docs/VERB-SIZING.md section 8). Owen 2026-10-09: "it can recommend using an api key if
# the models are under a certain size". 4B is the chosen default: the 0.8B and the 2B are
# what cards under 16 GiB get for every text verb today, and they are the ones whose answers
# fall furthest short. It only recommends: it never refuses and never changes the pick.
API_KEY_ADVICE_BELOW_PARAMS_B = 4


@dataclass(frozen=True)
class CapabilityClass:
    name: str
    job_type: str
    purpose: str
    plainly: str
    noun: str
    candidates: Callable[[str], tuple[Candidate, ...]] | None
    routable: bool = False
    work: "WorkingContext | None" = None
    client_sized: bool = False
    goal: "Goal | None" = None
    # A request of this class may carry images, so its record names the model that serves
    # those too (docs/VERB-SIZING.md section 8): `decide`.
    takes_images: bool = False
    # Families whose models the pick ranks before every other candidate, whatever their
    # size (docs/VERB-SIZING.md section 9): `rerank` takes its dedicated rerankers before
    # the general text models that can also judge relevance. Empty: one ranking for all.
    first_families: tuple[str, ...] = ()
    # The optional package (classnames.PACKAGE_NAMES) whose models this class picks from:
    # where it is not installed, the class picks nothing of it and says so by name; a
    # model outside it chosen in Settings is still served (`rerank` on a decide model).
    package: str | None = None

    def advises_api_key(self, picked: Candidate) -> bool:
        """The automatic pick is small enough to recommend an API key instead: a routable
        class (an upstream can take its work; `decide` reads logprobs no upstream returns)
        with a goal, whose pick has fewer than API_KEY_ADVICE_BELOW_PARAMS_B parameters."""
        return (
            self.routable
            and self.goal is not None
            and picked.params_b is not None
            and picked.params_b < API_KEY_ADVICE_BELOW_PARAMS_B
        )

    def pick_order(self, found: tuple[Candidate, ...]) -> tuple[Candidate, ...]:
        """The candidates the automatic pick may take, best first (docs/VERB-SIZING.md
        rule 3): at or below the goal, the most parameters, then the highest precision,
        then a model's own form before a `weights_of` alias of it (the alias is the same
        weights with more to hold). The catalog's order, largest need first, settles the
        rest. A class with no goal keeps the catalog's order whole. A class with
        `first_families` ranks those families' models ahead of the rest (section 9)."""
        if self.goal is None:
            # A voice that loads only with a reference clip goes last (CRU-54): a pick of
            # it fails every request that carries none. Drama 3's zero-shot row needs
            # 32 GB and, largest first, would otherwise be the Mac's automatic voice.
            return tuple(sorted(found, key=lambda c: c.needs_reference))
        for candidate in found:
            if candidate.params_b is None or candidate.bits is None:
                missing = "params_b" if candidate.params_b is None else "bits"
                raise ValueError(
                    f"{candidate.id} is a candidate for {self.name}, whose goal is "
                    f"{self.goal.words}, and its manifest states no {missing} for this "
                    "backend: the pick ranks by both. State it in the manifest"
                )
        return tuple(
            sorted(
                (c for c in found if self.goal.admits(c.params_b)),
                key=lambda c: (
                    bool(self.first_families) and c.family not in self.first_families,
                    -c.params_b,
                    -c.bits,
                    c.alias,
                ),
            )
        )


DECIDE_STATE_TOKENS = 8192

GENERATE_DEFAULT_TOKENS = 8192

TEXT_FAMILIES = ("qwen4", "qwen3.8", "qwen3.5")

TEXT_FAMILIES_NOUN = "qwen4, qwen3.8 and qwen3.5 variants"

TEXT_MODELS = _from_catalog(load_all_manifests, *TEXT_FAMILIES)

CHAT_GOAL = Goal(
    params_b=None,
    source=(
        "Owen 2026-12-05: \"it should be able to request the largest available model, "
        "which is now the 35b. instead of defaulting to the 27b i want it to pull the 35b "
        "if it requests the biggest\" (docs/VERB-SIZING.md rule 2); it was 27B from "
        "2026-10-09 (\"chat should shoot for 27b\")"
    ),
)

DECIDE_GOAL = Goal(
    params_b=9,
    source=(
        "Owen 2026-10-09: \"decide shoots for 9b\" and \"each job should have a goal "
        "- 9b 16 bit for decide, for example\" (docs/VERB-SIZING.md rule 2)"
    ),
)

EMBED_GOAL = Goal(
    params_b=8,
    source=(
        "Owen 2026-10-10: embed's goal is Qwen3-Embedding-8B; for now the catalog ships "
        "the 8B alone at bf16, and a smaller one is a manifest added when it is needed "
        "(docs/VERB-SIZING.md section 9)"
    ),
)

RERANK_GOAL = Goal(
    params_b=8,
    source=(
        "Owen 2026-10-10: rerank's goal is Qwen3-Reranker-8B; for now the catalog ships "
        "the 8B alone at bf16, and a smaller one is a manifest added when it is needed "
        "(docs/VERB-SIZING.md section 9)"
    ),
)

EMBED_FAMILY = "qwen3-embedding"

RERANK_FAMILY = "qwen3-reranker"

VERB_WORK_TOKENS = 8192

# Who picks a class's model, and why the client never picks the quantization:
# docs/MODEL-CHOICE.md. The text classes it was written for (`clean`, `translate`,
# `simplify`, `analysis`) were retired to the apps on 2026-10-25 (classnames.RETIRED_CLASSES);
# `generate` and `decide` carry what it ruled.
CLASSES: tuple[CapabilityClass, ...] = (
    CapabilityClass(
        name="echo",
        job_type="echo",
        purpose="the test job type; it never touches the accelerator",
        plainly="run the test job",
        noun="engines",
        candidates=None,
    ),
    CapabilityClass(
        name="generate",
        job_type="llm",
        routable=True,
        client_sized=True,
        work=WorkingContext(
            tokens=GENERATE_DEFAULT_TOKENS,
            concurrency=1,
            source=(
                "Owen 2026-09-23: \"context limit can be set to 8k tokens by "
                "default, and it can request higher\"; one in flight, as its "
                "first measured user (ContentStudio, whose calls are serial) "
                "sends. A client states its own with ?context_tokens= and "
                "?concurrency= (ContentStudio asks for up to its "
                "LOCAL_FIELD_CTX_MAX, 40960)"
            ),
        ),
        purpose="open-ended text generation, with a 27B as its goal",
        plainly="generate text",
        noun=TEXT_FAMILIES_NOUN,
        candidates=TEXT_MODELS,
        goal=CHAT_GOAL,
    ),
    CapabilityClass(
        name="decide",
        job_type="llm",
        routable=False,
        work=WorkingContext(
            tokens=DECIDE_STATE_TOKENS,
            concurrency=2,
            source=(
                f"one {DECIDE_STATE_TOKENS}-token state (Foundry's Categorize "
                "tile: ~24 blocks with 12 of context each side) shared through "
                f"the prefix cache by up to {UNSTATED_ENGINE_CONCURRENCY} "
                "questions (enginespec.UNSTATED_ENGINE_CONCURRENCY), whose tails at "
                "one 544-token vLLM block each (docs/internals/engines-and-capability.md, \"The decision door\") come to "
                "about one more state"
            ),
        ),
        purpose="one-forward-pass decisions (the decision door)",
        plainly="decide",
        noun=TEXT_FAMILIES_NOUN,
        candidates=_from_catalog(load_all_manifests, *TEXT_FAMILIES, aliases=True),
        goal=DECIDE_GOAL,
        takes_images=True,
    ),
    CapabilityClass(
        name="embed",
        job_type="llm",
        routable=False,
        work=WorkingContext(
            tokens=VERB_WORK_TOKENS,
            concurrency=1,
            source=(
                f"one input of up to {VERB_WORK_TOKENS} tokens at a time: llama-server "
                "embeds a request's inputs in turn on its one slot, and the Mac's items "
                "route reads them as rows of the same forward, bounded the same way; "
                "Qwen3-Embedding's model card embeds at max_length 8192"
            ),
        ),
        purpose="text to vectors (the embed door)",
        plainly="embed text",
        noun="embedding models",
        candidates=_from_catalog(load_all_manifests, EMBED_FAMILY),
        goal=EMBED_GOAL,
        package=RETRIEVAL_PACKAGE,
    ),
    CapabilityClass(
        name="rerank",
        job_type="llm",
        routable=False,
        work=WorkingContext(
            tokens=VERB_WORK_TOKENS,
            concurrency=1,
            source=(
                f"one query and one document at a time, up to {VERB_WORK_TOKENS} tokens "
                "together: llama-server scores each document's reply in turn on its one "
                "slot over the query it holds in its cache; Qwen3-Reranker's model card "
                "scores at max_length 8192"
            ),
        ),
        purpose="relevance scores for documents against a query (the rerank door)",
        plainly="rerank documents",
        noun="rerankers and text models",
        candidates=_from_catalog(load_all_manifests, RERANK_FAMILY, *TEXT_FAMILIES),
        goal=RERANK_GOAL,
        first_families=(RERANK_FAMILY,),
        package=RETRIEVAL_PACKAGE,
    ),
    CapabilityClass(
        name="pages",
        job_type="llm",
        work=WorkingContext(
            tokens=32768,
            concurrency=PAGE_CONCURRENCY,
            source=(
                "models/dots-mocr.toml: context_default 32768 on cuda-linux, and "
                "one page is 3,450 (a book) to 14,400 (the largest) image tokens plus up to "
                f"16384 of answer, at the {PAGE_CONCURRENCY} pages in flight "
                "crucible/pages.py publishes to clients"
            ),
        ),
        purpose="reading page images (the VLM door)",
        plainly="read pages",
        noun="page readers",
        candidates=_from_catalog(load_all_manifests, "dots"),
    ),
    CapabilityClass(
        name="tts",
        job_type="tts",
        purpose="narration",
        plainly="narrate",
        noun="voices",
        candidates=_from_catalog(load_all_voices),
    ),
    CapabilityClass(
        name="asr",
        job_type="asr",
        purpose="transcription",
        plainly="transcribe",
        noun="transcribers",
        candidates=_from_catalog(load_all_asr_manifests, aliases=True),
    ),
    CapabilityClass(
        name="align",
        job_type="align",
        purpose="forced alignment",
        plainly="align audio to text",
        noun="aligners",
        candidates=_from_catalog(load_all_align_manifests),
    ),
    CapabilityClass(
        name="rvc",
        job_type="rvc",
        purpose="voice conversion",
        plainly="convert a voice",
        noun="RVC models",
        candidates=_from_catalog(load_all_rvc_manifests),
    ),
    CapabilityClass(
        name="denoise",
        job_type="denoise",
        purpose="noise removal and stem separation",
        plainly="remove noise or split stems",
        noun="separator models",
        candidates=_from_catalog(load_all_denoise_manifests),
    ),
    CapabilityClass(
        name="image",
        job_type="image",
        purpose="image generation from a text prompt",
        plainly="generate images",
        noun="image models",
        candidates=_from_catalog(load_all_image_manifests),
    ),
    CapabilityClass(
        name="sfx",
        job_type="audio",
        purpose="sound effects from a text prompt",
        plainly="make sound effects",
        noun="sound-effect models",
        candidates=_from_catalog(load_sfx_manifests),
    ),
    CapabilityClass(
        name="music",
        job_type="audio",
        purpose="instrumental music from a text prompt",
        plainly="make music",
        noun="music models",
        candidates=_from_catalog(load_music_manifests),
    ),
    CapabilityClass(
        name="song",
        job_type="audio",
        purpose="songs with sung vocals from lyrics and style tags",
        plainly="make songs with vocals",
        noun="song models",
        candidates=_from_catalog(load_song_manifests),
    ),
    CapabilityClass(
        name="cutout",
        job_type="segment",
        purpose="the main subject's mask and cutout from a picture (background removal)",
        plainly="cut out a picture's subject",
        noun="cutout models",
        candidates=_from_catalog(load_cutout_manifests),
    ),
    CapabilityClass(
        name="select",
        job_type="segment",
        purpose="the mask of the object a caller points at with points or a box",
        plainly="select what is pointed at in a picture",
        noun="selection models",
        candidates=_from_catalog(load_select_manifests),
    ),
    CapabilityClass(
        name="video",
        job_type="video",
        purpose="video clips with synchronized sound from a text prompt or a start image",
        plainly="make video",
        noun="video models",
        candidates=_from_catalog(load_clip_manifests),
    ),
    CapabilityClass(
        name="score",
        job_type="score",
        purpose="a YuE2-native ABC score transcribed from a recorded song",
        plainly="transcribe a song into a score",
        noun="score transcribers",
        candidates=_from_catalog(load_all_score_manifests),
    ),
)

BY_NAME: dict[str, CapabilityClass] = {entry.name: entry for entry in CLASSES}


def _names_agree_with_classnames() -> None:
    stated = {
        "CLASS_NAMES": (CLASS_NAMES, tuple(entry.name for entry in CLASSES)),
        "ROUTABLE_CLASSES": (
            ROUTABLE_CLASSES,
            tuple(entry.name for entry in CLASSES if entry.routable),
        ),
        "SELECTABLE_CLASSES": (
            SELECTABLE_CLASSES,
            tuple(entry.name for entry in CLASSES if entry.candidates is not None),
        ),
    }
    for name, (named, built) in stated.items():
        if named != built:
            raise RuntimeError(
                f"crucible/classnames.py {name} is {named} but capability.CLASSES "
                f"builds {built}; change crucible/classnames.py to match"
            )


_names_agree_with_classnames()


def classes_for_job_type(job_type: str) -> tuple[CapabilityClass, ...]:
    return tuple(entry for entry in CLASSES if entry.job_type == job_type)


def models_by_class() -> dict[str, set[str]]:
    served: dict[str, set[str]] = {}
    for entry in CLASSES:
        source = entry.candidates
        if not isinstance(source, CatalogCandidates):
            continue
        if source.load is not load_all_manifests:
            continue
        served[entry.name] = {c.id for kind in BACKEND_ENGINES for c in source(kind)}
    return served


def classes_for_model(model_id: str) -> tuple[str, ...]:
    catalog = cached_catalog(load_all_manifests, manifests_dir)
    if model_id not in catalog:
        raise ValueError(
            f"{model_id!r} is not a model in this build's catalog; it ships "
            f"{sorted(catalog)}"
        )
    return tuple(
        name for name, served in models_by_class().items() if model_id in served
    )


__all__ = [
    "API_KEY_ADVICE_BELOW_PARAMS_B",
    "BY_NAME",
    "CATALOG_DIRECTORY",
    "CHAT_GOAL",
    "CLASSES",
    "CapabilityClass",
    "DECIDE_GOAL",
    "EMBED_FAMILY",
    "EMBED_GOAL",
    "RERANK_FAMILY",
    "RERANK_GOAL",
    "DECIDE_STATE_TOKENS",
    "GENERATE_DEFAULT_TOKENS",
    "Goal",
    "ROUTABLE_CLASSES",
    "SELECTABLE_CLASSES",
    "TEXT_FAMILIES",
    "TEXT_MODELS",
    "classes_for_job_type",
    "classes_for_model",
    "models_by_class",
]
