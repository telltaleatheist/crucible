"""Give sglang-omni 0.2.0's Fish Audio Drama 3 render history turns (CRU-56).

Crucible renders a chapter with its earlier accepted takes fed back (CRU-62): the
chapter's anchor and the previous take, each as a user turn (its text) and an
assistant voice turn (its codes) between the system block and the chunk's own turn.
That is audio.cpp's `previous_takes` layout (fish_drama3 prompt.cpp) and mlx-audio's
`build_frames(references, history, target)`. Upstream's prompt builder only knows
references in the system block, so this adds the turns, and carries them in on the
request's existing `references` list, so the HTTP layer is untouched:

  a reference whose `text` starts with HISTORY_MARK is a history turn, in order;
  its codes are the reference's `vq_codes` or its audio encoded, as any reference's.

  models/fishaudio_drama3/prompt.py
      build_prompt_rows(..., history=[ReferencePart]) lays each turn out as
      <|im_start|>user\\n<|speaker:0|> text<|im_end|>\\n
      <|im_start|>assistant\\n<|voice|>codes<|im_end|>\\n
      after the system block and before the chunk's own turn.
  models/fishaudio_drama3/speech_request.py
      splits the marked references off as the history and passes them in.

Without a marked reference nothing changes: the prompt rows are upstream's.

Usage: <env python> patch_sglang_omni_drama3_history.py <env prefix>

Idempotent by marker; all-or-nothing across the two files; pinned to
sglang-omni 0.2.0. A .orig snapshot of each file is kept.
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/fishaudio_drama3"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.2.0"

TAG = "# PATCH (crucible drama3-history v1, envs/tts/patches/patch_sglang_omni_drama3_history.py)"
#: What starts a history turn's `text` on the wire; the rest is the turn's text.
HISTORY_MARK = "[crucible-history] "

EDITS = {
    "prompt.py": (
        (
            "    codebook_size: int,\n"
            ") -> torch.Tensor:\n",
            "    codebook_size: int,\n"
            "    history: list[ReferencePart] | None = None,  " + TAG + "\n"
            ") -> torch.Tensor:\n",
        ),
        (
            "    validate_caller_text(text, \"input\")\n"
            "    segments += [MESSAGE_END, \"<|im_start|>user\\n\", with_speaker_tag(text, 0)]\n",
            "    validate_caller_text(text, \"input\")\n"
            "    segments.append(MESSAGE_END)\n"
            "    for turn_index, turn in enumerate(history or ()):  " + TAG + "\n"
            "        location = f\"history.{turn_index}\"\n"
            "        validate_caller_text(turn.transcript, location)\n"
            "        validate_audio_codes(\n"
            "            turn.audio_codes, num_codebooks, codebook_size, location\n"
            "        )\n"
            "        segments += [\n"
            "            \"<|im_start|>user\\n\",\n"
            "            with_speaker_tag(turn.transcript, 0),\n"
            "            MESSAGE_END,\n"
            "            GENERATION_START,\n"
            "            turn.audio_codes,\n"
            "            MESSAGE_END,\n"
            "        ]\n"
            "    segments += [\"<|im_start|>user\\n\", with_speaker_tag(text, 0)]\n",
        ),
    ),
    "speech_request.py": (
        (
            "        references = [\n"
            "            ReferencePart(\n"
            "                transcript=with_speaker_tag(transcript, 0),\n"
            "                audio_codes=self.reference_audio_codes(descriptor, index),\n"
            "            )\n"
            "            for index, (descriptor, transcript) in enumerate(\n"
            "                zip(reference_descriptors, transcripts, strict=True)\n"
            "            )\n"
            "        ]\n",
            "        history_mark = " + repr(HISTORY_MARK) + "  " + TAG + "\n"
            "        history = [\n"
            "            ReferencePart(\n"
            "                transcript=transcript[len(history_mark):],\n"
            "                audio_codes=self.reference_audio_codes(descriptor, index),\n"
            "            )\n"
            "            for index, (descriptor, transcript) in enumerate(\n"
            "                zip(reference_descriptors, transcripts, strict=True)\n"
            "            )\n"
            "            if transcript.startswith(history_mark)\n"
            "        ]\n"
            "        references = [\n"
            "            ReferencePart(\n"
            "                transcript=with_speaker_tag(transcript, 0),\n"
            "                audio_codes=self.reference_audio_codes(descriptor, index),\n"
            "            )\n"
            "            for index, (descriptor, transcript) in enumerate(\n"
            "                zip(reference_descriptors, transcripts, strict=True)\n"
            "            )\n"
            "            if not transcript.startswith(history_mark)\n"
            "        ]\n",
        ),
        (
            "                num_codebooks=self.num_codebooks,\n"
            "                codebook_size=self.codebook_size,\n"
            "            )\n",
            "                num_codebooks=self.num_codebooks,\n"
            "                codebook_size=self.codebook_size,\n"
            "                history=history,  " + TAG + "\n"
            "            )\n",
        ),
    ),
}


def package_dir(prefix: str) -> str:
    hits = sorted(
        {
            os.path.realpath(p)
            for p in glob.glob(
                f"{prefix}/lib/python*/site-packages/{PACKAGE_REL}/prompt.py"
            )
        }
    )
    if not hits:
        raise SystemExit(
            f"NOT_FOUND: no {PACKAGE_REL}/prompt.py under "
            f"{prefix}/lib/python*/site-packages"
        )
    if len(hits) > 1:
        raise SystemExit(
            f"AMBIGUOUS: {len(hits)} distinct site-packages trees under {prefix}: {hits}"
        )
    return os.path.dirname(hits[0])


def read(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def fail(code: str, message: str) -> None:
    print(f"{code}: {message}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    prefix = (sys.argv[1] if len(sys.argv) > 1 else "").rstrip("/")
    if not prefix:
        raise SystemExit("usage: patch_sglang_omni_drama3_history.py <env-prefix>")
    package = package_dir(prefix)
    paths = {name: os.path.join(package, name) for name in EDITS}
    live = {name: read(path) for name, path in paths.items()}
    todo = [name for name in EDITS if TAG not in live[name]]
    if not todo:
        for name in EDITS:
            print("ALREADY_PATCHED " + paths[name])
        return
    version_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(package))), VERSION_REL
    )
    found = re.search(r'__version__\s*=\s*"([^"]+)"', read(version_path))
    version = found.group(1) if found else None
    if version != EXPECTED_VERSION:
        fail(
            "VERSION_MISMATCH",
            f"this patch was derived against sglang-omni {EXPECTED_VERSION} and "
            f"{version_path} says {version!r}; re-derive it",
        )
    plan = {}
    for name in todo:
        patched = live[name]
        for old, new in EDITS[name]:
            if patched.count(old) != 1:
                fail(
                    "ANCHOR_NOT_FOUND",
                    f"expected exactly one {old.strip()[:80]!r} in {paths[name]}, "
                    f"found {patched.count(old)}",
                )
            patched = patched.replace(old, new)
        plan[name] = patched
    for name, patched in plan.items():
        shutil.copy2(paths[name], paths[name] + ".orig")
        with open(paths[name], "w", encoding="utf-8", newline="") as handle:
            handle.write(patched)
        print("PATCHED " + paths[name])
    for name in EDITS:
        if name not in plan:
            print("ALREADY_PATCHED " + paths[name])


if __name__ == "__main__":
    main()
