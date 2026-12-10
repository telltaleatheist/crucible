"""Name a Drama 3 request's generated codes by a key the client chose (sglang-omni 0.2.0).

The drama3-codes-out patch writes each request's codes under its request id, which the
client learns only from the response, after the vocoder has decoded the audio (~2.6 s a
chunk on owens-pc, CRU-56). Crucible's lanes send a lane's next chunk the moment the
previous take's codes exist, so the client names the file itself.

The key rides the request's `references`, the one carrier the HTTP layer passes through for
Drama 3 (v1 used `stage_params`, which sglang-omni's speech service refuses for this model
before the model code sees it: HTTP 400 on owens-pc, 2026-12-10):

  a reference `{"text": "[crucible-codes-key] <key>", "vq_codes": [[0]]}`;
  the preprocessor drops it before any reference or history is built;
  the engine stage writes the codes to `$CRUCIBLE_DRAMA3_CODES_DIR/key-<key>.npy` too.

  models/fishaudio_drama3/speech_request.py   the key reference is dropped
  models/fishaudio_drama3/request_builders.py the result adapter writes the key file

Requires the drama3-codes-out patch (its writer). Without a key reference nothing changes.

Usage: <env python> patch_sglang_omni_drama3_codes_key.py <env prefix>

Idempotent by marker; all-or-nothing across the two files; pinned to sglang-omni 0.2.0. An
env that holds v1's edits keeps them (inert: nothing sends stage_params) and gains v2's.
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/fishaudio_drama3"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.2.0"

TAG = "# PATCH (crucible drama3-codes-key v2, envs/tts/patches/patch_sglang_omni_drama3_codes_key.py)"
CODES_OUT_TAG = (
    "# PATCH (crucible drama3-codes-out v1, envs/tts/patches/patch_sglang_omni_drama3_codes_out.py)"
)
#: What starts the key reference's text; the rest is the key.
KEY_MARK = "[crucible-codes-key] "

EDITS = {
    "speech_request.py": (
        (
            "        text, reference_descriptors = speech_inputs(request.inputs)\n",
            "        text, reference_descriptors = speech_inputs(request.inputs)\n"
            "        reference_descriptors = [  " + TAG + "\n"
            "            descriptor\n"
            "            for descriptor in reference_descriptors\n"
            "            if not str(descriptor.get(\"text\") or \"\").startswith("
            + repr(KEY_MARK) + ")\n"
            "        ]\n",
        ),
    ),
    "request_builders.py": (
        (
            "        _crucible_write_codes(payload.request_id, payload.data.frames)  "
            + CODES_OUT_TAG + "\n",
            "        _crucible_write_codes(payload.request_id, payload.data.frames)  "
            + CODES_OUT_TAG + "\n"
            "        _crucible_inputs = getattr(payload.request, \"inputs\", None)  " + TAG + "\n"
            "        for _crucible_reference in (\n"
            "            (_crucible_inputs.get(\"references\") or [])\n"
            "            if isinstance(_crucible_inputs, dict) else []\n"
            "        ):\n"
            "            _crucible_text = str(\n"
            "                (_crucible_reference.get(\"text\") if isinstance(_crucible_reference, dict)\n"
            "                 else getattr(_crucible_reference, \"text\", None)) or \"\"\n"
            "            )\n"
            "            if _crucible_text.startswith(" + repr(KEY_MARK) + "):\n"
            "                _crucible_write_codes(\n"
            "                    \"key-\" + _crucible_text[len(" + repr(KEY_MARK) + "):].strip(),\n"
            "                    payload.data.frames,\n"
            "                )\n",
        ),
    ),
}


def package_dir(prefix: str) -> str:
    hits = sorted(
        {
            os.path.realpath(p)
            for p in glob.glob(
                f"{prefix}/lib/python*/site-packages/{PACKAGE_REL}/request_builders.py"
            )
        }
    )
    if not hits:
        raise SystemExit(
            f"NOT_FOUND: no {PACKAGE_REL}/request_builders.py under "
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
        raise SystemExit("usage: patch_sglang_omni_drama3_codes_key.py <env-prefix>")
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
    if CODES_OUT_TAG not in live["request_builders.py"]:
        fail("REQUIRES_CODES_OUT", "apply patch_sglang_omni_drama3_codes_out.py first")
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
        snapshot = paths[name] + ".pre-codes-key"
        if not os.path.exists(snapshot):
            shutil.copy2(paths[name], snapshot)
        with open(paths[name], "w", encoding="utf-8", newline="") as handle:
            handle.write(patched)
        print("PATCHED " + paths[name])
    for name in EDITS:
        if name not in plan:
            print("ALREADY_PATCHED " + paths[name])


if __name__ == "__main__":
    main()
