"""Hand back the codes sglang-omni 0.2.0's Fish Audio Drama 3 generated for a request (CRU-56).

Crucible feeds a chapter's earlier takes back as history turns (the drama3-history patch).
Sent as audio, every take is re-encoded by the codec on the CPU: ~35 s per chunk on
owens-pc, the most of an anchor+previous render's time. The codes the take was generated
from are a better history and cost nothing, but /v1/audio/speech returns audio only.

So the engine stage writes each finished request's frames, when the server was started
with CRUCIBLE_DRAMA3_CODES_DIR, to `<dir>/<request id>.npy`: int16 [num_codebooks, frames],
EOS dropped, exactly the codes the vocoder decodes. The response's X-Request-Id names the
file; narrator (same machine) reads and removes it and sends those codes back as the
history reference's `vq_codes`. Without the variable nothing is written.

  models/fishaudio_drama3/request_builders.py
      Drama3ResultAdapter.__call__ writes the file after it builds the result.

Usage: <env python> patch_sglang_omni_drama3_codes_out.py <env prefix>

Idempotent by marker; pinned to sglang-omni 0.2.0. A .orig snapshot is kept.
"""

import glob
import os
import re
import shutil
import sys

PACKAGE_REL = "sglang_omni/models/fishaudio_drama3"
VERSION_REL = "sglang_omni/__init__.py"
EXPECTED_VERSION = "0.2.0"
TARGET = "request_builders.py"

TAG = "# PATCH (crucible drama3-codes-out v1, envs/tts/patches/patch_sglang_omni_drama3_codes_out.py)"
#: The server's environment variable naming the directory (narrator sets it).
CODES_DIR_ENV = "CRUCIBLE_DRAMA3_CODES_DIR"

WRITER = '''

def _crucible_write_codes(request_id, frames) -> None:  ''' + TAG + '''
    """The request's generated codes, int16 [num_codebooks, frames], for narrator's
    history (CRU-56). Written to a temp name and renamed, so a reader never sees half."""
    directory = os.environ.get("''' + CODES_DIR_ENV + '''")
    if not directory or frames.numel() == 0:
        return
    import numpy

    name = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(request_id))
    path = os.path.join(directory, name + ".npy")
    codes = frames[:, 1:].T.contiguous().to(torch.int16).numpy()
    try:
        os.makedirs(directory, exist_ok=True)
        with open(path + ".part", "wb") as handle:
            numpy.save(handle, codes)
        os.replace(path + ".part", path)
    except OSError:
        pass
'''

EDITS = (
    (
        "import math\n",
        "import math\nimport os  " + TAG + "\n",
    ),
    (
        "class Drama3ResultAdapter:\n",
        WRITER.lstrip("\n") + "\n\nclass Drama3ResultAdapter:\n",
    ),
    (
        "            prompt_row_count=request_data.prompt_row_count,\n"
        "            finish_reason=request_data.finish_reason,\n"
        "        )\n"
        "        return payload\n",
        "            prompt_row_count=request_data.prompt_row_count,\n"
        "            finish_reason=request_data.finish_reason,\n"
        "        )\n"
        "        _crucible_write_codes(payload.request_id, payload.data.frames)  " + TAG + "\n"
        "        return payload\n",
    ),
)


def package_dir(prefix: str) -> str:
    hits = sorted(
        {
            os.path.realpath(p)
            for p in glob.glob(
                f"{prefix}/lib/python*/site-packages/{PACKAGE_REL}/{TARGET}"
            )
        }
    )
    if not hits:
        raise SystemExit(
            f"NOT_FOUND: no {PACKAGE_REL}/{TARGET} under "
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
        raise SystemExit("usage: patch_sglang_omni_drama3_codes_out.py <env-prefix>")
    package = package_dir(prefix)
    path = os.path.join(package, TARGET)
    live = read(path)
    if TAG in live:
        print("ALREADY_PATCHED " + path)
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
    patched = live
    for old, new in EDITS:
        if patched.count(old) != 1:
            fail(
                "ANCHOR_NOT_FOUND",
                f"expected exactly one {old.strip()[:80]!r} in {path}, "
                f"found {patched.count(old)}",
            )
        patched = patched.replace(old, new)
    shutil.copy2(path, path + ".orig")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(patched)
    print("PATCHED " + path)


if __name__ == "__main__":
    main()
