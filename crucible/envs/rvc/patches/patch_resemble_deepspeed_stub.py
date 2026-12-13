"""Place a stub `deepspeed` package in the rvc env (CRU-79).

resemble-enhance imports deepspeed at the top of its modules but uses it only for training
(the denoiser's inference path never calls it), and its metadata pins deepspeed==0.12.4,
which does not build here and drags in a second torch. The recipe installs resemble-enhance
with --no-deps, and this stub supplies exactly the names its imports reach:

    deepspeed.DeepSpeedConfig, deepspeed.init_distributed
    deepspeed.accelerator.get_accelerator().communication_backend_name()
    deepspeed.runtime.engine.DeepSpeedEngine
    deepspeed.runtime.utils.clip_grad_norm_

The stub has no dist-info, so no package that asks pip's metadata whether deepspeed is
installed (transformers, accelerate) sees one. Training is not something this env does.

usage: patch_resemble_deepspeed_stub.py <env-prefix>
"""

import glob
import os
import sys

MARKER = "CRUCIBLE_DEEPSPEED_STUB = 1"

FILES = {
    "deepspeed/__init__.py": (
        '"""A stub of deepspeed for resemble-enhance\'s inference (crucible, CRU-79)."""\n'
        + MARKER
        + "\n\n\n"
        "class DeepSpeedConfig:\n"
        "    pass\n"
        "\n\n"
        "def init_distributed(*args, **kwargs):\n"
        "    pass\n"
    ),
    "deepspeed/accelerator.py": (
        "class _Accelerator:\n"
        "    def communication_backend_name(self):\n"
        "        return 'gloo'\n"
        "\n\n"
        "def get_accelerator():\n"
        "    return _Accelerator()\n"
    ),
    "deepspeed/runtime/__init__.py": "",
    "deepspeed/runtime/engine.py": (
        "class DeepSpeedEngine:\n"
        "    pass\n"
    ),
    "deepspeed/runtime/utils.py": (
        "import torch\n"
        "\n"
        "clip_grad_norm_ = torch.nn.utils.clip_grad_norm_\n"
    ),
}


def site_packages(prefix: str) -> str:
    hits = sorted(glob.glob(f"{prefix}/lib/python*/site-packages"))
    if not hits:
        raise SystemExit(f"NOT_FOUND: no lib/python*/site-packages under {prefix}")
    if len(hits) > 1:
        raise SystemExit(f"AMBIGUOUS: {len(hits)} site-packages trees under {prefix}: {hits}")
    return hits[0]


def main() -> None:
    prefix = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CRUCIBLE_RVC_ENV", "")).rstrip("/")
    if not prefix:
        raise SystemExit("usage: patch_resemble_deepspeed_stub.py <env-prefix>")
    root = site_packages(prefix)
    if os.path.exists(os.path.join(root, "deepspeed")):
        init = os.path.join(root, "deepspeed", "__init__.py")
        text = open(init, encoding="utf-8").read() if os.path.isfile(init) else ""
        if MARKER not in text:
            raise SystemExit(
                f"REFUSED: {root}/deepspeed is a real deepspeed install, not this stub; "
                "the rvc env does not carry one"
            )
    changed = 0
    for rel, text in FILES.items():
        target = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.isfile(target) and open(target, encoding="utf-8").read() == text:
            continue
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        changed += 1
    print(("PATCHED " if changed else "ALREADY_PATCHED ") + os.path.join(root, "deepspeed"))


if __name__ == "__main__":
    main()
