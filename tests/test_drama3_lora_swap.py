"""Hot swap between Drama 3 LoRA adapters (CRU-72): the rules, the MLX wrappers' array swap
(numpy stand-ins), the sglang runtime's in-place copy (torch on the CPU), the swap mailbox, the
engine's voice switch, the residency's swap and the install-lora / retire-fused helpers.

Nothing here loads a model or touches a GPU.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from crucible import drama3fused, drama3lora, drama3retire  # noqa: E402
from crucible.cardkinds import KIND_TTS  # noqa: E402
from crucible.engines import NarratorEngine  # noqa: E402
from crucible.errors import JobError  # noqa: E402
from crucible.jobs.tts import common  # noqa: E402
from crucible.narratorengines import DRAMA3  # noqa: E402
from crucible.residency import Occupant, Residency, ResidentVoice  # noqa: E402

from .test_drama3_lora import (  # noqa: E402,F401  (fixtures and helpers)
    ALPHA, HIDDEN, KV_ROWS, PATCHES, RANK, SHAPES, WORKER_ROOT, adapter_dir, base_weights,
    DRAMA3_REL, canonical, fake_backbone, fmt, make_lora, make_env, merged, run_patch, runtime,
)
from .test_residency import holder  # noqa: E402,F401
from .test_residency_lifecycle import Stoppable, a_voice  # noqa: E402

BASE_A = "x/y@" + "a" * 40
BASE_B = "x/y@" + "b" * 40
BASE_DIR = str(Path("/base"))


def make_adapter(fmt, root: Path, name: str, *, seed: int, rank: int = RANK,
                 base: str = BASE_A, skip: tuple[str, ...] = (), overlay_sha: str | None = None):
    """An adapter directory in the converter's own format; returns (dir, the lora dict).
    `skip` drops those training stems (both halves)."""
    root.mkdir(parents=True, exist_ok=True)
    lora = make_lora(root / f"{name}.pt", seed=seed, rank=rank)
    if skip:
        raw = torch.load(root / f"{name}.pt", weights_only=False)
        for stem in skip:
            raw["lora"].pop(f"{stem}.lora.a")
            raw["lora"].pop(f"{stem}.lora.b")
            lora.pop(f"{stem}.lora.a")
            lora.pop(f"{stem}.lora.b")
        torch.save(raw, root / f"{name}.pt")
    voice = {"voice": name, "bases": {"cuda-linux": base}, "trained_against": "cuda-linux",
             "fused": {"rank": rank, "alpha": ALPHA}}
    if overlay_sha:
        voice["fused"]["sha256"] = overlay_sha
    (root / f"{name}.voice.json").write_text(json.dumps(voice), encoding="utf-8")
    out = root / name
    fmt.convert(str(root / f"{name}.pt"), str(out), alpha=ALPHA,
                voice_json=str(root / f"{name}.voice.json"), say=lambda _l: None)
    return out, lora


# ---- the rules -------------------------------------------------------------------------------


def test_two_adapters_swap_only_on_one_base_within_the_reserved_rank_and_modules(
    fmt, tmp_path: Path
) -> None:
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    b, _ = make_adapter(fmt, tmp_path, "b", seed=2)
    wide, _ = make_adapter(fmt, tmp_path, "wide", seed=3, rank=4)
    other, _ = make_adapter(fmt, tmp_path, "other", seed=4, base=BASE_B)
    loaded, new = fmt.load_adapter(str(a)), fmt.load_adapter(str(b))
    assert fmt.base_pin(loaded.meta) == BASE_A
    assert fmt.swap_refusal(loaded, new, RANK) is None
    assert "rank 4" in fmt.swap_refusal(loaded, fmt.load_adapter(str(wide)), RANK)
    assert fmt.swap_refusal(loaded, fmt.load_adapter(str(wide)), fmt.SWAP_RANK_FLOOR) is None
    assert "trained against" in fmt.swap_refusal(loaded, fmt.load_adapter(str(other)), RANK)
    # an adapter of fewer modules fits (the rest are zeroed); one of more does not
    fewer = replace(new, targets={m: t for m, t in list(new.targets.items())[:-2]})
    assert fmt.swap_refusal(loaded, fewer, RANK) is None
    assert "does not" in fmt.swap_refusal(fewer, new, RANK)
    reshaped = replace(new, targets={**new.targets, next(iter(new.targets)): {
        **next(iter(new.targets.values())), "in": 999}})
    assert "another shape" in fmt.swap_refusal(loaded, reshaped, RANK)


# ---- MLX: the wrappers' arrays replaced (numpy stands in for mlx.core) ------------------------

NP = SimpleNamespace(zeros=np.zeros, concatenate=np.concatenate, float32=np.float32,
                     bfloat16=np.float32)


@pytest.fixture()
def mlxlora(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import mlx_lora
    return mlx_lora


def np_load(path: str) -> dict:
    from safetensors.numpy import load_file
    return load_file(path)


def np_state(mlxlora, fmt, directory: Path, capacity: int) -> dict:
    """What apply_adapter builds, with numpy arrays in the wrappers."""
    adapter = fmt.load_adapter(str(directory))
    tensors = np_load(adapter.weights_path)
    wrappers = {}
    for module in adapter.targets:
        a, b = mlxlora._factors(tensors, module, adapter, capacity, NP)
        wrappers[module] = [(SimpleNamespace(lora_a=a, lora_b=b, scale=adapter.scale), None, None)]
    return {"adapter": adapter, "frame": adapter, "rank": capacity, "wrappers": wrappers}


def low_rank(wrapper, x):
    return (x @ wrapper.lora_a.T) @ wrapper.lora_b.T


def test_a_swap_replaces_each_wrappers_arrays_and_equals_a_fresh_load(
    mlxlora, fmt, tmp_path: Path
) -> None:
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    b, _ = make_adapter(fmt, tmp_path, "b", seed=2)
    state = np_state(mlxlora, fmt, a, capacity=RANK)
    fresh = np_state(mlxlora, fmt, b, capacity=RANK)
    held = [w for entries in state["wrappers"].values() for w, _, _ in entries]
    said: list[str] = []
    done = mlxlora.swap_adapter(state, str(b), log=said.append, xp=NP, load=np_load)
    assert done == {"rank": RANK, "capacity": RANK, "wrappers": len(held)}
    for module, entries in state["wrappers"].items():
        (wrapper, _, _), (want, _, _) = entries[0], fresh["wrappers"][module][0]
        assert any(wrapper is h for h in held)              # the wrapper objects stay
        assert np.array_equal(wrapper.lora_a, want.lora_a)
        assert np.array_equal(wrapper.lora_b, want.lora_b)
    assert state["adapter"].directory == str(b) and "swapped in place" in said[0]


def test_a_lower_rank_is_padded_to_the_wrappers_rank_with_the_same_product(
    mlxlora, fmt, tmp_path: Path
) -> None:
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1, rank=4)
    small, _ = make_adapter(fmt, tmp_path, "small", seed=2, rank=2)
    state = np_state(mlxlora, fmt, a, capacity=4)
    mlxlora.swap_adapter(state, str(small), xp=NP, load=np_load)
    plain = np_state(mlxlora, fmt, small, capacity=2)       # the same adapter, unpadded
    x = np.random.default_rng(0).standard_normal((3, 2 * HIDDEN)).astype(np.float32)
    for module, entries in state["wrappers"].items():
        padded, bare = entries[0][0], plain["wrappers"][module][0][0]
        assert padded.lora_a.shape[0] == 4 and bare.lora_a.shape[0] == 2
        n_in = padded.lora_a.shape[1]
        xin = x[:, :n_in] if n_in <= x.shape[1] else np.ones((3, n_in), np.float32)
        assert np.allclose(low_rank(padded, xin), low_rank(bare, xin), atol=1e-6)


def test_a_swap_that_does_not_fit_is_refused_and_changes_nothing(
    mlxlora, fmt, tmp_path: Path
) -> None:
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    wide, _ = make_adapter(fmt, tmp_path, "wide", seed=2, rank=4)
    other, _ = make_adapter(fmt, tmp_path, "other", seed=3, base=BASE_B)
    state = np_state(mlxlora, fmt, a, capacity=RANK)
    before = [(w.lora_a.copy(), w.lora_b.copy()) for e in state["wrappers"].values()
              for w, _, _ in e]
    for bad, why in ((wide, "rank 4"), (other, "trained against")):
        with pytest.raises(mlxlora.SwapRefused, match=why):
            mlxlora.swap_adapter(state, str(bad), xp=NP, load=np_load)
    after = [(w.lora_a, w.lora_b) for e in state["wrappers"].values() for w, _, _ in e]
    assert all(np.array_equal(x, y) and np.array_equal(p, q)
               for (x, p), (y, q) in zip(before, after))
    assert state["adapter"].directory == str(a)


def test_a_wrapper_the_new_adapter_does_not_target_is_zeroed(
    mlxlora, fmt, tmp_path: Path
) -> None:
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    few, _ = make_adapter(fmt, tmp_path, "few", seed=2, skip=("residual.1.wqkv",))
    state = np_state(mlxlora, fmt, a, capacity=RANK)
    mlxlora.swap_adapter(state, str(few), xp=NP, load=np_load)
    gone = state["wrappers"][canonical(fmt, "residual.1.wqkv")][0][0]
    assert not gone.lora_a.any() and not gone.lora_b.any()
    kept = state["wrappers"][canonical(fmt, "shared.0.wo")][0][0]
    assert kept.lora_a.any() and kept.lora_b.any()


# ---- sglang runtime: the same buffers, the same parameters --------------------------------------


def outputs(backbone, weights_by_module) -> dict:
    """Each hooked linear's output on a fixed input."""
    gen = torch.Generator().manual_seed(21)
    found = {}
    for layer, name in ((backbone.layers[3].self_attn, "qkv_proj"),
                        (backbone.layers[3].self_attn, "o_proj"),
                        (backbone.layers[0].linear_attn, "in_proj_qkvz"),
                        (backbone.layers[0].linear_attn, "out_proj")):
        module = getattr(layer, name)
        x = torch.randn(5, module.input_size, generator=gen)
        found[name] = module(x)[0].clone()
    return found


def expected(weights, lora, scale):
    gen = torch.Generator().manual_seed(21)
    out = {}
    table = merged(weights, lora, scale)
    for name, key, n_in in (("qkv_proj", "qkv", HIDDEN), ("o_proj", "o", KV_ROWS),
                            ("in_proj_qkvz", "qkvz", HIDDEN), ("out_proj", "out", KV_ROWS)):
        x = torch.randn(5, n_in, generator=gen)
        out[name] = torch.nn.functional.linear(x, table[key])
    return out


def buffers(runtime) -> list[tuple[int, tuple]]:
    return [(t.data_ptr(), tuple(t.shape))
            for _, path in runtime._state["paths"].values()
            for t in [path.a_t] + [s[4] for s in path.shards]]


class FakeDecoder(torch.nn.Module):
    """The tower as a loader sees it: parameters it copies checkpoint tensors into."""

    def __init__(self, weights):
        super().__init__()
        self.table = torch.nn.ParameterDict({
            name.replace(".", "__"): torch.nn.Parameter(torch.zeros_like(t), requires_grad=False)
            for name, t in weights})


def copy_loader(decoder, weights) -> None:
    for name, tensor in weights:
        decoder.table[name.replace(".", "__")].copy_(tensor)


def tower_weights(fmt) -> list:
    gen = torch.Generator().manual_seed(77)
    found = []
    for stem, (n_in, n_out) in SHAPES.items():
        if stem.startswith(("shared", "residual")):
            found.append((canonical(fmt, stem) + ".weight", torch.randn(n_out, n_in, generator=gen)))
    found.append(("audio_decoder_mtp.codebook_heads.0.weight", torch.randn(4, 4, generator=gen)))
    return found


def fused_tower(fmt, originals, lora, scale):
    out = {}
    stems = {canonical(fmt, s): s for s in SHAPES}
    for name, tensor in originals:
        module = name[:-len(".weight")]
        if module in stems and f"{stems[module]}.lora.b" in lora:
            stem = stems[module]
            tensor = tensor + scale * (lora[f"{stem}.lora.b"] @ lora[f"{stem}.lora.a"])
        out[name] = tensor
    return out


def attach_everything(runtime, fmt, monkeypatch, adapter, loader=copy_loader):
    monkeypatch.setenv(runtime.ENV, str(adapter))
    originals = tower_weights(fmt)
    decoder = FakeDecoder(originals)
    loader(decoder, runtime.merge_tower(originals))
    runtime.attach_tower(decoder, loader)
    weights = base_weights()
    backbone = fake_backbone(True, weights)
    runtime.attach_backbone(backbone, torch.float32)
    return originals, decoder, weights, backbone


def test_the_backbone_swap_writes_into_the_same_buffers_and_equals_a_fresh_load(
    runtime, fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, lora_a = make_adapter(fmt, tmp_path, "a", seed=1)
    b, lora_b = make_adapter(fmt, tmp_path, "b", seed=2)
    c, lora_c = make_adapter(fmt, tmp_path, "c", seed=3, rank=1)
    _, _, weights, backbone = attach_everything(runtime, fmt, monkeypatch, a)
    assert len(runtime._state["paths"]) == 4
    assert runtime._state["capacity"] == 16                  # the floor: rank-2 pads to it
    before = buffers(runtime)
    assert all(torch.allclose(outputs(backbone, None)[k], v, atol=1e-5)
               for k, v in expected(weights, lora_a, 2.0).items())
    facts = runtime.swap(str(b))
    assert facts["rank"] == RANK and facts["backbone"] == 4 and facts["tower"] == 7
    assert buffers(runtime) == before                        # the CUDA graph's pointers
    for key, want in expected(weights, lora_b, 2.0).items():
        assert torch.allclose(outputs(backbone, None)[key], want, atol=1e-5), key
    runtime.swap(str(c))                                     # rank 1, scale 4
    for key, want in expected(weights, lora_c, 4.0).items():
        assert torch.allclose(outputs(backbone, None)[key], want, atol=1e-5), key
    runtime.swap(str(a))
    for key, want in expected(weights, lora_a, 2.0).items():
        assert torch.allclose(outputs(backbone, None)[key], want, atol=1e-5), key
    assert buffers(runtime) == before
    assert runtime._state["adapter"].directory == str(a)


def test_a_backbone_swap_that_does_not_fit_leaves_the_loaded_adapter_serving(
    runtime, fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, lora_a = make_adapter(fmt, tmp_path, "a", seed=1)
    wide, _ = make_adapter(fmt, tmp_path, "wide", seed=2, rank=17)
    other, _ = make_adapter(fmt, tmp_path, "other", seed=3, base=BASE_B)
    _, _, weights, backbone = attach_everything(runtime, fmt, monkeypatch, a)
    for bad, why in ((wide, "rank 17"), (other, "trained against")):
        with pytest.raises(runtime.SwapRefused, match=why):
            runtime.swap(str(bad))
    for key, want in expected(weights, lora_a, 2.0).items():
        assert torch.allclose(outputs(backbone, None)[key], want, atol=1e-5)


def test_the_tower_is_re_merged_from_the_original_weights_into_the_same_parameters(
    runtime, fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, lora_a = make_adapter(fmt, tmp_path, "a", seed=1)
    b, lora_b = make_adapter(fmt, tmp_path, "b", seed=2)
    few, lora_few = make_adapter(fmt, tmp_path, "few", seed=3, skip=("shared.0.w1",))
    originals, decoder, _, _ = attach_everything(runtime, fmt, monkeypatch, a)
    pointers = {n: p.data_ptr() for n, p in decoder.named_parameters()}
    held = {name: t.clone() for name, t in originals}

    def check(lora):
        want = fused_tower(fmt, originals, lora, 2.0)
        for name, tensor in want.items():
            assert torch.allclose(decoder.table[name.replace(".", "__")], tensor, atol=1e-5), name

    check(lora_a)
    runtime.swap(str(b))
    check(lora_b)
    runtime.swap(str(few))                    # an adapter without w1: w1 goes back to the base's
    check(lora_few)
    runtime.swap(str(a))
    check(lora_a)
    assert {n: p.data_ptr() for n, p in decoder.named_parameters()} == pointers
    assert all(torch.equal(held[n], t) for n, t in originals)   # the originals are never merged into


def test_a_loader_that_replaces_a_parameter_is_fatal_not_silent(
    runtime, fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    b, _ = make_adapter(fmt, tmp_path, "b", seed=2)
    calls = []

    def moving_loader(decoder, weights):
        if calls:                              # the first load copies in; swaps reallocate
            for name, tensor in weights:
                decoder.table[name.replace(".", "__")] = torch.nn.Parameter(tensor.clone())
        else:
            copy_loader(decoder, weights)
        calls.append(1)

    attach_everything(runtime, fmt, monkeypatch, a, loader=moving_loader)
    with pytest.raises(runtime.SwapFatal, match="moved a parameter"):
        runtime.swap(str(b))


def test_the_swap_mailbox_answers_each_request_and_never_raises_into_the_server(
    runtime, fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    b, _ = make_adapter(fmt, tmp_path, "b", seed=2)
    wide, _ = make_adapter(fmt, tmp_path, "wide", seed=3, rank=17)
    attach_everything(runtime, fmt, monkeypatch, a)
    mailbox = tmp_path / "swap"
    mailbox.mkdir()
    stop = threading.Event()
    server = threading.Thread(target=runtime.serve_swap_requests, args=(str(mailbox), stop, 0.01))
    server.start()
    try:
        def ask(request_id: str, adapter: Path) -> dict:
            (mailbox / f"request-{request_id}.json").write_text(
                json.dumps({"adapter": str(adapter)}), encoding="utf-8")
            result = mailbox / f"result-{request_id}.json"
            deadline = time.time() + 20
            while not result.is_file() and time.time() < deadline:
                time.sleep(0.01)
            return json.loads(result.read_text(encoding="utf-8"))

        good = ask("1", b)
        assert good["ok"] and good["rank"] == RANK and good["seconds"] >= 0
        refused = ask("2", wide)
        assert refused == {"ok": False, "fatal": False, "error": refused["error"]}
        assert "rank 17" in refused["error"]
        missing = ask("3", tmp_path / "nowhere")
        assert missing["ok"] is False
    finally:
        stop.set()
        server.join(10)


# ---- the sglang backend's side of the mailbox ----------------------------------------------------


def make_sgl(tmp_path: Path, adapter: Path | None):
    from crucible_higgs.engine.drama3 import sgl_served

    env, model = tmp_path / "env", tmp_path / "model"
    env.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text("{}", encoding="utf-8")
    backend = sgl_served.SglServedBackend(
        env_prefix=str(env), model_dir=str(model), port=5999,
        server_log=str(tmp_path / "log"), lora_dir=None if adapter is None else str(adapter))
    backend.swap_dir = str(tmp_path / "swaps")
    backend._proc = SimpleNamespace(poll=lambda: None, returncode=None)
    return sgl_served, backend


def play_server(backend, answer: dict | None):
    """A thread that answers the first request in the swap directory (None: stays silent)."""
    def run():
        deadline = time.time() + 10
        directory = Path(backend.swap_dir)
        while time.time() < deadline:
            for request in directory.glob("request-*.json") if directory.is_dir() else ():
                serial = request.name[len("request-"):-len(".json")]
                if answer is not None:
                    (directory / f"result-{serial}.json").write_text(
                        json.dumps(answer), encoding="utf-8")
                request.unlink()
                return
            time.sleep(0.01)
    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_the_backend_swaps_through_the_mailbox_and_maps_the_answers(
    fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    b, _ = make_adapter(fmt, tmp_path, "b", seed=2)
    sgl_served, backend = make_sgl(tmp_path, a)
    assert backend.launch_environment()[sgl_served.SWAP_DIR_ENV] == backend.swap_dir
    thread = play_server(backend, {"ok": True, "seconds": 0.4, "rank": 2})
    facts = backend.swap_adapter(str(b), timeout=10)
    thread.join()
    assert facts["seconds"] == 0.4 and facts["backend"] == "sglang" and backend.lora_dir == str(b)
    assert backend.launch_environment()[sgl_served.LORA_ENV] == str(b)   # a restart keeps it
    for answer, error in (({"ok": False, "fatal": False, "error": "rank"}, sgl_served.SwapRefused),
                          ({"ok": False, "fatal": True, "error": "moved"}, sgl_served.SwapFatal)):
        thread = play_server(backend, answer)
        with pytest.raises(error):
            backend.swap_adapter(str(a), timeout=10)
        thread.join()
        assert backend.lora_dir == str(b) and not backend._swapping
    with pytest.raises(sgl_served.SwapFatal, match="did not answer"):
        backend.swap_adapter(str(a), timeout=0.2)


def test_the_backend_never_swaps_under_an_open_request_or_without_an_adapter(
    fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    a, _ = make_adapter(fmt, tmp_path, "a", seed=1)
    sgl_served, backend = make_sgl(tmp_path, a)
    backend._open_requests = 1
    with pytest.raises(sgl_served.Drama3ServerError, match="between requests"):
        backend.swap_adapter(str(a))
    backend._open_requests = 0
    backend._swapping = True
    with pytest.raises(sgl_served.Drama3ServerError, match="swapping"):
        backend.speak(SimpleNamespace())
    fused_module, fused = make_sgl(tmp_path / "f", None)
    assert fused_module.SWAP_DIR_ENV not in fused.launch_environment()
    with pytest.raises(sgl_served.SwapRefused, match="not running an adapter"):
        fused.swap_adapter(str(a))


# ---- the env patch: a v2 file is upgraded in place --------------------------------------------


def test_a_file_patched_by_v2_is_upgraded_to_v3_and_a_drifted_one_is_refused(
    tmp_path: Path,
) -> None:
    from crucible import envpatches

    fresh = make_env(tmp_path / "fresh")
    assert run_patch(envpatches.DRAMA3_LORA_SCRIPT, fresh).returncode == 0
    v3 = (fresh / DRAMA3_REL / "sglang_model.py").read_text(encoding="utf-8")
    assert "crucible_lora.attach_tower(self.audio_decoder, load_audio_decoder_weights)" in v3
    old = make_env(tmp_path / "old")
    assert run_patch(envpatches.DRAMA3_LORA_SCRIPT, old).returncode == 0
    v2 = "".join(line for line in v3.splitlines(keepends=True) if "attach_tower" not in line
                 ).replace("drama3-lora v3", "drama3-lora v2")
    target = old / DRAMA3_REL / "sglang_model.py"
    target.write_bytes(v2.encode("utf-8"))
    assert envpatches.DRAMA3_LORA_TAG not in v2
    done = run_patch(envpatches.DRAMA3_LORA_SCRIPT, old)
    assert done.returncode == 0 and "PATCHED " in done.stdout, done.stderr
    assert target.read_text(encoding="utf-8") == v3
    assert "ALREADY_PATCHED" in run_patch(envpatches.DRAMA3_LORA_SCRIPT, old).stdout
    drift = make_env(tmp_path / "drift")
    (drift / DRAMA3_REL / "sglang_model.py").write_bytes(
        v2.replace("crucible_lora.attach_backbone(self.model)",
                   "crucible_lora.attach_backbone(m)").encode("utf-8"))
    done = run_patch(envpatches.DRAMA3_LORA_SCRIPT, drift)
    assert done.returncode == 2 and "ANCHOR_NOT_FOUND" in done.stderr


# ---- the engine's voice switch ------------------------------------------------------------------


@pytest.fixture()
def drama3(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import engine
    return engine


class FakeServer:
    def __init__(self, error: Exception | None = None):
        self.swappable = True
        self.error = error
        self.asked: list[str] = []

    def swap_adapter(self, directory: str) -> dict:
        self.asked.append(directory)
        if self.error is not None:
            raise self.error
        return {"seconds": 0.5, "rank": 16, "capacity": 16}


def an_engine(drama3, server, **config):
    engine = object.__new__(drama3.Drama3Engine)
    engine.config = SimpleNamespace(
        backend="mlx", lora_dir="/adapters/a", overlay_dir=None, mlx_dir="/base", sgl_model_dir=None,
        context_tokens=4000, **config)
    engine.server = server
    engine.voice = "voice-a"
    engine.voice_ref = SimpleNamespace(name="voice-a")
    engine._pace, engine._history = object(), object()
    return engine


def new_config(**over):
    fields = dict(backend="mlx", lora_dir="/adapters/b", overlay_dir=None, mlx_dir="/base",
                  sgl_model_dir=None, context_tokens=3000, voice=SimpleNamespace(name="voice-b"))
    fields.update(over)
    return SimpleNamespace(**fields)


def test_an_engine_switches_to_another_adapter_voice_by_swapping(
    drama3, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeServer()
    engine = an_engine(drama3, server)
    monkeypatch.setattr(drama3, "drama3_config_from_worker_kwargs", lambda **_k: new_config())
    assert engine.set_voice("voice-a") is None                     # the same voice: nothing
    done = engine.set_voice("voice-b")
    assert server.asked == ["/adapters/b"]
    assert done["from"] == "voice-a" and done["to"] == "voice-b" and done["seconds"] == 0.5
    assert engine.voice == "voice-b" and engine.voice_ref.name == "voice-b"
    assert engine.config.lora_dir == "/adapters/b"
    assert engine.config.context_tokens == 4000                    # what the engine had grown to
    assert engine._pace is None and engine._history is None


@pytest.mark.parametrize("new, why", [
    (dict(lora_dir=None), "fused or base"),
    (dict(overlay_dir="/o"), "overlay"),
    (dict(mlx_dir="/other"), "another base"),
    (dict(backend="sglang"), "runs on sglang"),
])
def test_an_engine_refuses_the_switches_that_are_a_reload(
    drama3, monkeypatch: pytest.MonkeyPatch, new: dict, why: str
) -> None:
    engine = an_engine(drama3, FakeServer())
    monkeypatch.setattr(drama3, "drama3_config_from_worker_kwargs", lambda **_k: new_config(**new))
    with pytest.raises(ValueError, match=why):
        engine.set_voice("voice-b")
    assert engine.voice == "voice-a" and engine.server.asked == []


def test_a_refused_swap_changes_nothing_and_a_fatal_one_says_to_restart(
    drama3, monkeypatch: pytest.MonkeyPatch, fmt
) -> None:
    monkeypatch.setattr(drama3, "drama3_config_from_worker_kwargs", lambda **_k: new_config())
    refused = an_engine(drama3, FakeServer(fmt.SwapRefused("rank 17 is above the 16")))
    with pytest.raises(ValueError, match=r"nothing changed\): rank 17"):
        refused.set_voice("voice-b")
    assert refused.voice == "voice-a" and refused.config.lora_dir == "/adapters/a"
    fatal = an_engine(drama3, FakeServer(fmt.SwapFatal("moved")))
    with pytest.raises(drama3.served.Drama3ServerError, match="swap_fatal"):
        fatal.set_voice("voice-b")


# ---- the residency and the voice load -------------------------------------------------------------


def adapter_resident(voice_id="va", adapter="/ad/a", base=BASE_DIR, backend="mlx-darwin",
                     levers=None) -> ResidentVoice:
    return replace(a_voice(voice_id), backend=backend, narrator_engine=DRAMA3, sample_rate=44100,
                   adapter=adapter, base=base, levers=levers or {"serving_env": "mlx"})


def a_manifest(voice_id: str):
    return SimpleNamespace(id=voice_id, narrator_engine=DRAMA3, sample_rate=44100, serving=None,
                           fingerprint=lambda backend: f"{voice_id}@x")


def an_arm(adapter: str | None, backend="mlx-darwin"):
    return SimpleNamespace(backend=backend, adapter=adapter, weights_identity="r",
                           max_chars=500, memory_bytes_estimate=7)


class SwappableEngine(NarratorEngine):
    """A narrator whose load answers like the worker does for a swap."""

    def __init__(self, answer: dict | None = None, error: Exception | None = None):
        self._narrator_engine = DRAMA3
        self.answer = {"loaded": True, "sampleRate": 44100,
                       "swap": {"seconds": 0.7, "rank": 16}} if answer is None else answer
        self.error = error
        self.loads: list[tuple] = []
        self.adopted: list = []

    @property
    def pids(self) -> frozenset[int]:
        return frozenset({1})

    def stop(self) -> None:
        pass

    def adopt_voices(self, voices) -> None:
        self.adopted.append(voices)

    def load(self, *, voice, weights_dir, warm, on_progress=None) -> dict:
        self.loads.append((voice, str(weights_dir), warm))
        if self.error is not None:
            raise self.error
        return self.answer


def write_adapter_json(directory: Path, rank=16, pin=BASE_A) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter.json").write_text(
        json.dumps({"rank": rank, "bases": {"cuda-linux": pin}}), encoding="utf-8")
    return str(directory)


@pytest.fixture()
def swap_world(holder: Residency, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    old = write_adapter_json(tmp_path / "a")
    engine = SwappableEngine()
    holder.occupy(KIND_TTS, "va", lambda: Occupant(
        adapter_resident(adapter=old), engine=engine), say=lambda _m: None)
    monkeypatch.setattr(common, "write_document", lambda *a, **k: SimpleNamespace(path="doc"))
    return SimpleNamespace(holder=holder, engine=engine, tmp=tmp_path, old=old,
                           launch={"serving_env": "mlx"})


def try_swap(world, voice_id="vb", adapter=None, **over):
    adapter = adapter or write_adapter_json(world.tmp / voice_id)
    said: list[str] = []
    result = common.try_swap_voice(
        world.holder, a_manifest(voice_id), over.get("spec", an_arm(adapter)), Path("/base"),
        say=said.append, launch=over.get("launch", world.launch))
    return result, said


def test_a_voice_load_swaps_the_resident_adapter_voice_in_place(swap_world) -> None:
    resident, said = try_swap(swap_world)
    assert resident.voice_id == "vb" and resident.adapter.endswith("vb") and resident.base == BASE_DIR
    assert swap_world.holder.resident_voice.voice_id == "vb"
    assert swap_world.holder.voice_engine is swap_world.engine        # the same engine, kept
    assert swap_world.engine.loads == [("vb", str(Path("/base")), False)]
    assert len(swap_world.engine.adopted) == 1
    assert any("swapped in 0.7 s" in line for line in said)


@pytest.mark.parametrize("what, why", [
    (dict(spec=an_arm(None)), "fused or base"),
    (dict(spec=an_arm("/x", backend="cuda-linux")), "runs on mlx-darwin"),
    (dict(launch={"serving_env": "sglang"}), "other options"),
])
def test_a_voice_that_is_a_reload_is_not_swapped(swap_world, what: dict, why: str) -> None:
    resident, said = try_swap(swap_world, **what)
    assert resident is None and why in " ".join(said)
    assert swap_world.engine.loads == []
    assert swap_world.holder.resident_voice.voice_id == "va"


def test_another_base_pin_or_a_wider_rank_is_not_swapped(swap_world) -> None:
    for pin, rank, why in ((BASE_B, 16, "trained against"), (BASE_A, 32, "rank 32")):
        adapter = write_adapter_json(swap_world.tmp / f"w{rank}", rank=rank, pin=pin)
        resident, said = try_swap(swap_world, voice_id=f"w{rank}", adapter=adapter)
        assert resident is None and why in " ".join(said)


def test_a_refused_swap_falls_back_and_a_held_engine_is_never_swapped(swap_world) -> None:
    from crucible.engines import EngineError

    swap_world.engine.error = EngineError("narrator refused the request: swap refused")
    resident, said = try_swap(swap_world)
    assert resident is None and "did not take" in " ".join(said)
    assert swap_world.holder.resident_voice.voice_id == "va"        # the record still names it
    swap_world.engine.error = None
    swap_world.holder.claim("tts stream s1", may_mutate=False)
    with pytest.raises(JobError, match="held by 'tts stream s1'"):
        try_swap(swap_world)


def test_an_engine_that_answers_without_a_swap_is_an_error_not_a_guess(swap_world) -> None:
    swap_world.engine.answer = {"loaded": True, "sampleRate": 44100}
    resident, said = try_swap(swap_world)
    assert resident is None and "without a swap" in " ".join(said)
    assert swap_world.holder.resident_voice.voice_id == "va"


def test_a_job_that_holds_the_engine_for_itself_may_swap_from_its_own_thread(swap_world) -> None:
    with swap_world.holder.claimed("tts job j1", may_mutate=True):
        resident, _ = try_swap(swap_world)
    assert resident.voice_id == "vb"


# ---- install-lora ------------------------------------------------------------------------------


def install_world(fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status="test"):
    from crucible.voices import VOICES_DIR_ENV

    monkeypatch.setenv(VOICES_DIR_ENV, str(tmp_path / "voices"))
    make_lora(tmp_path / "lora-7.pt")
    voice_json = tmp_path / "voice.json"
    voice_json.write_text(json.dumps({
        "voice": "ds", "status": status, "bases": {"cuda-linux": BASE_A, "mlx-darwin": "m"},
        "fused": {"rank": RANK, "alpha": ALPHA, "sha256": "e" * 64},
        "prompt": drama3fused.BUILTIN_PROMPT,
        "sampling": {"temperature": 0.8, "top_k": 30, "ras": drama3fused.COMPILED_RAS},
        "band_chars": None}), encoding="utf-8")
    out = tmp_path / "ad"
    fmt.convert(str(tmp_path / "lora-7.pt"), str(out), alpha=ALPHA, voice_json=str(voice_json),
                say=lambda _l: None)
    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setattr(drama3lora, "_base", lambda config, kind, doc: (base, "a" * 40, None))
    return out


def read_voice(voice_id: str):
    from crucible.voices import home_voice_path, parse_voice

    path = home_voice_path(voice_id)
    return parse_voice(path.read_text(encoding="utf-8"), path, voice_id)


def test_install_lora_can_make_a_production_voice_that_keeps_its_display_and_caps(
    fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = install_world(fmt, tmp_path, monkeypatch)
    drama3lora.install(None, "cuda-linux", out, "ds-test", say=lambda _l: None)
    assert read_voice("ds-test").test and "TEST" in read_voice("ds-test").display
    # the fused voice an adapter replaces: its display, caps and pace carry over
    fused = {"id": "ds-fused", "display": "Deathstalker", "kind": "checkpoint",
             "narrator_engine": DRAMA3, "language": "en", "sample_rate": 44100,
             "pace": {"target_chars": 350}, "pace_guard": "log",
             "backends": {"cuda-linux": {
                 "path": str(tmp_path / "base"), "identity": "i", "memory_bytes_estimate": 1,
                 "estimate_basis": "declared", "estimate_note": "test", "max_chars": 420, "max_chars_basis": "measured",
                 "sampling": dict(drama3fused.FISH_SAMPLING)}}}
    from crucible.voices import write_home_voice

    write_home_voice("ds-fused", {"voice": fused})
    drama3lora.install(None, "cuda-linux", out, "ds-prod", say=lambda _l: None,
                       production=True, like="ds-fused")
    prod = read_voice("ds-prod")
    spec = prod.spec("cuda-linux")
    assert not prod.test and prod.display == "Deathstalker"
    assert prod.pace.target_chars == 350 and prod.pace_guard == "log"
    assert spec.max_chars == 420 and spec.max_chars_basis == "measured"
    assert spec.adapter and dict(spec.sampling) == drama3fused.FISH_SAMPLING
    # re-installing keeps what is there (the display somebody set), and --display beats it
    drama3lora.install(None, "cuda-linux", out, "ds-prod", say=lambda _l: None, production=True)
    assert read_voice("ds-prod").display == "Deathstalker"
    drama3lora.install(None, "cuda-linux", out, "ds-prod", say=lambda _l: None,
                       production=True, display="Deathstalker (LoRA)")
    assert read_voice("ds-prod").display == "Deathstalker (LoRA)"
    # a production install of an export with no earlier voice is named for the export
    drama3lora.install(None, "cuda-linux", out, "ds-new", say=lambda _l: None, production=True)
    assert read_voice("ds-new").display == "ds" and not read_voice("ds-new").test
    with pytest.raises(drama3lora.AdapterInstallError, match="--like"):
        drama3lora.install(None, "cuda-linux", out, "ds-x", say=lambda _l: None, like="nobody")


def test_the_mac_install_builds_the_trained_base_when_missing_and_only_once(
    fmt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = install_world(fmt, tmp_path, monkeypatch)
    monkeypatch.setattr(drama3lora.jobenv, "require_env", lambda *a, **k: Path("python"))
    monkeypatch.setattr(drama3lora.jobenv, "tts_env", lambda *a, **k: None)
    runs: list[list[str]] = []
    config = SimpleNamespace(home=tmp_path)

    def run(command, **_kw):
        runs.append(command)
        partial = Path(command[command.index("build") + 1])
        partial.mkdir(parents=True)
        (partial / "trained-base.json").write_text("{}", encoding="utf-8")
        (partial / "trained-base.safetensors").write_bytes(b"x")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    placed = drama3lora.ensure_trained_base(config, "mlx-darwin", out, say=lambda _l: None, run=run)
    trained = drama3lora._trained_base_module()
    assert placed.name == trained.key(BASE_A) and placed.parent.name == "_trained_base"
    assert runs[0][-2:] == ["--pin", BASE_A] and not placed.with_name(placed.name + ".partial").exists()
    assert drama3lora.ensure_trained_base(config, "mlx-darwin", out, say=lambda _l: None, run=run) == placed
    assert len(runs) == 1                                          # cached the second time
    assert drama3lora.ensure_trained_base(None, "cuda-linux", out) is None   # the PC's base is the int4
    bad = lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="no network")  # noqa: E731
    import shutil

    shutil.rmtree(placed)
    with pytest.raises(drama3lora.AdapterInstallError, match="no network"):
        drama3lora.ensure_trained_base(config, "mlx-darwin", out, say=lambda _l: None, run=bad)
    assert not placed.exists() and not placed.with_name(placed.name + ".partial").exists()


# ---- retire-fused --------------------------------------------------------------------------------


def retire_world(tmp_path: Path, monkeypatch, *, test=False, sha="e" * 64, trained=True):
    monkeypatch.setattr(drama3retire, "_format_module", lambda: _Fmt)
    monkeypatch.setattr(drama3retire, "_trained_base_module", lambda: SimpleNamespace(
        for_adapter=lambda directory: "base" if trained else None))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "voice.json").write_text(json.dumps({"fused": {"sha256": sha}}), encoding="utf-8")
    build = tmp_path / "_fused" / "rev-eeeeeeeeeeee"
    build.mkdir(parents=True)
    (build / "crucible-fused.json").write_text(json.dumps({"overlay_sha256": "e" * 64}),
                                               encoding="utf-8")
    (build / "model.gguf").write_bytes(b"0" * 1000)
    keep = tmp_path / "_fused" / "rev-other"
    keep.mkdir()
    (keep / "crucible-fused.json").write_text(json.dumps({"overlay_sha256": "f" * 64}),
                                              encoding="utf-8")

    def voice(voice_id, path, adapter_dir=None, is_test=False):
        arm = SimpleNamespace(adapter=adapter_dir, path=str(path))
        return SimpleNamespace(id=voice_id, narrator_engine=DRAMA3, test=is_test,
                               supports=lambda _b: True, spec=lambda _b, arm=arm: arm)

    return {"ds-fused": voice("ds-fused", build), "ds-old": voice("ds-old", build),
            "other-fused": voice("other-fused", keep),
            "ds-lora": voice("ds-lora", tmp_path / "base", str(adapter), test)}, build, keep


class _Fmt:
    class AdapterError(Exception):
        pass

    @staticmethod
    def load_adapter(directory, check_sha=False):
        return None


def test_retire_lists_the_fused_builds_a_verified_adapter_replaces_and_deletes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    voices, build, keep = retire_world(tmp_path, monkeypatch)
    result = drama3retire.report(None, "mlx-darwin", voices)
    assert [a["verified"] for a in result["adapters"]] == [True]
    (item,) = result["removable"]
    assert item["fused_voices"] == ["ds-fused", "ds-old"] and item["replaced_by"] == ["ds-lora"]
    assert item["directory"] == str(build) and item["bytes"] >= 1000
    assert result["unmatched_fused"] == [str(keep)]
    text = drama3retire.render(result)
    assert "nothing has been deleted" in text and "ds-fused, ds-old" in text
    assert build.is_dir() and (build / "model.gguf").is_file()          # read only


@pytest.mark.parametrize("kwargs, why", [
    (dict(test=True), "test voice"),
    (dict(trained=False), "trained base is not built"),
    (dict(sha=""), "names no fused overlay"),
])
def test_an_adapter_that_is_not_verified_retires_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kwargs: dict, why: str
) -> None:
    voices, _, _ = retire_world(tmp_path, monkeypatch, **kwargs)
    result = drama3retire.report(None, "mlx-darwin", voices)
    assert result["adapters"][0]["verified"] is False
    assert why in " ".join(result["adapters"][0]["problems"])
    assert result["removable"] == [] and len(result["unmatched_fused"]) == 2
