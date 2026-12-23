"""CRU-75: Drama 3 history `anchor`: every chunk is generated with one REAL recording as its
only earlier take; no previous take, no lanes, nothing generated is ever accepted."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from crucible import voiceanchor
from crucible.errors import ApiError
from crucible.jobs.tts.render import TtsParams, _require_history
from crucible.voices import VoiceError, parse_voice

WORKER_ROOT = Path(__file__).resolve().parent.parent / "crucible/jobs/tts/higgs"
GGUF = "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"


def _wav(path: Path, seconds: float = 2.0, rate: int = 8000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


def _voice_text(kind: str = "checkpoint", anchor: str = "") -> str:
    clips = ('clips = [{ file = "r.wav", transcript = "Ref.", seconds = 3.0 }]\n'
             if kind == "zeroshot" else "")
    return f"""
[voice]
id = "ft"
display = "ft"
kind = "{kind}"
narrator_engine = "drama3"
language = "en"
sample_rate = 44100

[voice.pace]
target_chars = 550
{anchor}
[voice.backends.mlx-darwin]
hf_repo = "Jmica/Drama-3-GGUF"
revision = "060acc8e5d9e5d16baf647c775dfe1a1438f5f35"
files = ["{GGUF}"]
memory_bytes_estimate = 34_000_000_000
estimate_basis = "declared"
estimate_note = "a note"
max_chars = 1000
max_chars_basis = "measured"
{clips}sampling = {{ temperature = 0.8, top_p = 0.95, top_k = 30 }}
sampling_reason = "the fine-tune's own"
"""


def _anchor_block(seconds: float = 2.0, text: str = "Hello there.", sha: str = "0" * 64) -> str:
    return (f'\n[voice.anchor]\nfile = "anchor.wav"\ntranscript = "{text}"\n'
            f'seconds = {seconds}\nsha256 = "{sha}"\n')


def _stored(tmp_path: Path, kind: str = "checkpoint"):
    """A voice whose anchor.wav is really in its folder, with the right sha256."""
    clip = _wav(tmp_path / "ft" / "anchor.wav")
    block = _anchor_block(2.0, sha=voiceanchor.sha256_of(clip))
    return parse_voice(_voice_text(kind, block), tmp_path / "ft.toml", "ft")


def _params(**kwargs) -> TtsParams:
    return TtsParams.model_validate({
        "language": "en", "take": 0, "history": "anchor",
        "chunks": [{"index": 0, "text": "One."}, {"index": 1, "text": "Two."}], **kwargs})


def test_anchor_is_a_history_mode_everywhere_modes_are_checked(tmp_path) -> None:
    from crucible.config import DRAMA3_HISTORY_MODES
    from crucible.drama3options import HISTORY_MODES
    from crucible.voices import HISTORY_MODES as VOICE_MODES
    assert all("anchor" in modes for modes in (DRAMA3_HISTORY_MODES, HISTORY_MODES, VOICE_MODES))
    assert _params().history == "anchor"
    voice = _stored(tmp_path)
    assert _require_history(voice, _params()) == "anchor"


def test_the_job_seed_the_stored_clip_or_a_named_refusal(tmp_path) -> None:
    bare = parse_voice(_voice_text(), tmp_path / "ft.toml", "ft")
    with pytest.raises(ApiError) as refused:
        _require_history(bare, _params())
    assert refused.value.code == "anchor_missing" and "set-anchor" in refused.value.message
    seeded = _params(previous=[{"role": "anchor", "text": "Real.", "input": "a.wav"}])
    assert _require_history(bare, seeded) == "anchor"          # (a) the job's own seed
    assert _require_history(_stored(tmp_path), _params()) == "anchor"   # (b) the stored clip
    # A job's seed wins without the stored clip even existing on disk.
    ghost = parse_voice(_voice_text("checkpoint", _anchor_block()), tmp_path / "ft.toml", "ft")
    assert _require_history(ghost, seeded) == "anchor"
    with pytest.raises(ApiError) as gone:                       # recorded but the wav is gone
        _require_history(ghost, _params())
    assert gone.value.code == "anchor_missing"


def test_a_stored_clip_that_changed_is_refused(tmp_path) -> None:
    voice = _stored(tmp_path)
    _wav(tmp_path / "ft" / "anchor.wav", seconds=3.0)
    with pytest.raises(ApiError) as refused:
        _require_history(voice, _params())
    assert refused.value.code == "anchor_missing" and "sha256" in refused.value.message


def test_a_previous_take_is_not_allowed_with_anchor() -> None:
    voice = parse_voice(_voice_text(), Path("ft.toml"), "ft")
    for seed in ({"role": "previous", "text": "x", "input": "a.wav"},
                 {"role": "anchor", "text": "x", "input": "a.wav", "before": 3}):
        with pytest.raises(ApiError) as refused:
            _require_history(voice, _params(previous=[seed]))
        assert refused.value.code == "history_malformed"


def test_the_manifest_anchor_is_checked_and_listed(tmp_path) -> None:
    for kind in ("checkpoint", "zeroshot"):
        voice = parse_voice(_voice_text(kind, _anchor_block(12.5, "Say it.")), Path("ft.toml"), "ft")
        assert voice.anchor.seconds == 12.5 and voice.anchor.preview() == "Say it."
        assert voice.to_dict()["anchor"]["sha256"] == "0" * 64
    with pytest.raises(VoiceError, match="at most 30"):
        parse_voice(_voice_text("checkpoint", _anchor_block(31)), Path("ft.toml"), "ft")
    with pytest.raises(VoiceError, match="no transcript"):
        parse_voice(_voice_text("checkpoint", _anchor_block(text="  ")), Path("ft.toml"), "ft")
    # A checkpoint still refuses `clips`: the anchor is a separate field.
    with pytest.raises(VoiceError, match="declares clips"):
        parse_voice(_voice_text().replace('sampling = {', 'clips = [{ file = "r.wav", '
                    'transcript = "R.", seconds = 3.0 }]\nsampling = {', 1),
                    Path("ft.toml"), "ft")


def test_set_and_clear_anchor_keep_the_clip_with_the_voice(tmp_path, monkeypatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    (home / "voices" / "ft.toml").write_text(_voice_text(), encoding="utf-8")
    clip = _wav(tmp_path / "in" / "mine.wav", 4.0)
    voice = voiceanchor.set_anchor("ft", clip, "  What was said.  ")
    stored = home / "voices" / "ft" / "anchor.wav"
    assert stored.is_file() and voice.anchor_path() == stored
    assert voice.anchor.transcript == "What was said." and voice.anchor.seconds == 4.0
    assert voiceanchor.verify(voice) == stored
    with pytest.raises(VoiceError, match="at most 30"):
        voiceanchor.set_anchor("ft", _wav(tmp_path / "in" / "long.wav", 31.0), "Long.")
    with pytest.raises(VoiceError, match="exact text"):
        voiceanchor.set_anchor("ft", clip, " ")
    assert voiceanchor.clear_anchor("ft") is True and not stored.exists()
    assert voiceanchor.clear_anchor("ft") is False


def test_a_reinstall_keeps_the_stored_anchor(tmp_path, monkeypatch) -> None:
    """CRU-77: writing the voice's manifest again (install-lora / install-fused over the same
    id) keeps its anchor while the clip is still there; a changed clip is not carried."""
    import tomllib

    from crucible.voices import write_home_voice

    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    (home / "voices" / "ft.toml").write_text(_voice_text(), encoding="utf-8")
    voiceanchor.set_anchor("ft", _wav(tmp_path / "in" / "mine.wav", 4.0), "Kept.")
    fresh = tomllib.loads(_voice_text())
    again = write_home_voice("ft", fresh)
    assert again.anchor is not None and again.anchor.transcript == "Kept."
    _wav(home / "voices" / "ft" / "anchor.wav", 3.0)          # the clip changed underneath
    assert write_home_voice("ft", tomllib.loads(_voice_text())).anchor is None


def test_a_zero_shot_speaker_is_a_voice_with_a_stored_reference(tmp_path, monkeypatch) -> None:
    """Owen, 2026-12-13: a zero-shot speaker is a voice entry on the base model's weights with
    its reference clip stored; a request's own reference overrides it; it can be removed."""
    import base64

    from crucible.jobs.tts.common import require_reference
    from crucible.voicecatalog import load_voice
    from crucible.voices import remove_home_voice

    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    clip = _wav(tmp_path / "in" / "tc-3.wav", 5.0)
    voice = voiceanchor.add_zeroshot("thirdreich-zs", "drama3-zeroshot", clip, "The Reich.",
                                     display="Third Reich (zero-shot)")
    assert voice.kind == "zeroshot" and voice.weights_of == "drama3-zeroshot"
    assert voice.display == "Third Reich (zero-shot)" and voice.anchor.seconds == 5.0
    loaded = load_voice("thirdreich-zs")
    stored = require_reference(loaded, None)
    assert stored is not None and stored.transcript == "The Reich." and stored.seconds == 5.0
    other = _wav(tmp_path / "in" / "mine.wav", 3.0).read_bytes()

    class Ref:
        def model_dump(self):
            return {"data": base64.b64encode(other).decode(), "transcript": "Mine."}

    assert require_reference(loaded, Ref()).transcript == "Mine."      # the caller's wins
    with pytest.raises(VoiceError, match="already exists"):
        voiceanchor.add_zeroshot("thirdreich-zs", "drama3-zeroshot", clip, "Again.")
    with pytest.raises(VoiceError, match="zeroshot base"):
        voiceanchor.add_zeroshot("x-zs", "higgs-default", clip, "No.")
    assert remove_home_voice("thirdreich-zs") is True
    assert not (home / "voices" / "thirdreich-zs").exists()
    assert remove_home_voice("thirdreich-zs") is False


def test_the_anchor_route_sets_and_clears(tmp_path, monkeypatch) -> None:
    import base64

    from crucible.api.routes import voices as routes

    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    (home / "voices" / "ft.toml").write_text(_voice_text(), encoding="utf-8")
    captured = {}

    class Router:
        def __getattr__(self, verb):
            return lambda path, **kw: (lambda fn: captured.setdefault((verb, path), fn))

    class Ctx:
        config = backend = store = None

        class residency:
            resident_kind = resident_id = None

    monkeypatch.setattr(routes, "tts_enabled", lambda config: None)
    monkeypatch.setattr(routes, "voice_rows", lambda *a, **k: [{"id": "ft"}])
    routes.register(type("R", (), {"private": Router()})(), Ctx())
    put = captured[("put", "/voices/{voice_id}/anchor")]
    delete = captured[("delete", "/voices/{voice_id}/anchor")]
    clip = _wav(tmp_path / "in" / "mine.wav", 4.0).read_bytes()

    class Req:
        def __init__(self, body):
            self.body = body

        async def json(self):
            return self.body

    import asyncio
    out = asyncio.run(put(Req({"text": "Said.", "wav_base64": base64.b64encode(clip).decode()}),
                          "ft"))
    assert out["voice"] == {"id": "ft"} and (home / "voices" / "ft" / "anchor.wav").is_file()
    with pytest.raises(ApiError) as bad:
        asyncio.run(put(Req({"text": "Said."}), "ft"))
    assert bad.value.code == "anchor_invalid"
    assert asyncio.run(delete("ft")).status_code == 204
    assert not (home / "voices" / "ft" / "anchor.wav").exists()


# ---- the engine ------------------------------------------------------------------------

@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(WORKER_ROOT))
    from crucible_higgs.engine.drama3 import engine, history, served
    from crucible_higgs.serve import worker as serve_worker
    return engine, history, served, serve_worker


def _engine(worker, tmp_path, width: int = 3):
    engine, _, served, _ = worker
    gguf = tmp_path / GGUF
    gguf.write_bytes(b"GGUF")
    from crucible_higgs.engine.protocol import DefaultVoice
    config = engine.Drama3Config(voice=DefaultVoice(name="ft"), gguf_path=str(gguf),
                                 context_tokens=6144)
    built = engine.Drama3Engine.__new__(engine.Drama3Engine)
    built.config, built.voice_ref, built.voice = config, config.voice, "ft"
    built._budget = engine.HiggsV3Budget(config)
    asked = []

    class Server:
        SUPPORTS_HISTORY = True

        def speak(self, request, *, text_chunk_size, previous_takes=None, history_anchor=False,
                  **_extra):
            asked.append((request.text, list(previous_takes or ()), history_anchor))
            return np.zeros(served.SAMPLES_PER_FRAME * 50, dtype=np.float32), 44100

    built.server = Server()
    built.BATCH_SIZE = width
    return built, asked


def test_every_chunk_gets_the_anchor_alone_and_nothing_is_accepted(worker, tmp_path) -> None:
    _, history, _, serve_worker = worker
    anchor = _wav(tmp_path / "anchor.wav")
    built, asked = _engine(worker, tmp_path)
    rows = [(0, "One."), (1, "Two."), (2, "Three."), (3, "Four.")]
    built.set_history("anchor", chapters={0: "a", 1: "a", 2: "b", 3: "b"}, lane_scope="chapter",
                      seeds=[{"role": "anchor", "text": "Real words.", "path": str(anchor),
                              "chapter": "a"}],
                      directory=str(tmp_path / "h"))
    out = sorted(index for index, audio, *_ in built.render_many(rows, tracker=None, width=4)
                 if audio is not None)
    assert out == [0, 1, 2, 3]
    assert len(asked) == 4
    for _text, takes, as_anchor in asked:
        assert takes == [("Real words.", str(anchor))] and as_anchor is True
    assert built.last_lane_layout is None                      # no lanes, no anchor chunk
    assert not (tmp_path / "h").exists() or not list((tmp_path / "h").glob("take-*.wav"))
    h = built._history
    assert h.takes_for("a") == h.takes_for("b") == [("Real words.", str(anchor))]
    with pytest.raises(ValueError, match="never accepts"):
        h.accept("a", 9, "x", np.zeros(10, dtype=np.float32))
    with pytest.raises(ValueError, match="never accepts"):
        h.accept_codes("a", 9, "x", 10, 21.5)


def test_anchor_without_a_seed_or_with_a_previous_seed_is_refused_by_the_engine(
        worker, tmp_path) -> None:
    built, _ = _engine(worker, tmp_path)
    with pytest.raises(ValueError, match="needs an anchor seed"):
        built.set_history("anchor", chapters={0: 1}, directory=str(tmp_path / "h"))
    prev = _wav(tmp_path / "p.wav")
    with pytest.raises(ValueError, match="only an anchor seed"):
        built.set_history("anchor", chapters={0: 1}, directory=str(tmp_path / "h"),
                          seeds=[{"role": "previous", "text": "x", "path": str(prev)}])


def test_the_worker_accepts_anchor_history(worker) -> None:
    _, history, _, serve_worker = worker
    assert history.parse_mode("anchor") == "anchor" and "anchor" in history.MODES

    class Engine:
        SUPPORTS_HISTORY = True
    assert serve_worker.parse_history("anchor", [{"text": "t", "path": "p"}], False,
                                      Engine()) == "anchor"


def test_pause_cap_is_set_shown_and_kept_by_a_reinstall(tmp_path, monkeypatch, capsys) -> None:
    from types import SimpleNamespace

    from crucible.cli.voices import cmd_voices_pause_cap
    from crucible.drama3fused import apply_pacing

    home = tmp_path / "home"
    monkeypatch.setenv("CRUCIBLE_HOME", str(home))
    monkeypatch.delenv("CRUCIBLE_VOICES_DIR", raising=False)
    (home / "voices").mkdir(parents=True)
    path = home / "voices" / "ft.toml"
    path.write_text(_voice_text(), encoding="utf-8")

    def run(seconds):
        return cmd_voices_pause_cap(SimpleNamespace(voice="ft", seconds=seconds))

    assert run("5.1") == 0 and "trimmed to 5.1 s" in capsys.readouterr().out
    assert parse_voice(path.read_text(encoding="utf-8"), path, "ft").pause_cap_s == 5.1
    for bad in ("0", "nan", "inf", "long"):
        assert run(bad) != 0
    assert run(None) == 0 and "5.1 s" in capsys.readouterr().out

    voice = {"pace": {}, "backends": {"cuda-linux": {}}}
    apply_pacing(voice, "cuda-linux", {}, "ft", say=lambda _line: None)
    assert voice["pause_cap_s"] == 5.1, "installing over the voice keeps it"
    assert run("off") == 0
    assert parse_voice(path.read_text(encoding="utf-8"), path, "ft").pause_cap_s is None
