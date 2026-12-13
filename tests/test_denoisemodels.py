from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from crucible import denoisemodels, weights
from crucible.config import load_config, write_config
from crucible.denoisemodels import (
    DenoiseManifestError,
    load_all_denoise_manifests,
    load_denoise_manifest,
    parse_denoise_manifest,
)
from crucible.jobs import denoise as denoise_job

from .conftest import FAKE_BACKEND, write_env_stamp

SHA = "7c1c39191edc34e942ca7f2346ce6b6c0e1208a5f76349ffce6f696bd12910de"
OTHER_SHA = "5d7d83b2e9d232da60941b717b0abdc345155d45cff3f79715cdb2790ba18c36"

GOOD = f"""
[model]
id = "demo-denoise"
display = "Demo Denoiser"
model_filename = "demo_denoise.ckpt"
config_filename = "demo_denoise_config.yaml"
primary_stem = "dry"
primary_is = "the dry speech"
secondary_is = "what was taken out"
sample_rate = 44100
hop_s = 8
licence = "MIT"

[backends.cuda-linux]
engine = "audio-separator"
hf_repo = "someone/Resources"
revision = "0123456789abcdef0123456789abcdef01234567"
model_path = "models/demo_denoise.ckpt"
model_sha256 = "{SHA}"
model_bytes = 913097300
config_path = "models/config_demo.yaml"
config_sha256 = "{OTHER_SHA}"
config_bytes = 1621
memory_bytes_estimate = 2523710036
"""


def parse(text: str, name: str = "demo-denoise"):
    return parse_denoise_manifest(text, Path(f"{name}.toml"), name)


def test_a_complete_manifest_parses() -> None:
    manifest = parse(GOOD)
    assert manifest.id == "demo-denoise"
    assert manifest.primary_stem == "dry"
    assert manifest.sample_rate == 44100
    spec = manifest.spec("cuda-linux")
    assert spec.model_sha256 == SHA
    assert spec.model_bytes == 913097300
    assert spec.config_bytes == 1621
    assert spec.total_bytes == 913097300 + 1621
    assert manifest.supports("cuda-linux")
    assert not manifest.supports("mlx-darwin")


def test_the_shipped_manifest_names_both_filenames_and_a_real_pin() -> None:
    manifest = load_denoise_manifest("denoise-roformer")
    assert manifest.model_filename.endswith(".ckpt")
    assert manifest.config_filename.endswith("_config.yaml")
    for kind in ("cuda-linux", "mlx-darwin"):
        spec = manifest.spec(kind)
        assert spec.model_path != manifest.model_filename
        assert spec.config_path.rsplit("/", 1)[-1] != manifest.config_filename
        assert len(spec.revision) == 40
        assert len(spec.model_sha256) == 64
        assert len(spec.config_sha256) == 64
        assert spec.model_bytes == 913_097_300
        assert spec.config_bytes == 1_621


def test_every_shipped_manifest_loads() -> None:
    manifests = load_all_denoise_manifests()
    assert sorted(manifests) == [
        "bleed-suppressor-roformer",
        "denoise-roformer",
        "instrumental-roformer-becruily",
        "instrumental-roformer-unwa-v1e",
        "resemble-denoise",
        "vocals-roformer",
    ]
    for manifest in manifests.values():
        assert manifest.primary_is and manifest.secondary_is and manifest.licence
        assert manifest.primary_stem == manifest.primary_stem.lower()


MIRROR_REVISION = "929e057b81aa49bc2e6490bef8671f47b2c120f6"

# The three separators an instrumental is made or cleaned with (Owen, 2026-10-11: "i can
# still hear the voice peeking through"). Every sha256 and size is the HuggingFace API's for
# Politrees/UVR_resources at the pin (the yaml digests hashed from the files fetched there);
# the config names are audio-separator 0.31.1's own (models.json), which it looks for
# beside the checkpoint, and the primary stem is the first of the config's instruments.
SEPARATORS = {
    "instrumental-roformer-becruily": {
        "model_filename": "mel_band_roformer_instrumental_becruily.ckpt",
        "config_filename": "config_mel_band_roformer_instrumental_becruily.yaml",
        "primary_stem": "instrumental",
        "model_path": "models/Roformer/MelBand/mel_band_roformer_instrumental_becruily.ckpt",
        "model_sha256": "a8da6632a1c25efb1c9be783ce9ea367d226d4b918cd6c3717c8b1d7a396041d",
        "model_bytes": 913_106_900,
        "config_path": (
            "models/Roformer/MelBand/config_melband_roformer_instrumental_becruily.yaml"
        ),
        "config_sha256": "a222235643d329817a1123d82d8eb38392d919e90ed597e053de49c092d3b442",
        "config_bytes": 1_736,
    },
    "instrumental-roformer-unwa-v1e": {
        "model_filename": "melband_roformer_inst_v1e.ckpt",
        "config_filename": "config_melbandroformer_inst.yaml",
        "primary_stem": "other",
        "model_path": "models/Roformer/MelBand/melband_roformer_inst_v1e.ckpt",
        "model_sha256": "df2bcdb8838b88264f5381dbb0ccd84a9926c9775cf548c34d8846f5cd20fe96",
        "model_bytes": 913_102_724,
        "config_path": "models/Roformer/MelBand/config_melband_roformer_inst.yaml",
        "config_sha256": "64c0cf23730f299c9c73470e4ba4b32120d8fec4fb1a0326dde1d61378cc6fc8",
        "config_bytes": 906,
    },
    "bleed-suppressor-roformer": {
        "model_filename": "mel_band_roformer_bleed_suppressor_v1.ckpt",
        "config_filename": "config_mel_band_roformer_bleed_suppressor_v1.yaml",
        "primary_stem": "instrumental",
        "model_path": "models/Roformer/MelBand/mel_band_roformer_bleed_suppressor_v1.ckpt",
        "model_sha256": "a9a9d10faa7f8997676a78e66d741d7acb9cc449334763f3c8f626d68ec6e575",
        "model_bytes": 913_102_724,
        "config_path": (
            "models/Roformer/MelBand/config_melband_roformer_bleed_suppressor_v1.yaml"
        ),
        "config_sha256": "bca5755de9946ded7fc37f36c1c9c213ed9f091fe0bc19c6fffaaa2ea7815972",
        "config_bytes": 917,
    },
}


@pytest.mark.parametrize("model_id", sorted(SEPARATORS))
def test_the_instrumental_separators_are_pinned_to_the_mirror(model_id: str) -> None:
    want = SEPARATORS[model_id]
    manifest = load_denoise_manifest(model_id)
    assert manifest.model_filename == want["model_filename"]
    assert manifest.config_filename == want["config_filename"]
    assert manifest.primary_stem == want["primary_stem"]
    assert manifest.primary_is.startswith("the instrumental")
    assert manifest.sample_rate == 44100
    assert manifest.hop_s == 8
    # No author states a licence; the mirror is MIT-tagged as a whole. Said as such.
    assert manifest.licence.startswith("none stated by the author")
    assert "MIT-tagged as a whole" in manifest.licence
    for kind in ("cuda-linux", "mlx-darwin"):
        spec = manifest.spec(kind)
        assert spec.engine == "audio-separator"
        assert spec.hf_repo == "Politrees/UVR_resources"
        assert spec.revision == MIRROR_REVISION
        for key in (
            "model_path", "model_sha256", "model_bytes",
            "config_path", "config_sha256", "config_bytes",
        ):
            assert getattr(spec, key) == want[key], key
        # Declared, as vocals-roformer's: the checkpoint plus the 1.5 GiB.
        assert spec.memory_bytes_estimate == want["model_bytes"] + 1_610_612_736


def test_no_two_separators_share_a_file_name() -> None:
    names = [
        name
        for manifest in load_all_denoise_manifests().values()
        for name in (manifest.model_filename, manifest.config_filename)
    ]
    assert len(names) == len(set(names))


def test_the_vocals_manifest_keeps_the_vocals_stem_from_the_mirror() -> None:
    manifest = load_denoise_manifest("vocals-roformer")
    assert manifest.model_filename == "vocals_mel_band_roformer.ckpt"
    assert manifest.config_filename == "vocals_mel_band_roformer.yaml"
    assert manifest.primary_stem == "vocals"
    assert manifest.sample_rate == 44100
    denoiser = load_denoise_manifest("denoise-roformer")
    assert {manifest.model_filename, manifest.config_filename}.isdisjoint(
        {denoiser.model_filename, denoiser.config_filename}
    )
    for kind in ("cuda-linux", "mlx-darwin"):
        spec = manifest.spec(kind)
        assert spec.engine == "audio-separator"
        assert spec.hf_repo == "Politrees/UVR_resources"
        assert spec.revision == denoiser.spec(kind).revision
        assert spec.model_path == "models/Roformer/MelBand/vocals_mel_band_roformer.ckpt"
        assert spec.model_sha256 == (
            "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"
        )
        assert spec.model_bytes == 913_106_900
        assert spec.config_path == (
            "models/Roformer/MelBand/config_melband_roformer_vocals_kim.yaml"
        )
        assert spec.config_sha256 == (
            "146b28921f01f2debd62f58222de3c732d82a8d2db6c4fac16653b0985ea0c6e"
        )
        assert spec.config_bytes == 895
        assert spec.memory_bytes_estimate == 913_106_900 + 1_610_612_736
    runtime = (
        Path(__file__).resolve().parents[1] / "docs" / "internals" / "jobs-runtime.md"
    ).read_text(encoding="utf-8")
    assert "denoise: the checkpoint plus that 1.5 GiB" in runtime


@pytest.mark.parametrize(
    "bad,fragment",
    [
        (GOOD.replace("primary_stem", "primary_stemm"), "primary_stemm"),
        (GOOD.replace('revision = "0123456789abcdef0123456789abcdef01234567"',
                      'revision = "main"'), "40-character"),
        (GOOD.replace(f'model_sha256 = "{SHA}"', 'model_sha256 = "abc"'),
         "sha256"),
        (GOOD.replace("model_bytes = 913097300", "model_bytes = 0"),
         "model_bytes"),
        (GOOD.replace("config_bytes = 1621", "config_bytes = 0"),
         "config_bytes"),
        (GOOD.replace("sample_rate = 44100", "sample_rate = 0"), "sample_rate"),
        (GOOD.replace("hop_s = 8", "hop_s = 0"), "hop_s"),
        (GOOD.replace('licence = "MIT"', 'licence = " "'), "licence"),
        (GOOD.replace('licence = "MIT"\n', ""), "licence"),
        (GOOD.replace('secondary_is = "what was taken out"', 'secondary_is = ""'),
         "secondary_is"),
        (GOOD.replace('engine = "audio-separator"', 'engine = "vllm"'),
         "does not denoise"),
        (GOOD.replace("[backends.cuda-linux]", "[backends.windows]"),
         "not a denoise backend"),
    ],
)
def test_what_the_loader_refuses(bad: str, fragment: str) -> None:
    with pytest.raises(DenoiseManifestError) as caught:
        parse(bad)
    assert fragment in str(caught.value)


@pytest.mark.parametrize(
    "value",
    ["../../etc/passwd", "sub/dir/model.ckpt", ".hidden.ckpt"],
)
def test_a_filename_that_is_a_path_is_refused(value: str) -> None:
    with pytest.raises(DenoiseManifestError) as caught:
        parse(GOOD.replace('model_filename = "demo_denoise.ckpt"',
                           f'model_filename = "{value}"'))
    assert "plain filename" in str(caught.value)


def test_an_id_that_disagrees_with_its_filename_is_refused() -> None:
    with pytest.raises(DenoiseManifestError) as caught:
        parse(GOOD, name="something-else")
    assert "the same thing" in str(caught.value)


CKPT = b"not really 913 MB"
YAML = b"chunk_size: 352800"


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def shipped_with_test_digests(model_id: str = "denoise-roformer"):
    manifest = load_denoise_manifest(model_id)
    backends = {
        kind: denoisemodels.DenoiseBackendSpec(
            backend=spec.backend,
            engine=spec.engine,
            hf_repo=spec.hf_repo,
            revision=spec.revision,
            model_path=spec.model_path,
            model_sha256=sha(CKPT),
            model_bytes=len(CKPT),
            config_path=spec.config_path,
            config_sha256=sha(YAML),
            config_bytes=len(YAML),
            memory_bytes_estimate=spec.memory_bytes_estimate,
        )
        for kind, spec in manifest.backends.items()
    }
    return denoisemodels.DenoiseManifest(
        id=manifest.id,
        display=manifest.display,
        model_filename=manifest.model_filename,
        config_filename=manifest.config_filename,
        primary_stem=manifest.primary_stem,
        primary_is=manifest.primary_is,
        secondary_is=manifest.secondary_is,
        sample_rate=manifest.sample_rate,
        hop_s=manifest.hop_s,
        licence=manifest.licence,
        backends=backends,
        path=manifest.path,
    )


@pytest.fixture
def config(home: Path):
    write_config(
        home,
        name="crucible@test",
        host="127.0.0.1",
        port=7100,
        token="t",
        backend_kind=FAKE_BACKEND.kind,
        enable_echo=False,
        enable_llm=False,
        enable_asr=False,
        enable_tts=False,
        enable_align=False,
        enable_rvc=False,
        enable_denoise=True,
        desktop_allowance_bytes=0,
        retention_days=7,
        desktop_allowance_basis="stated",
        desktop_allowance_note="",
    )
    return load_config(home)


def serve(monkeypatch: pytest.MonkeyPatch, payloads: dict[str, bytes]) -> list[str]:
    import huggingface_hub

    asked: list[str] = []

    def download(*, repo_id, filename, revision, local_dir, token=None, **_):
        asked.append(filename)
        if filename not in payloads:
            from huggingface_hub.errors import EntryNotFoundError

            raise EntryNotFoundError(f"{filename} is not in {repo_id}")
        destination = Path(local_dir) / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payloads[filename])
        return str(destination)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    return asked


def payloads_for(manifest, spec) -> dict[str, bytes]:
    return {spec.model_path: CKPT, spec.config_path: YAML}


def test_the_puller_and_the_job_read_the_same_layout(config) -> None:
    assert denoisemodels.denoise_models_root(config.home) == (
        denoise_job.denoise_models_dir(config)
    )
    assert denoise_job.denoise_models_dir_for(config.home).name == "denoise-models"


def test_the_file_list_is_the_manifest_s_two_names() -> None:
    manifest = load_denoise_manifest("denoise-roformer")
    spec = manifest.spec(FAKE_BACKEND.kind)
    files = denoisemodels.model_files(manifest, spec)
    assert [entry.source for entry in files] == [spec.model_path, spec.config_path]
    assert [entry.target for entry in files] == [
        manifest.model_filename,
        manifest.config_filename,
    ]
    assert files[1].target != files[1].source.rsplit("/", 1)[-1]
    for entry in files:
        assert entry.why.strip() != ""


def test_a_pull_places_both_files_where_the_job_looks(
    config, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    asked = serve(monkeypatch, payloads_for(manifest, spec))
    assert denoisemodels.missing(config.home, manifest) == [
        manifest.model_filename,
        manifest.config_filename,
    ]

    result = denoisemodels.pull(config, manifest, spec)

    assert asked == [spec.model_path, spec.config_path]
    root = denoisemodels.denoise_models_root(config.home)
    assert (root / manifest.model_filename).read_bytes() == CKPT
    assert (root / manifest.config_filename).read_bytes() == YAML
    assert result.bytes == len(CKPT) + len(YAML)
    assert denoisemodels.missing(config.home, manifest) == []
    assert not (root / ".crucible-files").exists()


def test_a_second_pull_at_the_same_pin_does_nothing(
    config, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    asked = serve(monkeypatch, payloads_for(manifest, spec))
    denoisemodels.pull(config, manifest, spec)
    asked.clear()
    denoisemodels.pull(config, manifest, spec)
    assert asked == []


def test_force_re_pulls(config, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    asked = serve(monkeypatch, payloads_for(manifest, spec))
    denoisemodels.pull(config, manifest, spec)
    asked.clear()
    denoisemodels.pull(config, manifest, spec, force=True)
    assert asked == [spec.model_path, spec.config_path]


def test_a_bad_digest_places_nothing_at_all(
    config, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    serve(monkeypatch, {spec.model_path: CKPT, spec.config_path: b"another config"})
    with pytest.raises(weights.WeightsError) as caught:
        denoisemodels.pull(config, manifest, spec)
    assert "hashes to" in str(caught.value)
    assert "NOTHING was placed" in str(caught.value)
    root = denoisemodels.denoise_models_root(config.home)
    assert not (root / manifest.model_filename).exists()
    assert denoisemodels.installed(config.home, manifest, spec) is None


def test_each_model_gets_its_own_stamp(config, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    serve(monkeypatch, payloads_for(manifest, spec))
    denoisemodels.pull(config, manifest, spec)
    root = denoisemodels.denoise_models_root(config.home)
    assert not (root / weights.STAMP_NAME).exists()
    stamp = root / f"crucible-pull-{manifest.id}.json"
    record = json.loads(stamp.read_text(encoding="utf-8"))
    assert record["hf_repo"] == spec.hf_repo
    assert record["revision"] == spec.revision
    assert [entry["target"] for entry in record["files"]] == [
        manifest.model_filename,
        manifest.config_filename,
    ]


def test_a_deleted_file_makes_the_set_not_installed(
    config, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    serve(monkeypatch, payloads_for(manifest, spec))
    denoisemodels.pull(config, manifest, spec)
    assert denoisemodels.installed(config.home, manifest, spec) is not None
    (denoisemodels.denoise_models_root(config.home) / manifest.config_filename).unlink()
    assert denoisemodels.installed(config.home, manifest, spec) is None


@pytest.fixture
def cli_backend(monkeypatch: pytest.MonkeyPatch):
    from crucible import cli

    monkeypatch.setattr(cli.common, "detect_backend", lambda: FAKE_BACKEND)
    return cli


def test_denoise_list_says_what_is_here_and_what_is_not(
    config, cli_backend, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    assert cli_backend.main(["denoise", "list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in rows] == [
        "bleed-suppressor-roformer",
        "denoise-roformer",
        "instrumental-roformer-becruily",
        "instrumental-roformer-unwa-v1e",
        "resemble-denoise",
        "vocals-roformer",
    ]
    for row in rows:
        assert row["installed"] is False
        assert row["present"] is False
        assert f"{denoisemodels.PULL_COMMAND} {row['id']}" in row["detail"]

    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    serve(monkeypatch, payloads_for(manifest, spec))
    monkeypatch.setattr(
        denoisemodels, "load_denoise_manifest", lambda *a, **k: manifest
    )
    monkeypatch.setattr(
        denoisemodels,
        "load_all_denoise_manifests",
        lambda *a, **k: {manifest.id: manifest},
    )
    assert cli_backend.main(["denoise", "pull", "denoise-roformer"]) == 0
    capsys.readouterr()

    assert cli_backend.main(["denoise", "list", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["installed"] is True
    assert rows[0]["missing"] == []


def test_denoise_list_prints_a_row_per_model(config, cli_backend, capsys) -> None:
    assert cli_backend.main(["denoise", "list"]) == 0
    out = capsys.readouterr().out
    assert "denoise-roformer" in out
    assert "not pulled" in out


def test_denoise_pull_refuses_an_unknown_id(config, cli_backend, capsys) -> None:
    assert cli_backend.main(["denoise", "pull", "no-such-model"]) == 1
    err = capsys.readouterr().err
    assert "no-such-model" in err
    assert "denoise-roformer" in err


def test_denoise_pull_refuses_a_backend_with_no_block(
    config, cli_backend, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    manifest = shipped_with_test_digests()
    only_mac = denoisemodels.DenoiseManifest(
        id=manifest.id,
        display=manifest.display,
        model_filename=manifest.model_filename,
        config_filename=manifest.config_filename,
        primary_stem=manifest.primary_stem,
        primary_is=manifest.primary_is,
        secondary_is=manifest.secondary_is,
        sample_rate=manifest.sample_rate,
        hop_s=manifest.hop_s,
        licence=manifest.licence,
        backends={"mlx-darwin": manifest.backends["mlx-darwin"]},
        path=manifest.path,
    )
    monkeypatch.setattr(
        denoisemodels, "load_denoise_manifest", lambda *a, **k: only_mac
    )
    assert cli_backend.main(["denoise", "pull", manifest.id]) == 1
    err = capsys.readouterr().err
    assert FAKE_BACKEND.kind in err
    assert "mlx-darwin" in err


def test_denoise_pull_refuses_a_digest_mismatch(
    config, cli_backend, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    serve(monkeypatch, {spec.model_path: b"substituted", spec.config_path: YAML})
    monkeypatch.setattr(
        denoisemodels, "load_denoise_manifest", lambda *a, **k: manifest
    )
    assert cli_backend.main(["denoise", "pull", manifest.id]) == 1
    assert "hashes to" in capsys.readouterr().err


def test_denoise_pull_says_so_when_the_file_is_not_there_afterwards(
    config, cli_backend, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    serve(monkeypatch, payloads_for(manifest, spec))
    monkeypatch.setattr(
        denoisemodels, "load_denoise_manifest", lambda *a, **k: manifest
    )

    real_pull = denoisemodels.pull

    def pull_then_lose_a_file(*args, **kwargs):
        result = real_pull(*args, **kwargs)
        (denoisemodels.denoise_models_root(config.home) / manifest.config_filename).unlink()
        return result

    monkeypatch.setattr(denoisemodels, "pull", pull_then_lose_a_file)
    assert cli_backend.main(["denoise", "pull", manifest.id]) == 1
    err = capsys.readouterr().err
    assert "the pull finished but" in err
    assert manifest.config_filename in err


@pytest.fixture
def rvc_env(home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import sys

    from crucible import jobenv

    directory = home / "envs" / "rvc"
    (directory / "bin").mkdir(parents=True)
    (directory / "bin" / "python").symlink_to(sys.executable)
    write_env_stamp(home, jobenv.worker_env("rvc", FAKE_BACKEND.kind), FAKE_BACKEND.kind)
    recipe = jobenv.recipe_for(jobenv.worker_env("rvc", FAKE_BACKEND.kind))
    pins = jobenv.recipe_pins(recipe)
    refs = jobenv.recipe_direct_references(recipe)
    monkeypatch.setattr(
        jobenv, "installed_packages", lambda _home, _type: dict(pins)
    )
    monkeypatch.setattr(
        jobenv, "installed_direct_references", lambda _home, _type: dict(refs)
    )
    return directory


def denoise_row(capsys: pytest.CaptureFixture[str], cli) -> dict:
    cli.main(["doctor", "--json"])
    report = json.loads(capsys.readouterr().out)
    return next(
        entry for entry in report["job_types"] if entry["name"] == "denoise"
    )


def test_the_doctor_line_flips_once_the_pull_has_run(
    config,
    cli_backend,
    monkeypatch: pytest.MonkeyPatch,
    rvc_env: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = denoise_row(capsys, cli_backend)
    assert before["ready"] is False
    assert denoisemodels.PULL_COMMAND in before["detail"]
    assert "denoise-roformer" in before["detail"]

    manifest = shipped_with_test_digests()
    spec = manifest.spec(FAKE_BACKEND.kind)
    serve(monkeypatch, payloads_for(manifest, spec))
    denoisemodels.pull(config, manifest, spec)
    capsys.readouterr()

    after = denoise_row(capsys, cli_backend)
    assert after["ready"] is True
    assert "installed: ['denoise-roformer']" in after["detail"]
    row = next(row for row in after["models"] if row["id"] == "denoise-roformer")
    shipped = load_denoise_manifest("denoise-roformer").spec(FAKE_BACKEND.kind)
    assert row["revision"] == shipped.revision
    assert row["source"] == f"{shipped.hf_repo}:{shipped.model_path}"


def test_the_refusal_names_the_command_that_fetches_them(config) -> None:
    from crucible.errors import ApiError

    manifest = load_denoise_manifest("denoise-roformer")
    with pytest.raises(ApiError) as caught:
        denoise_job._require_model_files(config, manifest)
    error = caught.value
    assert error.code == "denoise_model_missing"
    assert error.details["command"] == f"{denoisemodels.PULL_COMMAND} {manifest.id}"
    assert error.details["command"] in error.message
    assert error.details["hf_repo"] == "Politrees/UVR_resources"


# ---- resemble-denoise (CRU-79) ---------------------------------------------------------

RESEMBLE_REVISION = "4e3510ce4a8391159f665903544c5150bee7b2cb"


def test_resemble_denoise_is_pinned_to_the_weights_repo_on_both_backends() -> None:
    manifest = load_denoise_manifest("resemble-denoise")
    assert manifest.sample_rate == 44100
    assert manifest.primary_stem == "denoised"
    assert manifest.licence.startswith("MIT")
    for kind in ("cuda-linux", "mlx-darwin"):
        spec = manifest.spec(kind)
        assert spec.engine == denoisemodels.ENGINE_RESEMBLE == "resemble-enhance"
        assert manifest.engine_on(kind) == "resemble-enhance"
        assert spec.hf_repo == "ResembleAI/resemble-enhance"
        assert spec.revision == RESEMBLE_REVISION
        assert spec.model_path == "enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt"
        assert spec.model_sha256 == (
            "f9d035f318de3e6d919bc70cf7ad7d32b4fe92ec5cbe0b30029a27f5db07d9d6"
        )
        assert spec.model_bytes == 713176232
        assert spec.config_path == "enhancer_stage2/hparams.yaml"
        assert spec.config_sha256 == (
            "80c3f15bc5a5b2cacf2c698699a0f6599d62911c0d53e1d6dee895c0d7cbaeac"
        )
        assert spec.memory_bytes_estimate > spec.model_bytes


def test_a_manifest_names_either_engine_a_backend_takes_and_no_other() -> None:
    resemble = GOOD.replace('engine = "audio-separator"', 'engine = "resemble-enhance"')
    assert parse(resemble).spec("cuda-linux").engine == "resemble-enhance"
    assert parse(GOOD).spec("cuda-linux").engine == "audio-separator"
    with pytest.raises(DenoiseManifestError, match="does not denoise on cuda-linux"):
        parse(GOOD.replace('engine = "audio-separator"', 'engine = "something-else"'))


def test_a_model_has_no_engine_on_a_backend_it_has_no_block_for() -> None:
    manifest = parse(GOOD)
    assert manifest.engine_on("mlx-darwin") is None
