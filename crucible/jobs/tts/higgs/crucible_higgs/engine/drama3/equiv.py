"""Live equivalence check: a fused Drama 3 voice against the same voice as base + LoRA adapter.

Deterministic and sampling-free, so it works where a seeded render does not (the PC's
sglang-omni takes no seed). Both runs prefill the SAME fixed prompt (reference-bracket-v1: a
fixed target text after one fixed history turn whose frames are seeded random codes), the
backbone teacher-forced over every row, and the codebook tower teacher-forced with each row's
following frame. What is written is the logits that come out:

  semantic   the semantic head's logits [rows, 4097] (the backbone: attention, gated-delta,
             experts, and so the backbone's adapted linears)
  heads      the nine codebook heads' logits [9, rows, 4096] (the tower's adapted layers),
             compared on the rows whose next frame is audio

`compare` then prints, per array: max and mean absolute difference (next to the logits' own
standard deviation) and the top-1 agreement. A fused int8 dense backbone and an int4 base plus
adapter use different dense weights, and the Mac's 8-bit base is not the weights the LoRA was
trained against, so expect a small difference and not zero; the numbers are for a person to
judge. A WRONG fused-shard or row order would show as top-1 agreement collapsing.

MAC (MLX), one run per configuration (the model is ~30 GB; do not hold two):
    python -m crucible_higgs.engine.drama3.equiv mlx --model-dir <mlx-audio dir> \
        --overlay <fused dir> --out fused.npz
    python -m crucible_higgs.engine.drama3.equiv mlx --model-dir <mlx-audio dir> \
        --adapter <adapter dir> --out adapter.npz
    python -m crucible_higgs.engine.drama3.equiv compare fused.npz adapter.npz

PC (sglang-omni), inside the sgl020 env's python, for a server started with the dump on (the
patch sglang-omni-drama3-lora must be in the env: loading an adapter voice applies it, or run
patch_sglang_omni_drama3_lora.py <env prefix>), width 1 (the tower runs unfused over the whole
prompt, which needs free memory):
    DRAMA3_SGL_DEBUG_LOGITS=<dir> <start the server on the fused model dir>
    python -m crucible_higgs.engine.drama3.equiv sgl --url http://127.0.0.1:<port> \
        --debug-dir <dir> --out fused.npz
    ... restart the server on the int4 base with DRAMA3_SGL_LORA=<adapter dir> ...
    python -m crucible_higgs.engine.drama3.equiv sgl ... --out adapter.npz
    python -m crucible_higgs.engine.drama3.equiv compare fused.npz adapter.npz
The MLX and sgl prompts are the same template but not the same numbers; compare within a
machine.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request

import numpy as np

HISTORY_TEXT = 'The quick brown fox jumped over the lazy dog, and then it was gone.'
TARGET_TEXT = 'Nobody had expected the lighthouse to be lit that night.'
CODEBOOKS, CODEBOOK_SIZE = 10, 4096


def fixed_codes(frames: int, seed: int) -> np.ndarray:
    """The history turn's codes [10, frames]: seeded, in range, the same on every machine."""
    return np.random.default_rng(seed).integers(0, CODEBOOK_SIZE, size=(CODEBOOKS, frames))


# ---- compare --------------------------------------------------------------------------


def _stats(a: np.ndarray, b: np.ndarray) -> dict:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    agree = (a.argmax(-1) == b.argmax(-1))
    return {
        'rows': int(a.shape[0]), 'max_abs': float(diff.max()), 'mean_abs': float(diff.mean()),
        'logit_std': float(a.std()), 'top1_agree': float(agree.mean()),
        'top1_differ': int((~agree).sum()),
    }


def compare(path_a: str, path_b: str, say=print) -> dict:
    a, b = np.load(path_a), np.load(path_b)
    for key in ('semantic', 'heads'):
        if a[key].shape != b[key].shape:
            raise ValueError(
                f'{key}: {path_a} is {a[key].shape} and {path_b} is {b[key].shape}; the two runs '
                'did not see the same prompt (same --frames, --seed and texts on both).')
    result = {'semantic': _stats(a['semantic'], b['semantic']), 'heads': []}
    mask = a['head_rows'].astype(bool) & b['head_rows'].astype(bool)
    for index in range(a['heads'].shape[0]):
        result['heads'].append(_stats(a['heads'][index][mask], b['heads'][index][mask]))

    def line(name, s):
        return (f"{name:<12} rows {s['rows']:>4}  max|d| {s['max_abs']:.4f}  mean|d| "
                f"{s['mean_abs']:.5f}  (logit std {s['logit_std']:.3f})  top-1 agree "
                f"{100 * s['top1_agree']:.1f}% ({s['top1_differ']} differ)")

    say(f'A {path_a}\nB {path_b}')
    say(line('semantic', result['semantic']))
    for index, stats in enumerate(result['heads']):
        say(line(f'head {index + 1}', stats))
    return result


# ---- MLX ------------------------------------------------------------------------------


def run_mlx(model_dir: str, out: str, *, overlay: str = None, adapter: str = None,
            frames: int = 48, seed: int = 0, rows: int = 256, say=print) -> str:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    if bool(overlay) == bool(adapter):
        raise ValueError('give exactly one of --overlay (fused) or --adapter.')
    model = load_model(model_dir)
    if overlay:
        from .mlx_fused import apply_overlay
        apply_overlay(model, overlay, log=say)
    else:
        from .mlx_lora import apply_adapter
        from . import trained_base
        base = trained_base.for_adapter(adapter)
        if base:
            trained_base.apply(model, base, log=say)
        apply_adapter(model, adapter, log=say)
    mx.eval(model.parameters())
    codes = mx.array(fixed_codes(frames, seed).astype(np.int32))
    built, _ = model.build_frames([], [(HISTORY_TEXT, codes)], TARGET_TEXT)
    built = built[None]
    hidden = model.backbone.model(None, cache=model.backbone.make_cache(),
                                  input_embeddings=model._embed(built))
    semantic = model.semantic_head(hidden).astype(mx.float32)
    tower = model.tower
    cur, nxt = built[:, :-1], built[:, 1:]
    labelled = tower.is_semantic(nxt[..., 0])
    caches = tower.make_cache()
    state = tower._enrich(hidden[:, :-1], nxt[..., 1], labelled, cur, caches)
    offset = len(tower.shared_layers)
    heads = []
    for index, (layer, head) in enumerate(zip(tower.residual_layers, tower.codebook_heads)):
        state = layer(state, nxt[..., index + 1], labelled, caches[offset + index])
        heads.append(head(state).astype(mx.float32))
    keep = min(rows, nxt.shape[1])
    arrays = {
        'semantic': np.array(semantic[0, -keep:]),
        'heads': np.stack([np.array(h[0, -keep:]) for h in heads]),
        'head_rows': np.array(labelled[0, -keep:]),
        'rows': np.array(built.shape[1]),
    }
    np.savez(out, **arrays)
    say(f'{built.shape[1]} prompt rows; wrote {out}')
    return out


# ---- sglang ---------------------------------------------------------------------------


def run_sgl(url: str, debug_dir: str, out: str, *, frames: int = 48, seed: int = 0,
            say=print) -> str:
    from .sgl_served import HISTORY_MARK, SPEECH_PATH

    before = set(os.listdir(debug_dir)) if os.path.isdir(debug_dir) else set()
    body = {
        'input': TARGET_TEXT, 'response_format': 'wav', 'max_new_tokens': 1,
        'temperature': 1.0, 'top_p': 0.9,
        'references': [{'vq_codes': fixed_codes(frames, seed).tolist(),
                        'text': HISTORY_MARK + HISTORY_TEXT}],
    }
    request = urllib.request.Request(
        url.rstrip('/') + SPEECH_PATH, data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=1800) as answer:
        answer.read()
    new = sorted(n for n in os.listdir(debug_dir) if n.startswith('prefill-') and n not in before)
    if not new:
        raise RuntimeError(
            f'no prefill-*.npz appeared in {debug_dir}: the server was not started with '
            'DRAMA3_SGL_DEBUG_LOGITS set to it, or the env lacks the drama3-lora patch.')
    shutil.copyfile(os.path.join(debug_dir, new[-1]), out)
    say(f'{new[-1]} -> {out}')
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='crucible_higgs.engine.drama3.equiv')
    sub = parser.add_subparsers(dest='command', required=True)
    mlx = sub.add_parser('mlx')
    mlx.add_argument('--model-dir', required=True)
    mlx.add_argument('--overlay')
    mlx.add_argument('--adapter')
    mlx.add_argument('--out', required=True)
    sgl = sub.add_parser('sgl')
    sgl.add_argument('--url', required=True)
    sgl.add_argument('--debug-dir', required=True)
    sgl.add_argument('--out', required=True)
    for each in (mlx, sgl):
        each.add_argument('--frames', type=int, default=48)
        each.add_argument('--seed', type=int, default=0)
    cmp_ = sub.add_parser('compare')
    cmp_.add_argument('a')
    cmp_.add_argument('b')
    args = parser.parse_args(argv)
    if args.command == 'mlx':
        run_mlx(args.model_dir, args.out, overlay=args.overlay, adapter=args.adapter,
                frames=args.frames, seed=args.seed)
    elif args.command == 'sgl':
        run_sgl(args.url, args.debug_dir, args.out, frames=args.frames, seed=args.seed)
    else:
        compare(args.a, args.b)
    return 0


if __name__ == '__main__':
    sys.exit(main())
