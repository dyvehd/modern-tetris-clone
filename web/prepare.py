"""Build the static trainer with the same geometry, weights and search as native."""
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'src'))
from tetris.ai.bore import _RULES, FINISH_WEIGHTS, CRUISE_WEIGHTS
from tetris.config import Keybinds, load_config


def write(path, data):
    text = json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n'
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def export_models(folder):
    # Only publish coefficients, never the replay IDs, answers or deck.
    def projection(file, variant):
        raw = json.loads((folder / file).read_text())
        model = raw['models'][variant]
        by_name = dict(zip(model['columns'], model['weights'], strict=True))
        return [by_name.get(name, 0) / std for name, std in zip(raw['features'], raw['scaler']['std'], strict=True)]

    review = folder / 'review'
    write(HERE / 'src/models.json', dict(fast=projection('model.json', 'full'),
          visual=projection('visual.json', 'visual'),
          classifier=json.loads((review / 'rating_model.json').read_text()),
          thresholds=json.loads((review / 'summary.json').read_text())['thresholds']))


def build():
    src = HERE / 'src'
    src.mkdir(exist_ok=True)
    cfg = load_config()
    write(src / 'generated.json', dict(geometry=list(_RULES[True]), finish=FINISH_WEIGHTS,
          cruise=CRUISE_WEIGHTS, keys=asdict(cfg.keys), defaults=asdict(Keybinds()),
          das=cfg.input.das_ms, arr=cfg.input.arr_ms,
          sdf=0 if math.isinf(cfg.input.sdf) else cfg.input.sdf))
    if '--refresh-models' in sys.argv:
        export_models(ROOT / 'tmp/intuition')

    bore = ROOT / 'bots/bore'
    inputs = [Path(__file__), bore / 'intuition.cpp', bore / 'search.cpp', bore / 'fast.h']
    zig = os.environ.get('ZIG') or shutil.which('zig') or ROOT / 'tmp/web-sdk/ziglang/zig'
    exports = ['malloc', 'bore_search_basalt', 'intuition_choices', 'intuition_line']
    exports.extend(['flint_batch', 'flint_offset', 'flint_run', 'flint_finish'])
    exports.extend(['layer_data', 'layer_size', 'layer_end', 'layer_part', 'layer_expand', 'layer_merge'])
    for filename, flags in [('flint.wasm', []), ('flint-simd.wasm', ['-msimd128'])]:
        wasm = HERE / 'public' / filename
        if wasm.exists() and all(p.stat().st_mtime <= wasm.stat().st_mtime for p in inputs):
            continue
        subprocess.run([zig, 'c++', '-target', 'wasm32-wasi', *flags, '-mexec-model=reactor',
                        '-std=c++17', '-O3', '-DNDEBUG', '-fno-exceptions', '-Wl,-z,stack-size=2097152',
                        '-Wl,--strip-all', *(f'-Wl,--export={s}' for s in exports),
                        bore / 'intuition.cpp', '-o', wasm], check=True)


if __name__ == '__main__':
    build()
