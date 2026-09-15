"""Command line for :mod:`optflowapp`.

::

    python -m optflowapp defaults optical > opt.yaml
    python -m optflowapp optical -c opt.yaml -o optflowapp_out/Optical
    python -m optflowapp optical --m3d -c opt.yaml -o optflowapp_out/Optical_m3d
    python -m optflowapp ddm --preset binary_cr_cro -o optflowapp_out/ddm_library.in
    python -m optflowapp m3d-set optflowapp_out
    python -m optflowapp tui --outdir optflowapp_out
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Iterable

from optflowapp import model

DEFAULT_OUTDIR = "optflowapp_out"


def _load_config(path: str | None) -> dict:
    if not path:
        return {}
    with open(path) as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(text) or {}
    return json.loads(text)


def _dump(obj: Any, fmt: str) -> str:
    if fmt == "yaml":
        import yaml
        return yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    return json.dumps(obj, indent=2)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m optflowapp",
                                 description="Render DUV optical-model / DDM-library files from Jinja2 templates.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("optical", help="render an optical-parameters file")
    s.add_argument("-c", "--config", help="YAML/JSON overrides")
    s.add_argument("-o", "--out", help="output path (default stdout)")
    s.add_argument("--m3d", action="store_true", help="append the HHA/DDM block")
    s.add_argument("--no-validate", action="store_true")

    s = sub.add_parser("ddm", help="render a masksim DDM edge-library input file")
    s.add_argument("-c", "--config", help="YAML/JSON overrides")
    s.add_argument("-o", "--out", help="output path (default stdout)")
    s.add_argument("--preset", choices=tuple(model.MASK_PRESETS), default="attpsm_mosi_6pct")
    s.add_argument("--no-validate", action="store_true")

    s = sub.add_parser("m3d-set", help="write matching HHA optical file + DDM input into a directory")
    s.add_argument("outdir", nargs="?", default=DEFAULT_OUTDIR)
    s.add_argument("--optical-config")
    s.add_argument("--ddm-config")
    s.add_argument("--preset", choices=tuple(model.MASK_PRESETS), default="attpsm_mosi_6pct")

    s = sub.add_parser("defaults", help="print the default parameter tree")
    s.add_argument("kind", choices=("optical", "ddm"))
    s.add_argument("--format", choices=("yaml", "json"), default="yaml")
    s.add_argument("--preset", choices=tuple(model.MASK_PRESETS), default="attpsm_mosi_6pct")

    s = sub.add_parser("tui", help="interactive Textual form (optflowapp.tui)")
    s.add_argument("--outdir", default=DEFAULT_OUTDIR)
    s.add_argument("--config", help="optflow_config.yaml from a previous session")

    a = ap.parse_args(list(argv) if argv is not None else None)

    if a.cmd == "tui":
        from optflowapp.tui import main as tui_main
        return tui_main(["--outdir", a.outdir] + (["--config", a.config] if a.config else []))
    if a.cmd == "defaults":
        tree = model.optical_defaults() if a.kind == "optical" else model.ddm_defaults(a.preset)
        sys.stdout.write(_dump(tree, a.format))
        return 0
    if a.cmd == "m3d-set":
        paths = model.write_m3d_set(a.outdir, _load_config(a.optical_config), _load_config(a.ddm_config),
                                    preset=a.preset)
        for k, v in paths.items():
            print(f"{k}: {v}")
        return 0

    cfg = _load_config(a.config)
    if a.cmd == "optical":
        text = model.render_optical(cfg, m3d=a.m3d, validate=not a.no_validate)
    else:
        text = model.render_ddm(cfg, validate=not a.no_validate, preset=a.preset)
    if a.out:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            fh.write(text)
        print(f"wrote {a.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0
