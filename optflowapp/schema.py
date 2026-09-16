"""Field schema for the optical / DDM parameter trees.

Each :class:`Field` maps one dotted path of the parameter tree used by
:mod:`optflowapp.model` to a keyword of the optical (or DDM input) file,
quotes the ``Usage`` line of that keyword from the manual, tells whether
the manual marks it as required, and carries a short description condensed
from the keyword page (page number included).  The Textual UI in
:mod:`optflowapp.tui` builds its forms and tooltips from this table;
nothing here depends on Textual.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable

from optflowapp.model import (COMPOSITE_NO_PROFILE, ILLUM_TYPES, POLARIZATION_TAKES_DIRECTION,
                              POLARIZATIONS)

Predicate = Callable[[dict], bool]

MANUAL_OPT = "Optical File Parameters"
MANUAL_DDM = "DDM Library Input File Format"


@dataclass(frozen=True)
class Field:
    """One configurable parameter.

    ``required`` may be a bool or a predicate over the *current* flat value
    dict (``{path: parsed_value}``) so that e.g. ``sigma_in`` is only
    mandatory for annular-type sources.
    """

    path: str
    label: str
    kind: str                       # float | int | str | choice | bool | floats | ints | lines
    help: str
    section: str
    usage: str = ""                 # manual "Usage" line
    page: int | None = None
    required: bool | Predicate = False
    choices: tuple = ()
    placeholder: str = ""
    parse: Callable[[str], Any] | None = None   # for kind == "lines" / structured text
    fmt: Callable[[Any], str] | None = None     # value -> text (defaults / round trip)
    extra: dict = field(default_factory=dict)

    def is_required(self, values: dict) -> bool:
        return self.required(values) if callable(self.required) else bool(self.required)

    def tooltip(self, ddm: bool = False, default_text: str = "") -> str:
        parts = []
        if self.usage:
            parts.append(f"Usage: {self.usage}")
        parts.append(self.help.strip())
        if default_text:
            parts.append(f"Default here: {default_text}")
        ref = MANUAL_DDM if ddm else MANUAL_OPT
        page = f", p.{self.page}" if self.page else ""
        parts.append(f"[{ref}{page}]")
        return "\n\n".join(parts)


# ----------------------------------------------------------------------
# parsers for multi-line / structured fields
# ----------------------------------------------------------------------
def _num(tok: str) -> float | int:
    v = float(tok)
    return int(v) if v.is_integer() and "." not in tok and "e" not in tok.lower() else v


def _maybe_num(tok: str):
    try:
        return _num(tok)
    except ValueError:
        return tok


def parse_film_lines(text: str) -> list[dict]:
    """``thickness N K ["comment"]`` per line (optical-file film stack)."""
    out = []
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        toks = shlex.split(ln)
        if len(toks) < 3:
            raise ValueError(f"film line needs at least: thickness N K -- {ln!r}")
        out.append({"thickness": _num(toks[0]), "n": _num(toks[1]), "k": _num(toks[2]),
                    "comment": " ".join(toks[3:])})
    return out


def parse_ddm_film_lines(text: str) -> list[dict]:
    """``t n k ["comments"] [local_slope] [sidewall sw_w sw_n sw_k]`` per line."""
    out = []
    for ln in text.splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        toks = shlex.split(ln)
        if len(toks) < 3:
            raise ValueError(f"film line needs at least: t n k -- {ln!r}")
        rec = {"thickness": _num(toks[0]), "n": _num(toks[1]), "k": _num(toks[2]),
               "comment": "", "slope": None, "sidewall": None}
        rest = toks[3:]
        if rest and not re.fullmatch(r"[-+.\deE]+", rest[0]) and rest[0] != "sidewall":
            rec["comment"] = rest.pop(0)
        if rest and rest[0] != "sidewall":
            rec["slope"] = _num(rest.pop(0))
        if rest and rest[0] == "sidewall":
            if len(rest) != 4:
                raise ValueError(f"sidewall takes three numbers (sw_w sw_n sw_k) -- {ln!r}")
            rec["sidewall"] = [_num(x) for x in rest[1:4]]
        elif rest:
            raise ValueError(f"unexpected tokens after slope: {rest} -- {ln!r}")
        out.append(rec)
    return out


def parse_capping_lines(text: str) -> list[dict]:
    """``thickness n k`` per line."""
    return [{"thickness": r["thickness"], "n": r["n"], "k": r["k"]} for r in parse_film_lines(text)]


def parse_polarization(text: str) -> list[list] | None:
    """``TYPE w [TYPE w ...]`` with ``LINEAR w direction`` -> ``[[TYPE, w(, dir)], ...]``.

    Manual "Source Polarization": ``[ UNPOLARIZED w | TE w | TM w | LINEARX w |
    LINEARY w | LINEAR w direction | ASML_QUADRANT w | SPLIT_XY w ]``.
    """
    toks = text.split()
    if not toks:
        return None
    out: list[list] = []
    i = 0
    while i < len(toks):
        kind = toks[i].upper()
        if kind not in POLARIZATIONS:
            raise ValueError(f"unknown polarization {toks[i]!r}; use one of {POLARIZATIONS}")
        n = 3 if kind in POLARIZATION_TAKES_DIRECTION else 2
        if i + n > len(toks):
            raise ValueError(f"{kind} needs {'weight direction' if n == 3 else 'a weight'}")
        out.append([kind] + [_num(t) for t in toks[i + 1:i + n]])
        i += n
    if len(out) > 3:
        raise ValueError("at most three polarization terms per source element")
    return out


def fmt_polarization(v) -> str:
    return " ".join(" ".join(str(t) for t in term) for term in (v or []))


def parse_composite_lines(text: str) -> list[dict]:
    """One composite primitive per line (manual "Syntax for Primitive Shapes")::

        PRIMITIVE profile WEIGHT w KEY val ... [pol w [direction]] ...

    ``profile`` is one of SHARP | ERF | MAP and is omitted for SQUARE /
    AUTOMAP / COHERENT.  Keys are stored lower-case in ``params`` in the
    order written; polarization terms go to ``polarization``.
    """
    out = []
    for ln in text.splitlines():
        toks = shlex.split(ln)
        if not toks or toks[0].startswith("#"):
            continue
        prim = toks[0].upper()
        rec: dict[str, Any] = {"primitive": prim, "profile": None, "weight": None,
                               "params": [], "polarization": []}
        i = 1
        if prim not in COMPOSITE_NO_PROFILE:
            if len(toks) < 2:
                raise ValueError(f"{prim} needs a profile (SHARP | ERF | MAP) -- {ln!r}")
            rec["profile"] = toks[1].upper()
            i = 2
        while i < len(toks):
            k = toks[i]
            ku = k.upper()
            if ku in POLARIZATIONS:
                n = 3 if ku in POLARIZATION_TAKES_DIRECTION else 2
                if i + n > len(toks):
                    raise ValueError(f"{ku} needs {'weight direction' if n == 3 else 'a weight'} -- {ln!r}")
                rec["polarization"].append([ku] + [_num(t) for t in toks[i + 1:i + n]])
                i += n
                continue
            if i + 1 >= len(toks):
                raise ValueError(f"{k!r} has no value -- {ln!r}")
            v = toks[i + 1]
            if ku == "WEIGHT":
                rec["weight"] = _num(v)
            else:
                rec["params"].append([k.lower(), _maybe_num(v)])
            i += 2
        if rec["weight"] is None:
            raise ValueError(f"{prim}: WEIGHT w is required -- {ln!r}")
        out.append(rec)
    return out


def fmt_composite(rows) -> str:
    lines = []
    for r in rows or []:
        parts = [r["primitive"]]
        if r.get("profile"):
            parts.append(r["profile"])
        parts += ["weight", str(r.get("weight", 1))]
        for k, v in r.get("params") or []:
            parts += [k, str(v)]
        for term in r.get("polarization") or []:
            parts += [str(t) for t in term]
        lines.append(" ".join(parts))
    return "\n".join(lines)


def parse_kernel_lines(text: str) -> list[dict]:
    """``N [TYPE type args...] [SCALE s] [SQUARE yes|no] [USESOCS yes|no]`` per line."""
    out = []
    for ln in text.splitlines():
        toks = ln.split()
        if not toks or toks[0].startswith("#"):
            continue
        rec = {"index": int(toks[0]), "type": None, "options": {}}
        i = 1
        while i < len(toks):
            k = toks[i].upper()
            if k == "TYPE":
                j = i + 1
                parts = []
                while j < len(toks) and toks[j].upper() not in ("SCALE", "SQUARE", "USESOCS"):
                    parts.append(toks[j])
                    j += 1
                rec["type"] = "TYPE " + " ".join(parts)
                i = j
            elif k in ("SCALE", "SQUARE", "USESOCS"):
                if i + 1 >= len(toks):
                    raise ValueError(f"{k} has no value -- {ln!r}")
                rec["options"][k] = toks[i + 1]
                i += 2
            else:
                raise ValueError(f"kernel: unknown option {toks[i]!r} (TYPE | SCALE | SQUARE | USESOCS)")
        out.append(rec)
    return out


def parse_sector_lines(text: str) -> list[dict]:
    """``sigma S [sigma_in SI illumangle IA rotangle R]`` per line (hha_sector)."""
    out = []
    for ln in text.splitlines():
        toks = ln.split()
        if not toks or toks[0].startswith("#"):
            continue
        if len(toks) % 2:
            raise ValueError(f"hha_sector: key/value pairs expected -- {ln!r}")
        rec = {}
        for k, v in zip(toks[::2], toks[1::2]):
            if k not in ("sigma", "sigma_in", "illumangle", "rotangle"):
                raise ValueError(f"hha_sector accepts sigma / sigma_in / illumangle / rotangle -- {ln!r}")
            rec[k] = _num(v)
        if "sigma" not in rec:
            raise ValueError(f"hha_sector needs sigma -- {ln!r}")
        opt = [rec.get(k) for k in ("sigma_in", "illumangle", "rotangle")]
        if any(v is not None for v in opt) and not all(v is not None for v in opt):
            raise ValueError("hha_sector: if any of sigma_in / illumangle / rotangle is given, all three are required")
        out.append(rec)
    return out


def fmt_sectors(rows) -> str:
    return "\n".join(" ".join(f"{k} {r[k]}" for k in ("sigma", "sigma_in", "illumangle", "rotangle")
                              if r.get(k) is not None) for r in rows or [])


def parse_range(text: str):
    """``auto`` or ``bright_gap [a b:c:d] dark_gap [...]`` -> "auto" | dict."""
    text = text.strip()
    if not text:
        return None
    if text.lower() == "auto":
        return "auto"
    found = re.findall(r"(\w+)\s*\[([^\]]*)\]", text)
    if not found:
        raise ValueError("range syntax: auto  |  bright_gap [0.04:0.01:0.4 0.45] dark_gap [...]")
    return {tone: vals.split() for tone, vals in found}


def parse_hha_approxorder(text: str):
    """``all`` | ``scale 1.5`` -> "all" | {"scale": 1.5}."""
    toks = text.split()
    if len(toks) == 1 and toks[0].lower() == "all":
        return "all"
    if len(toks) == 2 and toks[0].lower() == "scale":
        return {"scale": _num(toks[1])}
    raise ValueError("hha_approxorder [ all | scale s ]")


def fmt_hha_approxorder(v) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else f"scale {v['scale']}"


def parse_floats(text: str) -> list[float] | None:
    toks = text.replace(",", " ").split()
    return [_num(t) for t in toks] if toks else None


def parse_ints(text: str) -> list[int] | None:
    toks = text.replace(",", " ").split()
    return [int(t) for t in toks] if toks else None


def fmt_films(rows) -> str:
    return "\n".join(
        f"{r['thickness']} {r['n']} {r['k']}" + (f" \"{r['comment']}\"" if r.get("comment") else "")
        + (f" {r['slope']}" if r.get("slope") is not None else "")
        + (" sidewall " + " ".join(str(x) for x in r["sidewall"]) if r.get("sidewall") else "")
        for r in (rows or []))


def fmt_kernels(rows) -> str:
    lines = []
    for r in rows or []:
        parts = [str(r["index"])]
        if r.get("type"):
            parts.append(r["type"])
        for k, v in (r.get("options") or {}).items():
            parts += [k, str(v)]
        lines.append(" ".join(parts))
    return "\n".join(lines)


def fmt_list(v) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return str(v)


def parse_grid(text: str):
    """gridsize: one value -> scalar, three values -> (dx, dy, dz)."""
    vals = parse_floats(text)
    if vals is None:
        return None
    if len(vals) not in (1, 3):
        raise ValueError("gridsize val_in_um | dx dy dz")
    return vals[0] if len(vals) == 1 else vals


def fmt_range(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return " ".join(f"{tone} [{' '.join(str(x) for x in vals)}]" for tone, vals in v.items())


# ----------------------------------------------------------------------
# predicates
# ----------------------------------------------------------------------
def _ill(values: dict) -> str:
    return str(values.get("illumination.type") or "").upper()


def _not_composite(v: dict) -> bool:
    return _ill(v) != "COMPOSITE"


def _is_composite(v: dict) -> bool:
    return _ill(v) == "COMPOSITE"


def _needs_sigma_in(v: dict) -> bool:
    return _ill(v) in ("ANNULAR", "QUASAR", "QUAD", "CROSS_QUAD", "DIPOLE",
                       "ASML_DIPOLE", "ASML_POLE", "ASML_MIRRORED_POLE")


def _needs_illumangle(v: dict) -> bool:
    return _ill(v) in ("QUASAR", "ASML_DIPOLE", "ASML_POLE", "ASML_MIRRORED_POLE")


def _is_offaxis(v: dict) -> bool:
    return _ill(v) == "OFFAXIS"


def _profile(v: dict) -> str:
    return str(v.get("illumination.profile") or "").upper()


def _erf_simple(v: dict) -> bool:
    """ERF profile on a simple (non-COMPOSITE) source -> dsigma required."""
    return _not_composite(v) and _profile(v) == "ERF" and _ill(v) != "CROSS_QUAD"


def _erf_needs_dsigma_in(v: dict) -> bool:
    return _erf_simple(v) and _needs_sigma_in(v)


def _erf_needs_dillumangle(v: dict) -> bool:
    return _erf_simple(v) and _needs_illumangle(v)


def _map_simple(v: dict) -> bool:
    return _not_composite(v) and _profile(v) == "MAP"


def _immersion(v: dict) -> bool:
    na = v.get("na")
    return na is not None and na > 1.0


def _vector(v: dict) -> bool:
    return bool(v.get("vectormodelflag", 1))


# ----------------------------------------------------------------------
# optical file (thin mask)
# ----------------------------------------------------------------------
S_SYS, S_SRC, S_PUP, S_FOC, S_FILM, S_KER, S_TCC, S_POST, S_MISC = (
    "Exposure system", "Illumination source", "Projection pupil", "Focus", "Wafer film stack",
    "SOCS kernels", "TCC engine", "Image post-processing", "Misc")

OPTICAL_FIELDS: tuple[Field, ...] = (
    # --- system ---------------------------------------------------------
    Field("version", "version", "int", section=S_SYS, page=451, required=True,
          usage="version num",
          help="Optical file format version (required). Version >= 9: magnification defaults to 4, "
               "forcePower2LUT is fixed to 0 and forceKernelSymmetry defaults to 1; version 12 turns on "
               "-tight / -strict_center for `hha_sectorization energy`. Use the latest (13)."),
    Field("engine", "engine", "choice", section=S_SYS, page=385, required=True,
          usage="engine { rapidTCC | TCCcalc }", choices=("rapidTCC", "TCCcalc"),
          help="TCC computation engine (required). rapidTCC is the fast engine and should be used when the "
               "optical diameter exceeds ~1.2 um; TCCcalc is the classic direct integration."),
    Field("wavelength", "opticalsystem lambda [um]", "float", section=S_SYS, page=424, required=True,
          usage="opticalsystem lambda NA sigma [ sigma_in ]",
          help="Exposure wavelength in micrometres (required): 0.248 for KrF, 0.193 for ArF. Not nanometres."),
    Field("na", "opticalsystem NA", "float", section=S_SYS, page=424, required=True,
          usage="opticalsystem lambda NA sigma [ sigma_in ]",
          help="Numerical aperture of the projection lens (required). NA cannot exceed the refractive index "
               "of the image-side medium: <= 1 in air; immersion (NA > 1) also needs `ambient`."),
    Field("magnification", "magnification", "float", section=S_SYS, page=421, required=_vector,
          usage="magnification mag|{mag_x mag_y}",
          help="Reduction ratio (mask / wafer). The vector thin-film model needs the real value (usually 4). "
               "Default 1.0 below version 9, 4.0 from version 9 on. Treated as required when "
               "vectormodelflag is 1."),
    Field("ambient", "ambient N", "float", section=S_SYS, page=374, required=_immersion,
          usage="ambient N",
          help="Real refractive index of the medium above the top film. Default 1 (vacuum). Required for "
               "immersion: ultrapure water at 193.39 nm and 21.5 C is 1.43664 +/- 0.00002. Empty = air."),
    Field("vectormodelflag", "vectormodelflag", "choice", section=S_SYS, page=450, required=True,
          usage="vectormodelflag { 0 | 1 }", choices=("1", "0"),
          help="1 = vector imaging model (needed at high NA, requires the real magnification, usually 4); "
               "0 = scalar model (simulator default)."),
    # --- source ---------------------------------------------------------
    Field("illumination.type", "illumtype", "choice", section=S_SRC, page=404, required=True,
          usage="illumtype { STANDARD | ANNULAR | QUAD | QUASAR | CROSS_QUAD | DIPOLE | OFFAXIS | "
                "ASML_DIPOLE | ASML_POLE | ASML_MIRRORED_POLE | COMPOSITE }",
          choices=ILLUM_TYPES,
          help="Source shape (required). COMPOSITE builds the source from the primitive lines below and "
               "ignores sigma / sigma_in. A non-COMPOSITE shape combined with a source polarization is "
               "written as a one-primitive COMPOSITE automatically."),
    Field("illumination.sigma", "opticalsystem sigma (outer)", "float", section=S_SRC, page=424,
          required=_not_composite, usage="opticalsystem lambda NA sigma [ sigma_in ]",
          help="Partial coherence factor (outer sigma), 0 < sigma <= 1. Required for every non-COMPOSITE "
               "source; not written for COMPOSITE."),
    Field("illumination.sigma_in", "opticalsystem sigma_in (inner)", "float", section=S_SRC, page=424,
          required=_needs_sigma_in, usage="opticalsystem lambda NA sigma [ sigma_in ]",
          help="Inner sigma, used by ANNULAR / QUASAR / QUAD / CROSS_QUAD / DIPOLE / ASML_* sources; "
               "0 <= sigma_in < sigma."),
    Field("illumination.illumangle", "illumangle [deg]", "float", section=S_SRC, page=402,
          required=_needs_illumangle, usage="illumangle angle",
          help="Pole opening angle in degrees for QUASAR / ASML_POLE / ASML_DIPOLE / ASML_MIRRORED_POLE. "
               "No default -- required for those shapes."),
    Field("illumination.rotangle", "rotangle [deg]", "float", section=S_SRC, page=436,
          usage="rotangle rot",
          help="Rotation of the source about the x axis (degrees) for ASML_POLE / ASML_MIRRORED_POLE / "
               "QUAD / DIPOLE / OFFAXIS / ASML_DIPOLE. Default 0."),
    Field("illumination.illumspot", "illumspot r1 r2", "floats", section=S_SRC, page=403, required=_is_offaxis,
          usage="illumspot r1 r2", placeholder="center radius", parse=parse_floats, fmt=fmt_list,
          help="OFFAXIS spot: r1 = spot centre (sigma coordinates), r2 = radius. Default: no spot."),
    # --- GUI "Add Source Element": profile (A), smoothing deltas (C), polarization (D) ---
    Field("illumination.profile", "Profile", "choice", section=S_SRC, page=464, required=_not_composite,
          usage="PRIMITIVE profile WEIGHT w <shape keys> ... ; profile = {SHARP | ERF | MAP}",
          choices=("ERF", "SHARP", "MAP"),
          help="How the source intensity changes from bright to dark (GUI 'Add Source Element', suggested "
               "value ERF). SHARP = step function; ERF = error-function edge rising from 0.5 % to 99.5 % "
               "inside the delta range given by dsigma / dsigma_in / dillumangle; MAP = intensity taken from a "
               "source map file. Only COMPOSITE primitives carry a profile, so ERF / MAP (or any polarization) "
               "make the simple illumtype be written as a one-primitive COMPOSITE line; SHARP without "
               "polarization keeps the plain `illumtype` + `opticalsystem sigma` form."),
    Field("illumination.dsigma", "ERF dsigma (outer edge)", "float", section=S_SRC, page=465,
          required=_erf_simple, usage="... SIGMA sigma {DSIGMA dsigma} ... (ERF profile only)",
          help="ERF smoothing width of the outer edge in sigma units (transition 0.5 % -> 99.5 %). Typical "
               "scanner pupil blur 0.02-0.1; the manual example uses 0.1. Required for ERF (except "
               "CROSS_QUAD, which has no delta); ignored for SHARP / MAP."),
    Field("illumination.dsigma_in", "ERF dsigma_in (inner edge)", "float", section=S_SRC, page=465,
          required=_erf_needs_dsigma_in, usage="... SIGMA_IN sigma_in {DSIGMA dsigma DSIGMA_IN dsigma_in} ...",
          help="ERF smoothing width of the inner edge (sigma units) for shapes with sigma_in: ANNULAR, "
               "QUASAR, ASML_DIPOLE / ASML_POLE / ASML_MIRRORED_POLE. Required for ERF on those shapes."),
    Field("illumination.dillumangle", "ERF dillumangle [deg]", "float", section=S_SRC, page=465,
          required=_erf_needs_dillumangle, usage="... ILLUMANGLE angle {... DILLUMANGLE dangle} ...",
          help="ERF smoothing of the pole opening angle in degrees for QUASAR / ASML_DIPOLE / ASML_POLE / "
               "ASML_MIRRORED_POLE. Required for ERF on those shapes."),
    Field("illumination.map_file", "MAP source map file", "str", section=S_SRC, page=464, required=_map_simple,
          usage="... {FILE map_file} (MAP profile)", placeholder="path/to/source_map.txt",
          help="Source map file (manual 'Source Map File Format') used with the MAP profile; searched in the "
               "invocation directory, relative to the Optical file, or as an absolute path. Required for MAP."),
    Field("illumination.polarization", "Source polarization", "polarization", section=S_SRC, page=468,
          usage="<COMPOSITE source element> [ UNPOLARIZED w | TE w | TM w | LINEARX w | LINEARY w | "
                "LINEAR w direction | ASML_QUADRANT w | SPLIT_XY w ] (up to three terms)",
          parse=parse_polarization, fmt=fmt_polarization,
          placeholder="SPLIT_XY 1  |  UNPOLARIZED 0.9 TE 0.1  |  LINEAR 0.5 45 LINEAR 0.5 135",
          help="Polarization of the illumination (vector model), chosen like the GUI 'Add Source Element' "
               "dialog: tick up to three types and give each a weight (0-1, weights normally sum to 1); "
               "LINEAR also takes a direction in degrees. The manual only allows polarization on COMPOSITE "
               "source elements, so a simple illumtype is converted into a one-primitive COMPOSITE and the "
               "terms are appended to that line; for a COMPOSITE source they are appended to every "
               "primitive that has no polarization of its own. Default of the vector model is UNPOLARIZED. "
               "SPLIT_XY (formerly ASML_QUADRANT) = XY polarization (LINEARY in the east/west quadrants, "
               "LINEARX in north/south), TE = S, TM = P. HHA/DDM accepts UNPOLARIZED, TE, TM, LINEARX, "
               "LINEARY and SPLIT_XY. Nothing ticked = unpolarized (no conversion)."),
    Field("illumination.composite", "COMPOSITE primitives (one per line)", "lines", section=S_SRC, page=464,
          required=_is_composite, parse=parse_composite_lines, fmt=fmt_composite,
          usage="PRIMITIVE profile WEIGHT w <shape keys> {FILE map_file}|{INLINE id} {X_LOCATION none|loc} [pol w]... ; "
                "profile = {SHARP | ERF | MAP}",
          placeholder="ANNULAR SHARP weight 1 sigma 0.9 sigma_in 0.7 SPLIT_XY 1\n"
                      "ASML_DIPOLE SHARP weight 1 sigma 1 sigma_in 0.4 illumangle 40 rotangle 0 TE 1",
          help="Primitive lines of a COMPOSITE source. Shape keys per primitive: STANDARD sigma; "
               "ANNULAR / CROSS_QUAD sigma sigma_in; QUASAR sigma sigma_in illumangle; "
               "QUAD / DIPOLE / OFFAXIS sigma_cntr rotangle radius; ASML_DIPOLE / ASML_POLE / "
               "ASML_MIRRORED_POLE sigma sigma_in illumangle rotangle; SQUARE center_x center_y size "
               "gauss_sigma (no profile); AUTOMAP file|inline [limit slength swidth] (no profile); "
               "COHERENT coherent_x coherent_y (no profile). ERF profile adds dsigma / dsigma_in / "
               "dillumangle / dradius; MAP needs FILE or INLINE. Weights may be negative. "
               "`hha_sectorization composite` only accepts ASML_DIPOLE / ASML_POLE / STANDARD."),
    Field("illumination.apply_source_symmetry.mode", "applySourceSymmetry", "choice", section=S_SRC, page=375,
          usage="applySourceSymmetry { none | xydiag | xy | x | y } [ avg | max | min ]",
          choices=("", "none", "xydiag", "xy", "x", "y"),
          help="Symmetrise the source map: x / y fold about one axis (2 points), xy about both (4 points), "
               "xydiag adds the diagonals (8 points). Default none."),
    Field("illumination.apply_source_symmetry.method", "applySourceSymmetry method", "choice", section=S_SRC, page=375,
          usage="applySourceSymmetry { none | xydiag | xy | x | y } [ avg | max | min ]",
          choices=("", "avg", "max", "min"),
          help="How symmetric points are merged: avg (default) / max / min."),
    Field("illumination.remove_source_apodization", "remove_source_apodization", "choice", section=S_SRC, page=435,
          usage="remove_source_apodization { 0 | 1 }", choices=("", "0", "1"),
          help="1 = remove the pupil apodization from the source map before modelling (equivalent to "
               "remsap), for source maps measured at the exit pupil when the Jones pupil already contains "
               "the apodization. COMPOSITE source maps only. Default 0."),
    # --- pupil ----------------------------------------------------------
    Field("pupil.zernike", "zernike c1 c2 ...", "floats", section=S_PUP, page=459, parse=parse_floats, fmt=fmt_list,
          usage="zernike vals | {{file filename | inline inline_id} x_location loc}",
          placeholder="0 0 0 0.01 -0.005",
          help="Zernike aberration coefficients (Fringe order c1..cn). Units follow zernike_multiplier_flag: "
               "0 = fractions of a wavelength (default), 1 = micrometres. Empty = no aberration. "
               "The file / inline form (with the mandatory x_location) is available through the YAML config."),
    Field("pupil.zernike_multiplier_flag", "zernike_multiplier_flag", "choice", section=S_PUP, page=462,
          usage="zernike_multiplier_flag { 0 | 1 }", choices=("", "0", "1"),
          help="Unit of the Zernike coefficients: 0 = fraction of the wavelength (default); 1 = micrometres."),
    Field("pupil.apodization.edge_transmission", "pupilApodization edge_transmission", "float", section=S_PUP, page=426,
          usage="pupilApodization {edge_transmission et_val lossless_pt lp_val} | {file filename}",
          help="Transmission at the pupil edge (maximum NA), 0.5 .. 1.0; the pupil rolls off quadratically "
               "from the lossless_pt radius to this value. Give together with lossless_pt."),
    Field("pupil.apodization.lossless_pt", "pupilApodization lossless_pt", "float", section=S_PUP, page=426,
          usage="pupilApodization {edge_transmission et_val lossless_pt lp_val} | {file filename}",
          help="Normalised pupil radius (1.0 = maximum NA) inside which there is no attenuation, 0 .. 1."),
    Field("pupil.polarization", "pupilPolarization", "choice", section=S_PUP, page=431,
          usage="pupilPolarization { (none) | S | P | FILE path/filename.jpf | INLINE access_id }",
          choices=("", "S", "P"),
          help="Polarizing pupil: empty = unit Jones matrix (default, the lens does not change polarization); "
               "S = transmits s-polarization only; P = p-polarization only. Jones pupil files (.jpf) / inline "
               "blocks are available through the YAML config."),
    Field("pupil.pellicle.thickness", "pellicle thickness [um]", "float", section=S_PUP, page=425,
          usage="pellicle thickness re_ref_index [ im_ref_index ]",
          help="Mask pellicle thickness (um). The pellicle adds an analytically modelled apodization to the "
               "pupil. Empty = no pellicle."),
    Field("pupil.pellicle.n", "pellicle n", "float", section=S_PUP, page=425,
          usage="pellicle thickness re_ref_index [ im_ref_index ]", help="Real refractive index of the pellicle."),
    Field("pupil.pellicle.k", "pellicle k", "float", section=S_PUP, page=425,
          usage="pellicle thickness re_ref_index [ im_ref_index ]",
          help="Imaginary refractive index of the pellicle, default 0."),
    Field("pupil.lookup", "pupilLookup", "int", section=S_PUP, page=429, usage="pupilLookup num",
          help="Internal pupil grid num x num, must be odd, 201 recommended. Speeds up TCC generation "
               "considerably for multilayer vector models. No default (exact point-wise evaluation)."),
    # --- focus ----------------------------------------------------------
    Field("beamfocus", "beamfocus [um]", "float", section=S_FOC, page=380, required=True, usage="beamfocus zval",
          help="Best-focus position in the ambient medium relative to the ambient / first-film interface (um); "
               "positive into the film stack, negative outside. Required for thin-film models. It is not the "
               "best focus inside the resist (which sits near n_amb/n_resist * d)."),
    Field("defocuslevels.num", "defocuslevels num", "int", section=S_FOC, page=383, required=True,
          usage="defocuslevels {num start step} | {planes d1 d2 ... dn [weights w1 w2 ... wn]}",
          help="Number of defocus planes (required). Written as `defocuslevels num start step`; the planes are "
               "averaged with equal weight."),
    Field("defocuslevels.start", "defocuslevels start [um]", "float", section=S_FOC, page=383, required=True,
          usage="defocuslevels {num start step} | {planes d1 d2 ... dn [weights w1 w2 ... wn]}",
          help="Position of the first optical plane (um)."),
    Field("defocuslevels.step", "defocuslevels step [um]", "float", section=S_FOC, page=383, required=True,
          usage="defocuslevels {num start step} | {planes d1 d2 ... dn [weights w1 w2 ... wn]}",
          help="Spacing between planes (um), 0.002 .. 0.5."),
    Field("defocuslevels.planes", "defocuslevels planes d1 d2 ...", "floats", section=S_FOC, page=383,
          usage="defocuslevels planes d1 d2 ... dn [weights w1 w2 ... wn]", parse=parse_floats, fmt=fmt_list,
          help="Explicit list of defocus planes (um); replaces num / start / step when given."),
    Field("defocuslevels.weights", "defocuslevels weights w1 w2 ...", "floats", section=S_FOC, page=383,
          usage="defocuslevels planes d1 d2 ... dn [weights w1 w2 ... wn]", parse=parse_floats, fmt=fmt_list,
          help="Averaging weights, one per plane; equal weights when omitted."),
    Field("imageplanes.nominal", "imageplanes nominal d0 [um]", "float", section=S_FOC, page=408,
          usage="imageplanes nominal d0 [only | fixed | auto] {[num start step] | [planes d1 d2 ... dn]}",
          help="Nominal image plane d0 (um) of a 3D resist model. Filling it enables imageplanes interpolation."),
    Field("imageplanes.mode", "imageplanes mode", "choice", section=S_FOC, page=408,
          usage="imageplanes nominal d0 [only | fixed | auto] ...", choices=("", "auto", "fixed", "only"),
          help="auto = simulator picks the image planes (default); fixed = use the planes given below; "
               "only = no interpolation."),
    Field("imageplanes.planes", "imageplanes planes d1 d2 ...", "floats", section=S_FOC, page=408,
          usage="imageplanes nominal d0 ... [planes d1 d2 ... dn]", parse=parse_floats, fmt=fmt_list,
          help="Additional image planes stored with the model (um)."),
    Field("focusblur.lorentz", "focusblur lorentz gamma n", "floats", section=S_FOC, page=387,
          usage="focusblur [lorentz gamma n] [gauss sigma] [rectangle width] | [ssfile f | ssinline id zrange lo hi] | "
                "[lsfile f | lsinline id lca lca_per_pm] [integorder num] [filterval fval]",
          parse=parse_floats, fmt=fmt_list, placeholder="0.02 2.8",
          help="Chromatic focus blur from the laser bandwidth, modified Lorentzian: 0 <= gamma <= 0.5 um, "
               "2.0 <= n <= 4.0 (n defaults to 2.8)."),
    Field("focusblur.gauss", "focusblur gauss sigma [um]", "float", section=S_FOC, page=387,
          usage="focusblur [gauss sigma] ...", help="Stage-vibration focus error, Gaussian sigma, 0 .. 0.5 um."),
    Field("focusblur.rectangle", "focusblur rectangle width [um]", "float", section=S_FOC, page=387,
          usage="focusblur [rectangle width] ...",
          help="Stage tilt during scanning: total focus range seen by each image point."),
    Field("focusblur.integorder", "focusblur integorder", "int", section=S_FOC, page=387,
          usage="focusblur ... [integorder num]", help="Number of integration points of the focus-blur distribution."),
    Field("focusblur.filterval", "focusblur filterval", "float", section=S_FOC, page=387,
          usage="focusblur ... [filterval fval]", help="Cut-off threshold of the focus-blur distribution."),
    # --- film stack -----------------------------------------------------
    Field("film_stack", "film (top to bottom, one per line)", "lines", section=S_FILM, page=386,
          usage='film thickness N K "comment"', parse=parse_film_lines, fmt=fmt_films,
          placeholder='0.100 1.71 0.04 "ArF resist"\n0.035 1.82 0.34 "BARC"',
          help="Wafer films, one per line: thickness[um] N K \"comment\". Order follows the light (top film "
               "first); the ambient medium sits above the first film. The sign of K is irrelevant. Empty = "
               "aerial image in the ambient medium. 22 nm reference: 100 nm resist 1.71/0.04 over 35 nm "
               "BARC 1.82/0.34."),
    Field("substrate.n", "substrate N", "float", section=S_FILM, page=443, usage="substrate N K",
          help="Real refractive index of the substrate (optional Z-axis keyword; the manual only needs it for "
               "vector or thin-film scalar models). Si at 193 nm: 0.883. `substrate` takes exactly two numbers "
               "-- no comment string. Leave both N and K empty to omit the keyword."),
    Field("substrate.k", "substrate K", "float", section=S_FILM, page=443, usage="substrate N K",
          help="Imaginary refractive index of the substrate (optional, set together with N); the simulator uses "
               "-|K|. Si at 193 nm: 2.778."),
    Field("film2", "film2 (second stack, one per line)", "lines", section=S_FILM, page=386,
          usage='film2 thickness N K "comment"', parse=parse_film_lines, fmt=fmt_films,
          help="Second film stack for topography modelling, same format as film. Requires stack_weight."),
    Field("stack_weight", "stack_weight u", "float", section=S_FILM, page=442, usage="stack_weight u | stack2_weight v",
          help="Pupil-function weight u of the main stack: P = u*P1 + (1-u)*P2. Default 1 for a single stack."),
    Field("vertical_diffusion.length", "vertical_diffusion length s [um]", "float", section=S_FILM, page=454,
          usage="vertical_diffusion length s film num",
          help="Vertical diffusion length s (um) inside the resist; the image becomes the solution of the "
               "diffusion equation. Filling it enables vertical_diffusion."),
    Field("vertical_diffusion.film", "vertical_diffusion film num", "int", section=S_FILM, page=454,
          usage="vertical_diffusion length s film num",
          help="Index (1-based, in film order) of the resist film the diffusion is applied to."),
    Field("vertical_diffusion.boundary", "vertical_diffusion_boundary top", "str", section=S_FILM, page=455,
          usage="vertical_diffusion_boundary [top { isolation | {sink | adiabatic ctop} } ]",
          placeholder="isolation | sink | adiabatic 0.3",
          help="Boundary condition at the resist top: isolation (default) / sink (constant ctop) / adiabatic "
               "ctop with 0 .. 1 (0 = isolation, 1 = sink; 0 for negative resists, the clear-field intensity "
               "for positive resists)."),
    # --- SOCS kernels ---------------------------------------------------
    Field("kernels.approxorder", "approxorder", "int", section=S_KER, page=379, required=True,
          usage="approxorder numkern",
          help="Number of SOCS kernels (required). 0 for Hopkins batch models. In HHA models it is multiplied "
               "by the number of sectors / hha_approxorder scale."),
    Field("kernels.hoodpix", "hoodpix [um]", "float", section=S_KER, page=401, required=True, usage="hoodpix diam",
          help="Optical diameter (required): spatial range of influence of the optical system (um). Rounded up "
               "to a multiple of kerngrid (an even multiple from version 9). Rule of thumb >= 3 lambda/NA."),
    Field("kernels.kerngrid", "kerngrid [um]", "float", section=S_KER, page=420, required=True,
          usage="kerngrid units",
          help="Kernel (optical) grid size (um); sampling of the sparse-model LUTs. Smaller is more accurate "
               "but slower. hoodpix / kerngrid must be an even integer."),
    Field("kernels.force_kernel_symmetry", "forceKernelSymmetry", "choice", section=S_KER, page=394,
          usage="forceKernelSymmetry { 0 | -1 | 1 }", choices=("", "1", "0", "-1"),
          help="Adjust the kernel count to preserve TCC symmetry: 0 keep (default < v9); 1 search upwards "
               "(max +10, default >= v9); -1 search downwards."),
    Field("kernels.select_kernels", "selectKernels list", "ints", section=S_KER, page=437,
          usage="selectKernels list", parse=parse_ints, fmt=fmt_list,
          help="Indices of the SOCS kernels kept in the model. Non-HHA: count must equal approxorder. HHA: "
               "global linear numbering across sectors, at least one per sector."),
    Field("kernels.kernel", "kernel N [TYPE ...] (one per line)", "lines", section=S_KER, page=417,
          usage="kernel N [ TYPE type] [ SCALE scale] [ SQUARE yes | no ] [ USESOCS yes | no ]",
          parse=parse_kernel_lines, fmt=fmt_kernels, placeholder="0 TYPE gauss 0.02 SCALE 1 SQUARE no USESOCS yes",
          help="Replace or convolve one SOCS kernel: kernel N [TYPE tophat r_out r_in | gauss sigma] [SCALE s] "
               "[SQUARE yes|no] [USESOCS yes|no]; N = 0 .. M-1."),
    Field("kernels.kerneldiffusion", "kerneldiffusion sigma [um]", "float", section=S_KER, page=419,
          usage="kerneldiffusion sigma",
          help="Convolve every kernel with a Gaussian (standard deviation sigma, not a diffusion length); "
               "equivalent to pre-blurring the mask while keeping the kernel energy. 0 = none."),
    # --- TCC engine -----------------------------------------------------
    Field("tcc.convergence_tolerance", "convergence_tolerance", "float", section=S_TCC, page=381,
          usage="convergence_tolerance val",
          help="rapidTCC convergence tolerance, 0.005 .. 0.02 recommended, < 0.001 impractical, default 0.008. "
               "When set the x/y upsampling factors are derived automatically. Ignored by TCCcalc."),
    Field("tcc.pupil_sampling", "pupilSampling", "float", section=S_TCC, page=433, usage="pupilSampling value",
          help="rapidTCC pupil sampling distance (unit-circle normalised; 0.02 ~ 100 x 100 grid). > 0.02 is "
               "inaccurate, < 0.005 very slow, default 0.01."),
    Field("tcc.rapidtcc_uf", "rapidTCC_uf", "int", section=S_TCC, page=434, usage="rapidTCC_uf int",
          help="TCC matrix upsampling factor during rapidTCC modelling, small integer 1 .. 4, default 1. Does "
               "not affect simulation run time."),
    Field("tcc.tcccalc_integorder", "TCCcalc_integorder", "int", section=S_TCC, page=448,
          usage="TCCcalc_integorder num",
          help="TCCcalc integration points per unit maximum sigma, 8 .. 64, default 16. Use > 16 for high-order "
               "aberrations or rapidly varying source maps."),
    Field("tcc.apply_tcc_symmetry", "applyTCCsymmetry", "choice", section=S_TCC, page=377,
          usage="applyTCCsymmetry { xy | xydiag | none }", choices=("", "none", "xy", "xydiag"),
          help="Symmetry-average the TCC: xy = X/Y mirror (dipole-type sources); xydiag adds 4-fold rotation "
               "(circular / annular / QUASAR / 0 or 45 deg QUAD). Default none. Ignored when hha 1."),
    Field("tcc.force_power2_lut", "forcePower2LUT", "choice", section=S_TCC, page=395,
          usage="forcePower2LUT { 1 | 0 }", choices=("", "0", "1"),
          help="1 = optical diameter forced to a power-of-two multiple of kerngrid (default < v9); 0 = any "
               "integer multiple. Fixed to 0 from version 9; HHA requires 0."),
    # --- post-processing ------------------------------------------------
    Field("imagediffusion", "imagediffusion sigma [um]", "float", section=S_POST, page=405,
          usage="imagediffusion { 0 | sigma | weight1 w1 sigma1 s1 weight2 w2 sigma2 s2 }",
          help="Convolve the image with a single Gaussian (sigma, um); sigma < 0.2 um and <= 0.25 hoodpix. "
               "0 / empty = none. The double-Gaussian form is available through the YAML config."),
    Field("imagediffusion3d", "imagediffusion3d", "choice", section=S_POST, page=407,
          usage="imagediffusion3d { 0 | 1 | 2 }", choices=("", "0", "1", "2"),
          help="Dimensionality of the image diffusion: 0 none (default), 1 = 3D, 2 = 2D. Used with imagediffusion."),
    Field("image_normalization", "image_normalization", "choice", section=S_POST, page=409,
          usage="image_normalization { source_area | integ_source_area | TCC0000 | first_interface | ambient_level | "
                "{z_position z_in_um} | {clearfield value} }",
          choices=("", "source_area", "integ_source_area", "TCC0000", "first_interface", "ambient_level"),
          help="Image normalisation: source_area by the analytic source area (aerial image clear field = 1); "
               "integ_source_area by the numerically integrated source area; TCC0000; first_interface; "
               "ambient_level. z_position / clearfield forms via the YAML config."),
    Field("socs_normalization", "socs_normalization", "choice", section=S_POST, page=440,
          usage="socs_normalization none | tcc", choices=("", "none", "tcc"),
          help="SOCS kernel normalisation: none / tcc."),
    # --- misc -----------------------------------------------------------
    Field("skip_model_header", "skipModelHeader", "choice", section=S_MISC, page=439,
          usage="skipModelHeader { 0 | 1 }", choices=("", "0", "1"),
          help="1 = do not write Optical / illummap.smf into the model directory and omit the text header of the "
               "binaries, hiding the optical parameters when a model is shipped. Default 0."),
    Field("model1d", "model1D", "choice", section=S_MISC, page=423, usage="model1D { 0 | 1 }", choices=("0", "1"),
          help="1 = build a one-dimensional model, only valid for strictly 1D patterns (iso line, line/space); "
               "not usable for OPC. Default 0."),
    Field("name", "Model name (comment)", "str", section=S_MISC,
          help="Name written into the header comment; not parsed by the simulator."),
    Field("comment", "Free comment", "str", section=S_MISC, help="Free text written into the header comment."),
)

# ----------------------------------------------------------------------
# M3D block (only for the HHA optical file)
# ----------------------------------------------------------------------
S_M3D = "M3D (HHA + DDM)"

M3D_FIELDS: tuple[Field, ...] = (
    Field("m3d.hha", "hha", "choice", section=S_M3D, page=396, required=True, usage="hha { 0 | 1 }", choices=("1",),
          help="1 = Hybrid Hopkins-Abbe: one TCC / kernel set per source sector, correcting the Hopkins "
               "approximation at large incidence angles. Required for M3D models; applyTCCsymmetry is ignored. "
               "The resulting model is dense-only (no .omf)."),
    Field("m3d.ddm_model", "ddm_model", "choice", section=S_M3D, page=382, required=True,
          usage="ddm_model approx | full", choices=("full",),
          help="DDM library type (required). full = one TCC per polarization (two), used with a full DDM "
               "library; approx is the single-TCC unpolarised / EUV form and is not offered here. masksim reads "
               "it to decide fullddm yes/no."),
    Field("m3d.hha_sectorization.mode", "hha_sectorization", "choice", section=S_M3D, page=399, required=True,
          usage="hha_sectorization {{energy [sector_thresh] [-tight {0|1}] [-strict_center {0|1}] "
                "[-max_sectors_per_pol max_sectors]} | composite | manual}",
          choices=("energy", "composite", "manual"),
          help="How the source is split into sectors (required). energy: automatic energy clusters "
               "(recommended for all DUV sources); composite: one sector per COMPOSITE primitive (illumtype "
               "COMPOSITE with ASML_DIPOLE / ASML_POLE / STANDARD only); manual: hha_sector lines below."),
    Field("m3d.hha_sectorization.sector_thresh", "hha_sectorization energy sector_thresh", "float", section=S_M3D, page=399,
          usage="hha_sectorization energy [sector_thresh] ...",
          help="Energy fraction threshold of a sector (default 0.05 = 5 %). Sectors below it are merged into "
               "neighbours; lower it for more sectors."),
    Field("m3d.hha_sectorization.tight", "-tight", "choice", section=S_M3D, page=399,
          usage="hha_sectorization energy ... [-tight {0 | 1}]", choices=("", "1", "0"),
          help="1 = tightest source-map bounding region per sector. Default 1 from version 12, 0 before."),
    Field("m3d.hha_sectorization.strict_center", "-strict_center", "choice", section=S_M3D, page=399,
          usage="hha_sectorization energy ... [-strict_center {0 | 1}]", choices=("", "1", "0"),
          help="1 = only create a centre sector when the radial intensity has a dip. Default 1 from version 12."),
    Field("m3d.hha_sectorization.max_sectors_per_pol", "-max_sectors_per_pol", "int", section=S_M3D, page=399,
          usage="hha_sectorization energy ... [-max_sectors_per_pol max_sectors]",
          help="Maximum sectors per polarization; unlimited by default. May produce an unexpected centre sector."),
    Field("m3d.hha_sectorization.sectors", "hha_sector (manual, one per line)", "lines", section=S_M3D, page=398,
          usage="hha_sector sigma sigma [sigma_in si illumangle ia rotangle r]",
          parse=parse_sector_lines, fmt=fmt_sectors, placeholder="sigma 0.95 sigma_in 0.75 illumangle 30 rotangle 45",
          required=lambda v: v.get("m3d.hha_sectorization.mode") == "manual",
          help="Sector definitions for manual mode. sigma alone = circle; with sigma_in / illumangle / rotangle = "
               "annular sector like an ASML_POLE. If any optional argument is given, all three are required."),
    Field("m3d.hha_approxorder", "hha_approxorder", "str", section=S_M3D, page=397,
          usage="hha_approxorder [ all | scale s ]", placeholder="all | scale 1.5",
          parse=parse_hha_approxorder, fmt=fmt_hha_approxorder,
          help="Kernel budget per sector: all = approxorder kernels in every sector (total x sectors, can be "
               "slow); scale s = round(s * approxorder * sector weight) + 1 (default scale 1.5)."),
)

# ----------------------------------------------------------------------
# DDM library input (masksim)
# ----------------------------------------------------------------------
S_DBASE, S_DMASK, S_DOUT, S_DXT, S_DCOR = ("DDM basics", "Mask stack (4X dimensions)", "Output libraries",
                                           "Cross-talk signals", "Corner signals")


def _corner_not_sharp(v: dict) -> bool:
    return bool(v.get("corner.model")) and v.get("corner.model") != "none" and (v.get("corner.type") or "sharp") != "sharp"


DDM_FIELDS: tuple[Field, ...] = (
    Field("wavelength", "wavelength [um]", "float", section=S_DBASE, page=1261, required=True,
          usage="wavelength val_in_um", help="Simulation wavelength in micrometres (required), e.g. 0.193."),
    Field("reduction_factor", "reduction_factor", "float", section=S_DBASE, page=1269, required=True,
          usage="reduction_factor val | val_x val_y",
          help="Reduction factor (required); a single value for DUV (4). Passed through to the edge library "
               "for DDM, and used by the gridsize check."),
    Field("gridsize", "gridsize [um] (1 or 3 values)", "floats", section=S_DBASE, page=1261, required=True,
          usage="gridsize val_in_um | {dx dy dz}", parse=parse_grid, fmt=fmt_list,
          placeholder="0.002   or   0.002 0.002 0.008",
          help="FDTD grid (required): one value = cubic grid; dx dy dz = non-cubic (dx must equal dy, dz/dx <= 8). "
               "Must be < lambda/15; 0.002 recommended for DUV, 0.001 .. 0.005 for best accuracy. Adjusted "
               "automatically when cells-per-wavelength lambda/(max_n * grid) < 18."),
    Field("edgelength", "edgelength [um]", "float", section=S_DBASE, page=1262, usage="edgelength val_in_um",
          help="Edge length stored in the library (mask dimensions), rounded to a multiple of 2 * gridsize. "
               "DUV default 8.0."),
    Field("cycles", "cycles", "int", section=S_DBASE, page=1262, usage="cycles int",
          help="Number of FDTD time cycles (sets mincycle = maxcycle). Default floor[edgelength / (2 lambda)]."),
    Field("mincycle", "mincycle", "int", section=S_DBASE, page=1262, usage="mincycle int",
          help="Minimum number of cycles, default floor[edgelength / (2 lambda)]."),
    Field("maxcycle", "maxcycle", "int", section=S_DBASE, page=1262, usage="maxcycle int",
          help="Maximum number of cycles, default floor[edgelength / (2 lambda)]."),
    Field("illumination", "illumination (HHA optical file)", "str", section=S_DBASE, page=1267, required=True,
          usage="illumination path_to_optical_file",
          help="Path of an optical file with hha 1 and hha_sectorization (required); the sector information is "
               "read from it and its ddm_model decides fullddm yes/no. On save it is pointed at the HHA optical "
               "file written next to this input."),
    Field("chief_ray.theta", "chief_ray theta [deg]", "float", section=S_DBASE, page=1269,
          usage="chief_ray theta theta_value phi phi_value",
          help="Default chief-ray off-axis angle (deg), 0 <= theta < 45. DUV default theta 0 phi 0 -- usually left empty."),
    Field("chief_ray.phi", "chief_ray phi [deg]", "float", section=S_DBASE, page=1269,
          usage="chief_ray theta theta_value phi phi_value",
          help="Chief-ray azimuth (deg). phi must be 0 when theta is 0."),
    Field("compute_diagonals", "compute_diagonals", "choice", section=S_DBASE, page=1268,
          usage="compute_diagonals {0 | 1}", choices=("", "1", "0"),
          help="0 = skip the 45-degree edge signals, roughly halving run time. Default 1."),
    Field("domain", "domain", "choice", section=S_DBASE, page=1268, usage="domain {spatial | fourier}",
          choices=("", "spatial"), help="Output field domain: spatial (default). fourier is not supported."),
    Field("verbosity_snapping", "ddm_verbosity snapping", "bool", section=S_DBASE, page=1270,
          usage="ddm_verbosity snapping",
          help="Adds 'verbosity snapping' to the .ddm so that HHA simulations report (INFO) when a DDM signal of a "
               "different angle / polarization is snapped to."),
    # --- mask stack -----------------------------------------------------
    Field("substrate.n", "substrate n", "float", section=S_DMASK, page=1263, required=True,
          usage="substrate n [phasedepth phase_in_deg] [underetch val_in_um] [slope val_in_deg] [rounding radius_in_um]",
          help="Real refractive index of the mask blank (required); fused silica at 193 nm = 1.5607 "
               "(the manual example uses 1.563)."),
    Field("substrate.phasedepth", "substrate phasedepth [deg]", "float", section=S_DMASK, page=1263,
          usage="substrate n [phasedepth phase_in_deg] ...",
          help="Phase (deg) of the etch into the quartz below the film edge; masksim converts it to a depth "
               "with lambda and substrate n (193 nm quartz: ~1.05 deg per nm, 180 deg = ~172 nm). Use 180 "
               "only for masks whose shifter IS the quartz well: alternating PSM, chromeless / phase-edge. "
               "For an attenuated PSM (MoSi 6 %) the 180 deg comes from the absorber film itself -- leave "
               "this empty, or enter just the measured quartz over-etch compensation (a few degrees), never "
               "180, otherwise the phase is counted twice. Binary masks: empty. Default 0."),
    Field("substrate.underetch", "substrate underetch [um]", "float", section=S_DMASK, page=1263,
          usage="substrate n ... [underetch val_in_um] ...",
          help="Lateral under-etch of the substrate relative to the film edge (um). Default 0."),
    Field("substrate.slope", "substrate slope [deg]", "float", section=S_DMASK, page=1263,
          usage="substrate n ... [slope val_in_deg] ...",
          help="Sidewall angle of the substrate etch (deg), 90 = vertical. Default 90."),
    Field("substrate.rounding", "substrate rounding [um]", "float", section=S_DMASK, page=1263,
          usage="substrate n ... [rounding radius_in_um]",
          help="Radius of the inscribed circle rounding the substrate-etch corner (um). Default 0."),
    Field("substrate_capping_layers", "substrate_capping_layer (t n k per line)", "lines", section=S_DMASK, page=1267,
          usage="substrate_capping_layer thickness n k", parse=parse_capping_lines, fmt=fmt_films,
          help="Layers between substrate and absorber, one per line: thickness n k; the first line touches the substrate."),
    Field("films", "film (substrate upwards, one per line)", "lines", section=S_DMASK, page=1263, required=True,
          usage='film t n k ["comments"] [local_slope_in_degrees] [sidewall sw_w sw_n sw_k]',
          parse=parse_ddm_film_lines, fmt=fmt_films,
          placeholder='0.068 2.422 0.586 "MoSi 6%"\n0.055 1.477 1.762 "Cr" 85 sidewall 0.003 1.5 0.2',
          help="Absorber films (required, at least one), one per line: t n k \"comment\" [local slope] "
               "[sidewall width n k]. The first line is closest to the substrate; thicknesses are mask (4X) um; "
               "the sign of k is irrelevant. A local slope overrides stackslope for that film. Presets: 6 % "
               "att-PSM = 68 nm MoSi 2.422/0.586; binary = 55 nm Cr 1.477/1.762 + 18 nm CrO 1.965/1.201."),
    Field("stackslope", "stackslope [deg]", "float", section=S_DMASK, page=1264, usage="stackslope val_in_deg",
          help="Sidewall angle of the whole film stack, 90 = vertical. Default 90; the manual's best practice is 86."),
    Field("stackrounding", "stackrounding [um]", "float", section=S_DMASK, page=1264, usage="stackrounding val_in_um",
          help="Corner rounding radius at the top of the film stack (um). Default 0."),
    Field("objectplane", "objectplane [um]", "float", section=S_DMASK, page=1264, usage="objectplane val_in_um",
          help="Plane the scattered field is propagated to, relative to the top of the last film, positive towards "
               "the wafer. Use the default 0 for DUV."),
    # --- output ---------------------------------------------------------
    Field("bright_outputfile", "bright_outputfile", "str", section=S_DOUT, page=1269,
          usage="{bright_outputfile filename | dark_outputfile filename | both}",
          required=lambda v: not v.get("dark_outputfile"),
          help="Output DDM library for bright-field masks. At least one of bright / dark is required."),
    Field("dark_outputfile", "dark_outputfile", "str", section=S_DOUT, page=1269,
          usage="{bright_outputfile filename | dark_outputfile filename | both}",
          required=lambda v: not v.get("bright_outputfile"),
          help="Output DDM library for dark-field masks. At least one of bright / dark is required."),
    # --- crosstalk ------------------------------------------------------
    Field("crosstalk.model", "crosstalk_model", "choice", section=S_DXT, page=1270,
          usage="crosstalk_model {none | bright_gap | dark_gap | all}",
          choices=("", "all", "bright_gap", "dark_gap", "none"),
          help="Opposing-edge cross-talk signals: none; bright_gap (high-transmission gaps only); dark_gap; all "
               "(DUV default). Empty = masksim default. Cross-talk libraries are generated by default since "
               "2014.1; >= 32 MTflex cores are recommended."),
    Field("crosstalk.orientation", "crosstalk_orientation", "choice", section=S_DXT, page=1271,
          usage="crosstalk_orientation {all | horiz | vert | horizontal | vertical}",
          choices=("", "all", "horizontal", "vertical"),
          help="Compute cross-talk for horizontal / vertical / all gaps. Default all."),
    Field("crosstalk.range", "crosstalk_range", "str", section=S_DXT, page=1271,
          usage="crosstalk_range [bright_gap '[' r1low[:r1step:r1high] ... ']'] [dark_gap '[' t1low[:t1step:t1high] ... ']'] | auto",
          parse=parse_range, fmt=fmt_range,
          placeholder="auto   or   bright_gap [0.04:0.01:0.4 0.45:0.05:0.5] dark_gap [0.07 0.09 0.1:0.1:0.3]",
          help="Opposing-edge distances (mask um): auto = 60 logarithmically spaced distances from 20 nm to 40 % "
               "of the domain (crosstalk_stepsize not allowed); or explicit bright_gap / dark_gap lists."),
    Field("crosstalk.type", "crosstalk_type", "choice", section=S_DXT, page=1271,
          usage="crosstalk_type rect | signal | xtalkv3", choices=("", "rect", "xtalkv3"),
          help="rect = standard DUV cross-talk (default); xtalkv3 = version 3, needed for SRAF correction. "
               "signal is the EUV form."),
    Field("crosstalk.sraf_correction", "crosstalk_sraf_correction size [um]", "float", section=S_DXT, page=1271,
          usage="crosstalk_sraf_correction off | {on size sraf_width}",
          help="SRAF width (um) enables 'on size w': correction signals for the joint effect of SRAF and gap; "
               "requires crosstalk_type xtalkv3. Empty = off."),
    Field("crosstalk.stepsize", "crosstalk_stepsize [um]", "float", section=S_DXT, page=1272,
          usage="crosstalk_stepsize val",
          help="Pixel of the cross-talk signal (mask dimensions), 5 .. 10 nm recommended at 193 nm. Only used "
               "with the old 'start end' range format; not allowed with auto."),
    Field("crosstalk.domainsize", "crosstalk_domainsize [um]", "float", section=S_DXT, page=1273,
          usage="crosstalk_domainsize val", help="FDTD domain of the cross-talk simulation (mask um), default 2."),
    Field("crosstalk.shortcut_file", "crosstalk_ddm_shortcut_file", "str", section=S_DXT, page=1273,
          usage="crosstalk_ddm_shortcut_file existing_ddmfile",
          help="Import the DDM signals from an existing bright-field .ddm and only compute cross-talk. Few checks -- use with care."),
    # --- corners --------------------------------------------------------
    Field("corner.model", "corner_model", "choice", section=S_DCOR, page=1273,
          usage="corner_model {none | bright_corner | dark_corner | all}",
          choices=("", "none", "bright_corner", "dark_corner", "all"),
          help="Corner signals: none (default) / bright_corner / dark_corner / all. The tone refers to the region "
               "between the two edges."),
    Field("corner.type", "corner_type", "choice", section=S_DCOR, page=1274,
          usage="corner_type {sharp | chopped | rounded}", choices=("", "sharp", "chopped", "rounded"),
          help="sharp = 90-degree corners only (default); chopped / rounded need corner_range for the chop / rounding size."),
    Field("corner.range", "corner_range", "str", section=S_DCOR, page=1274, required=_corner_not_sharp,
          usage="corner_range {[bright_corner '[' r1low[:r1step:r1high] ... ']'] [dark_corner '[' ... ']']} | auto",
          parse=parse_range, fmt=fmt_range,
          placeholder="auto   or   bright_corner [0.04:0.01:0.4] dark_corner [0.07 0.09]",
          help="Chop / rounding sizes (mask um): auto ~ 0:gridsize:0.08, or explicit bright_corner / dark_corner "
               "lists. Required for chopped / rounded, not allowed with sharp."),
    Field("corner.domainsize", "corner_domainsize [um]", "float", section=S_DCOR, page=1275,
          usage="corner_domainsize val", help="Side of the square domain of the rigorous corner simulation, DUV default 2.0."),
    Field("corner.gridsize", "corner_gridsize", "str", section=S_DCOR, page=1275, placeholder="auto | disable | 0.005",
          usage="corner_gridsize auto | disable | val",
          help="FDTD grid of the corner simulation: auto (5 nm for DUV), disable (same as gridsize) or an explicit value (>= gridsize)."),
    Field("corner.shortcut_file", "corner_ddm_shortcut_file", "str", section=S_DCOR, page=1274,
          usage="corner_ddm_shortcut_file existing_ddmfile",
          help="Import the DDM signals from an existing bright-field .ddm and only compute corner signals. Use with care."),
)


def sections(fields: tuple[Field, ...]) -> list[str]:
    seen: list[str] = []
    for f in fields:
        if f.section not in seen:
            seen.append(f.section)
    return seen


# ----------------------------------------------------------------------
# flat <-> nested helpers
# ----------------------------------------------------------------------
def get_path(tree: dict, path: str, default=None):
    cur: Any = tree
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_path(tree: dict, path: str, value) -> None:
    parts = path.split(".")
    cur = tree
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def coerce(f: Field, text: str):
    """Parse the text of a widget for *f*; '' -> None (keep the default)."""
    text = (text or "").strip()
    if f.kind == "bool":
        return bool(text) and text.lower() in ("1", "true", "yes", "on")
    if not text:
        return None
    if f.parse:
        return f.parse(text)
    if f.kind == "float":
        return _num(text)
    if f.kind == "int":
        return int(float(text))
    if f.kind == "choice":
        return _num(text) if re.fullmatch(r"-?\d+", text) else text
    return text


def to_text(f: Field, value) -> str:
    if value is None:
        return ""
    if f.fmt:
        return f.fmt(value)
    if f.kind == "bool":
        return "1" if value else ""
    if isinstance(value, (list, tuple)):
        return " ".join(str(x) for x in value)
    return str(value)
