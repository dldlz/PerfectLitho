"""Optical-model / DDM-library file generation (Jinja2) for a DUV OPC flow.

Three templates live in ``optflowapp/templates``:

``optical_duv.opt.j2``
    DUV optical-parameters file, thin mask (Hopkins / SOCS, *no* M3D).
``optical_duv_m3d.opt.j2``
    Same file with the Hybrid-Hopkins-Abbe + DDM block appended
    (``hha 1``, ``ddm_model full``, ``hha_sectorization`` ...).
``ddm_library.in.j2``
    ``masksim`` input (``make_ddm_edge_library``) that builds the DDM edge
    library -- the actual "M3D file" -- from a mask stack + the HHA optical
    file above.

Keyword names, argument order and units follow the *Optical File
Parameters* reference and the *3D Mask Modeling With DDM and HHA* appendix
of the WORKbench manual; the exact ``Usage`` line of every keyword is
quoted next to its :class:`~optflowapp.schema.Field`.  EUV-only keywords
are not exposed.

Defaults describe a 22 nm planar-node, 193 nm immersion process (see
:func:`optical_defaults` / :func:`ddm_defaults` and :data:`MASK_PRESETS`
for the literature sources).

Typical use::

    from optflowapp import model

    opt = model.render_optical({"na": 1.2, "illumination": {"sigma": 0.85}})
    m3d = model.render_optical({...}, m3d=True)
    ddm = model.render_ddm({"illumination": "Optical_m3d"})

    model.write_m3d_set("optflowapp_out/", {...})   # .opt + ddm .in side by side

Command line: ``python -m optflowapp --help``.
"""

from __future__ import annotations

import copy
import functools
import os
from collections.abc import Mapping
from typing import Any

from jinja2 import Environment, FileSystemLoader

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")

# ----------------------------------------------------------------------
# enumerations copied from the manual "Usage" lines
# ----------------------------------------------------------------------
# illumtype { STANDARD | ANNULAR | QUAD | QUASAR | CROSS_QUAD | DIPOLE | OFFAXIS |
#             ASML_DIPOLE | ASML_POLE | ASML_MIRRORED_POLE | COMPOSITE }
ILLUM_TYPES = (
    "STANDARD", "ANNULAR", "QUAD", "QUASAR", "CROSS_QUAD", "DIPOLE", "OFFAXIS",
    "ASML_DIPOLE", "ASML_POLE", "ASML_MIRRORED_POLE", "COMPOSITE",
)
# "Syntax for Primitive Shapes Used with Composite Source": required keys per
# primitive, then the optional ones (ERF-only d* keys, MAP-only file/inline,
# XML-only x_location).
COMPOSITE_PRIMITIVES: dict[str, tuple[str, ...]] = {
    "STANDARD": ("sigma",),
    "ANNULAR": ("sigma", "sigma_in"),
    "QUASAR": ("sigma", "sigma_in", "illumangle"),
    "CROSS_QUAD": ("sigma", "sigma_in"),
    "QUAD": ("sigma_cntr", "rotangle", "radius"),
    "DIPOLE": ("sigma_cntr", "rotangle", "radius"),
    "OFFAXIS": ("sigma_cntr", "rotangle", "radius"),
    "ASML_DIPOLE": ("sigma", "sigma_in", "illumangle", "rotangle"),
    "ASML_POLE": ("sigma", "sigma_in", "illumangle", "rotangle"),
    "ASML_MIRRORED_POLE": ("sigma", "sigma_in", "illumangle", "rotangle"),
    "SQUARE": ("center_x", "center_y", "size", "gauss_sigma"),
    "AUTOMAP": (),            # FILE map_file | INLINE id
    "COHERENT": ("coherent_x", "coherent_y"),
}
COMPOSITE_OPTIONAL_KEYS = ("dsigma", "dsigma_in", "dillumangle", "dradius",
                           "file", "inline", "x_location", "limit", "slength", "swidth")
# primitives whose line carries no profile token
COMPOSITE_NO_PROFILE = ("SQUARE", "AUTOMAP", "COHERENT")
# profile = {SHARP | ERF | MAP}
COMPOSITE_PROFILES = ("SHARP", "ERF", "MAP")
# "Source Polarization": [ UNPOLARIZED w | TE w | TM w | LINEARX w | LINEARY w |
#                          LINEAR w direction | ASML_QUADRANT w | SPLIT_XY w ]
# (TE == S, TM == P).  Only COMPOSITE sources can carry polarization.
POLARIZATIONS = ("UNPOLARIZED", "TE", "TM", "S", "P", "LINEARX", "LINEARY",
                 "LINEAR", "ASML_QUADRANT", "SPLIT_XY")
POLARIZATION_TAKES_DIRECTION = ("LINEAR",)
# the seven types offered by the GUI "Add Source Element" dialog (Table 6-5, callout D)
GUI_POLARIZATIONS = ("UNPOLARIZED", "LINEARX", "LINEARY", "LINEAR", "TE", "TM", "SPLIT_XY")
# polarization types the HHA sectoriser / masksim understand
HHA_POLARIZATIONS = ("UNPOLARIZED", "TE", "TM", "S", "P", "LINEARX", "LINEARY", "SPLIT_XY")
# hha_sectorization composite only accepts these primitives
HHA_COMPOSITE_PRIMITIVES = ("ASML_DIPOLE", "ASML_POLE", "STANDARD")
ENGINES = ("rapidTCC", "TCCcalc")
IMAGE_NORMALIZATIONS = ("source_area", "integ_source_area", "TCC0000", "first_interface", "ambient_level")

# ----------------------------------------------------------------------
# 22 nm planar node reference values (193 nm immersion)
# ----------------------------------------------------------------------
#: n, k of materials at 193.4 nm used by the defaults (literature values).
MATERIALS_193 = {
    # ArF immersion resist: TOK/JSR-class 193 nm resists, n 1.71, k 0.039-0.052
    # (RIT bi-layer BARC study; Mack, "Impact of thin film metrology on ... BARCs")
    "resist": (1.71, 0.04),
    # Brewer Science 193 nm lower BARC (ARC29/ARC160 class): n 1.82, k 0.34
    "barc": (1.82, 0.34),
    # crystalline Si, Aspnes & Studna: 0.8831 + 2.778i
    "si": (0.883, 2.778),
    # ultrapure water at 193.39 nm, 21.5 C (manual `ambient` example): 1.43664
    "water": (1.43664, 0.0),
    # fused silica mask blank at 193.4 nm (Malitson dispersion)
    "quartz": (1.5607, 0.0),
    # 6 % MoSi att-PSM absorber as used in RCWA mask modelling: 68 nm, 2.422 + 0.586i
    "mosi_6pct": (2.422, 0.586),
    # binary mask absorber Cr (55 nm) + CrO anti-reflective cap (18 nm)
    "cr": (1.477, 1.762),
    "cro": (1.965, 1.201),
}

#: Ready-made mask stacks for the DDM library input (mask-scale um, substrate first).
MASK_PRESETS: dict[str, dict] = {
    "attpsm_mosi_6pct": {
        "label": "6% att-PSM: MoSi 68 nm",
        "description": "6% attenuated PSM, 68 nm MoSi on quartz (22 nm critical layers)",
        "name": "ddm_attpsm_mosi_193",
        "substrate": {"n": MATERIALS_193["quartz"][0]},
        "films": [
            {"thickness": 0.068, "n": MATERIALS_193["mosi_6pct"][0], "k": MATERIALS_193["mosi_6pct"][1],
             "comment": "MoSi 6%", "slope": None, "sidewall": None},
        ],
    },
    "binary_cr_cro": {
        "label": "Binary: Cr 55 nm + CrO 18 nm",
        "description": "Binary mask, 55 nm Cr + 18 nm CrO anti-reflective cap on quartz",
        "name": "ddm_binary_cr_193",
        "substrate": {"n": MATERIALS_193["quartz"][0]},
        "films": [
            {"thickness": 0.055, "n": MATERIALS_193["cr"][0], "k": MATERIALS_193["cr"][1],
             "comment": "Cr", "slope": None, "sidewall": None},
            {"thickness": 0.018, "n": MATERIALS_193["cro"][0], "k": MATERIALS_193["cro"][1],
             "comment": "CrO ARC", "slope": None, "sidewall": None},
        ],
    },
}


def optical_defaults() -> dict:
    """Default parameter tree: 22 nm planar node, 193 nm / 1.35 NA immersion.

    * annular source sigma 0.9 / 0.7 -- the standard OAI setting quoted for
      1.35 NA metal line/space patterning at the 28/22 nm nodes,
    * XY (``SPLIT_XY``) source polarization -- polarized illumination is
      what gives 1.35 NA dense pitches their contrast; because the manual
      only allows polarization inside COMPOSITE sources the renderer turns
      the annulus into a one-primitive COMPOSITE automatically,
    * 100 nm topcoat-free ArF resist over 35 nm BARC on Si (the resist /
      BARC stack used in 22 nm SRAM SMO experiments), water ambient.

    Every leaf may be overridden; ``None`` means "do not write the keyword"
    so the simulator applies its own default.  Lengths in um, angles in deg.
    """
    r_n, r_k = MATERIALS_193["resist"]
    b_n, b_k = MATERIALS_193["barc"]
    s_n, s_k = MATERIALS_193["si"]
    return {
        "name": "duv_193i_22nm_annular",
        "comment": "22 nm planar node reference: 193i NA1.35, annular 0.9/0.7, XY polarized",
        "version": 12,             # optical file format version (>= 9 recommended)
        "engine": "rapidTCC",      # engine { rapidTCC | TCCcalc }
        "skip_model_header": None,  # skipModelHeader { 0 | 1 }
        "model1d": 0,               # model1D { 0 | 1 }
        # exposure  -- opticalsystem lambda NA sigma [sigma_in]
        "wavelength": 0.193,       # um  (NOT nm)
        "na": 1.35,
        "magnification": 4,        # 4 is required for the vector model
        "ambient": MATERIALS_193["water"][0],   # None -> air (NA<1 only)
        "vectormodelflag": 1,
        # illumination
        "illumination": {
            "type": "ANNULAR",
            "sigma": 0.9,
            "sigma_in": 0.7,       # ANNULAR / QUASAR / QUAD / CROSS_QUAD / DIPOLE / ASML_*
            "illumangle": None,    # QUASAR, ASML_* opening angle (deg)
            "rotangle": None,      # source rotation (deg)
            "illumspot": None,     # (r1, r2) for OFFAXIS
            # intensity profile of the source edge -- GUI "Add Source Element":
            # SHARP | ERF | MAP (suggested ERF).  Anything but SHARP is written
            # as a one-primitive COMPOSITE (only primitives carry a profile).
            "profile": "ERF",
            "dsigma": 0.05,        # ERF: outer-edge transition width (sigma units)
            "dsigma_in": 0.05,     # ERF: inner-edge transition width (shapes with sigma_in)
            "dillumangle": None,   # ERF: opening-angle transition (deg) for QUASAR / ASML_*
            "map_file": None,      # MAP: source map file (FILE map_file)
            # source polarization, list of [TYPE, weight[, direction_deg]]
            # -> forces a COMPOSITE source (manual: polarization only in COMPOSITE)
            "polarization": [["SPLIT_XY", 1.0]],
            "composite": [],       # primitive dicts for type COMPOSITE (see parse_composite_lines)
            "inline_sourcemaps": {},   # id -> raw map text
            "apply_source_symmetry": None,  # {"mode": "xy", "method": "avg"}
            "remove_source_apodization": None,
        },
        # projection pupil
        "pupil": {
            "zernike": None,       # [c1..cn] | {"file": f, "x_location": loc} | {"inline": id, "x_location": loc}
            "zernike_multiplier_flag": None,
            "inline_zernike": {},
            "apodization": None,   # {"edge_transmission": .., "lossless_pt": ..} | {"file": f}
            "polarization": None,  # "S" | "P" | {"file": f} | {"inline": id}
            "inline_pupilmap": {},
            "pellicle": None,      # {"thickness": um, "n": .., "k": ..}
            "lookup": None,        # pupilLookup (odd, 201 recommended)
        },
        # focus
        "beamfocus": 0.0,
        "defocuslevels": {"num": 1, "start": 0.0, "step": 0.05, "planes": None, "weights": None},
        "imageplanes": None,       # {"nominal": z, "mode": "auto", "num":..,"start":..,"step":..}
        "focusblur": None,
        "inline_focusblur": {},
        # wafer film stack, top -> bottom (direction of light)
        "film_stack": [
            {"thickness": 0.100, "n": r_n, "k": r_k, "comment": "ArF resist (topcoat-free)"},
            {"thickness": 0.035, "n": b_n, "k": b_k, "comment": "BARC"},
        ],
        "substrate": {"n": s_n, "k": s_k},       # substrate N K  (exactly two arguments)
        "film2": [], "stack_weight": None,
        "film3": [], "stack2_weight": None,
        "vertical_diffusion": None,
        # SOCS kernels
        "kernels": {
            "approxorder": 24,
            "hoodpix": 2.56,       # optical diameter (um); hoodpix/kerngrid must be even
            "kerngrid": 0.004,
            "force_kernel_symmetry": None,
            "select_kernels": None,
            "kernel": [],
            "kerneldiffusion": None,
        },
        "tcc": {
            "convergence_tolerance": None,
            "pupil_sampling": None,
            "rapidtcc_uf": None,
            "tcccalc_integorder": None,
            "apply_tcc_symmetry": None,
            "force_power2_lut": None,
        },
        # image post-processing
        "imagediffusion": None,    # sigma | {"weight1","sigma1","weight2","sigma2"}
        "imagediffusion3d": None,
        "image_normalization": None,
        "socs_normalization": None,
        # M3D block (only rendered by the m3d template)
        "m3d": {
            "hha": 1,
            "ddm_model": "full",
            "hha_approxorder": None,   # "all" | {"scale": 1.5}
            "hha_sectorization": {
                "mode": "energy",      # energy | composite | manual  (DUV: energy)
                "sector_thresh": 0.05,
                "tight": None,
                "strict_center": None,
                "max_sectors_per_pol": None,
                "sectors": [],         # manual mode: {"sigma","sigma_in","illumangle","rotangle"}
            },
        },
    }


def ddm_defaults(preset: str = "attpsm_mosi_6pct") -> dict:
    """Default masksim DDM-library input for a 193 nm mask (see :data:`MASK_PRESETS`).

    All lengths are MASK-scale micrometres (4X).  ``films`` runs from the
    substrate upwards (opposite to the optical file).
    """
    pre = MASK_PRESETS[preset]
    return {
        "name": pre["name"],
        "comment": pre["description"],
        "wavelength": 0.193,
        "reduction_factor": 4,
        "gridsize": 0.002,         # um | (dx, dy, dz); < lambda/15
        "edgelength": None,        # default 8 um (DUV)
        "cycles": None, "mincycle": None, "maxcycle": None,
        # substrate n [phasedepth deg] [underetch um] [slope deg] [rounding um]
        "substrate": {"n": pre["substrate"]["n"], "phasedepth": None, "underetch": None,
                      "slope": None, "rounding": None},
        "substrate_capping_layers": [],
        "films": copy.deepcopy(pre["films"]),   # substrate -> top
        "stackslope": 86,          # manual best practice
        "stackrounding": None,
        "objectplane": 0,
        "illumination": "Optical_m3d",  # path to the HHA optical file
        "chief_ray": None,         # DUV default theta 0 phi 0
        "compute_diagonals": None, # 0 halves run time (no 45-deg edges)
        "domain": None,
        "bright_outputfile": "ddm_bright.ddm",
        "dark_outputfile": "ddm_dark.ddm",
        "verbosity_snapping": False,
        "crosstalk": {             # None -> masksim default (DUV: all, range auto)
            "model": "all", "orientation": None, "range": "auto", "type": None,
            "sraf_correction": None, "stepsize": None, "domainsize": None,
            "shortcut_file": None,
        },
        "corner": None,            # {"model": "all", "type": "chopped", "range": "auto"}
    }


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def deep_update(base: dict, overrides: Mapping | None) -> dict:
    """Recursively merge *overrides* into a copy of *base*.

    Dicts merge key-by-key; lists and scalars replace.  Returns the merged
    copy; ``base`` is left untouched.
    """
    out = copy.deepcopy(base)
    for key, val in (overrides or {}).items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_update(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def unknown_keys(defaults: Mapping, overrides: Mapping | None, prefix: str = "") -> list[str]:
    """Dotted paths in *overrides* that do not exist in *defaults*.

    Only non-empty dict levels present in *defaults* are checked; an empty
    dict default marks a free-form map (``inline_sourcemaps`` ...) and lists
    (composite primitives, films) are not policed.
    """
    bad = []
    for key, val in (overrides or {}).items():
        path = f"{prefix}{key}"
        if key not in defaults:
            bad.append(path)
        elif isinstance(val, Mapping) and isinstance(defaults[key], Mapping) and defaults[key]:
            bad.extend(unknown_keys(defaults[key], val, path + "."))
    return bad


def _merge_checked(defaults: dict, overrides: Mapping | None) -> dict:
    bad = unknown_keys(defaults, overrides)
    if bad:
        raise ParamError("unknown parameter(s): " + ", ".join(bad))
    return deep_update(defaults, overrides)


@functools.lru_cache(maxsize=1)
def _env() -> Environment:
    """Shared Jinja environment; caching it keeps the compiled templates
    (recompiling on every render cost ~25 ms per file)."""
    return Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        # optional sub-keys (e.g. apodization.file) may be absent -> render empty;
        # typos are caught by unknown_keys() before rendering instead.
    )


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _strip_blank_runs(text: str) -> str:
    """Cosmetic clean-up: collapse blank-line runs, drop empty section headers."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    keep = []
    for i, ln in enumerate(lines):
        if ln.startswith("# ---"):
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if not nxt or nxt.startswith("# ---"):
                continue
        keep.append(ln)
    out, blank = [], False
    for ln in keep:
        if ln.strip():
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip("\n") + "\n"


class ParamError(ValueError):
    """Raised when a parameter tree violates a rule stated in the manual."""


# ----------------------------------------------------------------------
# source polarization -> COMPOSITE conversion
# ----------------------------------------------------------------------
def simple_source_as_primitive(ill: Mapping) -> dict:
    """Express a non-COMPOSITE ``illumtype`` as one COMPOSITE primitive line.

    Uses the parameter names of "Syntax for Primitive Shapes Used with
    Composite Source".  QUAD / DIPOLE / OFFAXIS primitives are parametrised
    by ``sigma_cntr / rotangle / radius`` which cannot be derived from the
    ``opticalsystem`` sigma values, so those must be written as COMPOSITE by
    hand.
    """
    t = ill["type"]
    params: list[list] = []
    if t in ("STANDARD",):
        params = [["sigma", ill["sigma"]]]
    elif t in ("ANNULAR", "CROSS_QUAD"):
        params = [["sigma", ill["sigma"]], ["sigma_in", ill["sigma_in"]]]
    elif t == "QUASAR":
        params = [["sigma", ill["sigma"]], ["sigma_in", ill["sigma_in"]], ["illumangle", ill["illumangle"]]]
    elif t in ("ASML_DIPOLE", "ASML_POLE", "ASML_MIRRORED_POLE"):
        params = [["sigma", ill["sigma"]], ["sigma_in", ill["sigma_in"]],
                  ["illumangle", ill["illumangle"]], ["rotangle", ill["rotangle"] or 0]]
    else:
        raise ParamError(
            f"illumination.profile / polarization: illumtype {t} has no equivalent COMPOSITE primitive "
            "with the same parameters (QUAD/DIPOLE/OFFAXIS use sigma_cntr/rotangle/radius) -- "
            "set illumination.type COMPOSITE and write the primitive line yourself, or use profile SHARP "
            "without polarization")
    for k, v in params:
        if v is None:
            raise ParamError(f"illumination.{k} is required for illumtype {t}")
    if not (0 < float(ill["sigma"]) <= 1.0):
        raise ParamError(f"illumination.sigma={ill['sigma']}: must be in (0, 1]")
    if any(k == "sigma_in" for k, _ in params) and not (0 <= float(ill["sigma_in"]) < float(ill["sigma"])):
        raise ParamError("illumination.sigma_in must satisfy 0 <= sigma_in < sigma")
    prof = str(ill.get("profile") or "SHARP").upper()
    if prof not in COMPOSITE_PROFILES:
        raise ParamError(f"illumination.profile={ill.get('profile')!r}: profile = {{SHARP | ERF | MAP}}")
    if prof == "ERF":
        # {DSIGMA d DSIGMA_IN d_in DILLUMANGLE d_ang} -- the "d" group follows the shape keys
        # and mirrors them: every shape key with an ERF delta needs that delta.
        deltas = {"sigma": "dsigma", "sigma_in": "dsigma_in", "illumangle": "dillumangle"}
        if t == "CROSS_QUAD":
            deltas = {}            # manual: CROSS_QUAD has no delta arguments
        for k, _ in list(params):
            dk = deltas.get(k)
            if dk is None:
                continue
            if ill.get(dk) is None:
                raise ParamError(f"illumination.{dk} is required for the ERF profile of {t}")
            params.append([dk, ill[dk]])
    elif prof == "MAP":
        if not ill.get("map_file"):
            raise ParamError("illumination.map_file is required for the MAP profile (FILE map_file)")
        params.append(["file", ill["map_file"]])
    return {"primitive": t, "profile": prof, "weight": 1, "params": params,
            "polarization": [list(p) for p in (ill.get("polarization") or [])]}


def apply_source_polarization(p: dict) -> dict:
    """Resolve the GUI-style source settings into COMPOSITE primitives (in place).

    * simple illumtype + (polarization or profile != SHARP) -> one-primitive
      COMPOSITE (only primitives carry a profile / polarization),
    * COMPOSITE + polarization -> primitives without their own polarization
      inherit it.
    """
    ill = p["illumination"]
    pol = ill.get("polarization") or []
    if ill["type"] == "COMPOSITE":
        for e in ill["composite"]:
            if pol and not e.get("polarization"):
                e["polarization"] = [list(x) for x in pol]
        return p
    if pol or str(ill.get("profile") or "SHARP").upper() != "SHARP":
        ill["composite"] = [simple_source_as_primitive(ill)]
        ill["type"] = "COMPOSITE"
    return p


# ----------------------------------------------------------------------
# validation -- rules quoted from the manual keyword pages
# ----------------------------------------------------------------------
def _check_polarization(pols, where: str, err: list[str], m3d: bool) -> None:
    for pol in pols or []:
        if not pol:
            err.append(f"{where}: empty polarization entry")
            continue
        kind = str(pol[0]).upper()
        if kind not in POLARIZATIONS:
            err.append(f"{where}: polarization {pol[0]!r} not in {POLARIZATIONS}")
            continue
        want = 3 if kind in POLARIZATION_TAKES_DIRECTION else 2
        if len(pol) != want:
            err.append(f"{where}: {kind} takes {'weight direction' if want == 3 else 'weight'} -> {pol}")
        elif not all(_is_num(x) for x in pol[1:]):
            err.append(f"{where}: {kind} weight/direction must be numbers -> {pol}")
        elif not (0 < float(pol[1]) <= 1):
            err.append(f"{where}: {kind} weight {pol[1]} must be in (0, 1]")
        if m3d and kind not in HHA_POLARIZATIONS:
            err.append(f"{where}: polarization {kind} is not supported by HHA/DDM {HHA_POLARIZATIONS}")


def _check_primitive(i: int, e: Mapping, err: list[str], warn: list[str], m3d: bool) -> None:
    where = f"illumination.composite[{i}]"
    prim = str(e.get("primitive", "")).upper()
    if prim not in COMPOSITE_PRIMITIVES:
        err.append(f"{where}.primitive={e.get('primitive')!r} not in {tuple(COMPOSITE_PRIMITIVES)}")
        return
    prof = e.get("profile")
    if prim in COMPOSITE_NO_PROFILE:
        if prof:
            err.append(f"{where}: {prim} takes no profile token")
    elif str(prof).upper() not in COMPOSITE_PROFILES:
        err.append(f"{where}.profile={prof!r}: profile = {{SHARP | ERF | MAP}}")
    if not _is_num(e.get("weight")):
        err.append(f"{where}: weight must be a number")
    keys = [str(k).lower() for k, _ in (e.get("params") or [])]
    for k in COMPOSITE_PRIMITIVES[prim]:
        if k not in keys:
            err.append(f"{where}: {prim} requires {k.upper()}")
    for k in keys:
        if k not in COMPOSITE_PRIMITIVES[prim] and k not in COMPOSITE_OPTIONAL_KEYS:
            err.append(f"{where}: unknown primitive argument {k.upper()}")
    if prim == "AUTOMAP" and not ({"file", "inline"} & set(keys)):
        err.append(f"{where}: AUTOMAP requires FILE map_file or INLINE id")
    if str(prof).upper() == "MAP" and not ({"file", "inline"} & set(keys)):
        err.append(f"{where}: MAP profile requires FILE map_file or INLINE id")
    if str(prof).upper() != "ERF" and any(k.startswith("d") and k in COMPOSITE_OPTIONAL_KEYS for k in keys):
        err.append(f"{where}: DSIGMA/DSIGMA_IN/DILLUMANGLE/DRADIUS are only valid for the ERF profile")
    _check_polarization(e.get("polarization"), where, err, m3d)
    pols = e.get("polarization") or []
    if len(pols) > 3:
        err.append(f"{where}: at most three polarization terms per primitive")
    if pols and all(len(p) > 1 and _is_num(p[1]) for p in pols):
        total = sum(float(p[1]) for p in pols)
        if abs(total - 1.0) > 1e-6:
            warn.append(f"{where}: polarization weights sum to {total:g} (the manual examples sum to 1)")
    if m3d and prim not in HHA_COMPOSITE_PRIMITIVES:
        warn.append(f"{where}.primitive={prim} is outside the set accepted by "
                    f"`hha_sectorization composite` {HHA_COMPOSITE_PRIMITIVES} (fine with energy)")


def validate_optical(p: Mapping, m3d: bool = False) -> list[str]:
    """Check an optical parameter tree (after :func:`apply_source_polarization`).

    Returns a list of non-fatal warnings; raises :class:`ParamError` on
    hard errors (wrong units, illegal enum values, inconsistent stack).
    """
    err, warn = [], []
    wl, na, ill = p["wavelength"], p["na"], p["illumination"]

    if not (0.1 < wl < 1.0):
        err.append(f"wavelength={wl}: opticalsystem takes micrometres (0.193), not nm")
    if not (0 < na < 1.7):
        err.append(f"na={na} out of range")
    if na > 1.0 and p["ambient"] in (None, 1.0):
        err.append("NA > 1 (immersion) requires `ambient` refractive index > 1")
    if p["vectormodelflag"] not in (0, 1):
        err.append("vectormodelflag { 0 | 1 }")
    if p["vectormodelflag"] and p["magnification"] != 4:
        err.append("vectormodelflag 1 requires magnification 4 (manual)")
    if p["engine"] not in ENGINES:
        err.append(f"engine={p['engine']!r}: engine {{ rapidTCC | TCCcalc }}")
    if not (isinstance(p["version"], int) and p["version"] >= 1):
        err.append("version must be a positive integer")

    if ill["type"] not in ILLUM_TYPES:
        err.append(f"illumination.type={ill['type']!r} not in {ILLUM_TYPES}")
    if ill.get("polarization") and ill["type"] != "COMPOSITE":
        err.append("source polarization is only allowed in COMPOSITE sources "
                   "(call apply_source_polarization first)")
    if ill["type"] == "COMPOSITE":
        if not ill["composite"]:
            err.append("illumination.type COMPOSITE needs at least one primitive")
        # no weight-sum check: the manual composes an annulus from STANDARD weight 1 + weight -1
        for i, e in enumerate(ill["composite"]):
            _check_primitive(i, e, err, warn, m3d)
    else:
        if ill["sigma"] is None or not (0 < ill["sigma"] <= 1.0):
            err.append(f"illumination.sigma={ill['sigma']}: must be in (0, 1]")
        if ill["sigma_in"] is not None and ill["sigma"] is not None and not (0 <= ill["sigma_in"] < ill["sigma"]):
            err.append("illumination.sigma_in must satisfy 0 <= sigma_in < sigma")
        if ill["type"] in ("ANNULAR", "QUASAR", "QUAD", "CROSS_QUAD", "DIPOLE",
                           "ASML_DIPOLE", "ASML_POLE", "ASML_MIRRORED_POLE") and ill["sigma_in"] is None:
            err.append(f"illumination.type {ill['type']} needs sigma_in")
        if ill["type"] in ("QUASAR", "ASML_DIPOLE", "ASML_POLE", "ASML_MIRRORED_POLE") and ill["illumangle"] is None:
            err.append(f"illumination.type {ill['type']} needs illumangle")
        if ill["type"] == "OFFAXIS" and not ill["illumspot"]:
            err.append("illumination.type OFFAXIS needs illumspot r1 r2")
        if ill["illumspot"] is not None and len(ill["illumspot"]) != 2:
            err.append("illumspot r1 r2 takes exactly two values")
    ass = ill.get("apply_source_symmetry")
    if isinstance(ass, Mapping):
        if ass.get("mode") not in ("none", "xydiag", "xy", "x", "y"):
            err.append("applySourceSymmetry { none | xydiag | xy | x | y } [ avg | max | min ]")
        if ass.get("method") not in (None, "avg", "max", "min"):
            err.append("applySourceSymmetry method: avg | max | min")
    if ill.get("remove_source_apodization") not in (None, 0, 1):
        err.append("remove_source_apodization { 0 | 1 }")

    for i, f in enumerate(p["film_stack"]):
        if f["thickness"] <= 0 or f["thickness"] > 5:
            err.append(f"film_stack[{i}].thickness={f['thickness']} looks wrong (um expected)")
    if not p["film_stack"]:
        warn.append("empty film_stack: image is computed in the ambient medium")
    if set(p["substrate"]) - {"n", "k"}:
        err.append("substrate N K takes exactly two arguments (n, k)")
    s_n, s_k = p["substrate"].get("n"), p["substrate"].get("k")
    if (s_n is None) != (s_k is None):
        err.append("substrate N K: give both n and k, or leave both empty to omit the keyword")
    elif s_n is None and (p["vectormodelflag"] == 1 or p["film_stack"]):
        warn.append("substrate omitted: the manual requires it for vector / thin-film scalar models")
    if p["film2"] and p["stack_weight"] is None:
        err.append("film2 given but stack_weight missing")
    if p["film3"] and (p["stack2_weight"] is None or not p["film2"]):
        err.append("film3 requires film2 and stack2_weight")

    dl = p["defocuslevels"]
    if dl.get("planes"):
        if dl.get("weights") and len(dl["weights"]) != len(dl["planes"]):
            err.append("defocuslevels weights must match planes length")
    elif not (isinstance(dl.get("num"), int) and dl["num"] >= 1):
        err.append("defocuslevels num must be an integer >= 1")
    elif dl.get("start") is None or dl.get("step") is None:
        err.append("defocuslevels num start step: start and step are required")
    if p["imageplanes"] and p["imageplanes"].get("mode") not in (None, "only", "fixed", "auto"):
        err.append("imageplanes nominal d0 [only | fixed | auto]")

    ker = p["kernels"]
    if not (isinstance(ker["approxorder"], int) and ker["approxorder"] >= 0):
        err.append("kernels.approxorder must be a non-negative integer")
    if ker["hoodpix"] <= 0 or ker["kerngrid"] <= 0:
        err.append("kernels.hoodpix / kerngrid must be positive (um)")
    else:
        ratio = ker["hoodpix"] / ker["kerngrid"]
        if abs(ratio - round(ratio)) > 1e-6 or round(ratio) % 2:
            err.append(f"hoodpix/kerngrid={ratio:.4f} must be an even integer (version >= 9)")
        if ker["hoodpix"] < 3 * wl / na:
            warn.append(f"hoodpix={ker['hoodpix']} < 3*lambda/NA={3*wl/na:.3f}: optical diameter may truncate the PSF")
    if ker["force_kernel_symmetry"] not in (None, -1, 0, 1):
        err.append("forceKernelSymmetry { 0 | -1 | 1 }")
    imd = p["imagediffusion"]
    if _is_num(imd) and imd > 0:
        if imd >= 0.2 or imd > 0.25 * ker["hoodpix"]:
            err.append("imagediffusion sigma must be < 0.2 um and < 0.25*hoodpix")
    if p["imagediffusion3d"] not in (None, 0, 1, 2):
        err.append("imagediffusion3d { 0 | 1 | 2 }")
    imn = p["image_normalization"]
    if isinstance(imn, str) and imn not in IMAGE_NORMALIZATIONS:
        err.append(f"image_normalization: {IMAGE_NORMALIZATIONS} | z_position z | clearfield v")
    if isinstance(imn, Mapping) and not ({"z_position", "clearfield"} & set(imn)):
        err.append("image_normalization dict needs z_position or clearfield")
    if p["socs_normalization"] not in (None, "none", "tcc"):
        err.append("socs_normalization none | tcc")

    if p["pupil"]["lookup"] is not None and p["pupil"]["lookup"] % 2 == 0:
        err.append("pupil.lookup (pupilLookup) must be odd")

    def _needs(group: Mapping | None, name: str, keys: tuple[str, ...], unless: tuple[str, ...] = ()):
        if not group or any(group.get(k) for k in unless):
            return
        lacking = [k for k in keys if group.get(k) is None]
        if lacking:
            err.append(f"{name} requires {', '.join(lacking)}")

    pup = p["pupil"]
    _needs(pup["apodization"], "pupilApodization", ("edge_transmission", "lossless_pt"), unless=("file",))
    if pup["apodization"] and pup["apodization"].get("edge_transmission") is not None:
        et = pup["apodization"]["edge_transmission"]
        if not (0.5 <= et <= 1.0):
            err.append("pupilApodization edge_transmission must be in [0.5, 1.0]")
    _needs(pup["pellicle"], "pellicle", ("thickness", "n"))
    _needs(p["imageplanes"], "imageplanes", ("nominal",))
    _needs(p["vertical_diffusion"], "vertical_diffusion", ("length", "film"))
    if isinstance(pup["zernike"], Mapping):
        if not (pup["zernike"].get("file") or pup["zernike"].get("inline")):
            err.append("pupil.zernike dict needs 'file' or 'inline'")
        if pup["zernike"].get("x_location") is None:
            err.append("zernike {file | inline} requires x_location loc")
    if pup["zernike_multiplier_flag"] not in (None, 0, 1):
        err.append("zernike_multiplier_flag { 0 | 1 }")
    if isinstance(pup["polarization"], str) and pup["polarization"] not in ("S", "P"):
        err.append("pupilPolarization { S | P | FILE path | INLINE id }")
    if isinstance(p["imagediffusion"], Mapping):
        _needs(p["imagediffusion"], "imagediffusion (double gaussian)", ("weight1", "sigma1", "weight2", "sigma2"))
    if p["engine"] == "TCCcalc" and p["tcc"]["pupil_sampling"] is not None:
        warn.append("pupilSampling is only honoured by engine rapidTCC")
    if p["tcc"]["apply_tcc_symmetry"] not in (None, "xy", "xydiag", "none"):
        err.append("applyTCCsymmetry { xy | xydiag | none }")
    if p["tcc"]["rapidtcc_uf"] is not None and not (1 <= p["tcc"]["rapidtcc_uf"] <= 4):
        err.append("rapidTCC_uf is a small integer 1..4")
    if p["tcc"]["tcccalc_integorder"] is not None and not (8 <= p["tcc"]["tcccalc_integorder"] <= 64):
        err.append("TCCcalc_integorder must be in 8..64")

    if m3d:
        m = p["m3d"]
        if m["hha"] != 1:
            err.append("the M3D optical file needs hha 1")
        if m["ddm_model"] != "full":
            err.append("DUV DDM models use `ddm_model full` (`approx` is EUV-only)")
        sec = m["hha_sectorization"]
        if sec["mode"] not in ("energy", "composite", "manual"):
            err.append("hha_sectorization {energy | composite | manual}")
        if sec["mode"] == "composite":
            if ill["type"] != "COMPOSITE":
                err.append("hha_sectorization composite requires illumination.type COMPOSITE")
            for i, e in enumerate(ill.get("composite") or []):
                if str(e.get("primitive")).upper() not in HHA_COMPOSITE_PRIMITIVES:
                    err.append(f"hha_sectorization composite: composite[{i}] must be one of {HHA_COMPOSITE_PRIMITIVES}")
        if sec["mode"] == "manual":
            if not sec["sectors"]:
                err.append("hha_sectorization manual requires hha_sector lines")
            for i, s in enumerate(sec["sectors"]):
                if s.get("sigma") is None:
                    err.append(f"hha_sector[{i}]: sigma is required")
                opt = [s.get(k) for k in ("sigma_in", "illumangle", "rotangle")]
                if any(v is not None for v in opt) and not all(v is not None for v in opt):
                    err.append(f"hha_sector[{i}]: sigma_in, illumangle and rotangle must be given together")
        if sec["mode"] == "energy" and sec["sector_thresh"] is not None and not (0 < sec["sector_thresh"] < 1):
            err.append("sector_thresh is a fraction of total source energy (default 0.05)")
        for k in ("tight", "strict_center"):
            if sec.get(k) not in (None, 0, 1):
                err.append(f"hha_sectorization -{k} {{0 | 1}}")
        if p["tcc"]["force_power2_lut"] not in (0, None):
            err.append("HHA requires forcePower2LUT 0")
        ha = m["hha_approxorder"]
        if isinstance(ha, Mapping) and (ha.get("scale") is None or ha["scale"] <= 0):
            err.append("hha_approxorder scale s: s must be > 0")
        elif ha is not None and not isinstance(ha, Mapping) and ha != "all":
            err.append("hha_approxorder [ all | scale s ]")
        if p["tcc"]["apply_tcc_symmetry"] not in (None, "none"):
            warn.append("applyTCCsymmetry is ignored when hha 1")

    if err:
        raise ParamError("\n".join(err))
    return warn


def validate_ddm(p: Mapping) -> list[str]:
    """Check a DDM-library parameter tree (mask-scale units)."""
    err, warn = [], []
    wl = p["wavelength"]
    if not (0.1 < wl < 1.0):
        err.append(f"wavelength={wl}: micrometres expected (0.193)")
    gs = p["gridsize"]
    gvals = [gs] if _is_num(gs) else list(gs)
    if _is_num(gs):
        pass
    elif len(gvals) != 3 or gvals[0] != gvals[1]:
        err.append("gridsize must be a scalar or dx dy dz with dx == dy")
    elif gvals[2] / gvals[0] > 8:
        err.append("gridsize dz/dx must not exceed 8")
    if max(gvals) >= wl / 15:
        err.append(f"gridsize={gs}: must be < wavelength/15 = {wl/15:.4f} um")
    if not p["films"]:
        err.append("at least one film (absorber) is required")
    for i, f in enumerate(p["films"]):
        if not (0 < f["thickness"] < 1):
            err.append(f"films[{i}].thickness={f['thickness']}: mask-scale um expected")
        if f.get("sidewall") is not None and len(f["sidewall"]) != 3:
            err.append(f"films[{i}].sidewall must be width n k")
        if f.get("slope") is not None and not (0 < f["slope"] <= 90):
            err.append(f"films[{i}].slope in (0, 90] degrees")
    if not (p["bright_outputfile"] or p["dark_outputfile"]):
        err.append("at least one of bright_outputfile / dark_outputfile is required")
    if not p["illumination"]:
        err.append("illumination must point at an HHA-enabled optical file")
    if p["cycles"] is not None and (p["mincycle"] is not None or p["maxcycle"] is not None):
        warn.append("cycles overrides mincycle/maxcycle")
    if p["compute_diagonals"] not in (None, 0, 1):
        err.append("compute_diagonals { 0 | 1 }")
    if p["domain"] not in (None, "spatial"):
        err.append("domain spatial (fourier is not supported)")
    ct = p["crosstalk"]
    if ct:
        if ct["model"] not in ("none", "bright_gap", "dark_gap", "all"):
            err.append("crosstalk_model none | bright_gap | dark_gap | all")
        if ct.get("orientation") not in (None, "all", "horiz", "vert", "horizontal", "vertical"):
            err.append("crosstalk_orientation {all | horiz | vert | horizontal | vertical}")
        if ct.get("type") not in (None, "rect", "signal", "xtalkv3"):
            err.append("crosstalk_type rect | signal | xtalkv3")
        if ct.get("sraf_correction") and ct.get("type") != "xtalkv3":
            err.append("crosstalk_sraf_correction requires crosstalk_type xtalkv3")
        if ct.get("range") == "auto" and ct.get("stepsize") is not None:
            err.append("crosstalk_stepsize is not allowed with crosstalk_range auto")
    co = p["corner"]
    if co:
        if co["model"] not in ("none", "bright_corner", "dark_corner", "all"):
            err.append("corner_model none | bright_corner | dark_corner | all")
        if co.get("type", "sharp") not in ("sharp", "chopped", "rounded"):
            err.append("corner_type sharp | chopped | rounded")
        if co.get("type", "sharp") != "sharp" and not co.get("range"):
            err.append("corner_type chopped/rounded requires corner_range")
    if p["substrate"].get("n") is None:
        err.append("substrate n is required")
    if p["substrate"].get("slope") is not None and not (0 < p["substrate"]["slope"] <= 90):
        err.append("substrate slope in (0, 90] degrees")
    if p["stackslope"] is not None and not (0 < p["stackslope"] <= 90):
        err.append("stackslope in (0, 90] degrees")
    cr = p["chief_ray"]
    if cr:
        if cr.get("theta") is None or cr.get("phi") is None:
            err.append("chief_ray theta t phi p requires both angles")
        elif not (0 <= cr["theta"] < 45) or (cr["theta"] == 0 and cr["phi"] != 0):
            err.append("chief_ray: 0 <= theta < 45, and phi must be 0 when theta is 0")
    if err:
        raise ParamError("\n".join(err))
    return warn


# ----------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------
def prepare_optical(overrides: Mapping | None = None, *, validate: bool = True, m3d: bool = False) -> dict:
    """Merged + polarization-resolved parameter tree (what the template sees)."""
    p = _merge_checked(optical_defaults(), overrides) if validate else deep_update(optical_defaults(), overrides)
    apply_source_polarization(p)
    if validate:
        validate_optical(p, m3d=m3d)
    return p


def render_optical(overrides: Mapping | None = None, *, m3d: bool = False,
                   validate: bool = True) -> str:
    """Render an optical-parameters file.

    Parameters
    ----------
    overrides
        Partial parameter tree merged onto :func:`optical_defaults`.
    m3d
        ``False`` -> thin-mask file; ``True`` -> HHA/DDM-enabled file.
    validate
        Run :func:`validate_optical` first.
    """
    p = prepare_optical(overrides, validate=validate, m3d=m3d)
    p["variant"] = "DUV, 3D mask (HHA + DDM)" if m3d else "DUV, thin mask (no M3D)"
    tpl = _env().get_template("optical_duv_m3d.opt.j2" if m3d else "optical_duv.opt.j2")
    return _strip_blank_runs(tpl.render(**p))


def render_ddm(overrides: Mapping | None = None, *, validate: bool = True,
               preset: str = "attpsm_mosi_6pct") -> str:
    """Render a masksim DDM edge-library input file (``make_ddm_edge_library``)."""
    base = ddm_defaults(preset)
    p = _merge_checked(base, overrides) if validate else deep_update(base, overrides)
    if validate:
        validate_ddm(p)
    return _strip_blank_runs(_env().get_template("ddm_library.in.j2").render(**p))


def write_m3d_set(outdir: str, optical: Mapping | None = None, ddm: Mapping | None = None,
                  *, optical_name: str = "Optical_m3d", ddm_name: str = "ddm_library.in",
                  preset: str = "attpsm_mosi_6pct") -> dict[str, str]:
    """Write a consistent HHA optical file + DDM input pair into *outdir*.

    The DDM input's ``illumination`` keyword is pointed at the optical file
    written here (unless explicitly overridden).  Returns ``{kind: path}``.
    """
    os.makedirs(outdir, exist_ok=True)
    opt_path = os.path.join(outdir, optical_name)
    ddm_over = dict(ddm or {})
    ddm_over.setdefault("illumination", optical_name)
    with open(opt_path, "w") as fh:
        fh.write(render_optical(optical, m3d=True))
    ddm_path = os.path.join(outdir, ddm_name)
    with open(ddm_path, "w") as fh:
        fh.write(render_ddm(ddm_over, preset=preset))
    return {"optical": opt_path, "ddm": ddm_path}
