"""Tests for optflowapp.model -- optical / DDM file rendering.

Reference strings come from the worked examples of the manual appendix
"3D Mask Modeling With DDM and HHA" ("Contents of dipole.opt" and the two
masksim input examples) and from the "Source Polarization" examples of the
optical-file reference.
"""

import re

import pytest

from optflowapp import cli, model
from optflowapp.model import ParamError, render_ddm, render_optical


def keywords(text):
    """{keyword: ['rest of line', ...]} for every non-comment line."""
    out = {}
    for ln in text.splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#") and ln not in ("}",):
            k, _, rest = ln.partition(" ")
            out.setdefault(k, []).append(rest.strip())
    return out


def body(text):
    return {ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")}


# --- manual example: dipole.opt (HHA / M3D) ---------------------------------
DIPOLE_OPT = {
    "version": 8,
    "na": 1.35,
    "ambient": 1.436,
    "illumination": {
        "type": "COMPOSITE", "polarization": [],
        "composite": [{"primitive": "ASML_DIPOLE", "profile": "SHARP", "weight": 1,
                       "params": [["sigma", 1], ["sigma_in", 0.4], ["illumangle", 40], ["rotangle", 0]],
                       "polarization": [["TE", 1]]}],
    },
    "defocuslevels": {"num": 1, "start": 0.05, "step": 0.02},
    "kernels": {"approxorder": 80, "hoodpix": 1.6, "kerngrid": 0.00625},
    "tcc": {"force_power2_lut": 0},
    "film_stack": [
        {"thickness": 0.10, "n": 1.5, "k": -0.06, "comment": "Wafer Film #1"},
        {"thickness": 0.03, "n": 1.7, "k": -0.2, "comment": "Wafer Film #2"},
        {"thickness": 0.2, "n": 1.5, "k": -0.5, "comment": "Wafer Film #3"},
    ],
    "substrate": {"n": 0.9, "k": -2.75},
    "m3d": {"hha_sectorization": {"mode": "energy", "sector_thresh": None}},
}

MANUAL_DIPOLE_LINES = """
version 8
engine rapidTCC
opticalsystem 0.193 1.35
defocuslevels 1 0.05 0.02
magnification 4
approxorder 80
hoodpix 1.6
kerngrid 0.00625
forcePower2LUT 0
illumtype COMPOSITE
ASML_DIPOLE SHARP weight 1 sigma 1 sigma_in 0.4 illumangle 40 rotangle 0 TE 1
hha 1
hha_sectorization energy
film 0.1 1.5 -0.06 "Wafer Film #1"
film 0.03 1.7 -0.2 "Wafer Film #2"
film 0.2 1.5 -0.5 "Wafer Film #3"
substrate 0.9 -2.75
beamfocus 0
vectormodelflag 1
ambient 1.436
ddm_model full
""".strip().splitlines()


def test_m3d_optical_reproduces_manual_dipole_example():
    got = body(render_optical(DIPOLE_OPT, m3d=True))
    assert got == set(MANUAL_DIPOLE_LINES), got ^ set(MANUAL_DIPOLE_LINES)


# --- 22 nm defaults -------------------------------------------------------------
def test_defaults_describe_22nm_193i_annular_xy_polarized():
    kw = keywords(render_optical())
    assert kw["opticalsystem"] == ["0.193 1.35"]           # COMPOSITE: no sigma on opticalsystem
    assert kw["illumtype"] == ["COMPOSITE"]
    # GUI-suggested ERF profile with its d-parameters, then the ticked polarization
    assert kw["ANNULAR"] == ["ERF weight 1 sigma 0.9 sigma_in 0.7 dsigma 0.05 dsigma_in 0.05 SPLIT_XY 1"]
    assert kw["ambient"] == ["1.43664"]
    assert kw["film"] == ['0.1 1.71 0.04 "ArF resist (topcoat-free)"', '0.035 1.82 0.34 "BARC"']
    assert kw["substrate"] == ["0.883 2.778"]              # exactly N K, no comment
    for k in ("hha", "ddm_model", "hha_sectorization", "hha_approxorder", "hha_sector"):
        assert k not in kw


def test_substrate_takes_exactly_two_arguments():
    text = render_optical({"substrate": {"n": 0.9, "k": -2.75}})
    assert re.search(r"^substrate 0\.9 -2\.75$", text, re.M)
    with pytest.raises(ParamError, match="unknown parameter"):
        render_optical({"substrate": {"n": 0.9, "k": 2.7, "comment": "Si"}})


def test_substrate_is_optional_but_must_be_a_pair():
    text = render_optical({"substrate": {"n": None, "k": None}})
    assert "substrate" not in keywords(text)                   # keyword omitted entirely
    with pytest.raises(ParamError, match="give both n and k"):
        render_optical({"substrate": {"n": 0.883, "k": None}})


def test_unpolarized_sharp_source_stays_simple_illumtype():
    kw = keywords(render_optical({"illumination": {"profile": "SHARP", "polarization": []}}))
    assert kw["opticalsystem"] == ["0.193 1.35 0.9 0.7"]
    assert kw["illumtype"] == ["ANNULAR"]


SHARP = {"profile": "SHARP"}


@pytest.mark.parametrize("ill, line", [
    ({"type": "STANDARD", "sigma": 0.6, "sigma_in": None, "polarization": [["UNPOLARIZED", 1]], **SHARP},
     "STANDARD SHARP weight 1 sigma 0.6 UNPOLARIZED 1"),                     # manual example 3
    ({"type": "STANDARD", "sigma": 0.6, "sigma_in": None, **SHARP,
      "polarization": [["LINEAR", 0.5, 45], ["LINEAR", 0.5, 135]]},
     "STANDARD SHARP weight 1 sigma 0.6 LINEAR 0.5 45 LINEAR 0.5 135"),      # LINEAR w direction
    ({"type": "STANDARD", "sigma": 0.6, "sigma_in": None, **SHARP,
      "polarization": [["UNPOLARIZED", 0.2], ["S", 0.4], ["P", 0.4]]},
     "STANDARD SHARP weight 1 sigma 0.6 UNPOLARIZED 0.2 S 0.4 P 0.4"),
    ({"type": "QUASAR", "sigma": 0.75, "sigma_in": 0.5, "illumangle": 40, "polarization": [["TE", 1.0]], **SHARP},
     "QUASAR SHARP weight 1 sigma 0.75 sigma_in 0.5 illumangle 40 TE 1"),    # manual example 4
    ({"type": "ASML_POLE", "sigma": 0.9, "sigma_in": 0.7, "illumangle": 30, "rotangle": 90,
      "polarization": [["LINEARX", 1]], **SHARP},
     "ASML_POLE SHARP weight 1 sigma 0.9 sigma_in 0.7 illumangle 30 rotangle 90 LINEARX 1"),
    # ERF: the d-group follows the shape keys (manual p.465 syntax); manual example p.468
    ({"type": "STANDARD", "sigma": 0.6, "sigma_in": None, "profile": "ERF", "dsigma": 0.1,
      "polarization": [["UNPOLARIZED", 0.9], ["TE", 0.1]]},
     "STANDARD ERF weight 1 sigma 0.6 dsigma 0.1 UNPOLARIZED 0.9 TE 0.1"),
    ({"type": "QUASAR", "sigma": 0.75, "sigma_in": 0.5, "illumangle": 40, "profile": "ERF",
      "dsigma": 0.05, "dsigma_in": 0.03, "dillumangle": 2, "polarization": []},
     "QUASAR ERF weight 1 sigma 0.75 sigma_in 0.5 illumangle 40 dsigma 0.05 dsigma_in 0.03 dillumangle 2"),
    ({"type": "CROSS_QUAD", "sigma": 0.9, "sigma_in": 0.6, "profile": "ERF", "polarization": []},
     "CROSS_QUAD ERF weight 1 sigma 0.9 sigma_in 0.6"),                       # no deltas for CROSS_QUAD
    # MAP: GUI recipe "STANDARD, MAP profile, sigma 1, source map file"
    ({"type": "STANDARD", "sigma": 1, "sigma_in": None, "profile": "MAP", "map_file": "src.map",
      "polarization": []},
     "STANDARD MAP weight 1 sigma 1 file src.map"),
])
def test_profile_or_polarization_makes_one_primitive_composite(ill, line):
    text = render_optical({"illumination": ill})
    assert "illumtype COMPOSITE" in text
    assert line in body(text)
    assert keywords(text)["opticalsystem"] == ["0.193 1.35"]


@pytest.mark.parametrize("ill, msg", [
    ({"profile": "ERF", "dsigma": None}, "dsigma is required for the ERF"),
    ({"profile": "ERF", "dsigma_in": None}, "dsigma_in is required for the ERF"),
    ({"type": "QUASAR", "illumangle": 30, "profile": "ERF"}, "dillumangle is required"),
    ({"profile": "MAP"}, "map_file is required for the MAP"),
    ({"profile": "GAUSS"}, "SHARP | ERF | MAP"),
    ({"polarization": [["TE", 1.5]]}, r"weight 1.5 must be in \(0, 1\]"),
])
def test_profile_requirements(ill, msg):
    with pytest.raises(ParamError, match=msg):
        render_optical({"illumination": ill})


def test_polarization_weights_not_summing_to_one_only_warn():
    p = model.prepare_optical({"illumination": {"polarization": [["TE", 0.5]]}}, validate=False)
    warns = model.validate_optical(p)
    assert any("polarization weights sum to 0.5" in w for w in warns)


def test_polarization_is_inherited_by_composite_primitives_without_their_own():
    text = render_optical({"illumination": {
        "type": "COMPOSITE", "polarization": [["SPLIT_XY", 0.92], ["UNPOLARIZED", 0.08]],
        "composite": [
            {"primitive": "STANDARD", "profile": "SHARP", "weight": 1, "params": [["sigma", 0.9]]},
            {"primitive": "STANDARD", "profile": "SHARP", "weight": -1, "params": [["sigma", 0.7]],
             "polarization": [["TE", 1]]},
        ]}})
    assert "STANDARD SHARP weight 1 sigma 0.9 SPLIT_XY 0.92 UNPOLARIZED 0.08" in body(text)
    assert "STANDARD SHARP weight -1 sigma 0.7 TE 1" in body(text)


@pytest.mark.parametrize("ill, msg", [
    ({"type": "DIPOLE", "sigma": 0.9, "sigma_in": 0.7, "polarization": [["TE", 1]]}, "sigma_cntr"),
    ({"type": "STANDARD", "sigma": 0.6, "polarization": [["RADIAL", 1]]}, "RADIAL"),
    ({"type": "STANDARD", "sigma": 0.6, "polarization": [["LINEAR", 1]]}, "weight direction"),
    ({"type": "STANDARD", "sigma": 0.6, "polarization": [["TE", 1], ["TM", 1], ["S", 1], ["P", 1]]},
     "at most three"),
])
def test_polarization_errors(ill, msg):
    with pytest.raises(ParamError, match=msg):
        render_optical({"illumination": ill})


def test_hha_rejects_polarizations_outside_the_ddm_set():
    with pytest.raises(ParamError, match="not supported by HHA"):
        render_optical({"illumination": {"polarization": [["ASML_QUADRANT", 1]]}}, m3d=True)
    render_optical({"illumination": {"polarization": [["ASML_QUADRANT", 1]]}})   # thin mask: fine


# --- composite primitive syntax ---------------------------------------------------
def test_composite_primitives_follow_manual_shape_keys():
    text = render_optical({"illumination": {"type": "COMPOSITE", "polarization": [], "composite": [
        {"primitive": "DIPOLE", "profile": "ERF", "weight": 1,
         "params": [["sigma_cntr", 0.8], ["rotangle", 0], ["radius", 0.15], ["dradius", 0.05]]},
        {"primitive": "SQUARE", "profile": None, "weight": 0.5,
         "params": [["center_x", 0.1], ["center_y", -0.1], ["size", 0.2], ["gauss_sigma", 0.05]]},
        {"primitive": "COHERENT", "profile": None, "weight": 0.1, "params": [["coherent_x", 0], ["coherent_y", 0]]},
        {"primitive": "AUTOMAP", "profile": None, "weight": 1, "params": [["file", "src.xml"], ["x_location", "none"]]},
        {"primitive": "STANDARD", "profile": "MAP", "weight": 1, "params": [["sigma", 1], ["inline", "S1"]]},
    ], "inline_sourcemaps": {"S1": "0 0 1"}}})
    got = body(text)
    for ln in ("DIPOLE ERF weight 1 sigma_cntr 0.8 rotangle 0 radius 0.15 dradius 0.05",
               "SQUARE weight 0.5 center_x 0.1 center_y -0.1 size 0.2 gauss_sigma 0.05",
               "COHERENT weight 0.1 coherent_x 0 coherent_y 0",
               "AUTOMAP weight 1 file src.xml x_location none",
               "STANDARD MAP weight 1 sigma 1 inline S1"):
        assert ln in got, ln


@pytest.mark.parametrize("prim, msg", [
    ({"primitive": "STANDARD", "profile": "GAUSSIAN", "weight": 1, "params": [["sigma", 0.6]]}, "SHARP | ERF | MAP"),
    ({"primitive": "ANNULAR", "profile": "SHARP", "weight": 1, "params": [["sigma", 0.9]]}, "requires SIGMA_IN"),
    ({"primitive": "DIPOLE", "profile": "SHARP", "weight": 1, "params": [["sigma", 0.9], ["sigma_in", 0.7]]}, "SIGMA_CNTR"),
    ({"primitive": "STANDARD", "profile": "SHARP", "weight": 1, "params": [["sigma", 0.9], ["dsigma", 0.1]]}, "ERF"),
    ({"primitive": "STANDARD", "profile": "MAP", "weight": 1, "params": [["sigma", 0.9]]}, "FILE map_file or INLINE"),
    ({"primitive": "SQUARE", "profile": "SHARP", "weight": 1,
      "params": [["center_x", 0], ["center_y", 0], ["size", 0.1], ["gauss_sigma", 0.01]]}, "no profile"),
    ({"primitive": "HEXAPOLE", "profile": "SHARP", "weight": 1, "params": []}, "primitive"),
    ({"primitive": "STANDARD", "profile": "SHARP", "weight": 1, "params": [["sigma", 0.6], ["radius", 1]]}, "unknown primitive argument"),
])
def test_composite_primitive_errors(prim, msg):
    with pytest.raises(ParamError, match=msg):
        render_optical({"illumination": {"type": "COMPOSITE", "polarization": [], "composite": [prim]}})


# --- other keywords ---------------------------------------------------------------
def test_m3d_variant_only_adds_the_hha_block():
    base, m3d = keywords(render_optical()), keywords(render_optical(m3d=True))
    assert set(m3d) - set(base) == {"hha", "ddm_model", "hha_sectorization"}
    assert m3d["hha"] == ["1"] and m3d["ddm_model"] == ["full"]
    assert m3d["hha_sectorization"] == ["energy 0.05"]
    for k in base:
        assert base[k] == m3d[k]


def test_no_euv_keywords_reachable():
    text = render_optical(m3d=True) + render_ddm()
    for k in ("pupilObscuration", "tatian", "zernike_rms_flag", "euv_multilayer",
              "capping_layer ", "imageshift", "chief_phi_range", "baseunitcells"):
        assert k not in text, k


def test_every_optional_keyword_renders_with_manual_syntax():
    over = {
        "skip_model_header": 0,
        "illumination": {"type": "QUASAR", "sigma": 0.95, "sigma_in": 0.75, "illumangle": 30,
                         "rotangle": 45, "profile": "SHARP", "polarization": [],
                         "inline_sourcemaps": {"S1": "0 0 1"},
                         "apply_source_symmetry": {"mode": "xy", "method": "avg"},
                         "remove_source_apodization": 1},
        "pupil": {"zernike": {"file": "lens.zrn", "x_location": 2.5}, "zernike_multiplier_flag": 1,
                  "apodization": {"edge_transmission": 0.9, "lossless_pt": 0.8},
                  "polarization": "S", "pellicle": {"thickness": 0.8, "n": 1.4},
                  "lookup": 401},
        "defocuslevels": {"planes": [-0.05, 0, 0.05], "weights": [1, 2, 1]},
        "imageplanes": {"nominal": 0.05, "mode": "auto", "num": 3, "start": 0, "step": 0.05},
        "focusblur": {"gauss": 0.01, "integorder": 5},
        "film2": [{"thickness": 0.09, "n": 1.71, "k": 0.02}], "stack_weight": 0.3,
        "vertical_diffusion": {"length": 0.02, "film": 2, "boundary": "adiabatic 0.3",
                               "scale": {"top": (1.0, 0.01)}},
        "kernels": {"force_kernel_symmetry": 1, "select_kernels": [1, 2],
                    "kernel": [{"index": 1, "type": "TYPE gauss 0.02", "options": {"SCALE": 1, "USESOCS": "yes"}}],
                    "kerneldiffusion": 0.005},
        "tcc": {"convergence_tolerance": 1e-6, "pupil_sampling": 0.005, "rapidtcc_uf": 2,
                "apply_tcc_symmetry": "xydiag"},
        "imagediffusion": {"weight1": 0.6, "sigma1": 0.01, "weight2": 0.4, "sigma2": 0.03},
        "imagediffusion3d": 1,
        "image_normalization": {"z_position": 0.05},
        "socs_normalization": "tcc",
        "m3d": {"hha_approxorder": {"scale": 1.5},
                "hha_sectorization": {"mode": "manual",
                                      "sectors": [{"sigma": 0.95, "sigma_in": 0.75,
                                                   "illumangle": 30, "rotangle": 45}]}},
    }
    kw = keywords(render_optical(over, m3d=True))
    expect = {
        "skipModelHeader": "0", "illumangle": "30", "rotangle": "45",
        "applySourceSymmetry": "xy avg", "remove_source_apodization": "1",
        "zernike": "file lens.zrn x_location 2.5", "zernike_multiplier_flag": "1",
        "pupilApodization": "edge_transmission 0.9 lossless_pt 0.8",
        "pupilPolarization": "S", "pellicle": "0.8 1.4", "pupilLookup": "401",
        "defocuslevels": "planes -0.05 0 0.05 weights 1 2 1",
        "imageplanes": "nominal 0.05 auto 3 0 0.05",
        "focusblur": "gauss 0.01 integorder 5",
        "film2": "0.09 1.71 0.02", "stack_weight": "0.3",
        "vertical_diffusion": "length 0.02 film 2",
        "vertical_diffusion_boundary": "top adiabatic 0.3",
        "vertical_diffusion_scale": "top 1 0.01",
        "forceKernelSymmetry": "1", "selectKernels": "1 2",
        "kernel": "1 TYPE gauss 0.02 SCALE 1 USESOCS yes", "kerneldiffusion": "0.005",
        "convergence_tolerance": "1e-06", "pupilSampling": "0.005", "rapidTCC_uf": "2",
        "applyTCCsymmetry": "xydiag",
        "imagediffusion": "weight1 0.6 sigma1 0.01 weight2 0.4 sigma2 0.03", "imagediffusion3d": "1",
        "image_normalization": "z_position 0.05", "socs_normalization": "tcc",
        "hha_approxorder": "scale 1.5", "hha_sectorization": "manual",
        "hha_sector": "sigma 0.95 sigma_in 0.75 illumangle 30 rotangle 45",
    }
    for k, v in expect.items():
        assert kw[k] == [v], (k, kw.get(k))
    assert kw["inline_sourcemap"] == ["S1 {"]


def test_one_keyword_per_line_starting_in_column_one():
    text = render_optical({"pupil": {"zernike": [0, 0.01]}, "focusblur": {"gauss": 0.01}}, m3d=True)
    for ln in text.splitlines():
        assert ln == ln.lstrip(), repr(ln)
        assert "  " not in ln.strip() or ln.startswith("#"), repr(ln)


# --- validation --------------------------------------------------------------
@pytest.mark.parametrize("over, msg", [
    ({"wavelength": 193}, "micrometres"),
    ({"ambient": None}, "immersion"),
    ({"magnification": 5}, "magnification 4"),
    ({"engine": "fast"}, "rapidTCC"),
    ({"illumination": {"type": "HEXAPOLE"}}, "illumination.type"),
    ({"illumination": {"sigma_in": 0.95, "profile": "SHARP", "polarization": []}}, "sigma_in"),
    ({"illumination": {"sigma_in": 0.95}}, "sigma_in"),                    # also caught before ERF conversion
    ({"illumination": {"type": "COMPOSITE", "polarization": []}}, "at least one primitive"),
    ({"illumination": {"type": "OFFAXIS", "profile": "SHARP", "polarization": []}}, "illumspot"),
    ({"illumination": {"type": "OFFAXIS"}}, "no equivalent COMPOSITE primitive"),
    ({"kernels": {"kerngrid": 0.011}}, "even integer"),
    ({"imagediffusion": 0.5}, "imagediffusion"),
    ({"imagediffusion3d": 3}, "imagediffusion3d"),
    ({"pupil": {"lookup": 200}}, "odd"),
    ({"pupil": {"zernike": {"file": "a.zrn"}}}, "x_location"),
    ({"pupil": {"apodization": {"edge_transmission": 0.2, "lossless_pt": 0.5}}}, "0.5, 1.0"),
    ({"pupil": {"polarization": "X"}}, "pupilPolarization"),
    ({"film2": [{"thickness": 0.1, "n": 1.7, "k": 0}]}, "stack_weight"),
    ({"tcc": {"apply_tcc_symmetry": "x"}}, "applyTCCsymmetry"),
    ({"tcc": {"rapidtcc_uf": 9}}, "rapidTCC_uf"),
    ({"image_normalization": "foo"}, "image_normalization"),
    ({"kernelz": {}}, "unknown parameter"),
    ({"kernels": {"hoodpx": 1.0}}, "unknown parameter"),
])
def test_optical_validation_errors(over, msg):
    with pytest.raises(ParamError, match=msg):
        render_optical(over)


@pytest.mark.parametrize("over, msg", [
    ({"m3d": {"ddm_model": "approx"}}, "EUV-only"),
    ({"m3d": {"hha_sectorization": {"mode": "composite"}},
      "illumination": {"profile": "SHARP", "polarization": []}}, "COMPOSITE"),
    ({"m3d": {"hha_sectorization": {"mode": "composite"}}}, "ASML_DIPOLE"),   # ANNULAR primitive not allowed
    ({"m3d": {"hha_sectorization": {"mode": "manual"}}}, "hha_sector"),
    ({"m3d": {"hha_sectorization": {"mode": "manual", "sectors": [{"sigma": 0.9, "sigma_in": 0.7}]}}}, "together"),
    ({"m3d": {"hha_approxorder": "some"}}, "hha_approxorder"),
    ({"tcc": {"force_power2_lut": 1}}, "forcePower2LUT 0"),
])
def test_m3d_validation_errors(over, msg):
    with pytest.raises(ParamError, match=msg):
        render_optical(over, m3d=True)


def test_m3d_rules_only_apply_to_m3d_variant():
    over = {"m3d": {"ddm_model": "approx"}}
    render_optical(over)
    with pytest.raises(ParamError):
        render_optical(over, m3d=True)


def test_warnings_are_returned_not_raised():
    p = model.prepare_optical({"kernels": {"hoodpix": 0.4, "kerngrid": 0.01}}, validate=False)
    warns = model.validate_optical(p)
    assert any("hoodpix" in w for w in warns)


# --- DDM library input --------------------------------------------------------
MANUAL_DDM_EXAMPLE_2 = """
make_ddm_edge_library
wavelength 0.193
reduction_factor 4
gridsize 0.002
substrate 1.563
objectplane 0
film 0.07 0.84 1.65 "Chrome"
film 0.012 1.2 1.65 "ARC"
stackslope 86
dark_outputfile ddm_dark.ddm
illumination dipole.opt
corner_model all
corner_type chopped
corner_range auto
""".strip().splitlines()


def test_ddm_reproduces_manual_example_2():
    text = render_ddm({"illumination": "dipole.opt", "bright_outputfile": None, "crosstalk": None,
                       "substrate": {"n": 1.563},
                       "films": [{"thickness": 0.07, "n": 0.84, "k": 1.65, "comment": "Chrome"},
                                 {"thickness": 0.012, "n": 1.2, "k": 1.65, "comment": "ARC"}],
                       "corner": {"model": "all", "type": "chopped", "range": "auto"}})
    got = body(text)
    assert got == set(MANUAL_DDM_EXAMPLE_2), got ^ set(MANUAL_DDM_EXAMPLE_2)


def test_ddm_presets_give_realistic_193nm_mask_stacks():
    kw = keywords(render_ddm())
    assert kw["substrate"] == ["1.5607"]
    assert kw["film"] == ['0.068 2.422 0.586 "MoSi 6%"']
    kw = keywords(render_ddm(preset="binary_cr_cro"))
    assert kw["film"] == ['0.055 1.477 1.762 "Cr"', '0.018 1.965 1.201 "CrO ARC"']


def test_ddm_film_order_is_substrate_first_and_sidewall_syntax():
    kw = keywords(render_ddm({"films": [
        {"thickness": 0.07, "n": 0.84, "k": 1.65, "comment": "Cr", "slope": 85, "sidewall": (0.003, 1.5, 0.2)},
        {"thickness": 0.012, "n": 1.2, "k": 1.65, "comment": "ARC"}]}))
    assert kw["film"] == ['0.07 0.84 1.65 "Cr" 85 sidewall 0.003 1.5 0.2', '0.012 1.2 1.65 "ARC"']


def test_ddm_range_syntax_matches_manual():
    kw = keywords(render_ddm({"crosstalk": {
        "model": "all",
        "range": {"bright_gap": ["0.04:0.01:0.400", "0.45:0.05:0.500"],
                  "dark_gap": [0.07, 0.09, "0.1:0.1:0.3"]}}}))
    assert kw["crosstalk_range"] == ["bright_gap [0.04:0.01:0.400 0.45:0.05:0.500] dark_gap [0.07 0.09 0.1:0.1:0.3]"]


def test_ddm_substrate_subkeywords_and_noncubic_grid():
    kw = keywords(render_ddm({"gridsize": (0.002, 0.002, 0.004),
                              "substrate": {"phasedepth": 180, "underetch": 0.01, "slope": 88}}))
    assert kw["gridsize"] == ["0.002 0.002 0.004"]
    assert kw["substrate"] == ["1.5607 phasedepth 180 underetch 0.01 slope 88"]


@pytest.mark.parametrize("over, msg", [
    ({"wavelength": 193}, "micrometres"),
    ({"gridsize": 0.02}, "wavelength/15"),
    ({"gridsize": (0.002, 0.003, 0.004)}, "dx == dy"),
    ({"gridsize": (0.001, 0.001, 0.009)}, "dz/dx"),
    ({"films": []}, "at least one film"),
    ({"bright_outputfile": None, "dark_outputfile": None}, "outputfile"),
    ({"crosstalk": {"model": "all", "range": "auto", "stepsize": 0.005}}, "not allowed"),
    ({"crosstalk": {"model": "all", "type": "rect", "sraf_correction": 0.06}}, "xtalkv3"),
    ({"crosstalk": {"model": "all", "orientation": "diagonal"}}, "crosstalk_orientation"),
    ({"corner": {"model": "all", "type": "rounded"}}, "corner_range"),
    ({"stackslope": 95}, "stackslope"),
    ({"compute_diagonals": 2}, "compute_diagonals"),
    ({"edgelenght": 8}, "unknown parameter"),
])
def test_ddm_validation_errors(over, msg):
    with pytest.raises(ParamError, match=msg):
        render_ddm(over)


# --- file set + CLI -----------------------------------------------------------
def test_write_m3d_set_links_ddm_to_optical(tmp_path):
    paths = model.write_m3d_set(str(tmp_path), {"na": 1.2}, {"stackslope": 88})
    opt = (tmp_path / "Optical_m3d").read_text()
    ddm = (tmp_path / "ddm_library.in").read_text()
    assert paths == {"optical": str(tmp_path / "Optical_m3d"), "ddm": str(tmp_path / "ddm_library.in")}
    assert "hha 1" in opt and "opticalsystem 0.193 1.2" in opt
    assert keywords(ddm)["illumination"] == ["Optical_m3d"]
    assert keywords(ddm)["stackslope"] == ["88"]


def test_cli_roundtrip_defaults_then_render(tmp_path, capsys):
    cli.main(["defaults", "optical", "--format", "json"])
    cfg = tmp_path / "opt.json"
    cfg.write_text(capsys.readouterr().out)
    out = tmp_path / "sub" / "Optical"
    cli.main(["optical", "--m3d", "-c", str(cfg), "-o", str(out)])
    assert render_optical(m3d=True) == out.read_text()

    cli.main(["ddm", "--preset", "binary_cr_cro", "-o", str(tmp_path / "ddm.in")])
    assert (tmp_path / "ddm.in").read_text() == render_ddm(preset="binary_cr_cro")

    cli.main(["m3d-set", str(tmp_path / "set")])
    assert (tmp_path / "set" / "Optical_m3d").exists() and (tmp_path / "set" / "ddm_library.in").exists()


def test_defaults_are_not_mutated_by_rendering():
    a = model.optical_defaults()
    render_optical({"kernels": {"approxorder": 99}, "film_stack": []})
    render_optical(m3d=True)                 # polarization folding must not leak into defaults
    assert model.optical_defaults() == a
    assert re.search(r"^approxorder 24$", render_optical(), re.M)
    d = model.ddm_defaults()
    render_ddm({"films": []} if False else {"stackslope": 80})
    assert model.ddm_defaults() == d
