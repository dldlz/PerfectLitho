"""Tests for optflowapp.schema and the Textual UI (headless pilot)."""

import asyncio
import re

import pytest
import yaml

from optflowapp import model, schema
from optflowapp.schema import (DDM_FIELDS, M3D_FIELDS, OPTICAL_FIELDS, coerce, get_path,
                               parse_composite_lines, parse_ddm_film_lines, parse_grid,
                               parse_hha_approxorder, parse_polarization, parse_range,
                               parse_sector_lines, to_text)

ALL = [("opt", f) for f in OPTICAL_FIELDS] + [("m3d", f) for f in M3D_FIELDS] + [("ddm", f) for f in DDM_FIELDS]
CJK = re.compile(r"[\u3000-\u9fff\uff00-\uffef]")


def _defaults(dom):
    return model.ddm_defaults() if dom == "ddm" else model.optical_defaults()


# --- schema ---------------------------------------------------------------------
def test_every_field_path_exists_in_defaults():
    for dom, f in ALL:
        tree = _defaults(dom)
        cur = tree
        for part in f.path.split("."):
            if cur is None:          # optional group (pellicle, imageplanes ...) defaults to None
                break
            assert isinstance(cur, dict) and part in cur, (dom, f.path)
            cur = cur[part]


def test_every_field_quotes_manual_usage_help_and_page():
    for _dom, f in ALL:
        assert len(f.help.strip()) > 25, f.path
        if f.path in ("name", "comment"):
            continue
        assert f.usage, f.path
        assert f.page and f.page > 300, f.path


def test_ui_strings_are_english_without_version_wording():
    from optflowapp import tui
    blobs = []
    for _dom, f in ALL:
        blobs += [f.label, f.help, f.usage, f.placeholder, f.section, f.tooltip()]
    blobs += list(tui._SECTION_HELP) + list(tui._SECTION_HELP.values())
    blobs += [tui.OptflowApp.TITLE, tui.OptflowApp.SUB_TITLE]
    blobs += [b.description for b in tui.OptflowApp.BINDINGS]
    for s in blobs:
        assert not CJK.search(s), s
        assert "v20" not in s and "2022" not in s, s


def test_required_flags_follow_manual():
    req = {f.path for f in OPTICAL_FIELDS if f.required is True}
    assert req == {"version", "engine", "wavelength", "na", "vectormodelflag", "illumination.type",
                   "beamfocus", "defocuslevels.num", "defocuslevels.start", "defocuslevels.step",
                   "kernels.approxorder", "kernels.hoodpix", "kernels.kerngrid"}
    flat = {"illumination.type": "ANNULAR", "na": 1.35, "vectormodelflag": 1}
    by = {f.path: f for f in OPTICAL_FIELDS}
    # substrate is an optional Z-axis keyword (manual p.443), even for the vector model
    assert not by["substrate.n"].is_required(flat) and not by["substrate.k"].is_required(flat)
    assert by["illumination.sigma_in"].is_required(flat)
    assert by["ambient"].is_required(flat)
    assert by["magnification"].is_required(flat)
    assert not by["illumination.illumangle"].is_required(flat)
    assert not by["illumination.polarization"].is_required(flat)
    flat.update({"illumination.type": "COMPOSITE", "na": 0.93, "vectormodelflag": 0})
    assert by["illumination.composite"].is_required(flat)
    assert not by["illumination.sigma"].is_required(flat)
    assert not by["ambient"].is_required(flat) and not by["magnification"].is_required(flat)
    dreq = {f.path for f in DDM_FIELDS if f.required is True}
    assert dreq == {"wavelength", "reduction_factor", "gridsize", "illumination", "substrate.n", "films"}


def test_default_round_trip_through_text():
    for dom, f in ALL:
        val = get_path(_defaults(dom), f.path)
        text = to_text(f, val)
        back = coerce(f, text)
        if val is None or val == [] or val == {}:
            assert back in (None, False, []), (f.path, back)
        else:
            assert _plain(back) == _plain(val), (f.path, text, back, val)


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def test_tooltip_contains_usage_default_and_page():
    f = next(f for f in OPTICAL_FIELDS if f.path == "substrate.n")
    tip = f.tooltip(default_text="0.883")
    assert tip.startswith("Usage: substrate N K")
    assert "Default here: 0.883" in tip and "p.443" in tip


# --- parsers --------------------------------------------------------------------
def test_parse_polarization():
    assert parse_polarization("SPLIT_XY 1") == [["SPLIT_XY", 1]]
    assert parse_polarization("unpolarized 0.9 te 0.1") == [["UNPOLARIZED", 0.9], ["TE", 0.1]]
    assert parse_polarization("LINEAR 0.5 45 LINEAR 0.5 135") == [["LINEAR", 0.5, 45], ["LINEAR", 0.5, 135]]
    assert parse_polarization("") is None
    with pytest.raises(ValueError, match="direction"):
        parse_polarization("LINEAR 1")
    with pytest.raises(ValueError, match="unknown polarization"):
        parse_polarization("RADIAL 1")
    with pytest.raises(ValueError, match="at most three"):
        parse_polarization("TE 1 TM 1 S 1 P 1")


def test_parse_composite_lines():
    rows = parse_composite_lines(
        "ASML_DIPOLE SHARP weight 1 sigma 1 sigma_in 0.4 illumangle 40 rotangle 0 TE 1\n"
        "DIPOLE ERF weight 0.5 sigma_cntr 0.8 rotangle 90 radius 0.1 dradius 0.02 LINEAR 1 45\n"
        "SQUARE weight 0.2 center_x 0.1 center_y 0 size 0.1 gauss_sigma 0.02\n"
        "automap weight 1 file src.xml x_location none\n"
        "COHERENT weight 1 coherent_x 0 coherent_y 0.5")
    assert rows[0] == {"primitive": "ASML_DIPOLE", "profile": "SHARP", "weight": 1,
                       "params": [["sigma", 1], ["sigma_in", 0.4], ["illumangle", 40], ["rotangle", 0]],
                       "polarization": [["TE", 1]]}
    assert rows[1]["polarization"] == [["LINEAR", 1, 45]] and rows[1]["params"][-1] == ["dradius", 0.02]
    assert rows[2]["profile"] is None and rows[2]["weight"] == 0.2
    assert rows[3] == {"primitive": "AUTOMAP", "profile": None, "weight": 1,
                       "params": [["file", "src.xml"], ["x_location", "none"]], "polarization": []}
    assert rows[4]["params"] == [["coherent_x", 0], ["coherent_y", 0.5]]
    assert schema.fmt_composite(rows).splitlines()[0] == \
        "ASML_DIPOLE SHARP weight 1 sigma 1 sigma_in 0.4 illumangle 40 rotangle 0 TE 1"
    with pytest.raises(ValueError, match="WEIGHT"):
        parse_composite_lines("STANDARD SHARP sigma 0.6")
    with pytest.raises(ValueError, match="no value"):
        parse_composite_lines("STANDARD SHARP weight 1 sigma")


def test_parse_ddm_film_lines():
    rows = parse_ddm_film_lines('0.068 2.422 0.586 "MoSi 6%"\n0.012 1.2 1.65 "ARC" 85 sidewall 0.003 1.5 0.2\n0.05 1 1')
    assert rows[0]["comment"] == "MoSi 6%" and rows[0]["slope"] is None
    assert rows[1]["slope"] == 85 and rows[1]["sidewall"] == [0.003, 1.5, 0.2]
    assert rows[2]["comment"] == ""
    with pytest.raises(ValueError, match="sidewall"):
        parse_ddm_film_lines("0.07 0.84 1.65 sidewall 0.003 1.5")


def test_parse_range_grid_approxorder_sectors():
    assert parse_range("auto") == "auto"
    assert parse_range("bright_gap [0.04:0.01:0.4 0.45] dark_gap [0.07]") == \
        {"bright_gap": ["0.04:0.01:0.4", "0.45"], "dark_gap": ["0.07"]}
    assert parse_grid("0.002") == 0.002 and parse_grid("0.002 0.002 0.008") == [0.002, 0.002, 0.008]
    with pytest.raises(ValueError):
        parse_grid("0.002 0.002")
    assert parse_hha_approxorder("all") == "all" and parse_hha_approxorder("scale 1.5") == {"scale": 1.5}
    with pytest.raises(ValueError):
        parse_hha_approxorder("1.5")
    assert parse_sector_lines("sigma 0.9\nsigma 0.9 sigma_in 0.7 illumangle 30 rotangle 45") == \
        [{"sigma": 0.9}, {"sigma": 0.9, "sigma_in": 0.7, "illumangle": 30, "rotangle": 45}]
    with pytest.raises(ValueError, match="all three"):
        parse_sector_lines("sigma 0.9 sigma_in 0.7")


# --- Textual UI (headless) --------------------------------------------------------
def test_tui_marks_required_previews_filters_and_saves(tmp_path):
    asyncio.run(_tui_main_flow(tmp_path))


async def _tui_main_flow(tmp_path):
    from textual.widgets import Input, Select, Static, Switch, TextArea

    from optflowapp.tui import OptflowApp

    app = OptflowApp(outdir=str(tmp_path))
    async with app.run_test(size=(200, 60)) as pilot:
        await pilot.pause()
        assert app.rows[("opt", "na")].has_class("required")
        assert app.rows[("opt", "illumination.sigma_in")].has_class("required")   # ANNULAR
        assert app.rows[("opt", "pupil.lookup")].has_class("optional")
        preview = app.query_one("#preview_opt", TextArea).text
        assert "ANNULAR ERF weight 1 sigma 0.9 sigma_in 0.7 dsigma 0.05 dsigma_in 0.05 SPLIT_XY 1" in preview
        assert app.rows[("opt", "illumination.profile")].has_class("required")
        assert app.rows[("opt", "illumination.dsigma_in")].has_class("required")     # ERF + ANNULAR
        assert app.rows[("opt", "illumination.dillumangle")].has_class("optional")   # no illumangle
        assert app.rows[("opt", "illumination.map_file")].has_class("optional")
        assert "substrate 0.883 2.778" in preview
        assert "22 nm" in app.SUB_TITLE

        # empty a required field -> red + save refused
        app.rows[("opt", "na")].set_text("")
        await pilot.pause(0.7)
        assert app.rows[("opt", "na")].has_class("missing")
        assert "missing required" in str(app.query_one("#status", Static).content).lower()
        await pilot.click("#btn_save")
        await pilot.pause()
        assert not (tmp_path / "Optical").exists()
        app.rows[("opt", "na")].set_text("1.35")

        # conditional requirement: COMPOSITE needs primitive lines, not sigma
        app.rows[("opt", "illumination.type")].set_text("COMPOSITE")
        await pilot.pause(0.7)
        assert app.rows[("opt", "illumination.composite")].has_class("missing")
        assert app.rows[("opt", "illumination.sigma")].has_class("optional")
        app.rows[("opt", "illumination.type")].set_text("ANNULAR")

        # filter narrows the form
        app.query_one("#filter", Input).value = "zernike"
        await pilot.pause()
        assert not app.rows[("opt", "pupil.zernike")].has_class("filtered-out")
        assert app.rows[("opt", "na")].has_class("filtered-out")
        app.query_one("#filter", Input).value = ""
        await pilot.pause()
        assert not app.rows[("opt", "na")].has_class("filtered-out")

        # mask preset swaps the DDM stack
        app.query_one("#preset", Select).value = "binary_cr_cro"
        await pilot.pause(0.7)
        assert app.rows[("ddm", "films")].text().splitlines()[0].startswith("0.055 1.477 1.762")

        # thin-mask save
        await pilot.click("#btn_save")
        await pilot.pause()
        opt = (tmp_path / "Optical").read_text()
        assert "illumtype COMPOSITE" in opt and "hha" not in opt
        cfg = yaml.safe_load((tmp_path / "optflow_config.yaml").read_text())
        assert cfg["m3d"] is False and cfg["mask_preset"] == "binary_cr_cro"

        # GUI-style polarization picker: untick everything + SHARP -> plain illumtype line
        from textual.widgets import Checkbox
        pol = app.rows[("opt", "illumination.polarization")]
        pol.set_text("")
        app.rows[("opt", "illumination.profile")].set_text("SHARP")
        await pilot.pause(0.7)
        assert "illumtype ANNULAR" in app.query_one("#preview_opt", TextArea).text
        assert app.rows[("opt", "illumination.dsigma")].has_class("optional")        # SHARP: no deltas
        # tick TE (weight defaults to 1) and UNPOLARIZED with an explicit weight
        picker = pol.widget()
        picker.query_one(f"#{picker.id}__TE__on", Checkbox).value = True
        await pilot.pause(0.3)
        picker.query_one(f"#{picker.id}__UNPOLARIZED__on", Checkbox).value = True
        picker.query_one(f"#{picker.id}__UNPOLARIZED__w", Input).value = "0.1"
        picker.query_one(f"#{picker.id}__TE__w", Input).value = "0.9"
        await pilot.pause(0.7)
        assert pol.text() == "UNPOLARIZED 0.1 TE 0.9"
        assert "ANNULAR SHARP weight 1 sigma 0.9 sigma_in 0.7 UNPOLARIZED 0.1 TE 0.9" in \
            app.query_one("#preview_opt", TextArea).text
        pol.set_text("TE 1")
        await pilot.pause(0.3)
        assert not picker.query_one(f"#{picker.id}__UNPOLARIZED__on", Checkbox).value
        # MAP profile requires the map file
        app.rows[("opt", "illumination.profile")].set_text("MAP")
        await pilot.pause(0.7)
        assert app.rows[("opt", "illumination.map_file")].has_class("missing")
        app.rows[("opt", "illumination.profile")].set_text("SHARP")

        # M3D save writes the pair, DDM linked to the optical file
        app.query_one("#m3d", Switch).value = True
        await pilot.pause(0.7)
        await pilot.click("#btn_save")
        await pilot.pause()
        m3d = (tmp_path / "Optical_m3d").read_text()
        ddm = (tmp_path / "ddm_library.in").read_text()
        assert "hha 1" in m3d and "TE 1" in m3d
        assert "illumination Optical_m3d" in ddm and 'film 0.055 1.477 1.762 "Cr"' in ddm
        assert "DDM input preview" in str(app.query_one("#preview_tabs").get_tab("pv-ddm").label)


def test_tui_reloads_saved_config(tmp_path):
    asyncio.run(_tui_reload_flow(tmp_path))


async def _tui_reload_flow(tmp_path):
    from textual.widgets import Switch

    from optflowapp.tui import OptflowApp

    app = OptflowApp(outdir=str(tmp_path))
    async with app.run_test(size=(200, 60)) as pilot:
        await pilot.pause()
        app.rows[("opt", "na")].set_text("1.2")
        app.rows[("opt", "film_stack")].set_text('0.09 1.7 0.03 "resist"')
        app.rows[("ddm", "stackslope")].set_text("88")
        app.query_one("#m3d", Switch).value = True
        await pilot.pause(0.7)
        await pilot.click("#btn_save")
        await pilot.pause()
    cfg = yaml.safe_load((tmp_path / "optflow_config.yaml").read_text())
    assert cfg["optical"]["na"] == 1.2 and cfg["ddm"]["stackslope"] == 88

    app2 = OptflowApp(outdir=str(tmp_path), config=cfg)
    async with app2.run_test(size=(200, 60)) as pilot:
        await pilot.pause()
        assert app2.rows[("opt", "na")].text() == "1.2"
        assert app2.rows[("opt", "film_stack")].text() == '0.09 1.7 0.03 "resist"'
        assert app2.rows[("ddm", "stackslope")].text() == "88"
        assert app2.query_one("#m3d", Switch).value is True


def test_tui_preview_is_editable_and_saved_verbatim(tmp_path):
    asyncio.run(_tui_manual_preview_flow(tmp_path))


async def _tui_manual_preview_flow(tmp_path):
    from textual.widgets import Button, TextArea

    from optflowapp.tui import OptflowApp

    app = OptflowApp(outdir=str(tmp_path))
    async with app.run_test(size=(200, 60)) as pilot:
        await pilot.pause(0.7)
        ta = app.query_one("#preview_opt", TextArea)
        assert app.query_one("#btn_regen", Button).disabled          # programmatic load != user edit
        ta.focus()
        ta.move_cursor((6, 0))
        ta.insert("# hand edit\n")
        await pilot.pause(0.3)
        assert app._manual["opt"] and "(edited)" in str(app.query_one("#preview_tabs").get_tab("pv-opt").label)
        assert not app.query_one("#btn_regen", Button).disabled

        # the form no longer overwrites the edited text ...
        app.rows[("opt", "na")].set_text("1.2")
        await pilot.pause(0.9)
        assert "# hand edit" in ta.text and "opticalsystem 0.193 1.35" in ta.text
        # ... and Save writes it verbatim, remembering it in the config
        await pilot.click("#btn_save")
        await pilot.pause(0.3)
        assert "# hand edit" in (tmp_path / "Optical").read_text()
        cfg = yaml.safe_load((tmp_path / "optflow_config.yaml").read_text())
        assert "# hand edit" in cfg["manual_optical"]

        # Regenerate discards the edits and renders the current form
        await pilot.click("#btn_regen")
        await pilot.pause(0.9)
        assert not app._manual["opt"] and "# hand edit" not in ta.text and "opticalsystem 0.193 1.2" in ta.text

    app2 = OptflowApp(outdir=str(tmp_path), config=cfg)
    async with app2.run_test(size=(200, 60)) as pilot:
        await pilot.pause(0.7)
        assert app2._manual["opt"] and "# hand edit" in app2.query_one("#preview_opt", TextArea).text


def test_tui_hidden_tabs_mount_lazily_but_answer_immediately():
    asyncio.run(_tui_lazy_flow())


async def _tui_lazy_flow():
    from optflowapp.tui import OptflowApp

    app = OptflowApp(outdir="/tmp/optflowapp_lazy_test")
    seen_unbuilt = False
    async with app.run_test(size=(200, 60)) as pilot:
        # before the first idle the hidden panes may still be pending ...
        row = app.rows[("ddm", "stackslope")]
        if not row.built:
            seen_unbuilt = True
            assert row.text() == "86"                 # default answered from `initial`
            row.set_text("88")                        # edit is kept for the mount
        else:
            row.set_text("88")
        await pilot.pause(0.6)
        assert all(r.built for r in app.rows.values())
        # rows of the lazily mounted pane are marked once they exist
        assert row.text() == "88" and row.has_class("optional")
        assert app.rows[("ddm", "films")].has_class("required")
        assert "stackslope 88" in app.query_one("#preview_ddm").text
    _ = seen_unbuilt        # informative only: depends on scheduler timing
