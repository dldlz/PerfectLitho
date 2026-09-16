"""Textual TUI for configuring the optical / DDM model files.

Run with::

    python -m optflowapp tui [--outdir DIR] [--config optflow_config.yaml]

* every parameter of :mod:`optflowapp.schema` gets an input pre-filled with
  the 22 nm reference default; leaving an optional field empty keeps the
  default (or lets the simulator apply its own),
* parameters the manual marks as *required* are highlighted (bold label,
  coloured bar, tinted input) and turn red when empty -- saving is
  refused until they are filled,
* hovering any label / input shows the manual ``Usage`` line, the keyword
  description, the current default and the page reference,
* the filter box narrows the form to matching keywords,
* the right pane previews the rendered file(s) live and shows validation
  messages from :mod:`optflowapp.model`; the previews are editable -- once
  touched by hand they are saved verbatim (and remembered in
  ``optflow_config.yaml``) until *Regenerate* (``Ctrl+G``) re-renders them
  from the form.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.lazy import Lazy
from textual.widgets import (Button, Checkbox, Footer, Header, Input, Label, Select, Static,
                             Switch, TabbedContent, TabPane, TextArea)

from optflowapp import model
from optflowapp.model import GUI_POLARIZATIONS, MASK_PRESETS, POLARIZATION_TAKES_DIRECTION, ParamError
from optflowapp.schema import (DDM_FIELDS, M3D_FIELDS, OPTICAL_FIELDS, Field, coerce, get_path,
                               parse_polarization, sections, set_path, to_text)

DOMAINS = {"opt": OPTICAL_FIELDS, "m3d": M3D_FIELDS, "ddm": DDM_FIELDS}
OPT_NAME, M3D_NAME, DDM_NAME, CFG_NAME = "Optical", "Optical_m3d", "ddm_library.in", "optflow_config.yaml"
DEFAULT_OUTDIR = "optflowapp_out"


def _wid(domain: str, path: str) -> str:
    return f"{domain}--{path.replace('.', '_')}"


def _defaults(domain: str, preset: str = "attpsm_mosi_6pct") -> dict:
    return model.ddm_defaults(preset) if domain == "ddm" else model.optical_defaults()


class PolarizationPicker(Vertical):
    """GUI-style source polarization: tick up to three types, give each a weight.

    Mirrors callout D of the Calibre "Add Source Element" dialog (UNPOLARIZED,
    LINEARX, LINEARY, LINEAR, TE, TM, SPLIT_XY).  ``text()`` returns the
    manual's ``TYPE w [direction]`` string so :func:`parse_polarization` and
    the model see exactly what a hand-written line would contain.
    """

    DEFAULT_WEIGHT = "1"

    def __init__(self, wid: str, initial: str, tooltip: str) -> None:
        super().__init__(id=wid, classes="polpick")
        self._initial, self._tip = initial, tooltip

    def compose(self) -> ComposeResult:
        for kind in GUI_POLARIZATIONS:
            with Horizontal(classes="polrow"):
                cb = Checkbox(kind, id=f"{self.id}__{kind}__on", compact=True)
                cb.tooltip = self._tip
                yield cb
                yield Label("weight", classes="polkey")
                yield Input("", id=f"{self.id}__{kind}__w", placeholder="0-1.0", compact=True, classes="polw",
                            disabled=True)
                if kind in POLARIZATION_TAKES_DIRECTION:
                    yield Label("direction [deg]", classes="polkey")
                    yield Input("", id=f"{self.id}__{kind}__dir", placeholder="0-180", compact=True,
                                classes="polw", disabled=True)

    def on_mount(self) -> None:
        self.set_text(self._initial)

    def _w(self, kind: str, what: str):
        return self.query_one(f"#{self.id}__{kind}__{what}")

    def text(self) -> str:
        parts = []
        for kind in GUI_POLARIZATIONS:
            if not self._w(kind, "on").value:
                continue
            parts += [kind, (self._w(kind, "w").value or "").strip() or self.DEFAULT_WEIGHT]
            if kind in POLARIZATION_TAKES_DIRECTION:
                parts.append((self._w(kind, "dir").value or "").strip() or "0")
        return " ".join(parts)

    def set_text(self, text: str) -> None:
        try:
            terms = parse_polarization(text or "") or []
        except ValueError:
            terms = []
        active: dict[str, list] = {}
        for t in terms:
            kind = {"S": "TE", "P": "TM", "ASML_QUADRANT": "SPLIT_XY"}.get(t[0], t[0])
            active.setdefault(kind, t[1:])          # first term of a type wins
        for kind in GUI_POLARIZATIONS:
            vals = active.get(kind)
            self._w(kind, "on").value = vals is not None
            self._w(kind, "w").value = str(vals[0]) if vals else ""
            if kind in POLARIZATION_TAKES_DIRECTION:
                self._w(kind, "dir").value = str(vals[1]) if vals and len(vals) > 1 else ""

    @on(Checkbox.Changed)
    def _toggled(self, event: Checkbox.Changed) -> None:
        kind = event.control.id.split("__")[1]
        w = self._w(kind, "w")
        if event.value and not w.value.strip():
            w.value = self.DEFAULT_WEIGHT
        w.disabled = not event.value
        if kind in POLARIZATION_TAKES_DIRECTION:
            self._w(kind, "dir").disabled = not event.value


class FieldRow(Horizontal):
    """Label + input + status badge for one :class:`Field`."""

    def __init__(self, domain: str, f: Field, initial: str, default_text: str) -> None:
        super().__init__(classes="row")
        self.domain, self.field_, self.initial, self.default_text = domain, f, initial, default_text

    def compose(self) -> ComposeResult:
        f = self.field_
        tip = f.tooltip(ddm=self.domain == "ddm", default_text=self.default_text or "(empty)")
        lab = Label(f.label, classes="flabel")
        lab.tooltip = tip
        yield lab
        yield Label("", classes="mark")          # coloured bar: required / missing / invalid
        if f.kind == "choice":
            opts = [(c if c else "(default)", c) for c in f.choices]
            w: Any = Select(opts, value=self.initial if self.initial in f.choices else Select.BLANK,
                            allow_blank=("" in f.choices or self.initial not in f.choices),
                            id=_wid(self.domain, f.path), compact=True)
        elif f.kind == "bool":
            w = Switch(value=self.initial == "1", id=_wid(self.domain, f.path))
        elif f.kind == "polarization":
            w = PolarizationPicker(_wid(self.domain, f.path), self.initial, tip)
        elif f.kind == "lines":
            w = TextArea(self.initial, id=_wid(self.domain, f.path), soft_wrap=False, classes="lines",
                         compact=True)
            w.placeholder = f.placeholder
        else:
            w = Input(self.initial, id=_wid(self.domain, f.path), placeholder=f.placeholder or "(default)",
                      compact=True)
        w.tooltip = tip
        yield w
        badge = Label("", classes="badge")
        badge.tooltip = tip
        yield badge

    # -- state -----------------------------------------------------------
    @property
    def built(self) -> bool:
        """False while the row sits in a not-yet-mounted (Lazy) tab pane."""
        return bool(self.children)

    def on_mount(self) -> None:
        if self.domain != "opt":            # lazily mounted pane -> re-mark once it exists
            self.app._lazy_pane_mounted()

    def widget(self):
        return self.query_one(f"#{_wid(self.domain, self.field_.path)}")

    def text(self) -> str:
        if not self.built:
            return self.initial
        w = self.widget()
        if isinstance(w, Select):
            return "" if w.value is Select.BLANK else str(w.value)
        if isinstance(w, Switch):
            return "1" if w.value else ""
        if isinstance(w, (TextArea, PolarizationPicker)):
            return w.text if isinstance(w, TextArea) else w.text()
        return w.value

    def set_text(self, text: str) -> None:
        if not self.built:
            self.initial = text             # picked up by compose() when the pane mounts
            return
        w = self.widget()
        if isinstance(w, Select):
            w.value = text if text in self.field_.choices else Select.BLANK
        elif isinstance(w, Switch):
            w.value = text == "1"
        elif isinstance(w, PolarizationPicker):
            w.set_text(text)
        elif isinstance(w, TextArea):
            w.text = text
        else:
            w.value = text

    def matches(self, needle: str) -> bool:
        if not needle:
            return True
        f = self.field_
        hay = " ".join((f.path, f.label, f.usage, f.help, f.section)).lower()
        return all(tok in hay for tok in needle.lower().split())

    def mark(self, required: bool, missing: bool, error: str | None) -> None:
        if not self.built:
            return                      # marked again after the lazy mount
        state = (required, missing, error)
        if state == getattr(self, "_state", None):
            return                      # nothing changed -> no repaint
        self._state = state
        self.set_class(required, "required")
        self.set_class(not required, "optional")
        self.set_class(missing, "missing")
        self.set_class(bool(error), "invalid")
        self.query_one(".mark", Label).update("▌" if (required or error) else "")
        badge = self.query_one(".badge", Label)
        if error:
            badge.update("invalid")
            badge.tooltip = error
        elif missing:
            badge.update("missing")
        elif required:
            badge.update("required")
        else:
            badge.update("")


class OptflowApp(App):
    """Form-based editor that renders the model files through :mod:`optflowapp.model`."""

    TITLE = "optflowapp - optical model & DDM library configurator"
    SUB_TITLE = "22 nm planar reference: 193i, NA 1.35, annular 0.9/0.7, XY polarized"
    CSS = """
    /* ---- toolbar: one compact line, vertically centred ------------------ */
    #toolbar { height: 3; padding: 0 1; background: $panel; align: left middle; }
    #toolbar Label { padding: 0 1 0 0; color: $text-muted; }
    #toolbar Input, #toolbar Select { background: $boost; margin: 0 2 0 0; }
    #toolbar Input:focus, #toolbar Select:focus { background: $primary 20%; }
    #toolbar #outdir { width: 1fr; min-width: 14; }
    #toolbar #filter { width: 20; }
    #toolbar Select { width: 26; }
    #toolbar Switch { border: none; height: 1; padding: 0 1; margin: 0 2 0 0; background: $boost; }
    #toolbar Button { margin: 0 0 0 1; min-width: 12; }

    /* ---- body ------------------------------------------------------------ */
    #body { height: 1fr; }
    #tabs { width: 3fr; }
    #right { width: 2fr; padding: 0 0 0 1; }
    #status { height: 9; padding: 0 1; border: round $primary; border-title-color: $primary;
              border-title-style: bold; overflow-y: auto; }
    #preview_tabs { height: 1fr; }
    #preview_tabs TextArea { height: 1fr; }

    /* ---- form rows: label | mark | widget | badge ------------------------ */
    .section { margin: 1 0 0 0; padding: 0 1; background: $primary 20%; color: $text; text-style: bold;
               border-left: thick $primary; }
    .section-help { color: $text-muted; text-style: italic; padding: 0 1 0 2; }
    .row { height: auto; padding: 0 1; }
    .row:hover { background: $boost; }
    .row .flabel { width: 34; padding: 0 1 0 0; text-align: right; color: $text-muted; }
    .row .mark { width: 1; }
    .row Input, .row Select { width: 1fr; background: $boost; }
    .row Input:focus, .row Select:focus { background: $primary 20%; }
    .row Switch { border: none; height: 1; padding: 0 1; background: $boost; }
    .row TextArea.lines { width: 1fr; height: 5; background: $boost; }
    .row .polpick { width: 1fr; height: auto; background: $boost; padding: 0 1; }
    .polrow { height: 1; }
    .polrow Checkbox { width: 18; padding: 0; background: transparent; }
    .polrow .polkey { width: auto; padding: 0 1; color: $text-muted; }
    .polrow Input.polw { width: 9; background: $surface; }
    .polrow Input.polw:disabled { color: $text-disabled; }
    .row .badge { width: 9; padding: 0 0 0 1; color: $text-muted; text-style: italic; }
    .row.required .flabel { color: $text; text-style: bold; }
    .row.required .mark, .row.required .badge { color: $warning; }
    .row.required Input, .row.required Select, .row.required TextArea { background-tint: $warning 8%; }
    .row.missing .flabel, .row.missing .mark, .row.missing .badge,
    .row.invalid .mark, .row.invalid .badge { color: $error; text-style: bold; }
    .row.missing Input, .row.missing Select, .row.missing TextArea,
    .row.invalid Input, .row.invalid TextArea { background-tint: $error 25%; }
    .row.filtered-out { display: none; }
    App.only-required .row.optional { display: none; }
    """
    BINDINGS = [
        Binding("ctrl+s", "save", "Save"),
        Binding("ctrl+p", "preview", "Preview"),
        Binding("ctrl+g", "regenerate", "Regenerate"),
        Binding("f2", "toggle_required", "Required only"),
        Binding("ctrl+f", "focus_filter", "Filter"),
        Binding("ctrl+r", "reset", "Reset defaults"),
        Binding("ctrl+t", "cycle_theme", "Theme"),
        Binding("ctrl+q", "quit", "Quit"),
    ]
    THEMES = ("tokyo-night", "nord", "catppuccin-mocha", "gruvbox", "textual-dark")

    def __init__(self, outdir: str = DEFAULT_OUTDIR, config: dict | None = None) -> None:
        super().__init__()
        self.theme = self.THEMES[0]
        self.outdir = outdir
        self.config = config or {}
        self.preset = self.config.get("mask_preset") or "attpsm_mosi_6pct"
        self.rows: dict[tuple[str, str], FieldRow] = {}
        self._timer = None
        # previews edited by hand: {"opt": bool, "ddm": bool}.  While True the
        # form no longer overwrites that preview and Save writes it verbatim.
        self._manual = {"opt": False, "ddm": False}
        self._loaded = {"opt": "", "ddm": ""}      # last text loaded programmatically

    # -- layout ------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(icon="◈")
        with Horizontal(id="toolbar"):
            yield Label("Output dir")
            yield Input(self.outdir, id="outdir", compact=True)
            yield Label("Mask preset")
            yield Select([(v["label"], k) for k, v in MASK_PRESETS.items()], value=self.preset,
                         allow_blank=False, id="preset", compact=True)
            yield Label("Filter")
            yield Input("", id="filter", placeholder="keyword...  ^F", compact=True)
            yield Label("M3D")
            yield Switch(value=bool(self.config.get("m3d", False)), id="m3d")
            yield Label("Required only")
            yield Switch(value=False, id="only_required")
            yield Button("Preview  ^P", id="btn_preview", variant="primary", compact=True)
            yield Button("Regenerate  ^G", id="btn_regen", variant="warning", compact=True, disabled=True)
            yield Button("Save  ^S", id="btn_save", variant="success", compact=True)
            yield Button("Reset  ^R", id="btn_reset", compact=True)
        with Horizontal(id="body"):
            with TabbedContent(id="tabs"):
                with TabPane("Optical file", id="pane-opt"):
                    yield from self._form("opt", "optical")
                # hidden tabs are mounted after the first frame (Textual Lazy):
                # the window appears ~3x sooner, the rows answer from `initial`
                # until they exist
                with TabPane("M3D block (HHA)", id="pane-m3d"):
                    yield from self._form("m3d", "optical", lazy=True)
                with TabPane("DDM library input", id="pane-ddm"):
                    yield from self._form("ddm", "ddm", lazy=True)
            with Vertical(id="right"):
                status = Static("", id="status")
                status.border_title = "Status"
                yield status
                with TabbedContent(id="preview_tabs"):
                    with TabPane("Optical preview", id="pv-opt"):
                        ta = TextArea("", id="preview_opt", soft_wrap=False, show_line_numbers=True,
                                      compact=True)
                        ta.tooltip = ("Rendered from the form.  You can edit the text directly: the file is "
                                      "then saved exactly as shown and the form stops overwriting it until "
                                      "you press Regenerate (^G).")
                        yield ta
                    with TabPane("DDM input preview", id="pv-ddm"):
                        ta = TextArea("", id="preview_ddm", soft_wrap=False, show_line_numbers=True,
                                      compact=True)
                        ta.tooltip = ("Rendered from the form.  Editable: manual text is saved as-is until "
                                      "Regenerate (^G).")
                        yield ta
        yield Footer()

    def _form(self, domain: str, cfg_key: str, lazy: bool = False):
        fields = DOMAINS[domain]
        defaults = _defaults(domain, self.preset)
        overrides = self.config.get(cfg_key) or {}
        scroll = VerticalScroll()
        with (Lazy(scroll) if lazy else scroll):
            for sec in sections(fields):
                n_req = sum(1 for f in fields if f.section == sec and f.required is True)
                n_all = sum(1 for f in fields if f.section == sec)
                yield Static(f"{sec}  [dim]{n_all} keywords, {n_req} required[/]", classes="section")
                if _SECTION_HELP.get(sec):
                    yield Static(_SECTION_HELP[sec], classes="section-help")
                for f in fields:
                    if f.section != sec:
                        continue
                    dflt = get_path(defaults, f.path)
                    val = get_path(overrides, f.path, dflt)
                    row = FieldRow(domain, f, to_text(f, val), to_text(f, dflt))
                    self.rows[(domain, f.path)] = row
                    yield row

    def on_mount(self) -> None:
        self._refresh(render=True)
        # hand-edited previews saved in a previous session
        for key, sel in (("opt", "#preview_opt"), ("ddm", "#preview_ddm")):
            text = self.config.get(f"manual_{'optical' if key == 'opt' else 'ddm'}")
            if text:
                self._set_preview(sel, text, force=True)
                self._set_manual(key, True)

    # -- collect -----------------------------------------------------------
    def _collect(self, domain: str):
        """-> (override tree, flat values, missing paths, {path: parse error})."""
        tree: dict = {}
        flat: dict = {}
        errors: dict[str, str] = {}
        for (dom, path), row in self.rows.items():
            if dom != domain:
                continue
            try:
                val = coerce(row.field_, row.text())
            except (ValueError, TypeError) as exc:
                errors[path] = str(exc)
                val = None
            flat[path] = val
        missing = []
        for (dom, path), row in self.rows.items():
            if dom != domain:
                continue
            f = row.field_
            req = f.is_required(flat)
            val = flat[path]
            empty = val is None or (isinstance(val, (list, dict, str)) and not val)
            if req and empty:
                missing.append(path)
            row.mark(req, req and empty, errors.get(path))
            if not empty and val is not None:
                set_path(tree, path, val)
        return tree, flat, missing, errors

    def _optical_overrides(self, m3d: bool):
        tree, _, missing, errors = self._collect("opt")
        t2, _, m2, e2 = self._collect("m3d")     # always collect so rows get marked
        if m3d:
            tree = model.deep_update(tree, t2)
            missing += m2
            errors.update(e2)
        # an emptied source polarization must override the default (which is polarized)
        if "polarization" not in tree.get("illumination", {}):
            tree.setdefault("illumination", {})["polarization"] = []
        return tree, missing, errors

    def _required_stats(self, m3d: bool) -> str:
        doms = ["opt"] + (["m3d", "ddm"] if m3d else [])
        total = filled = 0
        for (dom, _p), row in self.rows.items():
            if dom in doms and row.has_class("required"):
                total += 1
                filled += not row.has_class("missing")
        return f"required {filled}/{total} filled"

    # -- actions -----------------------------------------------------------
    def _refresh(self, render: bool) -> None:
        m3d = self.query_one("#m3d", Switch).value
        opt, missing, errors = self._optical_overrides(m3d)
        ddm, _, dmissing, derrors = self._collect("ddm")
        if m3d:
            missing += [f"ddm:{p}" for p in dmissing]
            errors.update({f"ddm:{k}": v for k, v in derrors.items()})
        status = [f"[dim]{self._required_stats(m3d)}   ·   [$warning]▌[/] required  [$error]▌[/] missing / invalid[/]"]
        status += self._manual_status()
        if missing:
            status.append(f"[bold $error]✗ Missing required ({len(missing)}):[/] " + ", ".join(missing))
        if errors:
            status.append("[bold $error]✗ Invalid input:[/] " + "; ".join(f"{k}: {v}" for k, v in errors.items()))
        if not render:
            self.query_one("#status", Static).update("\n".join(status))
            return
        opt_text = ddm_text = ""
        try:
            # problems in a hand-edited part do not block rendering the other part
            blocking = [p for p in missing if not (self._manual["opt"] and not p.startswith("ddm:"))
                        and not (self._manual["ddm"] and p.startswith("ddm:"))]
            blocking += [k for k in errors if not (self._manual["opt"] and not k.startswith("ddm:"))
                         and not (self._manual["ddm"] and k.startswith("ddm:"))]
            if blocking:
                raise ParamError("fill the required fields / fix invalid input first")
            warns = []
            if not self._manual["opt"]:
                warns = model.validate_optical(model.prepare_optical(opt, m3d=m3d), m3d=m3d)
                opt_text = model.render_optical(opt, m3d=m3d)
            ddm = dict(ddm)
            ddm.setdefault("illumination", M3D_NAME)
            try:
                ddm_text = model.render_ddm(ddm, preset=self.preset)
            except ParamError as exc:
                if m3d:
                    raise
                ddm_text = f"# DDM input not valid yet:\n# {exc}\n"
            status.insert(0, "[bold $success]✓ OK[/]  " + (f"{M3D_NAME} + {DDM_NAME}" if m3d else OPT_NAME)
                          + "  [dim]-> ready to save[/]")
            if warns:
                status.append("[bold $warning]! Warnings:[/] " + "; ".join(warns))
        except ParamError as exc:
            status.append("[bold $error]✗ Validation failed:[/]\n" + str(exc))
        except Exception as exc:  # template / parse problems
            status.append(f"[bold $error]✗ {type(exc).__name__}:[/] {exc}")
        self.query_one("#status", Static).update("\n".join(status))
        if opt_text:
            self._set_preview("#preview_opt", opt_text)
        if ddm_text:
            self._set_preview("#preview_ddm", ddm_text)

    def _set_preview(self, selector: str, text: str, *, force: bool = False) -> None:
        """Reload a preview only when it changed, keeping the scroll position.

        A preview the user has edited by hand is left alone unless *force*.
        """
        key = "opt" if selector == "#preview_opt" else "ddm"
        if self._manual[key] and not force:
            return
        ta = self.query_one(selector, TextArea)
        if ta.text == text:
            return
        x, y = ta.scroll_offset
        self._loaded[key] = text
        ta.load_text(text)
        ta.scroll_to(x, y, animate=False)

    def _set_manual(self, key: str, on: bool) -> None:
        if self._manual[key] == on:
            return
        self._manual[key] = on
        tabs = self.query_one("#preview_tabs", TabbedContent)
        base = "Optical preview" if key == "opt" else "DDM input preview"
        tabs.get_tab(f"pv-{key}").label = f"{base} (edited)" if on else base
        self.query_one("#btn_regen", Button).disabled = not any(self._manual.values())

    @on(TextArea.Changed, "#preview_opt, #preview_ddm")
    def _preview_edited(self, event: TextArea.Changed) -> None:
        key = "opt" if event.control.id == "preview_opt" else "ddm"
        # TextArea.Changed is delivered asynchronously, so a flag around load_text()
        # would not work: compare with the text we loaded ourselves instead.
        if event.control.text == self._loaded[key]:
            return                          # programmatic load, not a user edit
        if not self._manual[key]:
            self._set_manual(key, True)
            self._refresh(render=False)     # status line: "edited by hand"

    def _manual_status(self) -> list[str]:
        out = []
        for key, name in (("opt", "optical file"), ("ddm", "DDM input")):
            if self._manual[key]:
                out.append(f"[bold $warning]✎ {name} preview edited by hand[/] -- saved verbatim, form "
                           "changes no longer overwrite it; Regenerate (^G) discards the edits")
        return out

    @on(Button.Pressed, "#btn_regen")
    def action_regenerate(self) -> None:
        """Discard manual preview edits and render from the form again."""
        if not any(self._manual.values()):
            return
        for key in ("opt", "ddm"):
            self._set_manual(key, False)
        self._refresh(render=True)
        self.notify("Previews regenerated from the form")

    RENDER_DEBOUNCE = 0.2   # s between the last keystroke and the preview render

    def _schedule(self) -> None:
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.set_timer(self.RENDER_DEBOUNCE, lambda: self._refresh(render=True))

    def _lazy_pane_mounted(self) -> None:
        """Called by every row of a lazily mounted pane; coalesced into one refresh."""
        t = getattr(self, "_lazy_timer", None)
        if t is not None:
            t.stop()
        self._lazy_timer = self.set_timer(0.05, lambda: self._refresh(render=False))

    @on(Input.Changed)
    @on(Select.Changed)
    @on(TextArea.Changed)
    @on(Checkbox.Changed)
    def _changed(self, event) -> None:
        # Only react to the form widgets.  In particular the read-only preview
        # TextAreas post Changed when their text is loaded programmatically;
        # reacting to that would re-render every 0.5 s forever (flicker).
        wid = getattr(event.control, "id", None) or ""
        if not wid.startswith(tuple(f"{d}--" for d in DOMAINS)):
            return
        self._refresh(render=False)
        self._schedule()

    @on(Input.Changed, "#filter")
    def _filter_changed(self, event: Input.Changed) -> None:
        needle = event.value.strip()
        for row in self.rows.values():
            row.set_class(not row.matches(needle), "filtered-out")

    @on(Select.Changed, "#preset")
    def _preset_changed(self, event: Select.Changed) -> None:
        if event.value is Select.BLANK or event.value == self.preset:
            return
        self.preset = str(event.value)
        defaults = model.ddm_defaults(self.preset)
        for path in ("name", "comment", "substrate.n", "films"):
            row = self.rows.get(("ddm", path))
            if row is not None:
                row.set_text(to_text(row.field_, get_path(defaults, path)))
        self.notify(f"Mask preset applied: {MASK_PRESETS[self.preset]['label']}")
        self._refresh(render=True)

    @on(Switch.Changed, "#m3d")
    def _m3d_toggled(self, _event) -> None:
        self._refresh(render=True)

    @on(Switch.Changed, "#only_required")
    def _only_required(self, event: Switch.Changed) -> None:
        self.set_class(event.value, "only-required")

    @on(Switch.Changed)
    def _any_switch(self, event: Switch.Changed) -> None:
        if event.control.id not in ("m3d", "only_required"):
            self._schedule()

    @on(Button.Pressed, "#btn_preview")
    def action_preview(self) -> None:
        self._refresh(render=True)

    def action_focus_filter(self) -> None:
        self.query_one("#filter", Input).focus()

    @on(Button.Pressed, "#btn_reset")
    def action_reset(self) -> None:
        for (dom, path), row in self.rows.items():
            row.set_text(to_text(row.field_, get_path(_defaults(dom, self.preset), path)))
        for key in ("opt", "ddm"):
            self._set_manual(key, False)
        self._refresh(render=True)
        self.notify("Defaults restored (22 nm planar reference)")

    def _jump_to_first_problem(self) -> None:
        """Activate the tab of the first missing / invalid row and focus it."""
        for (dom, _path), row in self.rows.items():
            if row.built and (row.has_class("missing") or row.has_class("invalid")):
                self.query_one("#tabs", TabbedContent).active = f"pane-{dom}"
                row.scroll_visible()
                w = row.widget()
                if isinstance(w, PolarizationPicker):
                    w = w.query(Checkbox).first()
                w.focus()
                return

    def action_toggle_required(self) -> None:
        sw = self.query_one("#only_required", Switch)
        sw.value = not sw.value

    def action_cycle_theme(self) -> None:
        i = self.THEMES.index(self.theme) if self.theme in self.THEMES else -1
        self.theme = self.THEMES[(i + 1) % len(self.THEMES)]
        self.notify(f"Theme: {self.theme}", timeout=2)

    @on(Button.Pressed, "#btn_save")
    def action_save(self) -> None:
        outdir = self.query_one("#outdir", Input).value or DEFAULT_OUTDIR
        m3d = self.query_one("#m3d", Switch).value
        opt, missing, errors = self._optical_overrides(m3d)
        ddm, _, dmissing, derrors = self._collect("ddm")
        # a hand-edited preview is written verbatim, so its form problems do not block saving
        if self._manual["opt"]:
            missing = [p for p in missing if p.startswith("ddm:")]
            errors = {k: v for k, v in errors.items() if k.startswith("ddm:")}
        if m3d and not self._manual["ddm"]:
            missing += dmissing
            errors.update(derrors)
        if missing or errors:
            self._refresh(render=True)
            self.notify("Required fields missing or invalid input -- nothing saved", severity="error")
            self._jump_to_first_problem()
            return
        try:
            os.makedirs(outdir, exist_ok=True)
            written = []
            opt_text = (self.query_one("#preview_opt", TextArea).text if self._manual["opt"]
                        else model.render_optical(opt, m3d=m3d))
            p = os.path.join(outdir, M3D_NAME if m3d else OPT_NAME)
            with open(p, "w") as fh:
                fh.write(opt_text if opt_text.endswith("\n") else opt_text + "\n")
            written.append(p)
            ddm = dict(ddm)
            ddm.setdefault("illumination", M3D_NAME)
            if m3d:
                ddm_text = (self.query_one("#preview_ddm", TextArea).text if self._manual["ddm"]
                            else model.render_ddm(ddm, preset=self.preset))
                p = os.path.join(outdir, DDM_NAME)
                with open(p, "w") as fh:
                    fh.write(ddm_text if ddm_text.endswith("\n") else ddm_text + "\n")
                written.append(p)
            cfg = os.path.join(outdir, CFG_NAME)
            data = {"m3d": m3d, "mask_preset": self.preset, "optical": opt, "ddm": ddm}
            if self._manual["opt"]:
                data["manual_optical"] = opt_text
            if self._manual["ddm"]:
                data["manual_ddm"] = self.query_one("#preview_ddm", TextArea).text
            with open(cfg, "w") as fh:
                import yaml
                yaml.safe_dump(_plain(data), fh, sort_keys=False, allow_unicode=True)
            written.append(cfg)
        except ParamError as exc:
            self.query_one("#status", Static).update("[bold $error]✗ Validation failed:[/]\n" + str(exc))
            self.notify("Validation failed -- nothing saved", severity="error")
            return
        self._refresh(render=True)
        self.notify("Written:\n" + "\n".join(written), title="Saved", timeout=6)


_SECTION_HELP = {
    "Exposure system": "opticalsystem / magnification / ambient / vectormodelflag. The coloured bar marks fields "
                       "the manual requires; empty optional fields keep the default.",
    "Illumination source": "illumtype decides what is required: annular / pole sources need sigma_in, QUASAR and "
                           "ASML_* need illumangle, COMPOSITE uses primitive lines and ignores sigma. Profile "
                           "(SHARP / ERF / MAP, GUI suggests ERF) and the ticked polarization types follow the "
                           "'Add Source Element' dialog; ERF needs its d-parameters. Profile / polarization only "
                           "exist on COMPOSITE primitives, so a simple source using them is written as a "
                           "one-primitive COMPOSITE.",
    "Projection pupil": "Aberrations, apodization, polarizing pupil, pellicle. All optional.",
    "Focus": "beamfocus and defocuslevels are required; imageplanes / focusblur are optional (any sub-field enables them).",
    "Wafer film stack": "All optional. film: top film first; empty film list = aerial image in the ambient medium. "
                        "substrate N K takes exactly two numbers (set both or neither); the manual only needs it "
                        "for vector / thin-film scalar models.",
    "SOCS kernels": "approxorder / hoodpix / kerngrid are required; hoodpix / kerngrid must be an even integer.",
    "TCC engine": "rapidTCC only: convergence_tolerance / pupilSampling / rapidTCC_uf; TCCcalc only: TCCcalc_integorder.",
    "Image post-processing": "imagediffusion sigma < 0.2 um and <= 0.25 hoodpix.",
    "Misc": "skipModelHeader / model1D and the header comment.",
    "M3D (HHA + DDM)": "Written only when the M3D switch is on. hha 1 + ddm_model full + hha_sectorization are "
                       "required for the M3D optical file.",
    "DDM basics": "masksim input (make_ddm_edge_library). All lengths are mask-level (4X) micrometres. "
                  "illumination is pointed at Optical_m3d on save.",
    "Mask stack (4X dimensions)": "substrate n and at least one film are required; films run from the substrate "
                                  "upwards. stackslope 86 is the manual's best practice. Use the Mask preset "
                                  "selector for 6 % att-PSM (MoSi) or binary Cr/CrO. att-PSM: the 180 deg "
                                  "phase is in the MoSi film -- keep substrate phasedepth empty (or the "
                                  "measured quartz over-etch only); phasedepth 180 is for alt-PSM / chromeless.",
    "Output libraries": "At least one of bright_outputfile / dark_outputfile.",
    "Cross-talk signals": "Opposing-edge cross-talk library (DUV default all + range auto). auto forbids stepsize.",
    "Corner signals": "chopped / rounded need corner_range.",
}


def _plain(obj):
    """Tuples -> lists recursively (YAML safe_dump friendliness)."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m optflowapp tui",
                                 description="Textual UI for the optical / DDM parameter files.")
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR, help="directory the files are written to")
    ap.add_argument("--config", help="optflow_config.yaml written by a previous session")
    a = ap.parse_args(argv)
    cfg = {}
    if a.config:
        import yaml
        with open(a.config) as fh:
            cfg = yaml.safe_load(fh) or {}
    OptflowApp(outdir=a.outdir, config=cfg).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
