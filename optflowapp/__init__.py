"""optflowapp -- optical-model / DDM-library file generator + Textual TUI.

Sub-modules
-----------
``optflowapp.model``
    parameter defaults (22 nm planar, 193i), manual-rule validation and the
    Jinja2 rendering API (:func:`render_optical`, :func:`render_ddm`,
    :func:`write_m3d_set`).
``optflowapp.schema``
    one :class:`~optflowapp.schema.Field` per keyword: label, required
    flag, manual excerpt + page, text parsers.  Drives the TUI.
``optflowapp.tui``
    Textual application (``python -m optflowapp tui``).  Imported lazily so
    the rendering API does not depend on Textual.
``optflowapp.cli``
    ``python -m optflowapp`` sub-commands.
"""

from optflowapp import model, schema
from optflowapp.model import (MASK_PRESETS, ParamError, ddm_defaults, optical_defaults,
                              render_ddm, render_optical, write_m3d_set)

__all__ = [
    "model", "schema", "MASK_PRESETS", "ParamError", "ddm_defaults", "optical_defaults",
    "render_ddm", "render_optical", "write_m3d_set",
]
