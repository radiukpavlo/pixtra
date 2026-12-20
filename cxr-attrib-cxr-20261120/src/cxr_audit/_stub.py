"""Uniform marker for stages that are specified but not implemented yet.

Every skeleton function raises :class:`NotImplementedStage` naming the stage of the ADR-0004 stage graph
(``S00``-``S20``) and the SPECIFICATION.md section it will implement. ``tests/conftest.py`` reports such a test
as *skipped* with the stage id, so the acceptance-test skeletons stay green until the stage lands; the CLI exits
with :data:`EXIT_NOT_IMPLEMENTED`.
"""

from __future__ import annotations

import inspect
from typing import NoReturn

EXIT_NOT_IMPLEMENTED = 3


class NotImplementedStage(NotImplementedError):
    """A specified stage (or a building block of it) has no implementation yet."""

    def __init__(self, stage_id: str, what: str, spec_section: str = "") -> None:
        self.stage_id = stage_id
        self.what = what
        self.spec_section = spec_section
        where = f"; SPECIFICATION.md {spec_section}" if spec_section else ""
        super().__init__(f"{stage_id}: {what} is not implemented yet{where}")


def stub(stage_id: str, spec_section: str = "", what: str | None = None) -> NoReturn:
    """Raise :class:`NotImplementedStage` for the calling function (its qualified name is the default ``what``)."""

    if what is None:
        frame = inspect.currentframe()
        caller = frame.f_back if frame is not None else None
        what = caller.f_code.co_qualname if caller is not None else "stage"
    raise NotImplementedStage(stage_id, what, spec_section)
