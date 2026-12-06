"""How unbuilt functionality says so.

A function that is planned but not built raises ``NotImplementedError`` naming the
roadmap milestone that delivers it, and the issue when there is one. It never returns
a zero, an empty frame or any other plausible-looking default: a silently wrong number
is the worst failure this package can have (CLAUDE.md, invariant 11).
"""

from __future__ import annotations

from typing import NoReturn


def planned(milestone: str, what: str, issue: int | None = None) -> NoReturn:
    """Raise ``NotImplementedError`` for ``what``, delivered in ``milestone`` by ``issue``."""
    where = f"norn#{issue}; see ROADMAP.md" if issue is not None else "see ROADMAP.md"
    raise NotImplementedError(
        f"{what} is not built yet: it is delivered in milestone {milestone} ({where})."
    )
