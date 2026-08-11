"""No-op injector that records every action for assertion in tests."""

from __future__ import annotations

from ..types import now_ns
from .base import InputBackend
from .space import AgentAction


class NullInput(InputBackend):
    """Records actions instead of injecting them.

    Used by the synthetic smoke test and by every unit test, so the full env
    loop is exercisable with no game and no OS input permissions.
    """

    def __init__(self, world=None, keep_history: bool = True) -> None:
        super().__init__()
        self.history: list[tuple[int, AgentAction]] = []
        self.keep_history = keep_history
        self._world = world  # optional SyntheticWorld to drive

    def apply(self, action: AgentAction) -> None:
        released = self._update_state(action)
        if self.keep_history:
            self.history.append((now_ns(), action))
        if self._world is not None:
            self._world.apply_action(action, released=released,
                                     charge_ticks=self._state.charge_ticks)

    def release_all(self) -> None:
        self._state.__init__()  # reset to all-false, charge 0

    @property
    def last(self) -> AgentAction | None:
        return self.history[-1][1] if self.history else None
