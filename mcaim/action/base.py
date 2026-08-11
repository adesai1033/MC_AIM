"""Input injection interface.

Split out so the Windows-only injector is the *only* untested surface when the
project moves to the training box. Everything above this line runs on macOS.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import InputState
from .space import AgentAction


class InputBackend(ABC):
    """Applies a decoded action to the game and tracks held-input state.

    Implementations must be *edge-triggered* on key state: only send keydown
    for keys that were up and are now down, and keyup for the reverse. Sending
    keydown every tick produces auto-repeat and breaks sprint/charge.
    """

    def __init__(self) -> None:
        self._state = InputState()

    @property
    def state(self) -> InputState:
        return self._state

    @abstractmethod
    def apply(self, action: AgentAction) -> None:
        """Inject the action. Must update ``self._state``."""

    @abstractmethod
    def release_all(self) -> None:
        """Release every held key/button. Called on reset and shutdown.

        Critical for safety: without this, an exception mid-episode leaves keys
        physically held down in the user's session.
        """

    def close(self) -> None:
        self.release_all()

    def _update_state(self, action: AgentAction) -> bool:
        """Update held state and charge counter. Returns True if this is a release."""
        was_using = self._state.use
        self._state.forward = action.forward
        self._state.back = action.back
        self._state.left = action.left
        self._state.right = action.right
        self._state.jump = action.jump
        self._state.sprint = action.sprint
        self._state.attack = action.attack
        self._state.use = action.use

        released = was_using and not action.use
        if action.use:
            self._state.charge_ticks += 1
        elif released:
            pass  # caller reads charge_ticks before we clear it
        if not action.use and not released:
            self._state.charge_ticks = 0
        return released

    def clear_charge(self) -> None:
        self._state.charge_ticks = 0
