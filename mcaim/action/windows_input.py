"""Windows input injection.  [CANNOT BE EXECUTED ON THE macOS DEV MACHINE]

This module is importable anywhere but only constructible on Windows -- the
``ctypes.windll`` lookup happens in ``__init__``, not at import time, so the
backend registry and unit tests still work on macOS.

Three things here are load-bearing and are the usual reasons injection
"silently does nothing" against Minecraft:

1. **Scancodes, not virtual key codes.** Minecraft 1.8 uses LWJGL2, which reads
   DirectInput/raw input. ``SendInput`` with ``KEYEVENTF_SCANCODE`` is honoured;
   virtual-key events frequently are not.

2. **Relative mouse motion.** The cursor is grabbed, so absolute cursor moves
   (``pyautogui.moveTo``) do nothing useful. ``MOUSEEVENTF_MOVE`` without
   ``MOUSEEVENTF_ABSOLUTE`` delivers the deltas the game actually reads.

3. **No inter-call sleep.** ``pydirectinput`` applies a global ``PAUSE`` of 0.01s
   per call; ten sub-actions per tick would burn 100ms of a 50ms budget. We
   issue one batched ``SendInput`` call per tick instead.

If raw ``SendInput`` turns out to be filtered, the fallback is the Interception
kernel driver -- swap ``_send`` for an Interception call and nothing above this
file changes. Resolving that is the job of ``scripts/smoke_live.py --inject-only``.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

from .base import InputBackend
from .space import AgentAction

# --- scancodes (set 1) -----------------------------------------------------
SC_W, SC_A, SC_S, SC_D = 0x11, 0x1E, 0x1F, 0x20
SC_SPACE, SC_LCTRL = 0x39, 0x1D

INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_SCANCODE, KEYEVENTF_KEYUP = 0x0008, 0x0002
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010

ULONG_PTR = ctypes.POINTER(wintypes.ULONG)


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUTUNION)]


class WindowsInput(InputBackend):
    """Batched SendInput injector. Windows only."""

    def __init__(self, mouse_scale: float = 1.0) -> None:
        super().__init__()
        try:
            self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        except AttributeError as exc:  # pragma: no cover - macOS/Linux
            raise RuntimeError(
                "WindowsInput requires Windows. Use input_backend='null' "
                "with the synthetic backends for development on macOS."
            ) from exc
        self.mouse_scale = mouse_scale
        self._mouse_residual = [0.0, 0.0]

    # -- key mapping -------------------------------------------------------
    def _key_events(self, action: AgentAction) -> list[tuple[int, bool]]:
        """Edge-triggered (scancode, is_down) pairs for changed keys only."""
        prev, events = self._state, []
        for scan, new, old in (
            (SC_W, action.forward, prev.forward),
            (SC_A, action.left, prev.left),
            (SC_S, action.back, prev.back),
            (SC_D, action.right, prev.right),
            (SC_SPACE, action.jump, prev.jump),
            (SC_LCTRL, action.sprint, prev.sprint),
        ):
            if new != old:
                events.append((scan, new))
        return events

    def _mouse_flags(self, action: AgentAction) -> int:
        prev, flags = self._state, 0
        if action.attack != prev.attack:
            flags |= MOUSEEVENTF_LEFTDOWN if action.attack else MOUSEEVENTF_LEFTUP
        if action.use != prev.use:
            flags |= MOUSEEVENTF_RIGHTDOWN if action.use else MOUSEEVENTF_RIGHTUP
        return flags

    def _quantise(self, dx: float, dy: float) -> tuple[int, int]:
        """Accumulate sub-pixel residual so small deltas are not truncated to 0.

        Without this, every |delta| < 1px rounds to zero and the finest aim bins
        become dead -- silently removing the precision the non-linear bin set
        exists to provide.
        """
        out = []
        for i, v in enumerate((dx * self.mouse_scale, dy * self.mouse_scale)):
            total = self._mouse_residual[i] + v
            whole = int(total)
            self._mouse_residual[i] = total - whole
            out.append(whole)
        return out[0], out[1]

    # -- InputBackend ------------------------------------------------------
    def apply(self, action: AgentAction) -> None:
        key_events = self._key_events(action)
        mouse_flags = self._mouse_flags(action)
        mdx, mdy = self._quantise(action.dx, action.dy)
        if mdx or mdy:
            mouse_flags |= MOUSEEVENTF_MOVE

        inputs: list[_INPUT] = []
        for scan, is_down in key_events:
            flags = KEYEVENTF_SCANCODE | (0 if is_down else KEYEVENTF_KEYUP)
            inputs.append(
                _INPUT(type=INPUT_KEYBOARD,
                       union=_INPUTUNION(ki=_KEYBDINPUT(0, scan, flags, 0, None)))
            )
        if mouse_flags:
            inputs.append(
                _INPUT(type=INPUT_MOUSE,
                       union=_INPUTUNION(mi=_MOUSEINPUT(mdx, mdy, 0, mouse_flags, 0, None)))
            )

        if inputs:
            self._send(inputs)
        self._update_state(action)

    def _send(self, inputs: list[_INPUT]) -> None:
        n = len(inputs)
        arr = (_INPUT * n)(*inputs)
        sent = self._user32.SendInput(n, arr, ctypes.sizeof(_INPUT))
        if sent != n:  # pragma: no cover - Windows only
            raise OSError(
                f"SendInput injected {sent}/{n} events "
                f"(err {ctypes.get_last_error()}). If this is 0, the game is "
                "likely filtering synthetic input -- switch to the Interception driver."
            )

    def release_all(self) -> None:
        neutral = AgentAction()
        try:
            self.apply(neutral)
        finally:
            self._state.__init__()
            self._mouse_residual = [0.0, 0.0]
