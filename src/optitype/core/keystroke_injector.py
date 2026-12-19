"""
OS-Wide Keystroke Injector — OptiType v8.0
==========================================
Allows typing directly into any focused desktop application
(browsers, editors, chat apps, terminals) on Linux (Debian/Ubuntu) & Windows.

Backends auto-detected in order of reliability:
- Windows: Native Win32 SendInput via ctypes (supports full Unicode!)
- Linux (Wayland): wtype -> ydotool -> xdotool (for XWayland apps)
- Linux (X11): xdotool
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess


class KeystrokeInjector:
    """Cross-platform OS-level text/keystroke injector."""

    def __init__(self) -> None:
        self.system = platform.system()
        self.session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()
        self.backend = self._detect_backend()

    def _detect_backend(self) -> str:
        if self.system == "Windows":
            return "win32_sendinput"
        if self.system == "Linux":
            if self.session_type == "wayland":
                if shutil.which("wtype"):
                    return "wtype"
                if shutil.which("ydotool"):
                    return "ydotool"
                if shutil.which("xdotool"):
                    return "xdotool"
            else:
                if shutil.which("xdotool"):
                    return "xdotool"
                if shutil.which("wtype"):
                    return "wtype"
                if shutil.which("ydotool"):
                    return "ydotool"
        return "clipboard_only"

    @property
    def is_available(self) -> bool:
        return self.backend != "clipboard_only"

    @property
    def status_label(self) -> str:
        if self.backend == "win32_sendinput":
            return "OS Typing: Win32 SendInput"
        if self.backend == "wtype":
            return "OS Typing: Wayland (wtype)"
        if self.backend == "ydotool":
            return "OS Typing: Linux (ydotool)"
        if self.backend == "xdotool":
            if self.session_type == "wayland":
                return "OS Typing: xdotool (XWayland)"
            return "OS Typing: X11 (xdotool)"
        return "OS Typing: Clipboard Only"

    def type_text(self, text: str) -> bool:
        """Type Unicode text into the currently focused OS window."""
        if not text:
            return True
        if self.backend == "win32_sendinput":
            return self._win32_send_unicode(text)
        if self.backend == "wtype":
            return self._run(["wtype", "--", text])
        if self.backend == "ydotool":
            return self._run(["ydotool", "type", "--", text])
        if self.backend == "xdotool":
            return self._run(["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", text])
        return False

    def send_backspace(self) -> bool:
        if self.backend == "win32_sendinput":
            return self._win32_send_vk(0x08)
        if self.backend == "wtype":
            return self._run(["wtype", "-k", "BackSpace"])
        if self.backend == "ydotool":
            return self._run(["ydotool", "key", "14:1", "14:0"])
        if self.backend == "xdotool":
            return self._run(["xdotool", "key", "--clearmodifiers", "BackSpace"])
        return False

    def send_enter(self) -> bool:
        if self.backend == "win32_sendinput":
            return self._win32_send_vk(0x0D)
        if self.backend == "wtype":
            return self._run(["wtype", "-k", "Return"])
        if self.backend == "ydotool":
            return self._run(["ydotool", "key", "28:1", "28:0"])
        if self.backend == "xdotool":
            return self._run(["xdotool", "key", "--clearmodifiers", "Return"])
        return False

    @staticmethod
    def _run(cmd: list[str]) -> bool:
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=2, check=False)
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    @staticmethod
    def _build_win32_input_types():
        import ctypes
        from ctypes import wintypes

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", wintypes.WORD),
                ("wScan", wintypes.WORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_void_p),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", wintypes.DWORD),
                ("wParamL", wintypes.WORD),
                ("wParamH", wintypes.WORD),
            ]

        class INPUT(ctypes.Structure):
            class _U(ctypes.Union):
                _fields_ = [
                    ("mi", MOUSEINPUT),
                    ("ki", KEYBDINPUT),
                    ("hi", HARDWAREINPUT),
                ]

            _anonymous_ = ("u",)
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        return ctypes, KEYBDINPUT, INPUT

    @classmethod
    def _win32_send_unicode(cls, text: str) -> bool:
        try:
            ctypes, KEYBDINPUT, INPUT = cls._build_win32_input_types()
            INPUT_KEYBOARD = 1
            KEYEVENTF_UNICODE = 0x0004
            KEYEVENTF_KEYUP = 0x0002

            user32 = ctypes.windll.user32
            for ch in text:
                code = ord(ch)
                inp_down = INPUT(
                    type=INPUT_KEYBOARD,
                    ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE),
                )
                inp_up = INPUT(
                    type=INPUT_KEYBOARD,
                    ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                )
                arr = (INPUT * 2)(inp_down, inp_up)
                user32.SendInput(2, ctypes.byref(arr), ctypes.sizeof(INPUT))
            return True
        except Exception:
            return False

    @classmethod
    def _win32_send_vk(cls, vk_code: int) -> bool:
        try:
            ctypes, KEYBDINPUT, INPUT = cls._build_win32_input_types()
            INPUT_KEYBOARD = 1
            KEYEVENTF_KEYUP = 0x0002

            user32 = ctypes.windll.user32
            arr = (INPUT * 2)(
                INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=vk_code)),
                INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=vk_code, dwFlags=KEYEVENTF_KEYUP)),
            )
            user32.SendInput(2, ctypes.byref(arr), ctypes.sizeof(INPUT))
            return True
        except Exception:
            return False
