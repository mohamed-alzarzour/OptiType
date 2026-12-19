"""
6-Zone Hierarchical Keyboard State Machine — OptiType v8.0
==========================================================
Supports:
- English Frequency (en_frequency)
- English Alphabetical (en_alpha)
- Turkish Frequency (tr_frequency — full Turkish alphabet Ç, Ğ, İ, Ö, Ş, Ü)
- Full 100% gaze-accessible layers: Letters, Shift/Caps, Numbers, Symbols,
  Controls (Space, Delete, Enter, Undo, Copy, Clear), and Live Word Predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

ZONE_ORDER: list[str] = ["TL", "TM", "TR", "BL", "BM", "BR"]

LAYOUT_LABELS: dict[str, str] = {
    "en_frequency": "English (Frequency)",
    "en_alpha": "English (Alphabetical)",
    "tr_frequency": "Türkçe (Frekans)",
}

# Primary letter groups (5 letter groups in TL/TM/TR/BL/BM; BR is Actions/Z/More)
_LAYOUT_GROUPS: dict[str, dict[str, list[str]]] = {
    "en_frequency": {
        "TM": ["e", "t", "a", "o", "i"],
        "TL": ["n", "s", "r", "h", "l"],
        "TR": ["d", "c", "u", "m", "f"],
        "BM": ["p", "g", "w", "y", "b"],
        "BL": ["v", "k", "x", "j", "q"],
        "BR": ["z", "SPC", "DEL", "SHIFT", "MORE"],
    },
    "en_alpha": {
        "TL": ["a", "b", "c", "d", "e"],
        "TM": ["f", "g", "h", "i", "j"],
        "TR": ["k", "l", "m", "n", "o"],
        "BL": ["p", "q", "r", "s", "t"],
        "BM": ["u", "v", "w", "x", "y"],
        "BR": ["z", "SPC", "DEL", "SHIFT", "MORE"],
    },
    "tr_frequency": {
        "TM": ["a", "e", "i", "n", "r"],
        "TL": ["l", "ı", "d", "k", "m"],
        "TR": ["u", "y", "t", "s", "b"],
        "BM": ["o", "ü", "ş", "z", "g"],
        "BL": ["ç", "h", "v", "p", "c"],
        "BR": ["TR+", "SPC", "DEL", "SHIFT", "MORE"],
    },
}

_TR_EXTRA_CHARS: list[str] = ["ğ", "ö", "f", "j", "w"]
_NUMBERS_1: list[str] = ["0", "1", "2", "3", "4"]
_NUMBERS_2: list[str] = ["5", "6", "7", "8", "9"]
_PUNCT_1: list[str] = [".", ",", "?", "!", "SYM2"]
_PUNCT_2: list[str] = ["'", "@", "-", "_", "/"]
_TOOLS: list[str] = ["HOME", "REST", "OVERLAY", "ENTER", "APP"]
_APP_CONTROLS: list[str] = ["UNDO", "COPY", "CLEAR", "LAYOUT", "SPEED"]

_MORE_LABELS: dict[str, tuple[str, str]] = {
    "TL": ("0 – 4", "Digits 0 1 2 3 4"),
    "TM": ("5 – 9", "Digits 5 6 7 8 9"),
    "TR": (". , ? !", "Punctuation & symbols"),
    "BL": ("WORDS", "Complete predicted word"),
    "BM": ("CONTROLS", "Home · Rest · Overlay · Tools"),
    "BR": ("← BACK", "Return to letters"),
}

_SUBCHAR_SUBTITLES: dict[str, str] = {
    "HOME": "Return to Home screen",
    "OVERLAY": "Toggle Desktop Overlay",
    "REST": "Pause gaze safely",
    "LAYOUT": "Switch EN / TR layout",
    "SPEED": "Cycle dwell speed",
    "APP": "Undo · Copy · Clear · Layout",
    "SYM2": "' @ - _ /",
}


@dataclass
class ZoneDisplay:
    zone: str
    title: str
    subtitle: str = ""
    items: list[str] | None = None
    accent: str = "primary"  # primary | success | warning | danger | muted


@dataclass
class KeyEvent:
    """Action emitted when a character or command is selected."""

    kind: str  # "char" | "backspace" | "enter" | "word" | "copy" | "clear" | "undo" | "nav"
    value: str = ""
    text_snapshot: str = ""


class TypingEngine:
    """Pure-Python hierarchical 6-zone gaze typing state machine."""

    def __init__(self, layout_id: str = "en_frequency") -> None:
        self.layout_id = layout_id if layout_id in _LAYOUT_GROUPS else "en_frequency"
        self.typed_text: str = ""
        self._undo_stack: list[str] = []
        self.uppercase: bool = False
        self.caps_lock: bool = False
        self.mode: str = "GROUP"  # GROUP | CHAR | MORE | SUBCHAR | PREDICT
        self.selected_group: str | None = None
        self.sub_chars: list[str] = []
        self.suggestions: list[str] = []

    def set_layout(self, layout_id: str) -> None:
        if layout_id in _LAYOUT_GROUPS:
            self.layout_id = layout_id
            self.reset_navigation()

    def reset_navigation(self) -> None:
        self.mode = "GROUP"
        self.selected_group = None
        self.sub_chars = []

    def set_suggestions(self, suggestions: list[str]) -> None:
        self.suggestions = list(suggestions[:5])

    def _push_undo(self) -> None:
        self._undo_stack.append(self.typed_text)
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)

    def _format_char(self, ch: str) -> str:
        if len(ch) != 1 or not ch.isalpha():
            return ch
        if self.uppercase or self.caps_lock:
            # Handle Turkish dotted/dotless i correctly
            if self.layout_id == "tr_frequency":
                if ch == "i":
                    return "İ"
                if ch == "ı":
                    return "I"
            return ch.upper()
        return ch

    def _display_token(self, tok: str) -> str:
        labels = {
            "SPC": "SPACE",
            "DEL": "⌫ DEL",
            "SHIFT": "⇧ CAPS" if self.caps_lock else ("⇧ SHIFT" if self.uppercase else "⇧ shift"),
            "MORE": "123 / …",
            "TR+": "ğ ö f j w",
            "ENTER": "↵ ENTER",
            "UNDO": "↶ UNDO",
            "COPY": "⎘ COPY",
            "CLEAR": "✕ CLEAR",
            "SYM2": "' @ - _ /",
            "APP": "⚙ MORE",
            "HOME": "⌂ HOME",
            "OVERLAY": "⊞ OVERLAY",
            "REST": "⏸ REST",
            "LAYOUT": "🌐 LAYOUT",
            "SPEED": "⏱ SPEED",
        }
        if tok in labels:
            return labels[tok]
        return self._format_char(tok)

    def get_zone_displays(self) -> dict[str, ZoneDisplay]:
        """Return display data for all 6 zones in the current state."""
        result: dict[str, ZoneDisplay] = {}

        if self.mode == "GROUP":
            groups = _LAYOUT_GROUPS[self.layout_id]
            for z in ZONE_ORDER:
                items = [self._display_token(t) for t in groups[z]]
                accent = "warning" if z == "BR" else "primary"
                result[z] = ZoneDisplay(zone=z, title="", items=items, accent=accent)
            return result

        if self.mode == "CHAR" and self.selected_group:
            chars = _LAYOUT_GROUPS[self.layout_id][self.selected_group]
            for idx, z in enumerate(ZONE_ORDER):
                if idx < len(chars):
                    tok = chars[idx]
                    accent = "success"
                    if tok == "DEL":
                        accent = "danger"
                    elif tok in ("SHIFT", "MORE", "TR+"):
                        accent = "warning"
                    result[z] = ZoneDisplay(zone=z, title=self._display_token(tok), accent=accent)
                else:
                    result[z] = ZoneDisplay(zone=z, title="← BACK", accent="muted")
            return result

        if self.mode == "MORE":
            for z in ZONE_ORDER:
                title, sub = _MORE_LABELS[z]
                if z == "BL" and self.suggestions:
                    sub = " · ".join(self.suggestions[:3])
                accent = "muted" if z == "BR" else ("success" if z == "BL" else "warning")
                result[z] = ZoneDisplay(zone=z, title=title, subtitle=sub, accent=accent)
            return result

        if self.mode == "SUBCHAR":
            for idx, z in enumerate(ZONE_ORDER):
                if idx < len(self.sub_chars):
                    tok = self.sub_chars[idx]
                    if tok == "CLEAR":
                        accent = "danger"
                    elif tok in ("APP", "REST", "SYM2", "SPEED", "LAYOUT"):
                        accent = "warning"
                    elif tok in ("HOME", "OVERLAY"):
                        accent = "primary"
                    else:
                        accent = "success"
                    result[z] = ZoneDisplay(
                        zone=z,
                        title=self._display_token(tok),
                        subtitle=_SUBCHAR_SUBTITLES.get(tok, ""),
                        accent=accent,
                    )
                else:
                    result[z] = ZoneDisplay(zone=z, title="← BACK", accent="muted")
            return result

        if self.mode == "PREDICT":
            for idx, z in enumerate(ZONE_ORDER):
                if idx < len(self.suggestions):
                    result[z] = ZoneDisplay(
                        zone=z,
                        title=self.suggestions[idx],
                        subtitle="Complete word",
                        accent="success",
                    )
                else:
                    result[z] = ZoneDisplay(zone=z, title="← BACK", accent="muted")
            return result

        return result

    def select_zone(self, zone: str) -> KeyEvent:
        """Handle a confirmed dwell selection on `zone` (TL..BR)."""
        if zone not in ZONE_ORDER:
            return KeyEvent("nav", text_snapshot=self.typed_text)

        idx = ZONE_ORDER.index(zone)

        if self.mode == "GROUP":
            self.selected_group = zone
            self.mode = "CHAR"
            return KeyEvent("nav", value=zone, text_snapshot=self.typed_text)

        if self.mode == "CHAR" and self.selected_group:
            chars = _LAYOUT_GROUPS[self.layout_id][self.selected_group]
            if idx >= len(chars):
                self.reset_navigation()
                return KeyEvent("nav", value="BACK", text_snapshot=self.typed_text)
            tok = chars[idx]
            return self._execute_token(tok)

        if self.mode == "MORE":
            if zone == "TL":
                self.sub_chars = list(_NUMBERS_1)
                self.mode = "SUBCHAR"
            elif zone == "TM":
                self.sub_chars = list(_NUMBERS_2)
                self.mode = "SUBCHAR"
            elif zone == "TR":
                self.sub_chars = list(_PUNCT_1)
                self.mode = "SUBCHAR"
            elif zone == "BL":
                if self.suggestions:
                    self.mode = "PREDICT"
                else:
                    self.reset_navigation()
            elif zone == "BM":
                self.sub_chars = list(_TOOLS)
                self.mode = "SUBCHAR"
            else:
                self.reset_navigation()
            return KeyEvent("nav", value=zone, text_snapshot=self.typed_text)

        if self.mode == "SUBCHAR":
            if idx >= len(self.sub_chars):
                self.reset_navigation()
                return KeyEvent("nav", value="BACK", text_snapshot=self.typed_text)
            tok = self.sub_chars[idx]
            return self._execute_token(tok)

        if self.mode == "PREDICT":
            if idx < len(self.suggestions):
                word = self.suggestions[idx]
                self.reset_navigation()
                return self.apply_word(word)
            self.reset_navigation()
            return KeyEvent("nav", value="BACK", text_snapshot=self.typed_text)

        self.reset_navigation()
        return KeyEvent("nav", text_snapshot=self.typed_text)

    def _execute_token(self, tok: str) -> KeyEvent:
        if tok == "MORE":
            self.mode = "MORE"
            self.selected_group = None
            return KeyEvent("nav", value="MORE", text_snapshot=self.typed_text)

        if tok == "TR+":
            self.sub_chars = list(_TR_EXTRA_CHARS)
            self.mode = "SUBCHAR"
            return KeyEvent("nav", value="TR+", text_snapshot=self.typed_text)

        if tok == "SYM2":
            self.sub_chars = list(_PUNCT_2)
            self.mode = "SUBCHAR"
            return KeyEvent("nav", value="SYM2", text_snapshot=self.typed_text)

        if tok == "APP":
            self.sub_chars = list(_APP_CONTROLS)
            self.mode = "SUBCHAR"
            return KeyEvent("nav", value="APP", text_snapshot=self.typed_text)

        if tok in ("HOME", "OVERLAY", "REST", "LAYOUT", "SPEED"):
            self.reset_navigation()
            return KeyEvent("app", value=tok, text_snapshot=self.typed_text)

        if tok == "SHIFT":
            # Cycle: lowercase -> Shift (1 char) -> Caps Lock -> lowercase
            if not self.uppercase and not self.caps_lock:
                self.uppercase = True
            elif self.uppercase and not self.caps_lock:
                self.caps_lock = True
                self.uppercase = False
            else:
                self.caps_lock = False
                self.uppercase = False
            self.reset_navigation()
            return KeyEvent("nav", value="SHIFT", text_snapshot=self.typed_text)

        if tok == "DEL":
            ev = self.backspace()
            self.reset_navigation()
            return ev

        if tok == "SPC":
            self._push_undo()
            self.typed_text += " "
            self.reset_navigation()
            return KeyEvent("char", value=" ", text_snapshot=self.typed_text)

        if tok == "ENTER":
            self._push_undo()
            self.typed_text += "\n"
            self.reset_navigation()
            return KeyEvent("enter", value="\n", text_snapshot=self.typed_text)

        if tok == "UNDO":
            ev = self.undo()
            self.reset_navigation()
            return ev

        if tok == "COPY":
            self.reset_navigation()
            return KeyEvent("copy", value=self.typed_text, text_snapshot=self.typed_text)

        if tok == "CLEAR":
            ev = self.clear()
            self.reset_navigation()
            return ev

        # Regular character
        ch = self._format_char(tok)
        self._push_undo()
        self.typed_text += ch
        if self.uppercase:
            self.uppercase = False
        self.reset_navigation()
        return KeyEvent("char", value=ch, text_snapshot=self.typed_text)

    def apply_word(self, suggestion: str) -> KeyEvent:
        """Apply a word completion to `typed_text`."""
        from optitype.core.predictor import WordPredictor

        self._push_undo()
        new_text, delta = WordPredictor.apply_suggestion(self.typed_text, suggestion)
        self.typed_text = new_text
        if self.uppercase:
            self.uppercase = False
        return KeyEvent("word", value=delta, text_snapshot=self.typed_text)

    def backspace(self) -> KeyEvent:
        if self.typed_text:
            self._push_undo()
            self.typed_text = self.typed_text[:-1]
        return KeyEvent("backspace", value="\b", text_snapshot=self.typed_text)

    def undo(self) -> KeyEvent:
        if self._undo_stack:
            self.typed_text = self._undo_stack.pop()
        return KeyEvent("undo", value=self.typed_text, text_snapshot=self.typed_text)

    def clear(self) -> KeyEvent:
        if self.typed_text:
            self._push_undo()
            self.typed_text = ""
        return KeyEvent("clear", value="", text_snapshot=self.typed_text)
