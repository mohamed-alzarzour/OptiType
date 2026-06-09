"""
UI Theme — OptiType
============================================
PIL-based text rendering with TrueType fonts.
Zero-margin, edge-aligned visual system.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import subprocess

# ==============================================================================
# Colors (BGR for OpenCV, RGB for PIL)
# ==============================================================================
# OpenCV uses BGR
BG_DARK    = (12, 12, 18)
BG         = (18, 18, 26)
PANEL      = (22, 22, 32)
CARD       = (28, 30, 40)
CARD_HOVER = (35, 42, 56)
SURFACE    = (40, 42, 54)
BORDER     = (48, 50, 64)
BORDER_LT  = (60, 62, 78)

TEXT       = (230, 232, 240)
TEXT_SEC   = (170, 174, 188)
DIM        = (100, 104, 122)
MUTED      = (60, 62, 78)

ACCENT     = (230, 180, 40)     # Cyan-ish
ACCENT_DIM = (100, 80, 20)
GREEN      = (100, 210, 130)
GREEN_DIM  = (50, 100, 60)
YELLOW     = (70, 200, 240)     # Amber in BGR
RED        = (70, 70, 220)
RED_DIM    = (40, 40, 120)
WHITE      = (255, 255, 255)
BLACK      = (0, 0, 0)


def _bgr_to_rgb(color):
    """Convert BGR tuple to RGB tuple for PIL."""
    return (color[2], color[1], color[0])


# ==============================================================================
# Font System
# ==============================================================================
_FONT_PATHS = {
    'regular': None,
    'bold': None,
    'mono': None,
}

from paths import APP_DIR as _THEME_APP_DIR

def _find_fonts():
    """Locate TTF fonts: bundled first, then system (Linux + Windows)."""
    search = [
        # Bundled fonts (always available in packaged app)
        (os.path.join(_THEME_APP_DIR, 'assets', 'fonts', 'regular.ttf'), 'regular'),
        (os.path.join(_THEME_APP_DIR, 'assets', 'fonts', 'bold.ttf'), 'bold'),
        (os.path.join(_THEME_APP_DIR, 'assets', 'fonts', 'mono.ttf'), 'mono'),
        # Linux system fonts
        ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'regular'),
        ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 'bold'),
        ('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 'mono'),
        ('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', 'regular'),
        ('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf', 'bold'),
        ('/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf', 'mono'),
        # Windows system fonts
        ('C:/Windows/Fonts/segoeui.ttf', 'regular'),
        ('C:/Windows/Fonts/segoeuib.ttf', 'bold'),
        ('C:/Windows/Fonts/consola.ttf', 'mono'),
        ('C:/Windows/Fonts/arial.ttf', 'regular'),
        ('C:/Windows/Fonts/arialbd.ttf', 'bold'),
        ('C:/Windows/Fonts/cour.ttf', 'mono'),
    ]
    for path, style in search:
        if os.path.exists(path) and _FONT_PATHS[style] is None:
            _FONT_PATHS[style] = path

_find_fonts()

_FONT_CACHE = {}

def get_font(size, bold=False, mono=False):
    """Get a PIL ImageFont at the given size."""
    key = (size, bold, mono)
    if key not in _FONT_CACHE:
        if mono and _FONT_PATHS['mono']:
            path = _FONT_PATHS['mono']
        elif bold and _FONT_PATHS['bold']:
            path = _FONT_PATHS['bold']
        elif _FONT_PATHS['regular']:
            path = _FONT_PATHS['regular']
        else:
            _FONT_CACHE[key] = ImageFont.load_default()
            return _FONT_CACHE[key]
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


# ==============================================================================
# Canvas: PIL <-> OpenCV bridge
# ==============================================================================
class Canvas:
    """
    Rendering surface that uses PIL for text and OpenCV for shapes.
    PIL handles text (crisp TrueType), OpenCV handles shapes.
    Sync logic ensures both stay in sync without overwriting each other.
    """
    def __init__(self, w, h, bg=None):
        self.w = w
        self.h = h
        bg_color = bg or BG_DARK
        self.cv_img = np.full((h, w, 3), bg_color, dtype=np.uint8)
        self._pil_img = None
        self._draw = None
        self._pil_stale = True       # PIL needs refresh from CV
        self._pil_has_changes = False # PIL has text drawn that needs flushing to CV

    def _ensure_pil(self):
        """Make sure PIL image reflects the current CV state."""
        if self._pil_stale:
            rgb = cv2.cvtColor(self.cv_img, cv2.COLOR_BGR2RGB)
            self._pil_img = Image.fromarray(rgb)
            self._draw = ImageDraw.Draw(self._pil_img)
            self._pil_stale = False
            self._pil_has_changes = False

    def _flush_pil(self):
        """Push pending PIL text draws to CV image, then invalidate PIL."""
        if self._pil_has_changes and self._pil_img is not None:
            self.cv_img = cv2.cvtColor(np.array(self._pil_img), cv2.COLOR_RGB2BGR)
            self._pil_has_changes = False
        self._pil_stale = True

    def get_image(self):
        """Get the final OpenCV BGR image with all changes."""
        self._flush_pil()
        return self.cv_img

    # ── Text rendering (PIL) ──
    def text(self, x, y, text, color=TEXT, size=14, bold=False, mono=False, anchor='lt'):
        """
        Draw text with PIL TrueType font.
        anchor: 'lt'=left-top, 'ct'=center-top, 'rt'=right-top,
                'lm'=left-middle, 'mm'=center-middle, 'rm'=right-middle
        """
        self._ensure_pil()
        font = get_font(size, bold=bold, mono=mono)
        rgb_color = _bgr_to_rgb(color)
        self._draw.text((x, y), text, fill=rgb_color, font=font, anchor=anchor)
        self._pil_has_changes = True

    def text_size(self, text, size=14, bold=False, mono=False):
        """Get text bounding box size."""
        font = get_font(size, bold=bold, mono=mono)
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    # ── Shape rendering (OpenCV) ──
    def rect(self, x, y, w, h, color, thickness=-1):
        """Draw a rectangle."""
        self._flush_pil()
        if thickness == -1:
            cv2.rectangle(self.cv_img, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.rectangle(self.cv_img, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)

    def rounded_rect(self, x, y, w, h, color, radius=8, thickness=-1):
        """Draw a rounded rectangle."""
        self._flush_pil()
        _rounded_rect_cv(self.cv_img, x, y, w, h, color, radius, thickness)

    def line(self, x1, y1, x2, y2, color, thickness=1):
        """Draw a line."""
        self._flush_pil()
        cv2.line(self.cv_img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    def circle(self, cx, cy, radius, color, thickness=-1):
        """Draw a circle."""
        self._flush_pil()
        cv2.circle(self.cv_img, (cx, cy), radius, color, thickness, cv2.LINE_AA)

    def gradient_h(self, x, y, w, h, color1, color2):
        """Horizontal gradient."""
        self._flush_pil()
        if w <= 0 or h <= 0:
            return
        for i in range(w):
            t = i / max(w - 1, 1)
            c = tuple(int(color1[j] + (color2[j] - color1[j]) * t) for j in range(3))
            cv2.line(self.cv_img, (x + i, y), (x + i, y + h - 1), c, 1)

    def blit(self, img, x, y):
        """Paste an OpenCV image at position."""
        self._flush_pil()
        h, w = img.shape[:2]
        if x + w > self.w:
            w = self.w - x
        if y + h > self.h:
            h = self.h - y
        if w <= 0 or h <= 0:
            return
        self.cv_img[y:y+h, x:x+w] = img[:h, :w]

    def progress_bar(self, x, y, w, h, value, max_val=1.0, color=ACCENT, bg=CARD):
        """Draw a progress bar."""
        self.rounded_rect(x, y, w, h, bg, radius=h // 2)
        fill = max(0, min(1, value / max_val)) if max_val > 0 else 0
        fw = int(w * fill)
        if fw > 2:
            self.rounded_rect(x, y, fw, h, color, radius=h // 2)
        self.rounded_rect(x, y, w, h, BORDER, radius=h // 2, thickness=1)


def _rounded_rect_cv(img, x, y, w, h, color, radius=8, thickness=-1):
    """OpenCV rounded rectangle implementation."""
    if w <= 0 or h <= 0:
        return
    radius = min(radius, w // 2, h // 2)
    if thickness == -1:
        cv2.rectangle(img, (x + radius, y), (x + w - radius, y + h), color, -1)
        cv2.rectangle(img, (x, y + radius), (x + w, y + h - radius), color, -1)
        for cx, cy in [(x + radius, y + radius), (x + w - radius, y + radius),
                        (x + radius, y + h - radius), (x + w - radius, y + h - radius)]:
            cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)
    else:
        pts = [(x + radius, y), (x + w - radius, y), (x + w, y + radius), (x + w, y + h - radius),
               (x + w - radius, y + h), (x + radius, y + h), (x, y + h - radius), (x, y + radius)]
        for i in range(0, len(pts), 2):
            cv2.line(img, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)
        corners = [(x + w - radius, y + radius, -90), (x + w - radius, y + h - radius, 0),
                    (x + radius, y + h - radius, 90), (x + radius, y + radius, 180)]
        for cx, cy, start in corners:
            cv2.ellipse(img, (cx, cy), (radius, radius), 0, start, start + 90,
                       color, thickness, cv2.LINE_AA)


# ==============================================================================
# Screen utilities
# ==============================================================================
def get_screen_size():
    try:
        r = subprocess.run(['xdpyinfo'], capture_output=True, text=True, timeout=2)
        for line in r.stdout.split('\n'):
            if 'dimensions:' in line:
                parts = line.strip().split()[1].split('x')
                return int(parts[0]), int(parts[1])
    except:
        pass
    return 1366, 768


_icon_set_for = set()  # Track which windows already have icons

def make_fullscreen(name):
    sw, sh = get_screen_size()
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    # Set icon in background thread (delayed) to avoid visual artifacts
    if name not in _icon_set_for:
        _icon_set_for.add(name)
        import threading
        def _delayed_icon():
            import time
            time.sleep(0.3)  # Let the window render first
            set_window_icon(name)
        threading.Thread(target=_delayed_icon, daemon=True).start()
    return sw, sh


def set_window_icon(window_name):
    """
    Set the window icon to the app logo.
    Works on Linux (X11/XWayland) and Windows.
    """
    import platform

    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'assets', 'logo.png')
    if not os.path.exists(logo_path):
        return

    if platform.system() == 'Linux':
        _set_icon_linux(window_name, logo_path)
    elif platform.system() == 'Windows':
        _set_icon_windows(window_name, logo_path)


def _set_icon_linux(window_name, logo_path):
    """Set window icon on Linux using _NET_WM_ICON X11 property."""
    try:
        import struct

        # Load and resize icon to 64x64 RGBA
        icon = Image.open(logo_path).convert('RGBA').resize((64, 64),
                                                             Image.LANCZOS)
        w, h = icon.size
        pixels = list(icon.getdata())

        # Build _NET_WM_ICON data: [width, height, ARGB pixels...]
        icon_data = [w, h]
        for r, g, b, a in pixels:
            icon_data.append((a << 24) | (r << 16) | (g << 8) | b)

        # Find the window by name
        result = subprocess.run(
            ['xdotool', 'search', '--name', window_name],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode != 0 or not result.stdout.strip():
            return

        wid = result.stdout.strip().split('\n')[0]

        # Set _NET_WM_ICON property using xprop
        # Format: 32-bit cardinal values
        hex_data = ','.join(str(v) for v in icon_data)
        subprocess.run(
            ['xprop', '-id', wid, '-f', '_NET_WM_ICON', '32c',
             '-set', '_NET_WM_ICON', hex_data],
            capture_output=True, timeout=3
        )
    except Exception:
        pass  # Non-critical — fall back to default icon


def _set_icon_windows(window_name, logo_path):
    """Set window icon on Windows using Win32 API."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        # Find window by title
        hwnd = user32.FindWindowW(None, window_name)
        if not hwnd:
            return

        # Load icon from .ico file
        ico_path = logo_path.replace('.png', '.ico')
        if os.path.exists(ico_path):
            WM_SETICON = 0x0080
            ICON_BIG = 1
            ICON_SMALL = 0
            hicon = user32.LoadImageW(
                None, ico_path, 1, 0, 0, 0x00000010  # LR_LOADFROMFILE
            )
            if hicon:
                user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon)
                user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon)
    except Exception:
        pass


def show_confirm(title, message, win_name='Confirm'):
    """
    Show a Yes/No confirmation popup.
    Returns True if user pressed Y, False if N or ESC.
    """
    sw, sh = get_screen_size()
    W, H = make_fullscreen(win_name)

    selected = 0  # 0 = Yes, 1 = No

    while True:
        c = Canvas(W, H, BG_DARK)

        # Dim overlay
        pw, ph = 440, 200
        px, py = (W - pw) // 2, (H - ph) // 2

        c.rounded_rect(px, py, pw, ph, CARD, radius=10)
        c.rounded_rect(px, py, pw, ph, ACCENT, radius=10, thickness=2)

        # Title
        tw, _ = c.text_size(title, size=16, bold=True)
        c.text(px + (pw - tw) // 2, py + 16, title, ACCENT, size=16, bold=True)
        c.line(px + 16, py + 44, px + pw - 16, py + 44, BORDER, 1)

        # Message
        mw, _ = c.text_size(message, size=13)
        c.text(px + (pw - mw) // 2, py + 60, message, TEXT, size=13)

        # Buttons
        btn_w, btn_h = 120, 40
        gap = 30
        bx_yes = px + pw // 2 - btn_w - gap // 2
        bx_no = px + pw // 2 + gap // 2
        by = py + ph - btn_h - 24

        # Yes button
        if selected == 0:
            c.rounded_rect(bx_yes, by, btn_w, btn_h, GREEN, radius=6)
            yt = "Yes"
            yw, _ = c.text_size(yt, size=15, bold=True)
            c.text(bx_yes + (btn_w - yw) // 2, by + 10, yt, BLACK, size=15, bold=True)
        else:
            c.rounded_rect(bx_yes, by, btn_w, btn_h, CARD, radius=6)
            c.rounded_rect(bx_yes, by, btn_w, btn_h, BORDER, radius=6, thickness=1)
            yt = "Yes"
            yw, _ = c.text_size(yt, size=15)
            c.text(bx_yes + (btn_w - yw) // 2, by + 10, yt, DIM, size=15)

        # No button
        if selected == 1:
            c.rounded_rect(bx_no, by, btn_w, btn_h, RED, radius=6)
            nt = "No"
            nw, _ = c.text_size(nt, size=15, bold=True)
            c.text(bx_no + (btn_w - nw) // 2, by + 10, nt, WHITE, size=15, bold=True)
        else:
            c.rounded_rect(bx_no, by, btn_w, btn_h, CARD, radius=6)
            c.rounded_rect(bx_no, by, btn_w, btn_h, BORDER, radius=6, thickness=1)
            nt = "No"
            nw, _ = c.text_size(nt, size=15)
            c.text(bx_no + (btn_w - nw) // 2, by + 10, nt, DIM, size=15)

        # Hint
        ht = "LEFT/RIGHT: Select  |  ENTER: Confirm  |  ESC: Cancel"
        hw, _ = c.text_size(ht, size=10)
        c.text(px + (pw - hw) // 2, py + ph - 10, ht, MUTED, size=10)

        cv2.imshow(win_name, c.get_image())
        key = cv2.waitKey(25) & 0xFF

        if key == 27:  # ESC
            cv2.destroyWindow(win_name)
            return False
        elif key in (81, 2, 83, 3):  # LEFT / RIGHT
            selected = 1 - selected
        elif key in (13, 10):  # ENTER
            cv2.destroyWindow(win_name)
            return selected == 0
        elif key in (ord('y'), ord('Y')):
            cv2.destroyWindow(win_name)
            return True
        elif key in (ord('n'), ord('N')):
            cv2.destroyWindow(win_name)
            return False
