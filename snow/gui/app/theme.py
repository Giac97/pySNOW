"""Themes of the interface (palette, style sheet, plot and viewport colors): built-in presets and custom themes
(colors, font size, corner radius, density) saved in the settings and edited in the theme dialog
(snow.gui.app.theme_dialog)."""

import colorsys
import json
from dataclasses import asdict, dataclass, fields, replace

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

ROLE_LABELS = {"window": "Window background", "surface": "Panels and lists", "raised": "Inputs and buttons",
               "border": "Borders", "text": "Text", "muted": "Secondary text", "accent": "Accent",
               "accent_text": "Text on accent", "danger": "Errors", "warning": "Warnings", "success": "Success",
               "viewport_bottom": "Viewport background (bottom)", "viewport_top": "Viewport background (top)"}
COLOR_ROLES = list(ROLE_LABELS)
DENSITIES = {"compact": 0.7, "normal": 1.0, "comfortable": 1.35}


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    surface: str
    raised: str
    border: str
    text: str
    muted: str
    accent: str
    accent_text: str
    danger: str
    success: str
    viewport_bottom: str
    viewport_top: str
    base: str = ""              # 'dark' or 'light' (icons, plots); default: from the name
    font_pt: float = 0.0        # interface font size (0: the system one)
    radius: int = 6             # corner radius of buttons and inputs (px)
    density: str = "normal"     # compact / normal / comfortable spacing
    warning: str = ""           # warning text (default: an amber that suits the base)

    @property
    def dark(self):
        if self.base:
            return self.base == "dark"
        return QColor(self.window).lightness() < 128

    @property
    def accent_fill(self):
        """The accent as a background under accent_text (selected items, default buttons), darkened or lightened
        until that text is readable (WCAG AA, 4.5:1): a bright accent then still reads well as text on panels."""
        return ensure_contrast(self.accent, [self.accent_text], 4.5)

    @property
    def accent_fg(self):
        """The accent as text or a focus ring on the panels (readable on window, surface and raised)."""
        return ensure_contrast(self.accent, [self.window, self.surface, self.raised], 4.5)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


DARK = Theme("dark", window="#16181d", surface="#1d2026", raised="#262a32", border="#323743", text="#e4e7ec",
             muted="#8b93a3", accent="#5b8def", accent_text="#ffffff", danger="#f06a6a", success="#4cc38a",
             viewport_bottom="#101318", viewport_top="#2a3140", base="dark")
LIGHT = Theme("light", window="#eef0f3", surface="#ffffff", raised="#f6f7f9", border="#d9dde3", text="#1d2128",
              muted="#6b7280", accent="#2f6fe4", accent_text="#ffffff", danger="#d64545", success="#1f9d61",
              viewport_bottom="#d5dbe3", viewport_top="#ffffff", base="light")
PRESETS = {
    "dark": DARK,
    "light": LIGHT,
    "midnight": Theme("midnight", window="#0d1117", surface="#131a24", raised="#1a2330", border="#263245",
                      text="#dbe4f0", muted="#7d8ba1", accent="#3fa7ff", accent_text="#ffffff", danger="#ff6b6b",
                      success="#3ccf91", viewport_bottom="#06090f", viewport_top="#16233a", base="dark"),
    "nord": Theme("nord", window="#2e3440", surface="#3b4252", raised="#434c5e", border="#4c566a", text="#eceff4",
                  muted="#a3adbf", accent="#88c0d0", accent_text="#2e3440", danger="#bf616a", success="#a3be8c",
                  viewport_bottom="#242933", viewport_top="#3b4252", base="dark"),
    "dracula": Theme("dracula", window="#21222c", surface="#282a36", raised="#343746", border="#44475a",
                     text="#f8f8f2", muted="#9ea3c0", accent="#bd93f9", accent_text="#21222c", danger="#ff5555",
                     success="#50fa7b", viewport_bottom="#191a21", viewport_top="#343746", base="dark"),
    "solarized dark": Theme("solarized dark", window="#002b36", surface="#073642", raised="#0b4250",
                            border="#24505c", text="#eee8d5", muted="#93a1a1", accent="#268bd2",
                            accent_text="#fdf6e3", danger="#dc322f", success="#859900", viewport_bottom="#00212b",
                            viewport_top="#0b4250", base="dark"),
    "graphite": Theme("graphite", window="#1e1e1e", surface="#252526", raised="#2d2d30", border="#3e3e42",
                      text="#d4d4d4", muted="#9a9a9a", accent="#e0a030", accent_text="#1e1e1e", danger="#f14c4c",
                      success="#89d185", viewport_bottom="#141414", viewport_top="#333333", base="dark"),
    "high contrast dark": Theme("high contrast dark", window="#000000", surface="#0a0a0a", raised="#141414",
                                border="#9a9a9a", text="#ffffff", muted="#d0d0d0", accent="#ffd400",
                                accent_text="#000000", danger="#ff4d4d", success="#3dff8f",
                                viewport_bottom="#000000", viewport_top="#1a1a1a", base="dark"),
    "solarized light": Theme("solarized light", window="#eee8d5", surface="#fdf6e3", raised="#f5efdc",
                             border="#d6cfb8", text="#073642", muted="#657b83", accent="#268bd2",
                             accent_text="#fdf6e3", danger="#dc322f", success="#859900", viewport_bottom="#e4dcc3",
                             viewport_top="#fdf6e3", base="light"),
    "paper": Theme("paper", window="#f4f1ea", surface="#fffdf8", raised="#faf7f0", border="#e0d9cc", text="#2b2620",
                   muted="#7a7065", accent="#b5582c", accent_text="#ffffff", danger="#c0392b", success="#2e8b57",
                   viewport_bottom="#e8e2d6", viewport_top="#fffdf8", base="light"),
    "high contrast light": Theme("high contrast light", window="#ffffff", surface="#ffffff", raised="#f2f2f2",
                                 border="#000000", text="#000000", muted="#333333", accent="#0040c0",
                                 accent_text="#ffffff", danger="#b00000", success="#006b2d",
                                 viewport_bottom="#e6e6e6", viewport_top="#ffffff", base="light"),
}
ACCENTS = ["#5b8def", "#2f6fe4", "#3fa7ff", "#88c0d0", "#2bb5a5", "#4cc38a", "#e0a030", "#f07b3f", "#e45f9c",
           "#bd93f9", "#a274f0", "#f06a6a"]
_SETTINGS_KEY = "ui/custom_themes"


# --- color arithmetic (WCAG 2 contrast) --------------------------------------------------------------------------

def _rgb(color):
    c = QColor(color)
    return c.redF(), c.greenF(), c.blueF()


def luminance(color) -> float:
    """WCAG relative luminance of a color (0 black .. 1 white)."""
    def lin(x):
        return x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(x) for x in _rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    """WCAG contrast ratio of two colors (1 .. 21). 4.5 is the AA minimum for text, 3 for UI boundaries."""
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def mix(a, b, f) -> str:
    """Blend of two colors (f = 0: a, f = 1: b) as #rrggbb."""
    ca, cb = _rgb(a), _rgb(b)
    return QColor.fromRgbF(*[(1 - f) * x + f * y for x, y in zip(ca, cb)]).name()


def ensure_contrast(color, backgrounds, ratio=4.5) -> str:
    """The color with its lightness moved (hue kept) until it reaches `ratio` against every background: lighter
    on dark backgrounds, darker on light ones. Unchanged if it already does."""
    if min(contrast(color, bg) for bg in backgrounds) >= ratio:
        return QColor(color).name()
    lighten = sum(luminance(bg) for bg in backgrounds) / len(backgrounds) < 0.18
    h, l, s = colorsys.rgb_to_hls(*_rgb(color))
    best = QColor(color).name()
    for _ in range(50):
        l = min(1.0, l + 0.02) if lighten else max(0.0, l - 0.02)
        best = QColor.fromRgbF(*colorsys.hls_to_rgb(h, l, s)).name()
        if min(contrast(best, bg) for bg in backgrounds) >= ratio or l in (0.0, 1.0):
            break
    return best


def legible(t: "Theme") -> "Theme":
    """The theme with its text roles (secondary text, errors, warnings, success) made readable on every
    background they appear on (window, panels, inputs). Presets and custom themes alike go through this, so a
    hand-picked color never ends up as unreadable status text; the stored theme keeps the picked values."""
    bgs = [t.window, t.surface, t.raised]
    warning = t.warning or ("#e0a030" if t.dark else "#a86500")
    return replace(t, **{role: ensure_contrast(value, bgs, 4.5) for role, value in
                         (("muted", t.muted), ("danger", t.danger), ("success", t.success), ("warning", warning))})


STATUSES = ("muted", "danger", "warning", "success", "accent")


def set_status(widget, status=""):
    """Color a label (or line edit) by meaning: one of STATUSES, or "" for normal text. The color comes from the
    application style sheet, so it follows theme changes (an inline style sheet would keep the old color)."""
    if widget.property("status") == (status or None):
        return
    widget.setProperty("status", status or None)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _store():
    from PySide6.QtCore import QSettings
    return QSettings("pySNOW", "snow-gui")


def custom_themes() -> dict:
    """{name: Theme} saved by the user."""
    try:
        data = json.loads(_store().value(_SETTINGS_KEY, "{}") or "{}")
        return {name: Theme.from_dict(d) for name, d in data.items()}
    except (TypeError, ValueError):
        return {}


def save_custom(t: "Theme"):
    themes = {name: x.to_dict() for name, x in custom_themes().items()}
    themes[t.name] = t.to_dict()
    _store().setValue(_SETTINGS_KEY, json.dumps(themes))


def delete_custom(name):
    themes = {n: x.to_dict() for n, x in custom_themes().items() if n != name}
    _store().setValue(_SETTINGS_KEY, json.dumps(themes))


def get(name) -> "Theme":
    """A preset or custom theme by name (the dark one if unknown)."""
    return custom_themes().get(name) or PRESETS.get(name) or DARK


def all_names():
    return list(PRESETS) + [n for n in custom_themes() if n not in PRESETS]


CATEGORY_COLORS = {
    "Structure": "#5b8def", "Distributions": "#a274f0", "Global": "#2bb5a5", "Catalysis": "#f0a030",
    "Trajectory": "#e45f9c", "Selection": "#ef6a5a", "Coloring": "#3fbf7f", "Modification": "#8792a6",
    "Porous": "#c9a227", "Electronic": "#d9663a",
    "Other": "#8792a6",
}

_current = legible(DARK)


def current() -> Theme:
    """The applied theme, with legible text colors (see `legible`)."""
    return _current


def style_sheet(t: Theme) -> str:
    """The application style sheet of a (legible) theme.

    Interaction states are kept distinct so they never read as one another: hover lifts the background, keyboard
    focus draws the accent border, pressed sinks, disabled dims, and the accent fill (selection, default buttons)
    is adjusted so its text keeps 4.5:1 contrast."""
    k = DENSITIES.get(t.density, 1.0)
    r, rl, rs = t.radius, t.radius + 2, max(0, t.radius - 1)
    fill, ring = t.accent_fill, t.accent_fg
    hover = mix(t.raised, t.text, 0.07)                 # hovered controls: a step towards the text color
    pressed = mix(t.raised, t.text, 0.14)
    fill_hover = mix(fill, t.accent_text, 0.12)
    strong = mix(t.border, t.text, 0.25)                # borders of hovered inputs

    def pad(v, h):
        return f"{max(0, round(v * k))}px {max(0, round(h * k))}px"
    font = f"QWidget {{ font-size: {t.font_pt:g}pt; }}" if t.font_pt else ""
    return font + f"""
    QWidget {{ color: {t.text}; }}
    QMainWindow, QDialog {{ background: {t.window}; }}
    QMainWindow::separator {{ background: {t.window}; width: 4px; height: 4px; }}
    QMainWindow::separator:hover {{ background: {t.border}; }}
    QDockWidget {{ titlebar-close-icon: none; font-weight: 600; }}
    QDockWidget::title {{ background: {t.window}; padding: {pad(3, 8)}; color: {t.muted};
                          text-transform: uppercase; font-size: 8pt; letter-spacing: 1px; }}
    QToolBar {{ background: {t.window}; border: none; border-bottom: 1px solid {t.border}; padding: 2px 4px;
                spacing: 2px; }}
    QToolBar::separator {{ background: {t.border}; width: 1px; margin: 4px 6px; }}
    QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: {r}px; padding: 3px; }}
    QToolButton:hover {{ background: {hover}; border-color: {t.border}; }}
    QToolButton:focus {{ border-color: {ring}; }}
    QToolButton:pressed {{ background: {pressed}; }}
    QToolButton:checked {{ background: {fill}; color: {t.accent_text}; border-color: {fill}; }}
    QToolButton:checked:hover {{ background: {fill_hover}; }}
    QToolButton:disabled {{ color: {t.muted}; }}
    QMenuBar {{ background: {t.window}; padding: 1px; }}
    QMenuBar::item {{ padding: {pad(3, 9)}; border-radius: {rs}px; background: transparent; }}
    QMenuBar::item:selected {{ background: {hover}; }}
    QMenuBar::item:pressed {{ background: {pressed}; }}
    QMenu {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: {rl}px; padding: 5px; }}
    QMenu::item {{ padding: {pad(5, 12)}; padding-right: 22px; border-radius: {rs}px; }}
    QMenu::item:selected {{ background: {fill}; color: {t.accent_text}; }}
    QMenu::item:disabled {{ color: {t.muted}; background: transparent; }}
    QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 8px; }}
    QMenu::section {{ color: {t.muted}; font-weight: 600; padding: {pad(4, 10)}; }}
    QTabWidget::pane {{ border: 1px solid {t.border}; border-radius: {rl}px; background: {t.surface}; top: -1px; }}
    QTabBar::tab {{ background: transparent; color: {t.muted}; padding: {pad(4, 10)}; border: none;
                    border-bottom: 2px solid transparent; margin-right: 2px; }}
    QTabBar::tab:hover {{ color: {t.text}; border-bottom-color: {t.border}; }}
    QTabBar::tab:selected {{ color: {t.text}; border-bottom: 2px solid {t.accent}; }}
    QTabBar::tab:focus {{ color: {ring}; }}
    QPushButton {{ background: {t.raised}; border: 1px solid {t.border}; border-radius: {r}px; padding: {pad(4, 10)}; }}
    QPushButton:hover {{ background: {hover}; border-color: {strong}; }}
    QPushButton:focus {{ border-color: {ring}; }}
    QPushButton:pressed, QPushButton:checked {{ background: {pressed}; }}
    QPushButton:default, QPushButton[accent="true"] {{ background: {fill}; color: {t.accent_text};
                                                       border-color: {fill}; font-weight: 600; }}
    QPushButton:default:hover, QPushButton[accent="true"]:hover {{ background: {fill_hover}; }}
    QPushButton:default:focus, QPushButton[accent="true"]:focus {{ border-color: {t.text}; }}
    QPushButton:disabled {{ color: {t.muted}; background: {t.window}; border-color: {t.border};
                            font-weight: normal; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {t.raised}; border: 1px solid {t.border};
        border-radius: {r}px; padding: {pad(2, 6)}; min-height: {round(18 * k)}px; selection-background-color: {fill};
        selection-color: {t.accent_text}; }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {strong}; }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QComboBox:on {{ border-color: {ring}; }}
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
        background: {t.window}; color: {t.muted}; border-color: {t.border}; }}
    QLineEdit:read-only {{ background: {t.window}; }}
    QLineEdit[status="danger"] {{ border-color: {t.danger}; }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QComboBox QAbstractItemView {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: {r}px;
        selection-background-color: {fill}; selection-color: {t.accent_text}; outline: 0; padding: 4px; }}
    QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
        border: none; width: 16px; }}
    QSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::up-button:hover,
    QDoubleSpinBox::down-button:hover {{ background: {hover}; border-radius: {rs}px; }}
    QCheckBox, QRadioButton {{ spacing: 6px; }}
    QCheckBox:disabled, QRadioButton:disabled {{ color: {t.muted}; }}
    QGroupBox {{ border: 1px solid {t.border}; border-radius: {rl}px; margin-top: 1.1em; padding: {pad(8, 6)};
                 padding-top: 0.4em; }}
    QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 8px; padding: 0 4px;
                        font-weight: 600; }}
    QGroupBox:disabled {{ color: {t.muted}; }}
    QPlainTextEdit, QTextEdit, QTextBrowser {{ background: {t.surface}; border: 1px solid {t.border};
        border-radius: {rl}px; selection-background-color: {fill}; selection-color: {t.accent_text}; }}
    QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {ring}; }}
    QPlainTextEdit:read-only:focus, QTextEdit:read-only:focus, QTextBrowser:focus {{ border-color: {t.border}; }}
    QListWidget, QListView, QTreeView {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: {rl}px;
        padding: 2px; outline: 0; }}
    QListWidget:focus, QListView:focus, QTreeView:focus, QTableView:focus {{ border-color: {ring}; }}
    QListWidget::item, QListView::item {{ padding: {pad(3, 5)}; border-radius: {rs}px; margin: 0; }}
    QListWidget::item:hover, QListView::item:hover, QTreeView::item:hover {{ background: {hover}; }}
    QListWidget::item:selected, QListView::item:selected, QTreeView::item:selected {{
        background: {fill}; color: {t.accent_text}; }}
    QTableView, QTableWidget {{ background: {t.surface}; alternate-background-color: {t.raised};
        border: 1px solid {t.border}; border-radius: {rl}px; gridline-color: {t.border};
        selection-background-color: {fill}; selection-color: {t.accent_text}; }}
    QHeaderView::section {{ background: {t.raised}; color: {t.muted}; border: none;
        border-bottom: 1px solid {t.border}; padding: {pad(3, 6)}; font-weight: 600; }}
    QHeaderView::section:hover {{ color: {t.text}; }}
    QScrollArea {{ border: none; background: transparent; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
    QScrollBar::handle {{ background: {t.border}; border-radius: 4px; min-height: 24px; min-width: 24px; }}
    QScrollBar::handle:hover, QScrollBar::handle:pressed {{ background: {t.muted}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
        background: none; width: 0; height: 0; }}
    QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
    QSlider::groove:vertical {{ width: 4px; background: {t.border}; border-radius: 2px; }}
    QSlider::sub-page:horizontal, QSlider::add-page:vertical {{ background: {t.accent}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: {t.text}; width: 14px; height: 14px; margin: -5px 0;
        border-radius: 7px; border: 2px solid transparent; }}
    QSlider::handle:vertical {{ background: {t.text}; width: 14px; height: 14px; margin: 0 -5px;
        border-radius: 7px; border: 2px solid transparent; }}
    QSlider::handle:hover {{ background: {ring}; }}
    QSlider::handle:focus {{ border-color: {ring}; }}
    QSlider::handle:disabled {{ background: {t.border}; }}
    QProgressBar {{ background: {t.raised}; border: 1px solid {t.border}; border-radius: {r}px; text-align: center;
        min-height: 14px; }}
    QProgressBar::chunk {{ background: {t.accent}; border-radius: {rs}px; }}
    QSplitter::handle {{ background: transparent; }}
    QSplitter::handle:hover {{ background: {t.border}; }}
    QStatusBar {{ background: {t.window}; color: {t.muted}; border-top: 1px solid {t.border}; }}
    QStatusBar::item {{ border: none; }}
    QToolTip {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.border}; padding: 6px;
        border-radius: {r}px; }}
    QLabel[muted="true"] {{ color: {t.muted}; }}
    QLabel[heading="true"] {{ font-size: 10.5pt; font-weight: 600; }}
    QFrame[card="true"] {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: {rl}px; }}
    *[status="muted"] {{ color: {t.muted}; }}
    *[status="danger"] {{ color: {t.danger}; }}
    *[status="warning"] {{ color: {t.warning}; }}
    *[status="success"] {{ color: {t.success}; }}
    *[status="accent"] {{ color: {ring}; }}
    """


def apply(app: QApplication, name="dark") -> Theme:
    """Apply a theme (a name of a preset or custom theme, or a Theme)."""
    global _current
    t = legible(name if isinstance(name, Theme) else get(name))
    _current = t
    key = json.dumps(t.to_dict(), sort_keys=True)
    if app.property("snow_theme") == key:
        # already applied: setting the style, palette or style sheet again re-polishes every widget of the
        # application (slow, and unsafe while other windows are being destroyed)
        return t
    app.setStyle("Fusion")
    pal = QPalette()
    roles = {
        QPalette.Window: t.window, QPalette.WindowText: t.text, QPalette.Base: t.surface,
        QPalette.AlternateBase: t.raised, QPalette.Text: t.text, QPalette.Button: t.raised,
        QPalette.ButtonText: t.text, QPalette.Highlight: t.accent_fill, QPalette.HighlightedText: t.accent_text,
        QPalette.ToolTipBase: t.surface, QPalette.ToolTipText: t.text, QPalette.PlaceholderText: t.muted,
        QPalette.Link: t.accent_fg, QPalette.Mid: t.border, QPalette.Midlight: t.raised, QPalette.Dark: t.border,
    }
    for role, color in roles.items():
        pal.setColor(role, QColor(color))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(t.muted))
    app.setPalette(pal)
    sheet = style_sheet(t)
    if app.styleSheet() != sheet:
        app.setStyleSheet(sheet)
    app.setProperty("snow_theme", key)
    return t


def style_axes(fig, ax_list, t: Theme = None):
    """Apply the theme colors to a matplotlib figure."""
    t = t or _current
    fig.set_facecolor(t.surface)
    for ax in ax_list:
        ax.set_facecolor(t.surface)
        for spine in ax.spines.values():
            spine.set_color(t.border)
        ax.tick_params(colors=t.muted, which="both")
        ax.xaxis.label.set_color(t.text)
        if ax.yaxis.label.get_color() in ("black", "#000000"):  # keep labels colored like their series
            ax.yaxis.label.set_color(t.text)
        ax.title.set_color(t.text)
        ax.grid(True, color=t.border, alpha=0.6, linewidth=0.6)
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor(t.raised)
            legend.get_frame().set_edgecolor(t.border)
            for text in legend.get_texts():
                text.set_color(t.text)
