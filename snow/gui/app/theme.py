"""Dark and light themes of the interface (palette, style sheet, plot and viewport colors)."""

from dataclasses import dataclass

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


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

    @property
    def dark(self):
        return self.name == "dark"


DARK = Theme("dark", window="#16181d", surface="#1d2026", raised="#262a32", border="#323743", text="#e4e7ec",
             muted="#8b93a3", accent="#5b8def", accent_text="#ffffff", danger="#f06a6a", success="#4cc38a",
             viewport_bottom="#101318", viewport_top="#2a3140")
LIGHT = Theme("light", window="#eef0f3", surface="#ffffff", raised="#f6f7f9", border="#d9dde3", text="#1d2128",
              muted="#6b7280", accent="#2f6fe4", accent_text="#ffffff", danger="#d64545", success="#1f9d61",
              viewport_bottom="#d5dbe3", viewport_top="#ffffff")
THEMES = {"dark": DARK, "light": LIGHT}

CATEGORY_COLORS = {
    "Structure": "#5b8def", "Distributions": "#a274f0", "Global": "#2bb5a5", "Catalysis": "#f0a030",
    "Trajectory": "#e45f9c", "Selection": "#ef6a5a", "Coloring": "#3fbf7f", "Modification": "#8792a6",
    "Porous": "#c9a227", "Electronic": "#d9663a",
    "Other": "#8792a6",
}

_current = DARK


def current() -> Theme:
    return _current


def style_sheet(t: Theme) -> str:
    return f"""
    QWidget {{ color: {t.text}; }}
    QMainWindow, QDialog {{ background: {t.window}; }}
    QMainWindow::separator {{ background: {t.window}; width: 4px; height: 4px; }}
    QDockWidget {{ titlebar-close-icon: none; font-weight: 600; }}
    QDockWidget::title {{ background: {t.window}; padding: 3px 8px; color: {t.muted};
                          text-transform: uppercase; font-size: 8pt; letter-spacing: 1px; }}
    QToolBar {{ background: {t.window}; border: none; border-bottom: 1px solid {t.border}; padding: 2px 4px;
                spacing: 2px; }}
    QToolBar::separator {{ background: {t.border}; width: 1px; margin: 4px 6px; }}
    QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 3px; }}
    QToolButton:hover {{ background: {t.raised}; border-color: {t.border}; }}
    QToolButton:pressed, QToolButton:checked {{ background: {t.accent}; color: {t.accent_text}; }}
    QMenuBar {{ background: {t.window}; padding: 1px; }}
    QMenuBar::item {{ padding: 3px 9px; border-radius: 5px; background: transparent; }}
    QMenuBar::item:selected {{ background: {t.raised}; }}
    QMenu {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 8px; padding: 5px; }}
    QMenu::item {{ padding: 5px 22px 5px 12px; border-radius: 5px; }}
    QMenu::item:selected {{ background: {t.accent}; color: {t.accent_text}; }}
    QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 8px; }}
    QTabWidget::pane {{ border: 1px solid {t.border}; border-radius: 8px; background: {t.surface}; top: -1px; }}
    QTabBar::tab {{ background: transparent; color: {t.muted}; padding: 4px 10px; border: none;
                    border-bottom: 2px solid transparent; margin-right: 2px; }}
    QTabBar::tab:hover {{ color: {t.text}; }}
    QTabBar::tab:selected {{ color: {t.text}; border-bottom: 2px solid {t.accent}; }}
    QPushButton {{ background: {t.raised}; border: 1px solid {t.border}; border-radius: 6px; padding: 4px 10px; }}
    QPushButton:hover {{ border-color: {t.accent}; }}
    QPushButton:pressed {{ background: {t.border}; }}
    QPushButton:default, QPushButton[accent="true"] {{ background: {t.accent}; color: {t.accent_text};
                                                       border-color: {t.accent}; }}
    QPushButton:disabled {{ color: {t.muted}; background: {t.window}; }}
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {t.raised}; border: 1px solid {t.border};
        border-radius: 6px; padding: 2px 6px; min-height: 18px; selection-background-color: {t.accent}; }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {t.accent}; }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QComboBox QAbstractItemView {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 6px;
        selection-background-color: {t.accent}; selection-color: {t.accent_text}; outline: 0; padding: 4px; }}
    QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
        border: none; width: 16px; }}
    QCheckBox {{ spacing: 6px; }}
    QListWidget, QListView, QTreeView {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 8px;
        padding: 2px; outline: 0; }}
    QListWidget::item, QListView::item {{ padding: 3px 5px; border-radius: 5px; margin: 0; }}
    QListWidget::item:hover, QListView::item:hover {{ background: {t.raised}; }}
    QListWidget::item:selected, QListView::item:selected {{ background: {t.accent}; color: {t.accent_text}; }}
    QTableView, QTableWidget {{ background: {t.surface}; alternate-background-color: {t.raised};
        border: 1px solid {t.border}; border-radius: 8px; gridline-color: {t.border};
        selection-background-color: {t.accent}; selection-color: {t.accent_text}; }}
    QHeaderView::section {{ background: {t.raised}; color: {t.muted}; border: none;
        border-bottom: 1px solid {t.border}; padding: 3px 6px; font-weight: 600; }}
    QScrollArea {{ border: none; background: transparent; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
    QScrollBar::handle {{ background: {t.border}; border-radius: 4px; min-height: 24px; min-width: 24px; }}
    QScrollBar::handle:hover {{ background: {t.muted}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
        background: none; width: 0; height: 0; }}
    QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: {t.text}; width: 14px; height: 14px; margin: -5px 0;
        border-radius: 7px; }}
    QProgressBar {{ background: {t.raised}; border: 1px solid {t.border}; border-radius: 6px; text-align: center;
        min-height: 14px; }}
    QProgressBar::chunk {{ background: {t.accent}; border-radius: 5px; }}
    QSplitter::handle {{ background: transparent; }}
    QStatusBar {{ background: {t.window}; color: {t.muted}; border-top: 1px solid {t.border}; }}
    QStatusBar::item {{ border: none; }}
    QToolTip {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.border}; padding: 6px;
        border-radius: 6px; }}
    QLabel[muted="true"] {{ color: {t.muted}; }}
    QLabel[heading="true"] {{ font-size: 10.5pt; font-weight: 600; }}
    QFrame[card="true"] {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: 8px; }}
    """


def apply(app: QApplication, name: str = "dark") -> Theme:
    global _current
    t = THEMES.get(name, DARK)
    _current = t
    if app.property("snow_theme") == t.name:
        # already applied: setting the style, palette or style sheet again re-polishes every widget of the
        # application (slow, and unsafe while other windows are being destroyed)
        return t
    app.setStyle("Fusion")
    pal = QPalette()
    roles = {
        QPalette.Window: t.window, QPalette.WindowText: t.text, QPalette.Base: t.surface,
        QPalette.AlternateBase: t.raised, QPalette.Text: t.text, QPalette.Button: t.raised,
        QPalette.ButtonText: t.text, QPalette.Highlight: t.accent, QPalette.HighlightedText: t.accent_text,
        QPalette.ToolTipBase: t.surface, QPalette.ToolTipText: t.text, QPalette.PlaceholderText: t.muted,
        QPalette.Link: t.accent, QPalette.Mid: t.border, QPalette.Midlight: t.raised, QPalette.Dark: t.border,
    }
    for role, color in roles.items():
        pal.setColor(role, QColor(color))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(t.muted))
    app.setPalette(pal)
    sheet = style_sheet(t)
    if app.styleSheet() != sheet:
        app.setStyleSheet(sheet)
    app.setProperty("snow_theme", t.name)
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
