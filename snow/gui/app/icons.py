"""Line icons drawn as inline SVG, colored with the current theme."""

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from snow.gui.app import theme

# 24x24 paths, stroked with the icon color ('fill' entries are filled instead)
_PATHS = {
    "open": "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v1 M3 19V7 M3 19l2.6-7.6A2 2 0 0 1 7.5 10H21l-2.7 8.1A2 2 0 0 1 "
            "16.4 19H3z",
    "save": "M5 3h11l3 3v13a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z M7 3v5h8V3 M7 21v-7h10v7",
    "load": "M12 3v12 M7 10l5 5 5-5 M4 21h16",
    "code": "M8 6l-6 6 6 6 M16 6l6 6-6 6 M14 4l-4 16",
    "camera": "M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z "
              "M12 9a4 4 0 1 0 0 8a4 4 0 1 0 0-8z",
    "render": "M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2"
              "L16 18l2.2-.8z",
    "fit": "M4 9V4h5 M20 9V4h-5 M4 15v5h5 M20 15v5h-5",
    "popout": "M14 4h6v6 M20 4l-9 9 M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5",
    "maximize": "M4 4h16v16H4z M4 9h16",
    "restore": "M8 8h12v12H8z M4 16V5a1 1 0 0 1 1-1h11",
    "cube": "M12 2l9 5v10l-9 5-9-5V7z M12 22V12 M21 7l-9 5-9-5",
    "play": "fill:M7 4l13 8-13 8z",
    "pause": "fill:M6 4h4v16H6z M14 4h4v16h-4z",
    "stop": "fill:M6 6h12v12H6z",
    "terminal": "M3 5h18v14H3z M7 10l3 2-3 2 M12 15h5",
    "close": "M6 6l12 12 M18 6L6 18",
    "first": "fill:M19 5L9 12l10 7z M5 5h2v14H5z",
    "last": "fill:M5 5l10 7-10 7z M17 5h2v14h-2z",
    "prev": "M15 6l-6 6 6 6",
    "next": "M9 6l6 6-6 6",
    "plus": "M12 5v14 M5 12h14",
    "move": "M12 3v18 M3 12h18 M9 6l3-3 3 3 M9 18l3 3 3-3 M6 9l-3 3 3 3 M18 9l3 3-3 3",
    "undo": "M9 14L4 9l5-5 M4 9h11a5 5 0 0 1 0 10h-3",
    "redo": "M15 14l5-5-5-5 M20 9H9a5 5 0 0 0 0 10h3",
    "film": "M3 5h18v14H3z M7 5v14 M17 5v14 M3 9h4 M3 15h4 M17 9h4 M17 15h4",
    "ruler": "M3 17L17 3l4 4L7 21z M7 13l2 2 M10 10l2 2 M13 7l2 2",
    "trash": "M4 7h16 M10 11v6 M14 11v6 M6 7l1 13h10l1-13 M9 7V4h6v3",
    "up": "M12 19V5 M5 12l7-7 7 7",
    "down": "M12 5v14 M19 12l-7 7-7-7",
    "copy": "M9 9h11v11H9z M5 15H4V4h11v1",
    "sun": "M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8z M12 2v2 M12 20v2 M4.9 4.9l1.4 1.4 M17.7 17.7l1.4 1.4 M2 12h2 "
           "M20 12h2 M4.9 19.1l1.4-1.4 M17.7 6.3l1.4-1.4",
    "moon": "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z",
    "refresh": "M21 12a9 9 0 1 1-3-6.7L21 8 M21 3v5h-5",
    "layers": "M12 3l9 5-9 5-9-5z M3 13l9 5 9-5 M3 17l9 5 9-5",
    "chart": "M4 20V4 M4 20h16 M8 16v-5 M12 16V8 M16 16v-8",
    "warning": "M12 3l10 18H2z M12 10v5 M12 18v.5",
    "check": "M5 12l5 5 9-10",
    "file": "M6 2h9l5 5v15H6z M14 2v6h6",
    "atom": "M12 10.5a1.5 1.5 0 1 0 0 3a1.5 1.5 0 1 0 0-3z M12 2.5c2.2 0 4 4.3 4 9.5s-1.8 9.5-4 9.5-4-4.3-4-9.5 "
            "1.8-9.5 4-9.5z M3.8 7.2c1.1-1.9 5.7-1.3 10.2 1.3s7.3 6.3 6.2 8.3-5.7 1.3-10.2-1.3S2.7 9.1 3.8 7.2z",
}


def _svg(name: str, color: str) -> bytes:
    spec = _PATHS[name]
    if spec.startswith("fill:"):
        attrs = f'fill="{color}" stroke="none"'
        spec = spec[5:]
    else:
        attrs = f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{spec}" {attrs}/></svg>'
            ).encode()


def icon(name: str, color: str = None, size: int = 48) -> QIcon:
    """Icon `name` in `color` (default: the theme text color, muted when disabled)."""
    t = theme.current()
    result = QIcon()
    for mode, c in ((QIcon.Normal, color or t.text), (QIcon.Disabled, t.muted),
                    (QIcon.Active, color or t.text), (QIcon.Selected, t.accent_text)):
        renderer = QSvgRenderer(QByteArray(_svg(name, c)))
        pix = QPixmap(size, size)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        renderer.render(painter, QRectF(0, 0, size, size))
        painter.end()
        result.addPixmap(pix, mode)
    return result


def badge(color: str, size: int = 32) -> QIcon:
    """A small rounded square in `color`, used to mark modifier categories."""
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QColor(color))
    painter.setPen(Qt.NoPen)
    m = size * 0.22
    painter.drawRoundedRect(QRectF(m, m, size - 2 * m, size - 2 * m), size * 0.18, size * 0.18)
    painter.end()
    return QIcon(pix)
