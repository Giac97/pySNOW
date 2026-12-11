"""Reports: Methods & citations of a run (methods paragraph with numbered references, BibTeX, HTML or PDF report
with the figures and tables of its results panel; snow.gui.core.citations writes the text), and the report of the whole
analysis session (`pipeline_report_dialog`, snow.gui.core.pipeline_report)."""

import base64
import html
import io
import os

from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QTableWidget, QVBoxLayout)

from snow.gui.app import icons
from snow.gui.core import citations

MAX_TABLE_ROWS = 300


def panel_figures(panel):
    """PNG images (bytes) of the matplotlib figures shown in a panel."""
    if panel is None:
        return []
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    out = []
    for canvas in panel.findChildren(FigureCanvasQTAgg):
        buffer = io.BytesIO()
        canvas.figure.savefig(buffer, format="png", dpi=150, facecolor=canvas.figure.get_facecolor())
        out.append(buffer.getvalue())
    return out


def panel_tables(panel):
    """[(headers, rows)] of the tables shown in a panel (at most MAX_TABLE_ROWS rows each)."""
    if panel is None:
        return []
    out = []
    for table in panel.findChildren(QTableWidget):
        headers = [table.horizontalHeaderItem(c).text() if table.horizontalHeaderItem(c) else ""
                   for c in range(table.columnCount())]
        rows = []
        for r in range(min(table.rowCount(), MAX_TABLE_ROWS)):
            rows.append([table.item(r, c).text() if table.item(r, c) else "" for c in range(table.columnCount())])
        if rows:
            out.append((headers, rows))
    return out


def inspector_panels(window):
    """[(tab title, results path or None, [PNG bytes], [(headers, rows)])] of the results panels of the data inspector
    (not its fixed tabs) that show figures or tables (snow.gui.core.pipeline_report.panel_blocks)."""
    ins = getattr(window, "inspector", None)
    if ins is None:
        return []
    fixed = getattr(window, "_fixed_inspector_tabs", set())
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    out = []
    for i in range(ins.count()):
        title, widget = ins.tabText(i), ins.widget(i)
        if title in fixed or widget is None:
            continue
        if widget.findChildren(FigureCanvasQTAgg) or widget.findChildren(QTableWidget):
            out.append((title, getattr(widget, "path", None), panel_figures(widget), panel_tables(widget)))
    return out


def report_html(title, methods, references, figures=(), tables=(), image_src=None):
    """HTML report; images are embedded as data URIs unless image_src(k) gives their names (PDF resources)."""
    esc = html.escape
    parts = ["<html><head><meta charset='utf-8'><title>" + esc(title) + "</title>",
             "<style>body{font-family:sans-serif;max-width:900px;margin:2em auto;line-height:1.45}"
             "table{border-collapse:collapse;font-size:0.85em;margin:1em 0}"
             "td,th{border:1px solid #bbb;padding:2px 6px;text-align:right}th{background:#eee}"
             "img{max-width:100%;margin:0.5em 0}</style></head><body>",
             f"<h1>{esc(title)}</h1>", "<h2>Methods</h2>", f"<p>{esc(methods)}</p>"]
    if figures:
        parts.append("<h2>Figures</h2>")
        for k, png in enumerate(figures):
            if image_src:          # PDF: name and printed size (width, height) of the document resource
                parts.append(f"<div><img src='{image_src(k)}'></div><p><i>Figure {k + 1}</i></p>")
            else:
                src = "data:image/png;base64," + base64.b64encode(png).decode()
                parts.append(f"<div><img src='{src}' style='width:640px'></div><p><i>Figure {k + 1}</i></p>")
    if tables:
        parts.append("<h2>Tables</h2>")
        for k, (headers, rows) in enumerate(tables):
            parts.append(f"<p><i>Table {k + 1}</i></p><table><tr>"
                         + "".join(f"<th>{esc(h)}</th>" for h in headers) + "</tr>")
            parts += ["<tr>" + "".join(f"<td>{esc(v)}</td>" for v in row) + "</tr>" for row in rows]
            parts.append("</table>")
    parts.append("<h2>References</h2><ol>")
    parts += [f"<li>{esc(citations.reference_text(key))}</li>" for key in references]
    parts.append("</ol></body></html>")
    return "\n".join(parts)


def write_pdf(path, title, methods, references, figures=(), tables=(), panel_figures_=()):
    """PDF with matplotlib: text pages (methods, references), the figures (vector when the matplotlib figures of the
    panel are given, else the PNG images) and the tables, on A4 pages."""
    import textwrap
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    a4 = (8.27, 11.69)

    def text_pages(blocks):
        """blocks: [(text, size, bold, indent)] laid out top to bottom, wrapped, over as many pages as needed."""
        pages, fig, y = [], None, 0.0
        for text, size, bold, wrap in blocks:
            lines = textwrap.wrap(text, wrap) or [""]
            for line in lines:
                step = size * 1.45 / 72 / a4[1]
                if fig is None or y - step < 0.06:
                    fig = Figure(figsize=a4)
                    pages.append(fig)
                    y = 0.94
                fig.text(0.08, y, line, fontsize=size, fontweight="bold" if bold else "normal", va="top")
                y -= step
            y -= 0.008
        return pages

    blocks = [(title, 16, True, 70), ("Methods", 12, True, 90), (methods, 9.5, False, 105)]
    blocks.append(("References", 12, True, 90))
    blocks += [(f"[{k}] {citations.reference_text(key)}", 8.5, False, 115) for k, key in enumerate(references, 1)]
    with PdfPages(path) as pdf:
        for page in text_pages(blocks):
            pdf.savefig(page)
        if panel_figures_:
            for k, fig in enumerate(panel_figures_, 1):
                pdf.savefig(fig, facecolor=fig.get_facecolor())
        else:
            for k, png in enumerate(figures, 1):
                import matplotlib.image as mpimg
                image = mpimg.imread(io.BytesIO(png), format="png")
                fig = Figure(figsize=a4)
                ax = fig.add_axes([0.08, 0.35, 0.84, 0.55])
                ax.imshow(image)
                ax.set_axis_off()
                fig.text(0.08, 0.32, f"Figure {k}", fontsize=9, style="italic")
                pdf.savefig(fig)
        for k, (headers, rows) in enumerate(tables, 1):
            per_page = 45
            for start in range(0, len(rows), per_page):
                fig = Figure(figsize=a4)
                fig.text(0.08, 0.96, f"Table {k}" + (" (continued)" if start else ""), fontsize=9, style="italic")
                ax = fig.add_axes([0.08, 0.04, 0.84, 0.9])
                ax.set_axis_off()
                chunk = rows[start:start + per_page]
                table = ax.table(cellText=chunk, colLabels=headers, loc="upper center", cellLoc="right")
                table.auto_set_font_size(False)
                table.set_fontsize(7)
                table.scale(1, 1.15)
                pdf.savefig(fig)
    return path


class ReportDialog(QDialog):
    def __init__(self, directory, panel=None, parent=None):
        super().__init__(parent)
        self.directory, self.panel = directory, panel
        self.setWindowTitle("Methods & citations")
        self.resize(900, 700)
        layout = QVBoxLayout(self)
        info = QLabel(f"Run folder: {directory}. The text is generated from the scripts, inputs and results of the "
                      "run: check it against what you did and edit it freely before exporting.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        items = citations.describe_run(directory)
        text, self.keys = citations.methods_text(items)
        layout.addWidget(QLabel("Methods"))
        self.methods = QPlainTextEdit(text)
        layout.addWidget(self.methods, 2)
        layout.addWidget(QLabel("References (BibTeX)"))
        self.bib = QPlainTextEdit(citations.bibtex(self.keys))
        self.bib.setReadOnly(False)
        layout.addWidget(self.bib, 2)
        self.include = QCheckBox("Include the figures and tables of the results panel")
        self.include.setChecked(panel is not None)
        self.include.setEnabled(panel is not None)
        layout.addWidget(self.include)
        row = QHBoxLayout()
        for text_, icon, slot in (("Copy methods", "copy", self.copy), ("Save BibTeX…", "save", self.save_bib),
                                  ("Export HTML…", "file", self.export_html), ("Export PDF…", "file",
                                                                                self.export_pdf)):
            b = QPushButton(icons.icon(icon), text_)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        layout.addWidget(self.status)

    def title(self):
        return f"Report: {os.path.basename(os.path.normpath(self.directory))}"

    def _content(self):
        include = self.include.isChecked()
        return (self.title(), self.methods.toPlainText(), self.keys,
                panel_figures(self.panel) if include else [], panel_tables(self.panel) if include else [])

    def _figures(self):
        """The matplotlib figures of the panel (vector output in the PDF)."""
        if self.panel is None or not self.include.isChecked():
            return []
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        return [canvas.figure for canvas in self.panel.findChildren(FigureCanvasQTAgg)]

    def copy(self):
        refs = "\n".join(f"[{k}] {citations.reference_text(key)}" for k, key in enumerate(self.keys, 1))
        QApplication.clipboard().setText(self.methods.toPlainText() + "\n\nReferences\n" + refs)
        self.status.setText("Methods paragraph and references copied to the clipboard")

    def _ask(self, caption, name, filt):
        path, _ = QFileDialog.getSaveFileName(self, caption, os.path.join(self.directory, name), filt)
        return path

    def save_bib(self, path=None):
        path = path or self._ask("Save BibTeX", "references.bib", "BibTeX (*.bib)")
        if path:
            with open(path, "w") as f:
                f.write(self.bib.toPlainText())
            self.status.setText(f"Saved {path}")
        return path

    def export_html(self, path=None):
        path = path or self._ask("Export HTML report", "report.html", "HTML (*.html)")
        if path:
            with open(path, "w") as f:
                f.write(report_html(*self._content()))
            self.status.setText(f"Saved {path}")
        return path

    def export_pdf(self, path=None):
        path = path or self._ask("Export PDF report", "report.pdf", "PDF (*.pdf)")
        if path:
            write_pdf(path, *self._content(), panel_figures_=self._figures())
            self.status.setText(f"Saved {path}")
        return path


# ---------------------------------------------------------------------------------------------
# Report of the whole analysis session (snow.gui.core.pipeline_report)
# ---------------------------------------------------------------------------------------------

def _parse_frames(text, n_frames, current):
    """'current', '0, 10, -1' or 'a:b:step' (Python-like, -1 = last) → sorted frame indices."""
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part in ("current", "c", "."):
            out.append(current)
        elif ":" in part:
            bits = [int(b) if b.strip() else None for b in part.split(":")]
            out += list(range(n_frames))[slice(*bits)]
        else:
            i = int(part)
            out.append(i + n_frames if i < 0 else i)
    return sorted({min(max(0, i), max(0, n_frames - 1)) for i in out})


class PipelineReportDialog(QDialog):
    """Options of the session report (sections, title, author, snapshot frames) and HTML / PDF export."""

    def __init__(self, window, parent=None):
        from PySide6.QtWidgets import QFormLayout, QGridLayout, QLineEdit, QSpinBox
        from snow.gui.core import pipeline_report as R
        super().__init__(parent or window)
        self.window = window
        self.setWindowTitle("Analysis report")
        self.resize(760, 680)
        layout = QVBoxLayout(self)
        info = QLabel("A report of the session: data, pipeline with parameters, outputs of every modifier with "
                      "plots, time series, viewport snapshots, the results panels open in the data inspector and "
                      "the references. Export it as HTML (one self-contained file) or PDF.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        form = QFormLayout()
        source = window.pipeline.source
        base = os.path.splitext(os.path.basename(getattr(source, "path", "") or "session"))[0]
        self.title_edit = QLineEdit(f"Analysis of {base}")
        form.addRow("Title", self.title_edit)
        self.author = QLineEdit(window.settings_store.value("report/author", "") if hasattr(window, "settings_store")
                                else "")
        form.addRow("Author", self.author)
        self.frames = QLineEdit("current")
        self.frames.setToolTip("Frames to snapshot: 'current', a list '0, 10, -1' or a range 'start:stop:step' "
                               "(-1 = last frame)")
        form.addRow("Snapshot frames", self.frames)
        size = QHBoxLayout()
        self.snap_w, self.snap_h = QSpinBox(), QSpinBox()
        w, h = window.viewport.plotter.window_size
        for spin, value in ((self.snap_w, 1200), (self.snap_h, int(round(1200 * h / max(w, 1))))):
            spin.setRange(100, 8000)
            spin.setValue(value)
            size.addWidget(spin)
        size.addStretch(1)
        form.addRow("Snapshot size (px)", size)
        self.rows = QSpinBox()
        self.rows.setRange(5, 100000)
        self.rows.setValue(40)
        self.rows.setToolTip("Rows of the data tables written in the report (evenly sampled when longer)")
        form.addRow("Table rows (max)", self.rows)
        self.every = QSpinBox()
        self.every.setRange(0, 100000)
        self.every.setSpecialValueText("no")
        n = window.pipeline.n_frames
        self.every.setValue(max(1, n // 100) if n > 1 else 0)
        self.every.setToolTip("If the time series were not computed in the data inspector, compute them for the "
                              "report on every n-th frame")
        form.addRow("Compute time series every n-th frame", self.every)
        layout.addLayout(form)
        layout.addWidget(QLabel("Sections"))
        grid = QGridLayout()
        self.sections = {}
        for k, (key, label) in enumerate(R.SECTIONS):
            box = QCheckBox(label)
            box.setChecked(True)
            self.sections[key] = box
            grid.addWidget(box, k // 2, k % 2)
        layout.addLayout(grid)
        layout.addWidget(QLabel("Methods paragraph (generated; edit it freely)"))
        modifiers = window.pipeline.snapshot()
        text, self.method_keys = citations.methods_text(R.methods_items(window.pipeline, modifiers))
        self.methods = QPlainTextEdit(text)
        layout.addWidget(self.methods, 1)
        row = QHBoxLayout()
        for text_, icon, slot in (("Export HTML…", "file", self.export_html), ("Export PDF…", "file", self.export_pdf),
                                  ("Save BibTeX…", "save", self.save_bib)):
            b = QPushButton(icons.icon(icon), text_)
            b.clicked.connect(slot)
            row.addWidget(b)
        self.open_after = QCheckBox("Open after export")
        self.open_after.setChecked(True)
        row.addWidget(self.open_after)
        row.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._keys = list(self.method_keys)

    def options(self):
        from snow.gui.core import pipeline_report as R
        w = self.window
        frames = _parse_frames(self.frames.text(), w.pipeline.n_frames, int(getattr(w, "current_frame_index", 0)))
        return R.ReportOptions(title=self.title_edit.text().strip() or "Analysis report",
                               author=self.author.text().strip(),
                               sections={k for k, box in self.sections.items() if box.isChecked()},
                               snapshot_frames=frames, snapshot_size=(self.snap_w.value(), self.snap_h.value()),
                               max_table_rows=self.rows.value(), series_every=self.every.value(),
                               methods=self.methods.toPlainText().strip())

    def blocks(self):
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QProgressDialog
        from snow.gui.core import pipeline_report as R
        options = self.options()
        if hasattr(self.window, "settings_store"):
            self.window.settings_store.setValue("report/author", options.author)
        progress = QProgressDialog("Preparing the report…", None, 0, 0, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(200)

        def step(text):
            progress.setLabelText(text + "…")
            QApplication.processEvents()

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            panels = ()
            if "panels" in options.sections:
                step("Collecting the results panels")
                panels = inspector_panels(self.window)
            blocks, self._keys = R.collect_blocks(self.window, options, step, panels)
        finally:
            QApplication.restoreOverrideCursor()
            progress.close()
        return options.title, blocks

    def _ask(self, caption, name, filt):
        base = self.window._last_dir() if hasattr(self.window, "_last_dir") else os.getcwd()
        path, _ = QFileDialog.getSaveFileName(self, caption, os.path.join(base, name), filt)
        return path

    def _done(self, path):
        self.status.setText(f"Saved {path}")
        if self.open_after.isChecked() and not os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def export_html(self, path=None):
        from snow.gui.core import pipeline_report as R
        path = path or self._ask("Export HTML report", "analysis_report.html", "HTML (*.html)")
        if path:
            title, blocks = self.blocks()
            R.write_report_html(path, title, blocks)
            self._done(path)
        return path

    def export_pdf(self, path=None):
        from snow.gui.core import pipeline_report as R
        path = path or self._ask("Export PDF report", "analysis_report.pdf", "PDF (*.pdf)")
        if path:
            title, blocks = self.blocks()
            R.write_report_pdf(path, title, blocks)
            self._done(path)
        return path

    def save_bib(self, path=None):
        from snow.gui.core import pipeline_report as R
        path = path or self._ask("Save BibTeX", "references.bib", "BibTeX (*.bib)")
        if path:
            keys = list(self._keys)
            for k in R.modifier_citations(self.window.pipeline.modifiers):
                if k not in keys:
                    keys.append(k)
            with open(path, "w") as f:
                f.write(citations.bibtex(keys))
            self.status.setText(f"Saved {path}")
        return path


def pipeline_report_dialog(window):
    """Entry point for the main window menu: report of the current analysis session."""
    from PySide6.QtWidgets import QMessageBox
    if window.pipeline.source is None:
        QMessageBox.information(window, "Analysis report", "Load a structure or trajectory first.")
        return None
    dialog = PipelineReportDialog(window)
    dialog.exec()
    return dialog
