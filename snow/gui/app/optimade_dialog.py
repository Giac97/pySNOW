"""Search OPTIMADE databases (Materials Project, OQMD, NOMAD, Alexandria, COD, JARVIS, AFLOW, Materials Cloud, ...)
and open the structures found.

    OptimadeDialog(window).exec()
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from snow.gui.app import icons
from snow.gui.core import optimade

SETTINGS_PREFIX = "optimade/"
DEFAULT_SELECTED = ("optimade.materialsproject.org", "alexandria.icams.rub.de/pbe", "oqmd.org")


class _Item(QTableWidgetItem):
    def __lt__(self, other):
        a, b = self.data(Qt.UserRole), other.data(Qt.UserRole)
        if a is not None and b is not None:
            return a < b
        return self.text() < other.text()


def _item(value, fmt="{:.3f}"):
    if isinstance(value, bool) or value is None or value == "":
        text = "–" if value in (None, "") else str(value)
        num = None
    elif isinstance(value, (int, float)):
        text = fmt.format(value) if isinstance(value, float) else str(value)
        num = float(value)
    else:
        text, num = str(value), None
    item = _Item(text)
    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
    if num is not None:
        item.setData(Qt.UserRole, num)
        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return item


def _range(lo, hi, value, decimals=0, special="–", step=1.0):
    w = QDoubleSpinBox() if decimals else QSpinBox()
    if decimals:
        w.setDecimals(decimals)
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setSpecialValueText(special)
    w.setValue(value)
    return w


def _elements(text):
    return [e.strip().capitalize() for e in text.replace(",", " ").replace("-", " ").split() if e.strip()]


class OptimadeDialog(QDialog):
    """Search one or several OPTIMADE databases in background threads; open the selected structures."""

    COLUMNS = ["Database", "ID", "Formula", "Sites", "Elements", "Space group", "Band gap (eV)", "E hull (eV/at)",
               "E form (eV/at)"]
    EXTRA_COLUMNS = {"Band gap (eV)": "band_gap", "E hull (eV/at)": "hull", "E form (eV/at)": "formation_energy"}

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.setWindowTitle("Search OPTIMADE databases")
        self.resize(1150, 700)
        self._pool = ThreadPoolExecutor(8)
        self._jobs = []           # (future, kind, payload)
        self.databases = []
        self.state = {}           # base_url -> {'name', 'extras', 'next', 'history', 'total', 'error'}
        self.records = []
        self.page = 1
        self.last_path = None
        self.opened = []

        layout = QVBoxLayout(self)
        intro = QLabel("OPTIMADE is the common API of materials databases (providers.optimade.org). Choose one or "
                       "more databases, give the criteria and search; the structures are saved as extended XYZ in "
                       f"{optimade.cache_dir()} (with the full entry in .ref.json) and opened. Band gap, stability "
                       "and space group use each database's own fields and are skipped where they do not exist.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter, 1)

        # --- databases ---------------------------------------------------------------------------------
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.db_filter = QLineEdit()
        self.db_filter.setPlaceholderText("Filter databases…")
        self.db_filter.textChanged.connect(self._filter_databases)
        lv.addWidget(self.db_filter)
        self.db_list = QListWidget()
        self.db_list.setToolTip("Checked databases are searched in parallel")
        lv.addWidget(self.db_list, 1)
        row = QHBoxLayout()
        self.refresh_button = QPushButton("Refresh list")
        self.refresh_button.setIcon(icons.icon("refresh"))
        self.refresh_button.setToolTip("Reload the list of databases from providers.optimade.org")
        self.refresh_button.clicked.connect(lambda: self.load_databases(refresh=True))
        row.addWidget(self.refresh_button)
        self.db_origin = QLabel("")
        self.db_origin.setProperty("muted", True)
        row.addWidget(self.db_origin, 1)
        lv.addLayout(row)
        self.custom_url = QLineEdit()
        self.custom_url.setPlaceholderText("Other base URL (https://…), Enter to add")
        self.custom_url.returnPressed.connect(self._add_custom)
        lv.addWidget(self.custom_url)
        splitter.addWidget(left)

        # --- criteria and results ------------------------------------------------------------------------
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        criteria = QGroupBox("Criteria")
        grid = QHBoxLayout(criteria)
        f1, f2 = QFormLayout(), QFormLayout()
        grid.addLayout(f1, 1)
        grid.addLayout(f2, 1)
        er = QHBoxLayout()
        self.elements = QLineEdit()
        self.elements.setPlaceholderText("e.g. Pd H")
        er.addWidget(self.elements, 1)
        self.element_mode = QComboBox()
        self.element_mode.addItem("contains all", "contains")
        self.element_mode.addItem("only these", "only")
        self.element_mode.addItem("any of", "any")
        er.addWidget(self.element_mode)
        f1.addRow("Elements", er)
        self.exclude = QLineEdit()
        self.exclude.setPlaceholderText("e.g. O")
        f1.addRow("Without", self.exclude)
        fr = QHBoxLayout()
        self.formula = QLineEdit()
        self.formula.setPlaceholderText("e.g. PdH, SiO2, AB2")
        fr.addWidget(self.formula, 1)
        self.formula_kind = QComboBox()
        self.formula_kind.addItem("reduced", "reduced")
        self.formula_kind.addItem("anonymous", "anonymous")
        self.formula_kind.addItem("descriptive contains", "descriptive")
        fr.addWidget(self.formula_kind)
        f1.addRow("Formula", fr)
        ne = QHBoxLayout()
        self.nel_min, self.nel_max = _range(0, 20, 0), _range(0, 20, 0)
        ne.addWidget(self.nel_min)
        ne.addWidget(QLabel("to"))
        ne.addWidget(self.nel_max)
        f1.addRow("Elements count", ne)
        ns = QHBoxLayout()
        self.ns_min, self.ns_max = _range(0, 100000, 0), _range(0, 100000, 0)
        ns.addWidget(self.ns_min)
        ns.addWidget(QLabel("to"))
        ns.addWidget(self.ns_max)
        f1.addRow("Sites", ns)
        self.space_group = QLineEdit()
        self.space_group.setPlaceholderText("number (e.g. 225) or symbol")
        f2.addRow("Space group", self.space_group)
        bg = QHBoxLayout()
        self.gap_min = _range(-0.01, 100, -0.01, 2, "–", 0.1)
        self.gap_max = _range(-0.01, 100, -0.01, 2, "–", 0.1)
        bg.addWidget(self.gap_min)
        bg.addWidget(QLabel("to"))
        bg.addWidget(self.gap_max)
        f2.addRow("Band gap (eV)", bg)
        self.hull = _range(-0.001, 10, -0.001, 3, "–", 0.01)
        self.hull.setToolTip("Maximum energy above the convex hull (eV/atom), where the database provides it")
        f2.addRow("E above hull ≤", self.hull)
        self.raw = QLineEdit()
        self.raw.setPlaceholderText('raw OPTIMADE filter, e.g. nsites<10 AND _mp_chemical_system="H-Pd"')
        f2.addRow("Raw filter", self.raw)
        self.page_limit = QSpinBox()
        self.page_limit.setRange(1, 500)
        self.page_limit.setValue(25)
        f2.addRow("Per page", self.page_limit)
        rv.addWidget(criteria)
        self.preview = QLineEdit()
        self.preview.setReadOnly(True)
        self.preview.setToolTip("Filter sent (database-specific fields of the first checked database)")
        for w in (self.elements, self.exclude, self.formula, self.space_group, self.raw):
            w.textChanged.connect(self._update_preview)
            w.returnPressed.connect(self.search)
        for w in (self.element_mode, self.formula_kind):
            w.currentIndexChanged.connect(self._update_preview)
        for w in (self.nel_min, self.nel_max, self.ns_min, self.ns_max, self.gap_min, self.gap_max, self.hull):
            w.valueChanged.connect(self._update_preview)
        pr = QHBoxLayout()
        lab = QLabel("Filter")
        lab.setProperty("muted", True)
        pr.addWidget(lab)
        pr.addWidget(self.preview, 1)
        self.search_button = QPushButton("Search")
        self.search_button.setIcon(icons.icon("next"))
        self.search_button.setDefault(True)
        self.search_button.clicked.connect(self.search)
        pr.addWidget(self.search_button)
        rv.addLayout(pr)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)   # database order until a click
        self.table.cellDoubleClicked.connect(lambda *_: self.open_selected())
        rv.addWidget(self.table, 1)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rv.addWidget(self.status)
        buttons = QHBoxLayout()
        self.prev_button = QPushButton("Previous page")
        self.prev_button.setIcon(icons.icon("prev"))
        self.prev_button.clicked.connect(self.previous_page)
        self.next_button = QPushButton("Next page")
        self.next_button.setIcon(icons.icon("next"))
        self.next_button.clicked.connect(self.next_page)
        self.download_button = QPushButton("Download only")
        self.download_button.setIcon(icons.icon("save"))
        self.download_button.setToolTip("Save the selected structures without opening them")
        self.download_button.clicked.connect(lambda: self.open_selected(open_it=False))
        self.open_button = QPushButton("Open selected")
        self.open_button.setIcon(icons.icon("open"))
        self.open_button.setToolTip("Download and open (several selected: one multi-frame file)")
        self.open_button.clicked.connect(self.open_selected)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        for b in (self.prev_button, self.next_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        for b in (self.download_button, self.open_button, close):
            buttons.addWidget(b)
        rv.addLayout(buttons)
        splitter.addWidget(right)
        splitter.setSizes([260, 890])

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._restore()
        self._update_buttons()
        self.load_databases()

    # --- persistence -------------------------------------------------------------------------------------

    def _settings(self):
        return QSettings("pySNOW", "snow-gui")

    def criteria(self):
        return {"elements": self.elements.text(), "element_mode": self.element_mode.currentData(),
                "exclude": self.exclude.text(), "formula": self.formula.text(),
                "formula_kind": self.formula_kind.currentData(), "nel": [self.nel_min.value(), self.nel_max.value()],
                "nsites": [self.ns_min.value(), self.ns_max.value()], "space_group": self.space_group.text(),
                "gap": [self.gap_min.value(), self.gap_max.value()], "hull": self.hull.value(),
                "raw": self.raw.text(), "page_limit": self.page_limit.value()}

    def _restore(self):
        try:
            c = json.loads(self._settings().value(SETTINGS_PREFIX + "criteria", "") or "{}")
        except (TypeError, ValueError):
            c = {}
        self.elements.setText(c.get("elements", ""))
        for combo, key in ((self.element_mode, "element_mode"), (self.formula_kind, "formula_kind")):
            i = combo.findData(c.get(key))
            if i >= 0:
                combo.setCurrentIndex(i)
        self.exclude.setText(c.get("exclude", ""))
        self.formula.setText(c.get("formula", ""))
        self.nel_min.setValue(c.get("nel", [0, 0])[0])
        self.nel_max.setValue(c.get("nel", [0, 0])[1])
        self.ns_min.setValue(c.get("nsites", [0, 0])[0])
        self.ns_max.setValue(c.get("nsites", [0, 0])[1])
        self.space_group.setText(c.get("space_group", ""))
        self.gap_min.setValue(c.get("gap", [-1, -1])[0])
        self.gap_max.setValue(c.get("gap", [-1, -1])[1])
        self.hull.setValue(c.get("hull", -1))
        self.raw.setText(c.get("raw", ""))
        self.page_limit.setValue(int(c.get("page_limit", 25)))

    def _save(self):
        s = self._settings()
        s.setValue(SETTINGS_PREFIX + "criteria", json.dumps(self.criteria()))
        s.setValue(SETTINGS_PREFIX + "selected", json.dumps([d["base_url"] for d in self.checked_databases()]))

    # --- databases --------------------------------------------------------------------------------------

    def load_databases(self, refresh=False):
        self.refresh_button.setEnabled(False)
        self.db_origin.setText("Loading the list…")
        self._submit("providers", None, lambda: optimade.providers(refresh=refresh))

    def _show_databases(self, result):
        dbs, origin = result
        self.refresh_button.setEnabled(True)
        try:
            selected = set(json.loads(self._settings().value(SETTINGS_PREFIX + "selected", "") or "[]"))
        except (TypeError, ValueError):
            selected = set()
        if not selected:
            selected = {d["base_url"] for d in dbs if any(k in d["base_url"] for k in DEFAULT_SELECTED)}
        custom = [self.db_list.item(i).data(Qt.UserRole) for i in range(self.db_list.count())
                  if self.db_list.item(i).data(Qt.UserRole + 1)]
        self.db_list.clear()
        self.databases = list(dbs) + [c for c in custom if c["base_url"] not in {d["base_url"] for d in dbs}]
        for d in self.databases:
            self._add_database_item(d, d["base_url"] in selected)
        self.db_origin.setText({"cache": "cached list", "network": "from providers.optimade.org",
                                "fallback": "built-in list (offline)"}.get(origin, origin) +
                               f", {len(dbs)} databases")
        self._update_preview()

    def _add_database_item(self, d, checked, custom=False):
        item = QListWidgetItem(d["name"])
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        item.setToolTip(f"{d['base_url']}\n{d.get('provider', '')}\n{(d.get('description') or '')[:300]}")
        item.setData(Qt.UserRole, d)
        item.setData(Qt.UserRole + 1, custom)
        self.db_list.addItem(item)
        return item

    def _add_custom(self):
        url = self.custom_url.text().strip().rstrip("/")
        if not url.startswith("http"):
            return
        d = {"name": url.split("//", 1)[-1], "base_url": url, "provider": "custom", "description": ""}
        self.databases.append(d)
        self._add_database_item(d, True, custom=True)
        self.custom_url.clear()

    def _filter_databases(self, text):
        text = text.lower()
        for i in range(self.db_list.count()):
            item = self.db_list.item(i)
            d = item.data(Qt.UserRole)
            item.setHidden(bool(text) and text not in (d["name"] + " " + d["base_url"] + " " +
                                                       d.get("provider", "")).lower())

    def checked_databases(self):
        return [self.db_list.item(i).data(Qt.UserRole) for i in range(self.db_list.count())
                if self.db_list.item(i).checkState() == Qt.Checked]

    def set_checked(self, urls):
        """Check exactly the databases whose base URL contains one of `urls` (scripts and tests)."""
        for i in range(self.db_list.count()):
            item = self.db_list.item(i)
            on = any(u in item.data(Qt.UserRole)["base_url"] for u in urls)
            item.setCheckState(Qt.Checked if on else Qt.Unchecked)

    # --- filters -----------------------------------------------------------------------------------------

    def filter_args(self):
        """Keyword arguments of `optimade.build_filter` from the widgets (read in the GUI thread)."""
        gap = (self.gap_min.value() if self.gap_min.value() >= 0 else None,
               self.gap_max.value() if self.gap_max.value() >= 0 else None)
        return dict(elements=_elements(self.elements.text()), element_mode=self.element_mode.currentData(),
                    exclude=_elements(self.exclude.text()), nelements=(self.nel_min.value(), self.nel_max.value()),
                    formula=self.formula.text(), formula_kind=self.formula_kind.currentData(),
                    nsites=(self.ns_min.value(), self.ns_max.value()), space_group=self.space_group.text(),
                    band_gap=gap, max_hull=self.hull.value() if self.hull.value() >= 0 else None,
                    raw=self.raw.text())

    def filter_for(self, extras, args=None):
        return optimade.build_filter(**(args or self.filter_args()), extras=extras)

    def _update_preview(self, *args):
        dbs = self.checked_databases()
        extras = self.state.get(dbs[0]["base_url"], {}).get("extras", {}) if dbs else {}
        try:
            text, notes = self.filter_for(extras)
        except ValueError as err:
            self.preview.setText(f"⚠ {err}")
            return
        where = dbs[0]["name"] if dbs and extras else "the databases without these fields"
        self.preview.setText(text + (f"   [not applied for {where}: {', '.join(notes)}]" if notes else ""))

    # --- background jobs ---------------------------------------------------------------------------------

    def _submit(self, kind, payload, fn):
        self._jobs.append((self._pool.submit(fn), kind, payload))
        self._timer.start()
        self._update_buttons()

    def _busy(self):
        return any(kind in ("search", "download") for _, kind, _ in self._jobs)

    def _poll(self):
        done = [j for j in self._jobs if j[0].done()]
        for job in done:
            self._jobs.remove(job)
            future, kind, payload = job
            try:
                result = future.result()
            except Exception as err:
                result, error = None, f"{type(err).__name__}: {err}" if not isinstance(err, optimade.OptimadeError) \
                    else str(err)
            else:
                error = None
            if kind == "providers":
                self._show_databases(result if result is not None else (optimade.fallback_providers(), "fallback"))
            elif kind == "search":
                self._search_done(payload, result, error)
            elif kind == "download":
                self._download_done(payload, result, error)
        if not self._jobs:
            self._timer.stop()
        if done:
            self._update_buttons()

    def _update_buttons(self):
        busy = self._busy()
        self.search_button.setEnabled(not busy)
        has_next = any(s.get("next") for s in self.state.values())
        self.next_button.setEnabled(not busy and has_next)
        self.prev_button.setEnabled(not busy and self.page > 1)
        self.open_button.setEnabled(not busy and bool(self.records))
        self.download_button.setEnabled(not busy and bool(self.records))

    # --- search ------------------------------------------------------------------------------------------

    def search(self):
        if self._busy():
            return
        dbs = self.checked_databases()
        if not dbs:
            self.status.setText("Check at least one database")
            return
        try:
            self.filter_for({})
        except ValueError as err:
            self.status.setText(str(err))
            return
        self._save()
        self.page = 1
        self.records = []
        self.table.setRowCount(0)
        self.state = {d["base_url"]: {"name": d["name"], "history": [], "status": "searching…"} for d in dbs}
        limit = self.page_limit.value()
        args = self.filter_args()
        for d in dbs:
            base = d["base_url"]

            def job(base=base):
                extras = optimade.extra_fields(optimade.structure_properties(base))
                text, notes = optimade.build_filter(**args, extras=extras)
                fields = optimade.STANDARD_FIELDS + sorted(set(extras.values()))
                result = optimade.search(base, text, limit, fields=fields)
                result.update(extras=extras, notes=notes, filter=text)
                return result

            self._submit("search", (base, 1), job)
        self._show_status()

    def _page(self, delta):
        if self._busy():
            return
        target = self.page + delta
        jobs = 0
        for base, s in self.state.items():
            if delta > 0:
                url = s.get("next")
            else:
                hist = s.get("history", [])
                url = hist[target - 1] if 0 < target <= len(hist) else None
            if not url:
                s["status"] = "no more results" if delta > 0 else s.get("status", "")
                continue
            self._submit("search", (base, target),
                         lambda base=base, url=url: dict(optimade.search(base, url=url),
                                                         extras=self.state[base].get("extras", {})))
            s["status"] = "loading…"
            jobs += 1
        if jobs:
            self.page = target
            self.records = [r for r in self.records if r["base_url"] not in
                            {b for b, s in self.state.items() if s["status"] == "loading…"}]
        self._show_status()

    def next_page(self):
        self._page(+1)

    def previous_page(self):
        self._page(-1)

    def _search_done(self, payload, result, error):
        base, page = payload
        s = self.state.get(base)
        if s is None or page != self.page:
            return
        if error:
            s.update(status=f"error: {error}", next=None)
        else:
            hist = s.setdefault("history", [])
            first_ids = [e["id"] for e in result["entries"][:3]]
            if page > len(hist) and page > 1 and first_ids and first_ids == s.get("first_ids_prev"):
                s.update(status="the server does not paginate", next=None)
                self._show_status()
                return
            s["first_ids_prev"] = first_ids
            while len(hist) < page:
                hist.append(None)
            hist[page - 1] = result["url"]
            s.update(next=result["next"], total=result.get("total"), extras=result.get("extras", {}),
                     notes=result.get("notes", s.get("notes", [])))
            n = len(result["entries"])
            total = result.get("total")
            s["status"] = (f"{total} found" if isinstance(total, int) else f"{n} on this page") + \
                (f" (ignored: {', '.join(s['notes'])})" if s.get("notes") else "")
            for e in result["entries"]:
                self.records.append(self._record(base, s, e))
            if base == next(iter(self.state)):
                self._update_preview()
        self._fill_table()
        self._show_status()

    def _record(self, base, s, entry):
        a = entry["attributes"]
        extras = s.get("extras", {})

        def value(key):
            name = extras.get(key)
            v = a.get(name) if name else None
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        sg = a.get(extras.get("space_group_symbol", "")) if extras.get("space_group_symbol") else None
        sgn = a.get(extras.get("space_group_number", "")) if extras.get("space_group_number") else None
        sg_text = " ".join(str(x) for x in (sgn, sg) if x not in (None, ""))
        elements = a.get("elements")
        return {"base_url": base, "database": s["name"], "id": entry["id"], "attributes": a,
                "formula": a.get("chemical_formula_reduced") or a.get("chemical_formula_descriptive") or "",
                "nsites": a.get("nsites"), "elements": " ".join(elements) if isinstance(elements, list) else "",
                "space_group": sg_text, "band_gap": value("band_gap"), "hull": value("hull"),
                "formation_energy": value("formation_energy")}

    def _fill_table(self):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.records))
        for r, rec in enumerate(self.records):
            values = [rec["database"], rec["id"], rec["formula"], rec["nsites"], rec["elements"], rec["space_group"],
                      rec["band_gap"], rec["hull"], rec["formation_energy"]]
            for c, v in enumerate(values):
                item = _item(v)
                item.setData(Qt.UserRole + 1, r)
                if c == 0:
                    item.setToolTip(rec["base_url"])
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)

    def _show_status(self):
        lines = [f"{s['name']}: {s.get('status', '')}" for s in self.state.values()]
        self.status.setText(f"Page {self.page}. " + " · ".join(lines))

    # --- open --------------------------------------------------------------------------------------------

    def selected_records(self):
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.records[self.table.item(r, 0).data(Qt.UserRole + 1)] for r in rows]

    def open_selected(self, open_it=True):
        recs = self.selected_records()
        if not recs:
            self.status.setText("Select one or more structures first")
            return
        if self._busy():
            return

        def job():
            paths, errors = [], []
            for rec in recs:
                try:
                    paths.append(optimade.download(rec["base_url"], rec["id"], _short(rec["database"]),
                                                   rec["attributes"]))
                except Exception as err:
                    errors.append(f"{rec['id']}: {err}")
            combined = None
            if len(paths) > 1:
                combined = os.path.join(optimade.cache_dir(), f"selection_{time.strftime('%Y%m%d-%H%M%S')}.xyz")
                with open(combined, "w") as out:
                    for p in paths:
                        with open(p) as f:
                            out.write(f.read())
            return paths, combined, errors

        self.status.setText(f"Downloading {len(recs)} structure(s)…")
        self._submit("download", open_it, job)

    def _download_done(self, open_it, result, error):
        if error:
            self.status.setText(f"Download failed: {error}")
            return
        paths, combined, errors = result
        if errors:
            QMessageBox.warning(self, "OPTIMADE", "Some structures could not be downloaded:\n\n" + "\n".join(errors))
        if not paths:
            self.status.setText("Nothing downloaded")
            return
        self.opened = paths
        self.last_path = combined or paths[0]
        if not open_it:
            self.status.setText(f"Saved {len(paths)} file(s) in {os.path.dirname(paths[0])}")
            return
        ok = self.window.open_file(self.last_path)
        self.status.setText(f"Opened {self.last_path}" if ok is not False else f"Could not open {self.last_path}")
        if ok is not False and self.isModal():
            self.accept()

    def done(self, result):
        self._timer.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().done(result)


def _short(name):
    """Short database tag for file names ('The Materials Project' → 'materials_project')."""
    import re
    words = re.sub(r"\(.*?\)|-.*$", "", name).lower().replace("the ", "").split()
    tag = "_".join(words)[:30] or "optimade"
    paren = re.search(r"\((\w+)\)", name)
    return tag + (f"_{paren.group(1).lower()}" if paren else "")


__all__ = ["OptimadeDialog"]
