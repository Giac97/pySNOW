"""Undo/redo history of the pipeline (serialized states) and session files."""

import json

SESSION_VERSION = 1


class History:
    """Undo/redo history of states as a tree: going back and making a different change starts a new branch, and
    the previous one is kept (it can be reached with `goto`). `states` is the current branch: the path from the
    oldest kept state to the current one and on along the redo states; `undo`/`redo` move along it."""

    def __init__(self, initial, limit=200):
        self.limit = limit
        self.reset(initial)

    def reset(self, state, label="Start"):
        import time
        self.nodes = {0: {"state": state, "parent": None, "children": [], "next": None, "label": label,
                          "time": time.time()}}
        self.root = self.cur = 0
        self._new_id = 1

    # --- navigation ----------------------------------------------------------------------------

    @property
    def current(self):
        return self.nodes[self.cur]["state"]

    def path(self):
        """Node ids of the current branch (root → current → redo tip)."""
        ids = []
        node = self.cur
        while node is not None:
            ids.append(node)
            node = self.nodes[node]["parent"]
        ids.reverse()
        node = self.nodes[self.cur]["next"]
        while node is not None:
            ids.append(node)
            node = self.nodes[node]["next"]
        return ids

    @property
    def states(self):
        return [self.nodes[i]["state"] for i in self.path()]

    @property
    def index(self):
        return self.path().index(self.cur)

    def push(self, state, label="") -> bool:
        """Record a new state after the current one (ignored if equal to it); a previous redo branch is kept as
        a side branch of the tree."""
        import time
        if state == self.current:
            return False
        node = self._new_id
        self._new_id += 1
        self.nodes[node] = {"state": state, "parent": self.cur, "children": [], "next": None, "label": label,
                            "time": time.time()}
        self.nodes[self.cur]["children"].append(node)
        self.nodes[self.cur]["next"] = node
        self.cur = node
        self._prune()
        return True

    def can_undo(self):
        return self.nodes[self.cur]["parent"] is not None

    def can_redo(self):
        return self.nodes[self.cur]["next"] is not None

    def undo(self):
        if self.can_undo():
            self.cur = self.nodes[self.cur]["parent"]
        return self.current

    def redo(self):
        if self.can_redo():
            self.cur = self.nodes[self.cur]["next"]
        return self.current

    def goto(self, node):
        """Make a node of any branch the current state (its branch becomes the redo/undo path)."""
        if node not in self.nodes:
            raise KeyError(node)
        child = node
        parent = self.nodes[node]["parent"]
        while parent is not None:
            self.nodes[parent]["next"] = child
            child, parent = parent, self.nodes[parent]["parent"]
        self.cur = node
        return self.current

    def _prune(self):
        """Keep at most `limit` states along the path to the current one: older ones (and the branches hanging
        from them) are dropped."""
        depth = 0
        node = self.cur
        while self.nodes[node]["parent"] is not None:
            node = self.nodes[node]["parent"]
            depth += 1
        while depth + 1 > self.limit:
            old = self.root
            keep = self.nodes[old]["next"]
            for child in self.nodes[old]["children"]:
                if child != keep:
                    self._drop(child)
            del self.nodes[old]
            self.root = keep
            self.nodes[keep]["parent"] = None
            depth -= 1

    def _drop(self, node):
        for child in self.nodes[node]["children"]:
            self._drop(child)
        del self.nodes[node]

    def tree(self):
        """[(node id, depth in the tree, label, time, current?, on the current branch?)] in display order:
        depth-first, the current branch first at each fork."""
        on_path = set(self.path())
        out = []

        def visit(node, depth):
            n = self.nodes[node]
            out.append((node, depth, n["label"], n["time"], node == self.cur, node in on_path))
            children = sorted(n["children"], key=lambda c: (c != n["next"], -self.nodes[c]["time"]))
            for k, child in enumerate(children):
                visit(child, depth if k == 0 else depth + 1)
        visit(self.root, 0)
        return out


def describe_change(old, new):
    """Short description of the difference between two pipeline states (JSON strings of the modifiers)."""
    try:
        a, b = json.loads(old), json.loads(new)
    except (TypeError, ValueError):
        return "Change"
    title = lambda d: d.get("title") or d.get("type", "?")          # noqa: E731
    if len(b) == len(a) + 1:
        added = next((d for k, d in enumerate(b) if k >= len(a) or d != a[k]), b[-1])
        return f"Added {title(added)}"
    if len(b) == len(a) - 1:
        removed = next((d for k, d in enumerate(a) if k >= len(b) or d != b[k]), a[-1])
        return f"Removed {title(removed)}"
    if len(a) == len(b):
        diffs = [k for k in range(len(a)) if a[k] != b[k]]
        if len(diffs) == 2 and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]:
            return f"Moved {title(a[diffs[0]])}"
        if len(diffs) == 1:
            k = diffs[0]
            x, y = a[k], b[k]
            if x.get("enabled") != y.get("enabled"):
                return f"{'Enabled' if y.get('enabled') else 'Disabled'} {title(y)}"
            if x.get("title") != y.get("title"):
                return f"Renamed {title(x)} → {title(y)}"
            px, py = x.get("params", {}), y.get("params", {})
            changed = [p for p in py if px.get(p) != py.get(p)]
            if changed:
                p = changed[0]
                more = f" (+{len(changed) - 1})" if len(changed) > 1 else ""
                vx, vy = str(px.get(p))[:20], str(py.get(p))[:20]
                return f"{title(y)}: {p} {vx} → {vy}{more}"
            if y.get("type") == "EditAtoms" or "edit" in y.get("type", "").lower():
                return f"Edited atoms ({title(y)})"
        if diffs:
            return f"Changed {len(diffs)} modifiers"
    return "Pipeline changed"


def pipeline_state(modifiers) -> str:
    return json.dumps([m.to_dict() for m in modifiers], sort_keys=True, default=str)


def modifiers_from_state(state):
    from snow.gui.core.pipeline import Modifier
    return [Modifier.from_dict(d) for d in json.loads(state)]


def session_dict(source, modifiers, frame_index, camera, render_settings, picks=(), theme=""):
    """Everything needed to restore the work: data file, pipeline, frame, camera and display settings."""
    return {"version": SESSION_VERSION,
            "source": None if source is None else {"path": source.path, "format": source.fmt},
            "pipeline": [m.to_dict() for m in modifiers],
            "frame": int(frame_index),
            "camera": camera,
            "render": render_settings,
            "picks": [int(i) for i in picks],
            "theme": theme}


def save_session(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_session(path):
    with open(path) as f:
        data = json.load(f)
    if data.get("version", 0) > SESSION_VERSION:
        raise ValueError("The session was written by a newer version of pySNOW")
    return data
