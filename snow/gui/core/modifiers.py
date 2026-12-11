"""Pipeline modifiers wrapping the pySNOW analysis routines.

Each modifier declares its parameters (to build the GUI form), applies the corresponding snow
function to a `Frame` and can emit the equivalent lines of a standalone script.
"""

import json
import os
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from snow.catalysis import molecules as _molecules
from snow.descriptors import cna as snow_cna
from snow.descriptors.coordination import (agcn_calculator, bridge_gcn, coordination_number,
                                           four_hollow_gcn, three_hollow_gcn)
from snow.descriptors.distributions import (com_rdf_calculator, cut_layers, gdr_notnorm_calculator,
                                            pddf_calculator, pddf_calculator_by_elements)
from snow.descriptors.lae import LAE
from snow.descriptors.saxs import iq_from_pddf
from snow.descriptors.steinhardt import peratom_steinhardt
from snow.descriptors.shape_descriptors import (aspect_ratio, eccentricity, geometric_com, center_of_mass,
                                                gyr_desc, gyr_rad)
from snow.descriptors.strain_mono import strain_mono
from snow.descriptors.time_dependent import compute_MSD
from snow.gui.core import expressions
from snow.gui.core.frame import DataTable, SiteSet
from snow.gui.core.pipeline import Modifier, Param, register
from snow.misc.constants import mass
from snow.misc.rototranslation import align_axis_to_z, rotate_around_ax, translate_com_to_origin

CNA_PATTERNS = {
    0: "Unidentified",
    1: "Vertex (111)/(111)/(100)",
    2: "Edge (100)/distorted (111)",
    3: "Five-fold (555) axis",
    4: "FCC bulk",
    5: "Icosahedral center",
    6: "Edge (100)/(100)",
    7: "Twin-plane vertex",
    8: "Edge (111) re-entrance",
    9: "(111) re-entrance",
    10: "Edge (100)/(111)",
    11: "Vertex (100)/(111)",
    12: "(100) facet",
    13: "Five-fold axis (no center)",
    14: "Five-fold vertex",
    15: "(111) facet",
    16: "Twinning plane",
    17: "CNAP 17",
    18: "CNAP 18",
}

COLORMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "coolwarm", "RdBu_r", "Spectral_r",
             "turbo", "jet", "rainbow", "tab10", "tab20"]


_LIBRARY = {}


def _cnap_library():
    """The user CNAP library, re-read when its file changes."""
    from snow.descriptors.cnap_library import CNAPLibrary, default_path
    path = default_path()
    stamp = os.path.getmtime(path) if os.path.isfile(path) else None
    if _LIBRARY.get("key") != (path, stamp):
        _LIBRARY["key"], _LIBRARY["lib"] = (path, stamp), CNAPLibrary(path)
    return _LIBRARY["lib"]


# --- shared parameter definitions -------------------------------------------------------------

def _cutoff(default=3.0, label="Cutoff (Å)", tooltip="Nearest-neighbour cutoff distance"):
    return Param("cutoff", label, "float", default, 0.1, 50.0, 0.05, 3, tooltip=tooltip, suggest="cutoff")


_PBC = Param("pbc", "Periodic boundaries", "bool", False, suggest="pbc",
             tooltip="Use the simulation box of the frame (and its periodic directions) for minimum-image neighbours")


def _vector(text):
    if isinstance(text, str):
        text = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}.get(text.strip().lower(), text)
        values = [float(v) for v in text.replace(",", " ").split()]
    else:
        values = list(text)
    if len(values) != 3 or not np.any(values):
        raise ValueError(f"Expected a non-zero 3D vector, got '{text}'")
    return np.asarray(values, dtype=float)


def _selection(frame):
    sel = frame.properties.get("Selection")
    return None if sel is None else np.asarray(sel).astype(bool)


def _histogram_table(title, values, bins, x_label):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    counts, edges = np.histogram(values, bins=bins)
    return DataTable(title, 0.5 * (edges[1:] + edges[:-1]), {"Count": counts}, x_label, "Count", "bar")


def _counts_table(title, values, x_label):
    """Bar table counting occurrences of discrete values (e.g. coordination numbers)."""
    values, counts = np.unique(np.asarray(values), return_counts=True)
    return DataTable(title, values.astype(float), {"Count": counts}, x_label, "Count", "bar")


def _append_atoms(frame, elements, positions, skip=()):
    """Copy of `frame` with atoms appended; per-atom properties are padded (NaN, 0, '' or element colors)."""
    from snow.gui.core.elements import element_colors
    elements = np.asarray(elements).astype(str)
    n_new = len(elements)
    out = frame.copy()
    out.elements = np.concatenate([frame.elements, elements])
    out.positions = np.vstack([frame.positions, np.asarray(positions, float).reshape(-1, 3)])
    for name, values in frame.properties.items():
        values = np.asarray(values)
        if name in skip:
            continue
        if name == "Color":
            pad = element_colors(elements)
        elif values.dtype.kind in "biu":
            pad = np.zeros((n_new,) + values.shape[1:], dtype=values.dtype)
        elif values.dtype.kind == "f":
            pad = np.full((n_new,) + values.shape[1:], np.nan)
        else:
            pad = np.full((n_new,) + values.shape[1:], "", dtype=values.dtype)
        out.properties[name] = np.concatenate([values, pad])
    out.attributes["Number of atoms"] = out.n_atoms
    return out


# ==============================================================================================
# Transformations
# ==============================================================================================

@register
class AssignElements(Modifier):
    label = "Assign elements to types"
    modifies_structure = True
    category = "Modification"
    description = "Rename atom types, e.g. map LAMMPS numeric types to chemical symbols: '1=Au, 2=Pt'."
    params = [Param("mapping", "Mapping", "str", "1=Au, 2=Pt", tooltip="Comma separated type=Element pairs")]

    def _map(self):
        pairs = [p.split("=") for p in self["mapping"].replace(";", ",").split(",") if "=" in p]
        return {k.strip(): v.strip() for k, v in pairs}

    def apply(self, frame, ctx):
        mapping = self._map()
        out = frame.copy()
        out.elements = np.array([mapping.get(e, e) for e in frame.elements])
        return out

    def script(self):
        return [f"elements = np.array([{self._map()!r}.get(e, e) for e in elements])"]


@register
class CenterOfMass(Modifier):
    label = "Translate center of mass to origin"
    modifies_structure = True
    category = "Modification"
    description = "Shift the system so that its (mass-weighted or geometric) center is at the origin."
    params = [Param("mass_weighted", "Mass weighted", "bool", True)]
    script_imports = ["from snow.misc.rototranslation import translate_com_to_origin"]

    def apply(self, frame, ctx):
        out = frame.copy()
        out.positions = translate_com_to_origin(frame.positions, frame.elements if self["mass_weighted"] else None)
        return out

    def script(self):
        return [f"coords = translate_com_to_origin(coords, {'elements' if self['mass_weighted'] else 'None'})"]


@register
class Rotate(Modifier):
    label = "Rotate"
    modifies_structure = True
    category = "Modification"
    description = "Rotate the atoms around an axis passing through the geometric center (or the origin)."
    params = [
        Param("axis", "Axis", "str", "z", tooltip="x, y, z or a vector such as '1 1 0'"),
        Param("angle", "Angle (deg)", "float", 90.0, -360.0, 360.0, 5.0, 2),
        Param("about_center", "About geometric center", "bool", True),
    ]
    script_imports = ["from snow.misc.rototranslation import rotate_around_ax"]

    def apply(self, frame, ctx):
        center = geometric_com(frame.positions) if self["about_center"] else np.zeros(3)
        out = frame.copy()
        out.positions = rotate_around_ax(frame.positions - center, _vector(self["axis"]),
                                         np.radians(self["angle"])) + center
        return out

    def script(self):
        c = "coords.mean(axis=0)" if self["about_center"] else "np.zeros(3)"
        return [f"_center = {c}",
                f"coords = rotate_around_ax(coords - _center, {_vector(self['axis']).tolist()}, "
                f"np.radians({self['angle']})) + _center"]


@register
class AlignAxis(Modifier):
    label = "Align axis to z"
    modifies_structure = True
    category = "Modification"
    description = "Rotate the system so that the given axis becomes the z axis."
    params = [Param("axis", "Axis", "str", "1 1 1", tooltip="Vector such as '1 1 1'")]
    script_imports = ["from snow.misc.rototranslation import align_axis_to_z"]

    def apply(self, frame, ctx):
        out = frame.copy()
        out.positions = align_axis_to_z(frame.positions, _vector(self["axis"]))
        return out

    def script(self):
        return [f"coords = align_axis_to_z(coords, np.array({_vector(self['axis']).tolist()}))"]


# ==============================================================================================
# Selection and properties
# ==============================================================================================

@register
class ExpressionSelection(Modifier):
    label = "Expression selection"
    category = "Selection"
    description = ("Select atoms for which a boolean expression is true, e.g. "
                   "'CN < 9 and Element == \"Au\"'. Properties with spaces use '_' (CNA_pattern).")
    params = [
        Param("expression", "Expression", "expression", "CN < 12"),
        Param("mode", "Mode", "choice", "replace", choices=["replace", "add", "remove", "intersect"]),
    ]
    script_imports = ["from snow.gui.core.expressions import evaluate as evaluate_expression"]

    def apply(self, frame, ctx):
        new = expressions.evaluate(frame, self["expression"]).astype(bool)
        old = _selection(frame)
        if old is not None and self["mode"] != "replace":
            new = {"add": old | new, "remove": old & ~new, "intersect": old & new}[self["mode"]]
        out = frame.copy()
        out.properties["Selection"] = new.astype(int)
        out.attributes["Selected atoms"] = int(new.sum())
        return out

    def script(self):
        return ["# expression evaluated on a Frame built from the current arrays",
                "from snow.gui.core.frame import Frame",
                "_frame = Frame(elements, coords, properties=props)",
                f"_sel = evaluate_expression(_frame, {self['expression']!r}).astype(bool)",
                "props['Selection'] = _sel.astype(int)",
                "attrs['Selected atoms'] = int(_sel.sum())"]


@register
class InvertSelection(Modifier):
    label = "Invert selection"
    category = "Selection"
    description = "Select the atoms that are not selected and vice versa."
    params = []

    def apply(self, frame, ctx):
        sel = _selection(frame)
        sel = np.zeros(frame.n_atoms, bool) if sel is None else sel
        out = frame.copy()
        out.properties["Selection"] = (~sel).astype(int)
        out.attributes["Selected atoms"] = int((~sel).sum())
        return out

    def script(self):
        return ["props['Selection'] = 1 - props.get('Selection', np.zeros(len(coords), int))"]


@register
class DeleteSelected(Modifier):
    label = "Delete selected"
    modifies_structure = True
    category = "Selection"
    description = "Remove the selected atoms from the system (all following modifiers will not see them)."
    params = []

    def apply(self, frame, ctx):
        sel = _selection(frame)
        if sel is None:
            raise ValueError("No selection: add a selection modifier above this one")
        out = frame.subset(~sel)
        out.properties.pop("Selection", None)
        out.attributes["Number of atoms"] = out.n_atoms
        return out

    def script(self):
        return ["_keep = props.pop('Selection', np.zeros(len(coords), int)) == 0",
                "elements, coords = elements[_keep], coords[_keep]",
                "props = {k: np.asarray(v)[_keep] for k, v in props.items()}"]


def describe_edit(op) -> str:
    """One line describing an operation of EditAtoms."""
    def atoms(idx):
        idx = list(idx)
        return f"atom {idx[0]}" if len(idx) == 1 else (f"{len(idx)} atoms" if len(idx) > 4 else
                                                        "atoms " + ", ".join(map(str, idx)))
    kind = op.get("op")
    if kind == "delete":
        return f"Delete {atoms(op['indices'])}"
    if kind == "move":
        return f"Move {atoms(op['indices'])} by (" + ", ".join(f"{x:.3f}" for x in op["vector"]) + ") Å"
    if kind == "add":
        return f"Add {op['element']} at (" + ", ".join(f"{x:.3f}" for x in op["position"]) + ")"
    if kind == "element":
        return f"Set {atoms(op['indices'])} to {op['element']}"
    if kind == "select":
        return f"Select {atoms(op['indices'])}"
    return str(op)


def _edit_indices(op, n, k):
    idx = np.asarray(op["indices"], int)
    if len(idx) and (idx.min() < 0 or idx.max() >= n):
        raise ValueError(f"Edit {k + 1} ({describe_edit(op)}) refers to atom {int(idx.max())}, but this frame has "
                         f"{n} atoms at that point")
    return idx


@register
class EditAtoms(Modifier):
    label = "Edit atoms"
    modifies_structure = True
    category = "Modification"
    description = ("Atoms deleted, moved, added or changed by hand in the viewport (Edit menu), applied in order. "
                   "Indices refer to the atoms entering each operation; the same edits are applied to every frame.")
    params = [Param("operations", "Edits", "edits", [])]

    def apply(self, frame, ctx):
        from snow.gui.core.elements import element_colors
        out = frame.copy()
        for k, op in enumerate(self["operations"]):
            kind = op.get("op")
            if kind == "delete":
                keep = np.ones(out.n_atoms, bool)
                keep[_edit_indices(op, out.n_atoms, k)] = False
                out = out.subset(keep)
            elif kind == "move":
                idx = _edit_indices(op, out.n_atoms, k)
                out.positions = out.positions.copy()
                out.positions[idx] += np.asarray(op["vector"], float)
            elif kind == "add":
                out = _append_atoms(out, [op["element"]], [op["position"]])
            elif kind == "element":
                idx = _edit_indices(op, out.n_atoms, k)
                out.elements = out.elements.astype(object)
                out.elements[idx] = op["element"]
                out.elements = out.elements.astype(str)
                if "Color" in out.properties:
                    colors = np.array(out.properties["Color"], dtype=object)
                    for i, c in zip(idx, element_colors(np.full(len(idx), op["element"]))):
                        colors[i] = c
                    out.properties["Color"] = np.array(colors.tolist())
            elif kind == "select":
                sel = np.zeros(out.n_atoms, int)
                sel[_edit_indices(op, out.n_atoms, k)] = 1
                out.properties["Selection"] = sel
            else:
                raise ValueError(f"Unknown edit {op!r}")
        out.attributes["Number of atoms"] = out.n_atoms
        return out

    def script(self):
        lines = []
        for op in self["operations"]:
            kind = op.get("op")
            lines.append(f"# {describe_edit(op)}")
            if kind == "delete":
                lines += [f"_keep = np.ones(len(coords), bool); _keep[{list(op['indices'])}] = False",
                          "elements, coords = elements[_keep], coords[_keep]",
                          "props = {k: np.asarray(v)[_keep] for k, v in props.items()}"]
            elif kind == "move":
                lines.append(f"coords = coords.copy(); coords[{list(op['indices'])}] += {list(op['vector'])}")
            elif kind == "add":
                lines += [f"elements = np.append(elements, {op['element']!r})",
                          f"coords = np.vstack([coords, {list(op['position'])}])",
                          "props = {}  # per-atom properties are not padded for the new atom"]
            elif kind == "element":
                lines += ["elements = elements.astype(object)", f"elements[{list(op['indices'])}] = {op['element']!r}",
                          "elements = elements.astype(str)"]
            elif kind == "select":
                lines += ["props['Selection'] = np.zeros(len(coords), int)",
                          f"props['Selection'][{list(op['indices'])}] = 1"]
        return lines


def _three_numbers(text, what="direction"):
    try:
        v = np.array([float(x) for x in str(text).replace(",", " ").split()], float)
    except ValueError:
        v = np.zeros(0)
    if len(v) != 3 or not np.any(v):
        raise ValueError(f"The {what} must be three numbers, not all zero")
    return v


def slice_normal(frame, direction, miller):
    """Unit normal of a plane: Cartesian direction, or (hkl) of the cell (normal h b1 + k b2 + l b3)."""
    v = _three_numbers(direction, "plane normal")
    if miller:
        if frame.box is None:
            raise ValueError("Miller indices need a simulation cell: use a Cartesian normal")
        v = v @ np.linalg.inv(np.asarray(frame.box, float)).T      # reciprocal vectors (without 2π)
    return v / np.linalg.norm(v)


@register
class Slice(Modifier):
    label = "Slice"
    category = "Modification"
    description = ("Cut the system with a plane (or keep a slab of finite width) to look inside: the atoms on the "
                   "far side of the plane (or outside the slab) are deleted, selected or made transparent. The "
                   "normal is Cartesian or given by Miller indices (hkl) of the cell; the distance is measured "
                   "from the chosen reference point along the normal.")
    params = [
        Param("normal", "Normal (x y z or h k l)", "str", "0 0 1"),
        Param("miller", "Normal as Miller indices (hkl) of the cell", "bool", False),
        Param("reference", "Distance measured from", "choice", "center",
              choices=["center", "center of mass", "origin"],
              tooltip="center: centre of the atoms' bounding box; origin: (0, 0, 0)"),
        Param("distance", "Distance (Å)", "float", 0.0, -1e4, 1e4, 0.5, 3),
        Param("width", "Slab width (Å, 0 = half space)", "float", 0.0, 0.0, 1e4, 0.5, 3),
        Param("invert", "Invert (cut the other side / keep outside the slab)", "bool", False),
        Param("action", "Atoms cut away", "choice", "delete", choices=["delete", "select", "make transparent"]),
        Param("transparency", "Transparency of cut atoms", "float", 0.85, 0.0, 1.0, 0.05, 2),
    ]
    modifies_structure = True

    def cut_mask(self, frame):
        n = slice_normal(frame, self["normal"], self["miller"])
        pos = frame.positions
        if self["reference"] == "center":
            ref = 0.5 * (pos.min(axis=0) + pos.max(axis=0)) if len(pos) else np.zeros(3)
        elif self["reference"] == "center of mass":
            ref = pos.mean(axis=0) if len(pos) else np.zeros(3)
        else:
            ref = np.zeros(3)
        d = (pos - ref) @ n - self["distance"]
        cut = np.abs(d) > self["width"] / 2 if self["width"] > 0 else d > 0
        return ~cut if self["invert"] else cut

    def apply(self, frame, ctx):
        cut = self.cut_mask(frame)
        action = self["action"]
        if action == "delete":
            out = frame.subset(~cut)
        else:
            out = frame.copy()
            if action == "select":
                out.properties["Selection"] = cut.astype(int)
            else:
                old = np.asarray(frame.properties.get("Transparency", np.zeros(frame.n_atoms)), float)
                out.properties["Transparency"] = np.where(cut, np.maximum(old, self["transparency"]), old)
        out.attributes["Atoms cut by slice"] = int(cut.sum())
        return out

    def script(self):
        lines = ["from snow.gui.core.frame import Frame",
                 f"_cut = Slice(**{dict(self.values)!r}).cut_mask(Frame(elements, coords, box=box))"]
        if self["action"] == "delete":
            lines += ["elements, coords = elements[~_cut], coords[~_cut]",
                      "props = {k: np.asarray(v)[~_cut] for k, v in props.items()}"]
        elif self["action"] == "select":
            lines += ["props['Selection'] = _cut.astype(int)"]
        else:
            lines += [f"props['Transparency'] = np.where(_cut, {self['transparency']}, 0.0)"]
        return lines

    script_imports = ["from snow.gui.core.modifiers import Slice"]


@register
class Transparency(Modifier):
    label = "Make transparent (ghost atoms)"
    category = "Coloring"
    description = ("Draw atoms semi-transparent (viewport and POV-Ray), e.g. the shell of a nanoparticle to see the "
                   "core. Atoms chosen by an expression, or the selected atoms if the expression is empty.")
    params = [
        Param("expression", "Expression (empty = selected atoms)", "expression", "", allow_empty=True),
        Param("transparency", "Transparency", "float", 0.7, 0.0, 1.0, 0.05, 2),
    ]
    script_imports = ["from snow.gui.core.expressions import evaluate as evaluate_expression"]

    def _mask(self, frame):
        if self["expression"].strip():
            return expressions.evaluate(frame, self["expression"]).astype(bool)
        sel = _selection(frame)
        if sel is None:
            raise ValueError("No expression and no selection")
        return sel

    def apply(self, frame, ctx):
        mask = self._mask(frame)
        out = frame.copy()
        old = np.asarray(frame.properties.get("Transparency", np.zeros(frame.n_atoms)), float)
        out.properties["Transparency"] = np.where(mask, self["transparency"], old)
        out.attributes["Transparent atoms"] = int(mask.sum())
        return out

    def script(self):
        if self["expression"].strip():
            mask = ["from snow.gui.core.frame import Frame",
                    f"_mask = evaluate_expression(Frame(elements, coords, properties=props), "
                    f"{self['expression']!r}).astype(bool)"]
        else:
            mask = ["_mask = props['Selection'].astype(bool)"]
        return mask + [f"props['Transparency'] = np.where(_mask, {self['transparency']}, "
                       "props.get('Transparency', np.zeros(len(coords))))"]


@register
class RMSDToReference(Modifier):
    label = "RMSD to reference frame"
    category = "Structure"
    description = ("Root mean square deviation of the atoms from a reference frame of the same trajectory, after "
                   "removing the rigid translation and rotation; optionally matching atoms of the same element "
                   "(different chemical orderings or atom orders). Per-atom 'Displacement (Å)'; compute the time "
                   "series in the data inspector to follow the structural change along a run.")
    params = [
        Param("reference", "Reference frame", "int", 0, 0, 10**9, 1),
        Param("align", "Remove translation and rotation", "bool", True),
        Param("permute", "Match atoms of the same element", "bool", False,
              tooltip="Needed when atoms are in a different order (slower: assignment problem)"),
    ]
    script_imports = ["from snow.gui.core.compare import match"]

    def apply(self, frame, ctx):
        from snow.gui.core.compare import match
        if ctx is None or ctx.source is None:
            raise ValueError("No source to read the reference frame from")
        ref_index = min(self["reference"], ctx.source.n_frames - 1)
        ref = ctx.source.get_frame(ref_index)
        if ref.n_atoms != frame.n_atoms:
            raise ValueError(f"The reference frame has {ref.n_atoms} atoms, this frame {frame.n_atoms}")
        m = match(ref.positions, frame.positions, ref.elements, frame.elements, align=self["align"],
                  permute=self["permute"])
        out = frame.copy()
        disp = np.empty(frame.n_atoms)
        disp[m.permutation] = m.displacements          # displacement of every atom of this frame
        out.properties["Displacement (Å)"] = disp
        out.attributes["RMSD (Å)"] = m.rmsd
        out.attributes["Max displacement (Å)"] = float(disp.max()) if len(disp) else 0.0
        return out

    def script(self):
        return ["# reference: frame of the trajectory loaded above",
                f"_m = match(coords_list[{self['reference']}], coords, elements_list[{self['reference']}], elements, "
                f"align={self['align']}, permute={self['permute']})",
                "attrs['RMSD (Å)'] = _m.rmsd"]


@register
class ComputeProperty(Modifier):
    label = "Compute property"
    category = "Selection"
    description = "Create a per-atom property from an expression of existing ones, e.g. 'sqrt(X**2+Y**2+Z**2)'."
    params = [
        Param("name", "Output property", "str", "Distance from origin"),
        Param("expression", "Expression", "expression", "sqrt(X**2 + Y**2 + Z**2)"),
        Param("only_selected", "Only selected atoms (others get NaN)", "bool", False),
    ]
    script_imports = ["from snow.gui.core.expressions import evaluate as evaluate_expression",
                      "from snow.gui.core.frame import Frame"]

    def apply(self, frame, ctx):
        values = expressions.evaluate(frame, self["expression"]).astype(float)
        if self["only_selected"]:
            sel = _selection(frame)
            if sel is None:
                raise ValueError("No selection available")
            values[~sel] = np.nan
        out = frame.copy()
        out.properties[self["name"]] = values
        return out

    def script(self):
        return [f"props[{self['name']!r}] = evaluate_expression(Frame(elements, coords, properties=props), "
                f"{self['expression']!r}).astype(float)"]


# ==============================================================================================
# Structural descriptors (per atom)
# ==============================================================================================

@register
class CoordinationNumber(Modifier):
    label = "Coordination number"
    category = "Structure"
    description = "Number of neighbours within the cutoff of each atom (snow.descriptors.coordination)."
    params = [_cutoff(), _PBC]
    script_imports = ["from snow.descriptors.coordination import coordination_number"]

    def apply(self, frame, ctx):
        coords, box = frame.pbc_input(self["pbc"])
        cn = coordination_number(coords, self["cutoff"], pbc=self["pbc"], box=box)
        out = frame.copy()
        out.properties["CN"] = cn.astype(int)
        out.attributes["Mean CN"] = float(cn.mean())
        out.tables["Coordination histogram"] = _counts_table("Coordination histogram", cn.astype(int), "CN")
        return out

    def script(self):
        return [f"props['CN'] = coordination_number(coords, {self['cutoff']}, pbc={self['pbc']}, box=box)",
                "attrs['Mean CN'] = props['CN'].mean()"]


@register
class GeneralizedCoordination(Modifier):
    label = "Generalized coordination (atop)"
    category = "Structure"
    description = "Atop generalized coordination number (aGCN), optionally strained and only for surface atoms."
    params = [
        _cutoff(),
        Param("cn_max", "CN max", "float", 12.0, 1.0, 30.0, 1.0, 1),
        Param("surface_cn", "Only atoms with CN <", "int", 0, 0, 30, 1,
              tooltip="0 = all atoms; e.g. 12 restricts the calculation to surface atoms"),
        Param("strained", "Strained aGCN", "bool", False),
        Param("dbulk", "Bulk NN distance (Å)", "float", 2.77, 0.1, 10.0, 0.01, 3,
              tooltip="Only used for the strained aGCN", suggest="nn_distance"),
        _PBC,
    ]
    script_imports = ["from snow.descriptors.coordination import agcn_calculator, coordination_number"]

    def apply(self, frame, ctx):
        coords, box = frame.pbc_input(self["pbc"])
        _, gcn = agcn_calculator(coords, self["cutoff"], cn_max=self["cn_max"], strained=self["strained"],
                                 pbc=self["pbc"], box=box, dbulk=self["dbulk"])
        gcn = np.asarray(gcn, dtype=float)
        if self["surface_cn"] > 0:
            cn = coordination_number(coords, self["cutoff"], pbc=self["pbc"], box=box)
            gcn[cn >= self["surface_cn"]] = np.nan
        out = frame.copy()
        out.properties["aGCN"] = gcn
        out.attributes["Mean aGCN"] = float(np.nanmean(gcn)) if np.isfinite(gcn).any() else np.nan
        out.tables["aGCN histogram"] = _histogram_table("aGCN histogram", gcn, 40, "aGCN")
        return out

    def script(self):
        lines = [f"_, _gcn = agcn_calculator(coords, {self['cutoff']}, cn_max={self['cn_max']}, "
                 f"strained={self['strained']}, pbc={self['pbc']}, box=box, dbulk={self['dbulk']})",
                 "props['aGCN'] = np.asarray(_gcn, dtype=float)"]
        if self["surface_cn"] > 0:
            lines += [f"_cn = coordination_number(coords, {self['cutoff']}, pbc={self['pbc']}, box=box)",
                      f"props['aGCN'][_cn >= {self['surface_cn']}] = np.nan"]
        return lines


@register
class AdsorptionSites(Modifier):
    label = "Adsorption sites (bridge/hollow GCN)"
    category = "Structure"
    description = ("Locate surface bridge, three-hollow or four-hollow sites and compute their GCN. "
                   "Sites are drawn as small spheres colored by GCN: lower the atom radius scale in the Display "
                   "tab to see them. The four-hollow search scales as N_pairs^2 (slow for large systems).")
    _DEFAULT_CNMAX = {"bridge": 18.0, "three-hollow": 22.0, "four-hollow": 26.0}
    params = [
        Param("site", "Site type", "choice", "bridge", choices=["bridge", "three-hollow", "four-hollow"]),
        _cutoff(),
        Param("surface_cn", "Surface atoms: CN <", "int", 12, 1, 30, 1),
        Param("cn_max", "CN max (0 = default)", "float", 0.0, 0.0, 40.0, 1.0, 1,
              tooltip="0 uses 18 (bridge), 22 (three-hollow), 26 (four-hollow)"),
        Param("strained", "Strained GCN", "bool", False),
        Param("dbulk", "Bulk NN distance (Å)", "float", 2.77, 0.1, 10.0, 0.01, 3, suggest="nn_distance"),
        _PBC,
    ]
    script_imports = ["from snow.descriptors.coordination import bridge_gcn, three_hollow_gcn, four_hollow_gcn"]
    _FUNCS = {"bridge": "bridge_gcn", "three-hollow": "three_hollow_gcn", "four-hollow": "four_hollow_gcn"}

    def _kwargs(self):
        cn_max = self["cn_max"] or self._DEFAULT_CNMAX[self["site"]]
        return dict(cut_off=self["cutoff"], thr_cn=self["surface_cn"], cn_max=cn_max, phantom=True,
                    strained=self["strained"], dbulk=self["dbulk"] if self["strained"] else None,
                    pbc=self["pbc"])

    def apply(self, frame, ctx):
        coords, box, offset = frame.pbc_transform(self["pbc"])
        func = {"bridge": bridge_gcn, "three-hollow": three_hollow_gcn, "four-hollow": four_hollow_gcn}[self["site"]]
        sites, members, gcn = func(coords, box=box, **self._kwargs())
        gcn = np.asarray(gcn, dtype=float)
        sites = np.asarray(sites, dtype=float).reshape(-1, 3) + offset
        # bridge_gcn returns every pair, not only the surface ones matching the sites
        members = None if self["site"] == "bridge" else members
        name = f"{self['site']} sites"
        out = frame.copy()
        out.sites[name] = SiteSet(sites, gcn, "GCN", members)
        out.attributes[f"Number of {name}"] = len(gcn)
        if len(gcn):
            out.attributes[f"Mean {self['site']} GCN"] = float(gcn.mean())
            out.tables[f"{self['site']} GCN histogram"] = _histogram_table(
                f"{self['site']} GCN histogram", gcn, 30, "GCN")
        return out

    def script(self):
        kw = ", ".join(f"{k}={v!r}" for k, v in self._kwargs().items())
        site = self["site"]
        return [f"_sites, _members, _gcn = {self._FUNCS[site]}(coords, box=box, {kw})",
                f"tables['{site} sites'] = (np.asarray(_sites), np.asarray(_gcn))",
                f"attrs['Number of {site} sites'] = len(_gcn)"]


@register
class CommonNeighbourAnalysis(Modifier):
    label = "Common neighbour analysis"
    category = "Structure"
    description = ("Per-atom CNA patterns (CNAP) identifying bulk, facet, edge, vertex, twin and five-fold "
                   "environments (snow.descriptors.cna), plus the patterns you named in your CNAP library (Tools → "
                   "CNA pattern library; IDs from 101). 'CNA environment' gives every atom's pairs and signatures "
                   "explicitly, e.g. 12[4,2,1] = 12 neighbours with signature (4,2,1).")
    params = [
        Param("cutoff", "Cutoff (Å, 0 = adaptive)", "float", 3.0, 0.0, 50.0, 0.05, 3, suggest="cutoff"),
        _PBC,
        Param("library", "Use my CNAP library (named patterns)", "bool", True),
        Param("signatures", "Also tabulate pair signatures", "bool", False,
              tooltip="Computes the (r,s,t) signature distribution (second CNA pass)"),
    ]
    script_imports = ["from snow.descriptors.cna import cnap_peratom, calculate_cna_fast, pattern_string",
                      "from snow.descriptors.cnap_library import CNAPLibrary"]

    def state_key(self):
        # named patterns change the results: the library file is part of the state of this step
        return super().state_key() + ((_cnap_library().path, _LIBRARY["key"][1]) if self["library"] else ())

    def apply(self, frame, ctx):
        from snow.descriptors.cna import pattern_string
        coords, box = frame.pbc_input(self["pbc"])
        cutoff = self["cutoff"] or None
        library = _cnap_library() if self["library"] else None
        ids, keys = snow_cna.cnap_peratom(coords, cutoff, pbc=self["pbc"], box=box,
                                          extra=library.extra() if library else None, return_keys=True)
        names = dict(CNA_PATTERNS)
        if library:
            names.update(library.names())
        out = frame.copy()
        out.properties["CNA pattern"] = ids.astype(int)
        strings = [pattern_string(k) for k in keys]
        out.properties["CNA environment"] = np.array(strings, dtype=object).astype(str)
        values, counts = np.unique(ids, return_counts=True)
        example = {}
        for i, s_ in zip(ids, strings):
            example.setdefault(int(i), s_)
        out.tables["CNA patterns"] = DataTable(
            "CNA patterns", values.astype(float), {"Atoms": counts}, "CNAP id", "Atoms", "bar",
            x_ticklabels=[f"{v}: {names.get(int(v), '?')}" + (f"  {example[int(v)]}" if int(v) else "")
                          for v in values])
        for v, c in zip(values, counts):
            out.attributes[f"CNAP {v} ({names.get(int(v), '?')})"] = int(c)
        unknown = Counter(s_ for i, s_ in zip(ids, strings) if i == 0)
        if unknown:
            top = unknown.most_common(40)
            out.tables["CNA unidentified environments"] = DataTable(
                "CNA unidentified environments", np.arange(len(top), dtype=float),
                {"Atoms": np.array([c for _, c in top])}, "environment", "Atoms", "bar",
                x_ticklabels=[t for t, _ in top])
            out.attributes["CNA unidentified environments"] = len(unknown)
        if self["signatures"]:
            ctx.check_cancelled()
            _, sigs = snow_cna.calculate_cna_fast(coords, cutoff, pbc=self["pbc"], box=box)
            uniq, cnt = np.unique(sigs.astype(int), axis=0, return_counts=True)
            order = np.argsort(-cnt)
            out.tables["CNA signatures"] = DataTable(
                "CNA signatures", np.arange(len(order), dtype=float), {"Pairs (%)": 100.0 * cnt[order] / cnt.sum()},
                "signature", "Pairs (%)", "bar", x_ticklabels=[f"({r},{s},{t})" for r, s, t in uniq[order]])
        return out

    def script(self):
        cutoff = self["cutoff"] or None
        extra = "CNAPLibrary().extra()" if self["library"] else "None"
        lines = [f"_ids, _keys = cnap_peratom(coords, {cutoff}, pbc={self['pbc']}, box=box, extra={extra}, "
                 "return_keys=True)",
                 "props['CNA pattern'] = _ids",
                 "props['CNA environment'] = np.array([pattern_string(k) for k in _keys])"]
        if self["signatures"]:
            lines += [f"_, _sigs = calculate_cna_fast(coords, {cutoff}, pbc={self['pbc']}, box=box)",
                      "tables['CNA signatures'] = np.unique(_sigs, axis=0, return_counts=True)"]
        return lines


@register
class Steinhardt(Modifier):
    label = "Steinhardt order parameters"
    category = "Structure"
    description = "Per-atom Steinhardt bond-orientational order parameters Q_l (e.g. Q4, Q6)."
    params = [Param("degrees", "Degrees l", "str", "4 6", tooltip="Space separated list, e.g. '4 6 8'"),
              _cutoff(), _PBC]
    script_imports = ["from snow.descriptors.steinhardt import peratom_steinhardt"]

    def _ls(self):
        return [int(v) for v in self["degrees"].replace(",", " ").split()]

    def apply(self, frame, ctx):
        coords, box = frame.pbc_input(self["pbc"])
        ls = self._ls()
        q = peratom_steinhardt(coords, ls, self["cutoff"], pbc=self["pbc"], box=box)
        out = frame.copy()
        for l, values in zip(ls, q):
            out.properties[f"Q{l}"] = values
            out.attributes[f"Mean Q{l}"] = float(values.mean())
        return out

    def script(self):
        ls = self._ls()
        return [f"_q = peratom_steinhardt(coords, {ls}, {self['cutoff']}, pbc={self['pbc']}, box=box)"] + \
               [f"props['Q{l}'] = _q[{i}]" for i, l in enumerate(ls)]


@register
class Strain(Modifier):
    label = "Strain"
    category = "Structure"
    description = "Per-atom strain (%) of the nearest-neighbour distances relative to a reference distance."
    params = [Param("dist_0", "Reference distance (Å)", "float", 2.77, 0.1, 10.0, 0.01, 3, suggest="nn_distance"),
              _cutoff()]
    script_imports = ["from snow.descriptors.strain_mono import strain_mono"]

    def apply(self, frame, ctx):
        strain = strain_mono(frame.positions, self["dist_0"], self["cutoff"])
        out = frame.copy()
        out.properties["Strain (%)"] = strain
        out.attributes["Mean strain (%)"] = float(strain.mean())
        out.tables["Strain histogram"] = _histogram_table("Strain histogram", strain, 40, "Strain (%)")
        return out

    def script(self):
        return [f"props['Strain (%)'] = strain_mono(coords, {self['dist_0']}, {self['cutoff']})"]


@register
class LocalEnvironment(Modifier):
    label = "Local atomic environment (LAE)"
    category = "Structure"
    description = "Number of homo- and hetero-species bonds per atom, for alloys."
    params = [_cutoff()]
    script_imports = ["from snow.descriptors.lae import LAE"]

    def apply(self, frame, ctx):
        cn, homo, hetero = LAE(list(frame.elements), frame.positions, self["cutoff"])
        out = frame.copy()
        out.properties["CN"] = cn
        out.properties["Homo bonds"] = homo
        out.properties["Hetero bonds"] = hetero
        out.attributes["Fraction of hetero bonds"] = float(hetero.sum() / max(cn.sum(), 1))
        labels = [f"{h}/{x}" for h, x in zip(homo, hetero)]
        pairs = Counter(labels).most_common()
        out.tables["LAE (homo/hetero)"] = DataTable(
            "LAE (homo/hetero)", np.arange(len(pairs), dtype=float), {"Atoms": [c for _, c in pairs]},
            "homo/hetero bonds", "Atoms", "bar", x_ticklabels=[k for k, _ in pairs])
        return out

    def script(self):
        return [f"props['CN'], props['Homo bonds'], props['Hetero bonds'] = LAE(list(elements), coords, "
                f"{self['cutoff']})"]


# ==============================================================================================
# Distributions (data tables)
# ==============================================================================================

@register
class PDDF(Modifier):
    label = "Pair distance distribution (PDDF)"
    category = "Distributions"
    description = "Histogram of all interatomic distances, total and per element pair."
    params = [
        Param("bin_width", "Bin width", "float", 0.05, 0.001, 5.0, 0.01, 3),
        Param("by_elements", "Also per element pair", "bool", True),
        Param("lattice_units", "Lattice units", "bool", False),
        Param("lattice", "Lattice constant (Å)", "float", 4.08, 0.1, 20.0, 0.01, 4),
    ]
    script_imports = ["from snow.descriptors.distributions import pddf_calculator, pddf_calculator_by_elements"]

    def apply(self, frame, ctx):
        lat = self["lattice"] if self["lattice_units"] else None
        x, total = pddf_calculator(frame.positions, self["bin_width"], self["lattice_units"], lat)
        columns = {"All": total}
        species = frame.species()
        if self["by_elements"] and len(species) > 1:
            span = len(x) * self["bin_width"]
            for i, a in enumerate(species):
                for b in species[i:]:
                    ctx.check_cancelled()
                    if a == b and np.count_nonzero(frame.elements == a) < 2:
                        continue
                    _, c = pddf_calculator_by_elements(list(frame.elements), frame.positions, [a, b],
                                                       self["bin_width"], self["lattice_units"], lat, cutoff=span)
                    columns[f"{a}-{b}"] = c[:len(x)]
        out = frame.copy()
        unit = "r (lattice units)" if self["lattice_units"] else "r (Å)"
        out.tables["PDDF"] = DataTable("PDDF", x, columns, unit, "Pairs")
        return out

    def script(self):
        lat = self["lattice"] if self["lattice_units"] else None
        return [f"_r, _pddf = pddf_calculator(coords, {self['bin_width']}, {self['lattice_units']}, {lat})",
                "tables['PDDF'] = (_r, _pddf)"]


@register
class RadialDistribution(Modifier):
    label = "Radial distribution g(r)"
    category = "Distributions"
    description = "Radial distribution function, normalized with the convex-hull density of the cluster."
    params = [Param("cutoff", "Cutoff (Å)", "float", 10.0, 0.5, 100.0, 0.5, 2),
              Param("bin_width", "Bin width (Å)", "float", 0.05, 0.001, 5.0, 0.01, 3)]
    script_imports = ["from snow.descriptors.distributions import gdr_notnorm_calculator"]

    def apply(self, frame, ctx):
        x, g = gdr_notnorm_calculator(frame.positions, self["cutoff"], bin_precision=self["bin_width"])
        out = frame.copy()
        out.tables["g(r)"] = DataTable("g(r)", x, {"g(r)": g}, "r (Å)", "g(r)")
        return out

    def script(self):
        return [f"tables['g(r)'] = gdr_notnorm_calculator(coords, {self['cutoff']}, "
                f"bin_precision={self['bin_width']})"]


@register
class RadialDistributionCOM(Modifier):
    label = "Distance from center of mass"
    category = "Distributions"
    description = "Distribution of the atomic distances from the center of mass, total and per element."
    params = [Param("bin_width", "Bin width (Å)", "float", 0.2, 0.001, 5.0, 0.05, 3),
              Param("mass_weighted", "Mass-weighted center", "bool", True)]
    script_imports = ["from snow.descriptors.distributions import com_rdf_calculator"]

    def apply(self, frame, ctx):
        com = center_of_mass(frame.elements, frame.positions) if self["mass_weighted"] \
            else geometric_com(frame.positions)
        x, total = com_rdf_calculator(frame.positions, self["bin_width"], com=com)
        columns = {"All": total}
        edges = np.append(x - self["bin_width"] / 2, x[-1] + self["bin_width"] / 2)
        dist = np.linalg.norm(frame.positions - com, axis=1)
        species = frame.species()
        if len(species) > 1:
            for el in species:
                columns[el], _ = np.histogram(dist[frame.elements == el], bins=edges)
        out = frame.copy()
        out.properties["Distance from COM"] = dist
        out.tables["Distance from COM"] = DataTable("Distance from COM", x, columns, "r (Å)", "Atoms")
        return out

    def script(self):
        com = "elements=elements" if self["mass_weighted"] else "com=coords.mean(axis=0)"
        return [f"tables['Distance from COM'] = com_rdf_calculator(coords, {self['bin_width']}, {com})"]


@register
class LayerProfile(Modifier):
    label = "Layer profile"
    category = "Distributions"
    description = "Number of atoms (and of two chosen species) in slabs perpendicular to an axis."
    params = [
        Param("layer_height", "Layer height (Å)", "float", 2.0, 0.01, 50.0, 0.1, 3),
        Param("axis", "Axis", "str", "z", tooltip="x, y, z or a vector such as '1 1 0'"),
        Param("species_a", "Species A", "element", "", allow_empty=True),
        Param("species_b", "Species B", "element", "", allow_empty=True),
    ]
    script_imports = ["from snow.descriptors.distributions import cut_layers"]

    def _axis(self):
        a = self["axis"].strip().lower()
        return a if a in ("x", "y", "z") else _vector(a)

    def apply(self, frame, ctx):
        a, b = self["species_a"] or None, self["species_b"] or None
        result = cut_layers(frame.elements, frame.positions, self["layer_height"], self._axis(), a, b)
        columns = {"All": result[1]}
        rest = list(result[2:])
        for sp in (a, b):
            if sp is not None:
                columns[sp] = rest.pop(0)
        out = frame.copy()
        out.tables["Layer profile"] = DataTable("Layer profile", np.asarray(result[0], float), columns,
                                                "Layer", "Atoms", "bar" if len(columns) == 1 else "line")
        return out

    def script(self):
        a, b = self["species_a"] or None, self["species_b"] or None
        axis = self._axis()
        axis = repr(axis) if isinstance(axis, str) else f"np.array({axis.tolist()})"
        return [f"tables['Layer profile'] = cut_layers(elements, coords, {self['layer_height']}, {axis}, {a!r}, {b!r})"]


@register
class PropertyHistogram(Modifier):
    label = "Histogram"
    category = "Distributions"
    description = "Histogram of any per-atom property."
    params = [
        Param("property", "Property", "property", "CN"),
        Param("bins", "Bins", "int", 30, 1, 1000, 1),
        Param("only_selected", "Only selected atoms", "bool", False),
    ]

    def apply(self, frame, ctx):
        values = frame.get_scalar(self["property"])
        if self["only_selected"]:
            sel = _selection(frame)
            if sel is None:
                raise ValueError("No selection available")
            values = values[sel]
        out = frame.copy()
        name = f"Histogram: {self['property']}"
        out.tables[name] = _histogram_table(name, values, self["bins"], self["property"])
        return out

    def script(self):
        return [f"tables['Histogram'] = np.histogram(props[{self['property']!r}], bins={self['bins']})"]


@register
class SAXS(Modifier):
    label = "SAXS spectrum"
    category = "Distributions"
    description = "Small-angle X-ray scattering intensity I(q) from the element-resolved PDDF (Debye formula)."
    params = [
        Param("q_min", "q min (1/Å)", "float", 0.05, 0.0, 50.0, 0.05, 3),
        Param("q_max", "q max (1/Å)", "float", 3.0, 0.01, 50.0, 0.1, 3),
        Param("n_q", "Number of q points", "int", 200, 2, 5000, 10),
        Param("bin_width", "PDDF bin width (Å)", "float", 0.01, 0.0005, 1.0, 0.005, 4),
        Param("log", "Logarithmic intensity", "bool", True),
    ]
    script_imports = ["from snow.descriptors.distributions import pddf_calculator_by_elements",
                      "from snow.descriptors.saxs import iq_from_pddf"]

    def apply(self, frame, ctx):
        q = np.linspace(self["q_min"], self["q_max"], self["n_q"])
        species = frame.species()
        span = (np.ptp(frame.positions, axis=0).max() * np.sqrt(3) + 2 * self["bin_width"])
        iq = np.zeros_like(q)
        for i, a in enumerate(species):
            n_a = int(np.count_nonzero(frame.elements == a))
            for b in species[i:]:
                ctx.check_cancelled()
                if a == b and n_a < 2:
                    dists, counts = np.zeros(1), np.zeros(1)
                else:
                    dists, counts = pddf_calculator_by_elements(list(frame.elements), frame.positions, [a, b],
                                                                self["bin_width"], False, cutoff=span)
                nonzero = counts > 0
                dists, counts = dists[nonzero], counts[nonzero]
                iq += np.array([iq_from_pddf(a, b, qq, dists, counts, nat=n_a if a == b else 0) for qq in q])
        out = frame.copy()
        out.tables["SAXS"] = DataTable("SAXS", q, {"I(q)": iq}, "q (1/Å)", "I(q)", log_y=self["log"])
        return out

    def script(self):
        return [f"_q = np.linspace({self['q_min']}, {self['q_max']}, {self['n_q']})",
                "_iq = np.zeros_like(_q)",
                "_species = sorted(set(elements))",
                "for _i, _a in enumerate(_species):",
                "    for _b in _species[_i:]:",
                f"        _d, _c = pddf_calculator_by_elements(list(elements), coords, [_a, _b], {self['bin_width']}, "
                "False, cutoff=np.ptp(coords, axis=0).max() * 2)",
                "        _nat = np.count_nonzero(elements == _a) if _a == _b else 0",
                "        _iq += [iq_from_pddf(_a, _b, q, _d[_c > 0], _c[_c > 0], nat=_nat) for q in _q]",
                "tables['SAXS'] = (_q, _iq)"]


# ==============================================================================================
# Global descriptors
# ==============================================================================================

@register
class ShapeDescriptors(Modifier):
    label = "Shape descriptors"
    category = "Global"
    description = ("Gyration radius, asphericity, acylindricity, relative shape anisotropy, aspect ratio, "
                   "eccentricity and center of mass.")
    params = [Param("mass_weighted", "Mass weighted (gyration radius, aspect ratio)", "bool", False),
              Param("only_selected", "Only selected atoms", "bool", False)]
    script_imports = ["from snow.descriptors.shape_descriptors import gyr_rad, gyr_desc, aspect_ratio, eccentricity"]

    def apply(self, frame, ctx):
        pos, els = frame.positions, frame.elements
        if self["only_selected"]:
            sel = _selection(frame)
            if sel is None:
                raise ValueError("No selection available")
            pos, els = pos[sel], els[sel]
        masses = np.array([mass[e] for e in els]) if self["mass_weighted"] else None
        b, c, k = gyr_desc(pos)
        com = center_of_mass(els, pos) if self["mass_weighted"] else geometric_com(pos)
        out = frame.copy()
        out.attributes.update({
            "Gyration radius (Å)": float(gyr_rad(pos, masses)),
            "Asphericity": float(np.real(b)),
            "Acylindricity": float(np.real(c)),
            "Relative shape anisotropy": float(np.real(k)),
            "Aspect ratio": float(np.real(aspect_ratio(pos, masses))),
            "Eccentricity": float(eccentricity(pos)),
            "COM x": float(com[0]), "COM y": float(com[1]), "COM z": float(com[2]),
        })
        return out

    def script(self):
        masses = "np.array([mass[e] for e in elements])" if self["mass_weighted"] else "None"
        lines = ["from snow.misc.constants import mass"] if self["mass_weighted"] else []
        return lines + [
            f"attrs['Gyration radius (Å)'] = gyr_rad(coords, {masses})",
            "attrs['Asphericity'], attrs['Acylindricity'], attrs['Relative shape anisotropy'] = gyr_desc(coords)",
            f"attrs['Aspect ratio'] = aspect_ratio(coords, {masses})",
            "attrs['Eccentricity'] = eccentricity(coords)"]


@register
class PtORRActivity(Modifier):
    label = "ORR activity (Pt nanoparticles)"
    category = "Catalysis"
    description = ("Specific/mass activity at 0.9 V and overpotential of Pt nanoparticles from the surface aGCN "
                   "distribution (snow.catalysis.Pt_ORR, Rossi et al. PCCP 2019).")
    params = [Param("lattice", "Lattice constant (Å)", "float", 3.9174, 1.0, 10.0, 0.01, 4),
              Param("cutoff_factor", "Cutoff / lattice", "float", 0.85, 0.5, 1.5, 0.01, 3)]
    script_imports = ["from collections import Counter",
                      "from snow.descriptors.coordination import agcn_calculator, coordination_number",
                      "from snow.catalysis.Pt_ORR import get_geometry_properties, get_physical_and_surface_props, "
                      "perform_activity_analysis"]

    def apply(self, frame, ctx):
        from snow.catalysis.Pt_ORR import (get_geometry_properties, get_physical_and_surface_props,
                                           perform_activity_analysis)
        cutoff = self["cutoff_factor"] * self["lattice"]
        _, agcns = agcn_calculator(frame.positions, cutoff)
        num_nn = coordination_number(frame.positions, cutoff)
        geo = get_geometry_properties(frame.positions)
        phys = get_physical_and_surface_props(agcns, num_nn, geo["natoms"], self["lattice"])
        counts = Counter(np.round(agcns[phys["surf_mask"]], 3))
        unique, occ = np.array(sorted(counts)), np.array([counts[g] for g in sorted(counts)])
        if not len(unique):
            raise ValueError("No surface atoms found (CN < 11): check the lattice constant/cutoff")
        sa, ma, eta = perform_activity_analysis(unique, occ, phys)
        out = frame.copy()
        out.properties["Surface (CN<11)"] = phys["surf_mask"].astype(int)
        out.attributes.update({
            "ORR SA@0.9V (mA/cm2)": float(sa), "ORR MA@0.9V (mA/mg)": float(ma), "ORR eta1 (V)": float(eta),
            "Diameter (nm)": float(geo["rij_max"] / 10.0), "Active surface (cm2)": float(phys["active_surf_cm2"]),
            "Surface atoms": int(phys["counter_surf"]), "NP mass (mg)": float(phys["mass_np_mg"]),
        })
        out.tables["Surface aGCN distribution"] = DataTable(
            "Surface aGCN distribution", unique, {"Occurrences": occ}, "aGCN", "Occurrences", "bar")
        return out

    def script(self):
        lat = self["lattice"]
        return [f"_cut = {self['cutoff_factor']} * {lat}",
                "_, _agcns = agcn_calculator(coords, _cut)",
                "_geo = get_geometry_properties(coords)",
                f"_phys = get_physical_and_surface_props(_agcns, coordination_number(coords, _cut), "
                f"_geo['natoms'], {lat})",
                "_counts = Counter(np.round(_agcns[_phys['surf_mask']], 3))",
                "_sa, _ma, _eta = perform_activity_analysis(np.array(list(_counts.keys())), "
                "np.array(list(_counts.values())), _phys)",
                "attrs.update({'ORR SA@0.9V (mA/cm2)': _sa, 'ORR MA@0.9V (mA/mg)': _ma, 'ORR eta1 (V)': _eta})"]


@register
class AddAdsorbates(Modifier):
    label = "Add adsorbates"
    modifies_structure = True
    category = "Catalysis"
    description = ("Cover the surface with molecules (O, OH, CO, H2O, OOH, benzene, ... or a custom xyz file) on atop, "
                   "bridge, hollow sites or on the selected atoms, avoiding overlaps (snow.catalysis.add_molecule). "
                   "The anchor height gives the chosen bond length to the site atoms. Added atoms get the "
                   "'Adsorbate' property (molecule index, 0 for the substrate).")
    ADATOM = "Adatom (substrate element)"
    CUSTOM = "Custom (xyz file)"
    params = [
        Param("molecule", "Molecule", "choice", "O", choices=list(_molecules.available_molecules()) + [ADATOM, CUSTOM]),
        Param("custom_file", "Custom molecule file", "file", "",
              tooltip="xyz file of the molecule, oriented along +z (only for the custom molecule)"),
        Param("anchor", "Custom anchor atom index", "int", 0, 0, 1000, 1),
        Param("sites", "Sites", "choice", "atop", choices=["atop", "bridge", "three-hollow", "four-hollow",
                                                           "selected atoms"]),
        _cutoff(),
        Param("surface_cn", "Surface atoms: CN <", "int", 12, 1, 30, 1),
        Param("bond", "Bond to site atoms (Å, 0 = typical)", "float", 0.0, 0.0, 10.0, 0.05, 3),
        Param("coverage", "Fraction of sites kept", "float", 1.0, 0.0, 1.0, 0.05, 3),
        Param("theta", "Tilt θ (deg)", "float", 0.0, -180.0, 180.0, 5.0, 1),
        Param("phi", "Rotation φ around normal (deg)", "float", 0.0, -360.0, 360.0, 5.0, 1),
        Param("overlap_scale", "Overlap radius scale", "float", 0.75, 0.1, 2.0, 0.05, 3,
              tooltip="Atoms closer than the sum of their scaled display radii are considered overlapping"),
        Param("seed", "Random seed", "int", 0, 0, 10**6, 1),
        Param("facing", "Only sites facing", "choice", "all", choices=["all", "+x", "-x", "+y", "-y", "+z", "-z"],
              tooltip="Keep only sites whose outward normal points along this direction (e.g. +z: top of a slab)"),
        _PBC,
    ]
    _AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
    script_imports = ["from snow.catalysis.add_molecule import surface_sites, cover_sites, locally_normal_direction",
                      "from snow.catalysis.molecules import get_molecule, read_molecule, bond_length, site_height",
                      "from snow.gui.core.elements import element_radius",
                      "from scipy.spatial import cKDTree"]

    def _molecule(self, frame):
        name = self["molecule"]
        if name == self.CUSTOM:
            if not self["custom_file"]:
                raise ValueError("Choose the xyz file of the custom molecule")
            el, coords = _molecules.read_molecule(self["custom_file"], self["anchor"])
            return el, coords, self["bond"] or 2.0
        d_nn = self._d_nn(frame)
        if name == self.ADATOM:
            species, counts = np.unique(frame.elements, return_counts=True)
            return [str(species[np.argmax(counts)])], np.zeros((1, 3)), self["bond"] or d_nn
        el, coords = _molecules.get_molecule(name)
        return el, coords, self["bond"] or _molecules.bond_length(name)

    @staticmethod
    def _d_nn(frame):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(frame.positions).query(frame.positions, k=2)
        return float(np.median(d[:, 1]))

    def apply(self, frame, ctx):
        from snow.catalysis.add_molecule import cover_sites, locally_normal_direction, surface_sites
        from snow.gui.core.elements import element_radius
        el_mol, coords_mol, bond = self._molecule(frame)
        # sites are searched on the substrate only (not on molecules added by modifiers above)
        previous = np.asarray(frame.properties.get("Adsorbate", np.zeros(frame.n_atoms, int)))
        # with pbc, sites are searched on wrapped coordinates and shifted back by `offset`
        coords, box, offset = frame.pbc_transform(self["pbc"])
        substrate = coords[previous == 0]
        if self["sites"] == "selected atoms":
            sel = _selection(frame)
            if sel is None or not sel.any():
                raise ValueError("No selected atoms: add a selection modifier above this one")
            sites = coords[sel]
            directions = np.array([locally_normal_direction(substrate, site, self["cutoff"], box) for site in sites])
            height = bond
        else:
            sites, directions = surface_sites(substrate, self["cutoff"], self["surface_cn"], self["sites"],
                                              pbc=self["pbc"], box=box)
            height = _molecules.site_height(bond, self["sites"], self._d_nn(frame))
        sites = sites + offset
        if self["facing"] != "all" and len(sites):
            keep = directions @ np.array(self._AXES[self["facing"]], float) > 0.5
            sites, directions = sites[keep], directions[keep]
        ctx.check_cancelled()
        radii = {e: self["overlap_scale"] * element_radius(e) for e in set(frame.elements.tolist()) | set(el_mol)}
        new_el, new_coords = cover_sites(list(frame.elements), frame.positions, sites, directions, el_mol, coords_mol,
                                         height, radii, ratio=self["coverage"], theta=np.radians(self["theta"]),
                                         phi=np.radians(self["phi"]), seed=self["seed"], verbose=False, box=box)
        n_old, n_new = frame.n_atoms, len(new_el) - frame.n_atoms
        out = _append_atoms(frame, new_el[n_old:], new_coords[n_old:], skip=("Adsorbate",))
        n_mols = n_new // len(el_mol)
        first_id = int(previous.max()) + 1 if len(previous) else 1
        out.properties["Adsorbate"] = np.concatenate([previous.astype(int),
                                                      np.repeat(np.arange(first_id, first_id + n_mols), len(el_mol))])
        out.attributes["Adsorbed molecules"] = n_mols
        out.attributes["Candidate sites"] = len(sites)
        out.attributes["Adsorbate height (Å)"] = float(height)
        return out

    def script(self):
        name = self["molecule"]
        if name == self.CUSTOM:
            lines = [f"_el_mol, _mol = read_molecule({self['custom_file']!r}, {self['anchor']})",
                     f"_bond = {self['bond'] or 2.0}"]
        elif name == self.ADATOM:
            lines = ["_species, _counts = np.unique(elements, return_counts=True)",
                     "_el_mol, _mol = [str(_species[np.argmax(_counts)])], np.zeros((1, 3))"]
        else:
            lines = [f"_el_mol, _mol = get_molecule({name!r})", f"_bond = {self['bond'] or 'bond_length(' + repr(name) + ')'}"]
        lines += ["_d_nn = float(np.median(cKDTree(coords).query(coords, k=2)[0][:, 1]))"]
        if name == self.ADATOM:
            lines += [f"_bond = {self['bond'] or '_d_nn'}"]
        if self["sites"] == "selected atoms":
            lines += ["_sites = coords[props['Selection'].astype(bool)]",
                      f"_dirs = np.array([locally_normal_direction(coords, s, {self['cutoff']}) for s in _sites])",
                      "_height = _bond"]
        else:
            if self["pbc"]:
                lines += ["# with pbc and box = [Lx, Ly, Lz], coordinates must lie in [0, L)"]
            lines += [f"_sites, _dirs = surface_sites(coords, {self['cutoff']}, {self['surface_cn']}, {self['sites']!r}, "
                      f"pbc={self['pbc']}, box=box)",
                      f"_height = site_height(_bond, {self['sites']!r}, _d_nn)"]
        if self["facing"] != "all":
            lines += [f"_keep = _dirs @ np.array({list(self._AXES[self['facing']])}, float) > 0.5",
                      "_sites, _dirs = _sites[_keep], _dirs[_keep]"]
        lines += [
            f"_radii = {{e: {self['overlap_scale']} * element_radius(e) for e in set(elements) | set(_el_mol)}}",
            "_n_old = len(elements)",
            f"elements, coords = cover_sites(list(elements), coords, _sites, _dirs, _el_mol, _mol, _height, _radii, "
            f"ratio={self['coverage']}, theta=np.radians({self['theta']}), phi=np.radians({self['phi']}), "
            f"seed={self['seed']}, verbose=False, box={'box' if self['pbc'] else 'None'})",
            "elements = np.asarray(elements)",
            "attrs['Adsorbed molecules'] = (len(elements) - _n_old) // len(_el_mol)",
            "props = {}  # per-atom properties of the substrate no longer match the number of atoms",
        ]
        return lines


# ==============================================================================================
# Building: replicate, alloys, defects
# ==============================================================================================

def _parse_concentrations(text):
    """'Pt:0.25, Ni 0.1, Au=10%' -> {'Pt': 0.25, 'Ni': 0.1, 'Au': 0.1}."""
    out = {}
    for item in text.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.replace(":", " ").replace("=", " ").split()
        if len(parts) != 2:
            raise ValueError(f"Cannot read '{item}': use Element:fraction, e.g. Pt:0.25")
        value = parts[1]
        out[parts[0]] = float(value[:-1]) / 100 if value.endswith("%") else float(value)
    return out


@register
class Replicate(Modifier):
    label = "Replicate"
    modifies_structure = True
    category = "Modification"
    description = "Repeat the periodic cell nx × ny × nz times along its cell vectors (per-atom properties follow)."
    params = [Param("nx", "nx", "int", 2, 1, 50, 1), Param("ny", "ny", "int", 2, 1, 50, 1),
              Param("nz", "nz", "int", 2, 1, 50, 1)]
    script_imports = ["from snow.build.modify import replicate"]

    def apply(self, frame, ctx):
        from snow.build.modify import replicate
        if frame.box is None:
            raise ValueError("Replicate needs a simulation cell")
        reps = (self["nx"], self["ny"], self["nz"])
        elements, positions, cell, index = replicate(frame.elements, frame.positions - frame.origin, frame.box, reps)
        out = frame.copy()
        out.elements, out.positions, out.box = elements, positions + frame.origin, cell
        out.properties = {k: np.asarray(v)[index] for k, v in frame.properties.items()}
        out.attributes["Number of atoms"] = out.n_atoms
        out.sites = {}
        return out

    def script(self):
        return [f"elements, coords, box, _index = replicate(elements, coords, box, ({self['nx']}, {self['ny']}, "
                f"{self['nz']}))", "props = {k: np.asarray(v)[_index] for k, v in props.items()}"]


@register
class SubstitutionalAlloy(Modifier):
    label = "Substitutional alloy (random)"
    modifies_structure = True
    category = "Modification"
    description = ("Replace a fraction of the host atoms (all, or one element, optionally only the selected atoms) "
                   "with other elements at random: e.g. 'Pt:0.25, Ni:0.1' (fractions of the host atoms or %).")
    params = [
        Param("substitutions", "Substitutions (element:fraction)", "str", "Pt:0.25"),
        Param("host", "Host element (empty = all)", "element", "", allow_empty=True),
        Param("only_selected", "Only selected atoms", "bool", False),
        Param("mode", "Concentration", "choice", "exact", choices=["exact", "random"],
              tooltip="exact: exactly round(fraction × N) atoms; random: each atom replaced with that probability"),
        Param("seed", "Random seed", "int", 0, 0, 10**6, 1),
    ]
    script_imports = ["from snow.build.modify import random_substitution"]

    def apply(self, frame, ctx):
        from snow.build.modify import random_substitution
        mask = _selection(frame) if self["only_selected"] else None
        if self["only_selected"] and mask is None:
            raise ValueError("No selection available")
        subs = _parse_concentrations(self["substitutions"])
        elements, substituted = random_substitution(frame.elements, subs, self["host"] or None, mask, self["seed"],
                                                    self["mode"] == "exact")
        out = frame.copy()
        out.elements = elements
        out.properties["Substituted"] = substituted.astype(int)
        for el in subs:
            out.attributes[f"Substituted {el}"] = int(np.sum(substituted & (elements == el)))
        return out

    def script(self):
        subs = _parse_concentrations(self["substitutions"])
        mask = "props['Selection'].astype(bool)" if self["only_selected"] else "None"
        return [f"elements, _sub = random_substitution(elements, {subs!r}, {self['host'] or None!r}, {mask}, "
                f"seed={self['seed']}, exact={self['mode'] == 'exact'})", "props['Substituted'] = _sub.astype(int)"]


@register
class InterstitialSites(Modifier):
    label = "Interstitial sites & defects"
    modifies_structure = True
    category = "Modification"
    description = ("Find interstitial sites (centres of the largest empty spheres between atoms: tetrahedral, "
                   "octahedral, …) and optionally fill some of them at random with interstitial atoms. Sites are "
                   "local maxima of the free volume (bcc octahedral sites, saddle points, are not included).")
    params = [
        Param("action", "Action", "choice", "identify", choices=["identify", "insert atoms"]),
        Param("min_radius", "Minimum free radius (Å)", "float", 0.5, 0.0, 10.0, 0.1, 2,
              tooltip="Distance from the site to the nearest atom"),
        Param("kind", "Site type", "choice", "all", choices=["all", "tetrahedral", "octahedral", "trigonal"]),
        Param("element", "Interstitial element", "str", "H"),
        Param("number", "Atoms to insert", "int", 1, 1, 100000, 1),
        Param("min_separation", "Minimum distance between inserted atoms (Å)", "float", 2.0, 0.0, 20.0, 0.1, 2),
        Param("seed", "Random seed", "int", 0, 0, 10**6, 1),
        _PBC,
    ]
    script_imports = ["from snow.build.modify import interstitial_sites, insert_interstitials"]

    def apply(self, frame, ctx):
        from snow.build.modify import insert_interstitials, interstitial_sites
        coords, box, offset = frame.pbc_transform(self["pbc"])
        cell = np.diag(box) if box is not None and np.ndim(box) == 1 else box
        # periodic directions use images; non-periodic ones (e.g. the vacuum of a slab) keep the sites inside
        pbc = tuple(bool(p) for p in frame.pbc) if self["pbc"] else (False, False, False)
        found = interstitial_sites(coords, cell, pbc, min_radius=self["min_radius"])
        kinds = np.array(found["kind"])
        keep = np.ones(len(kinds), bool) if self["kind"] == "all" else kinds == self["kind"]
        sites = found["positions"][keep] + offset
        radius = found["radius"][keep]
        out = frame.copy()
        out.sites["interstitial sites"] = SiteSet(sites, radius, "free radius (Å)")
        names, counts = np.unique(kinds, return_counts=True)
        for name, count in zip(names, counts):
            out.attributes[f"{name} sites"] = int(count)
        if len(names):
            out.tables["Interstitial sites"] = DataTable("Interstitial sites", np.arange(len(names), dtype=float),
                                                         {"Sites": counts}, "type", "Sites", "bar",
                                                         x_ticklabels=list(names))
        if self["action"] == "insert atoms":
            _, _, chosen = insert_interstitials(frame.elements, frame.positions, sites, self["element"],
                                                self["number"], self["seed"], self["min_separation"])
            out = _append_atoms(out, [self["element"]] * len(chosen), sites[chosen], skip=("Interstitial",))
            out.properties["Interstitial"] = np.concatenate([np.asarray(frame.properties.get(
                "Interstitial", np.zeros(frame.n_atoms, int))), np.ones(len(chosen), int)])
            out.attributes["Inserted interstitials"] = len(chosen)
        return out

    def script(self):
        pbc = "(True, True, True)" if self["pbc"] else "(False, False, False)"
        lines = [f"_sites = interstitial_sites(coords, box, {pbc}, min_radius={self['min_radius']})"
                 + ("  # set the periodic directions of your cell" if self["pbc"] else "")]
        if self["kind"] != "all":
            lines.append(f"_pos = _sites['positions'][np.array(_sites['kind']) == {self['kind']!r}]")
        else:
            lines.append("_pos = _sites['positions']")
        if self["action"] == "insert atoms":
            lines.append(f"elements, coords, _filled = insert_interstitials(elements, coords, _pos, "
                         f"{self['element']!r}, {self['number']}, seed={self['seed']}, "
                         f"min_separation={self['min_separation']})")
            lines.append("props = {}  # per-atom properties no longer match the number of atoms")
        lines.append("attrs['Interstitial sites'] = len(_pos)")
        return lines


@register
class Rattle(Modifier):
    label = "Rattle"
    modifies_structure = True
    category = "Modification"
    description = "Random displacements of the atoms (gaussian or uniform), e.g. to break symmetry before a relaxation."
    params = [
        Param("stdev", "Amplitude (Å)", "float", 0.05, 0.0, 5.0, 0.01, 3,
              tooltip="Standard deviation per component (gaussian) or maximum displacement (uniform)"),
        Param("distribution", "Distribution", "choice", "gaussian", choices=["gaussian", "uniform"]),
        Param("only_selected", "Only selected atoms", "bool", False),
        Param("seed", "Random seed", "int", 0, 0, 10**6, 1),
    ]
    script_imports = ["from snow.build.modify import rattle"]

    def apply(self, frame, ctx):
        from snow.build.modify import rattle
        mask = _selection(frame) if self["only_selected"] else None
        if self["only_selected"] and mask is None:
            raise ValueError("No selection available")
        out = frame.copy()
        out.positions = rattle(frame.positions, self["stdev"], self["seed"], mask, self["distribution"])
        out.attributes["Rattle RMS (Å)"] = float(np.sqrt(np.mean(np.sum((out.positions - frame.positions) ** 2,
                                                                         axis=1))))
        return out

    def script(self):
        mask = "props['Selection'].astype(bool)" if self["only_selected"] else "None"
        return [f"coords = rattle(coords, {self['stdev']}, seed={self['seed']}, mask={mask}, "
                f"distribution={self['distribution']!r})"]


def _direction(text):
    values = [float(x) for x in text.replace(",", " ").split()]
    if len(values) != 3:
        raise ValueError("The layer direction must be three numbers (h k l)")
    return tuple(values)


@register
class InitialMagneticMoments(Modifier):
    label = "Initial moments & oxidation states"
    category = "Modification"
    description = ("Estimate the initial magnetic moments and charges of a DFT calculation: oxidation states by charge "
                   "balance for atoms bonded to anions (d/f electron count, high or low spin), bulk to free-atom "
                   "moments with the coordination for magnetic metals, optional antiferromagnetic order. The input "
                   "generators can read the 'Initial magmom' and 'Initial charge' properties.")
    params = [
        Param("spin_state", "Spin state of the ions", "choice", "auto", choices=["auto", "high", "low"],
              tooltip="auto: high spin 3d ions (low spin octahedral Co3+, Ni3+), low spin 4d/5d ions"),
        Param("ordering", "Magnetic order", "choice", "ferro",
              choices=["ferro", "antiferro-layers", "antiferro-neighbours"],
              tooltip="antiferro-layers: alternating layers normal to (h k l); antiferro-neighbours: alternating "
                      "signs between nearest magnetic neighbours"),
        Param("direction", "Layers normal to (h k l)", "str", "0 0 1"),
        Param("scale", "Scale of the moments", "float", 1.0, 0.0, 5.0, 0.1, 2,
              tooltip="> 1 starts further above the expected moments"),
        Param("default", "Moment of non-magnetic atoms (μB)", "float", 0.0, -10.0, 10.0, 0.1, 2),
        Param("charge_scale", "Charges / oxidation states", "float", 0.5, 0.0, 1.0, 0.05, 2,
              tooltip="Starting charges are this fraction of the formal oxidation states"),
        Param("total_charge", "Total charge (e)", "float", 0.0, -100.0, 100.0, 1.0, 1),
        _PBC,
    ]
    script_imports = ["from snow.build.magnetism import initial_guess"]

    def apply(self, frame, ctx):
        from snow.build.magnetism import initial_guess
        use = self["pbc"] and frame.box is not None
        guess = initial_guess(frame.elements, frame.positions - (frame.origin if use else 0),
                              frame.box if use else None, tuple(frame.pbc) if use else (False, False, False),
                              self["spin_state"], self["ordering"], _direction(self["direction"]), self["default"],
                              self["scale"], self["charge_scale"], self["total_charge"])
        out = frame.copy()
        out.properties["Oxidation state"] = guess.oxidation
        out.properties["Initial magmom"] = guess.moments
        out.properties["Initial charge"] = guess.charges
        out.attributes["Total initial moment (μB)"] = round(guess.total_moment, 3)
        rows = sorted(guess.groups(), key=lambda r: (r[0], -r[2], -r[3]))
        labels = [f"{el}{ox:+g} {m:+g}μB" if env == "ionic" else f"{el} {m:+g}μB" for el, env, ox, m, q, n in rows]
        out.tables["Initial moments"] = DataTable("Initial moments", np.arange(len(rows), dtype=float),
                                                  {"Atoms": np.array([r[5] for r in rows])}, "kind", "Atoms", "bar",
                                                  x_ticklabels=labels)
        for k, note in enumerate(guess.warnings + guess.notes, 1):
            out.attributes[f"Note {k}"] = ("⚠ " if k <= len(guess.warnings) else "") + note
        return out

    def script(self):
        pbc = "(True, True, True)" if self["pbc"] else "(False, False, False)"
        return [f"_guess = initial_guess(elements, coords, box, {pbc}, spin_state={self['spin_state']!r}, "
                f"ordering={self['ordering']!r}, direction={_direction(self['direction'])}, default={self['default']}, "
                f"scale={self['scale']}, charge_scale={self['charge_scale']}, total_charge={self['total_charge']})"
                + ("  # set the periodic directions of your cell" if self["pbc"] else ""),
                "props['Initial magmom'], props['Initial charge'] = _guess.moments, _guess.charges",
                "props['Oxidation state'] = _guess.oxidation"]


# ==============================================================================================
# Trajectory analysis
# ==============================================================================================

_MSD_CACHE = {}


@register
class MeanSquaredDisplacement(Modifier):
    label = "Mean squared displacement"
    category = "Trajectory"
    description = ("MSD of the raw source trajectory (all frames), relative to the first frame or step by step. "
                   "With 'only selected', the selection of the current frame is used for all frames.")
    params = [Param("step_by_step", "Relative to previous frame", "bool", False),
              Param("only_selected", "Only selected atoms", "bool", False)]
    script_imports = ["from snow.descriptors.time_dependent import compute_MSD"]

    def apply(self, frame, ctx):
        source = ctx.source
        mask = np.ones(source.get_frame(0).n_atoms, bool)
        if self["only_selected"]:
            sel = _selection(frame)
            if sel is None or len(sel) != len(mask):
                raise ValueError("A selection over all atoms of the source is required")
            mask = sel
        key = (source.path, source.n_frames, self["step_by_step"], mask.tobytes())
        if key not in _MSD_CACHE:
            movie = []
            for i in range(source.n_frames):
                ctx.check_cancelled()
                movie.append(source.get_frame(i).positions)
            if len({len(m) for m in movie}) != 1:
                raise ValueError("MSD needs the same number of atoms in every frame")
            _MSD_CACHE.clear()
            _MSD_CACHE[key] = compute_MSD(movie, [mask] * len(movie), self["step_by_step"])
        msd = _MSD_CACHE[key]
        out = frame.copy()
        out.tables["MSD"] = DataTable("MSD", np.arange(len(msd), dtype=float), {"MSD (Å²)": msd}, "Frame", "MSD (Å²)")
        out.attributes["MSD (Å²)"] = float(msd[ctx.frame_index])
        return out

    def script(self):
        return ["# MSD is a trajectory-level quantity, computed once outside the frame loop:",
                f"# msd = compute_MSD(coords_list, step_by_step={self['step_by_step']})"]


@register
class CoordinationPolyhedra(Modifier):
    label = "Coordination polyhedra"
    category = "Coloring"
    description = ("Polyhedra (convex hulls) of the neighbours of the centre atoms, coloured as the centres: e.g. "
                   "centres 'Element == \"Ti\"' with oxygen vertices, or the environment of selected atoms. Shown "
                   "in the viewport and in POV-Ray renders; per-atom 'Polyhedron volume (Å³)'.")
    params = [
        Param("centers", "Centre atoms (expression, empty = selected)", "expression", "", allow_empty=True),
        Param("vertices", "Vertex element (empty = any)", "element", "", allow_empty=True),
        _cutoff(),
        Param("opacity", "Opacity", "float", 0.55, 0.05, 1.0, 0.05, 2),
        Param("edges", "Draw edges", "bool", True),
    ]
    script_imports = ["from snow.descriptors.surface_mesh import coordination_polyhedra"]

    def apply(self, frame, ctx):
        from snow.descriptors.surface_mesh import coordination_polyhedra
        from snow.gui.core.frame import Mesh
        if self["centers"].strip():
            centers = np.flatnonzero(expressions.evaluate(frame, self["centers"]).astype(bool))
        else:
            sel = _selection(frame)
            if sel is None:
                raise ValueError("No centre expression and no selection")
            centers = np.flatnonzero(sel)
        mask = None if not self["vertices"] else (frame.elements == self["vertices"])
        polys = coordination_polyhedra(frame.positions, centers, self["cutoff"], mask)
        out = frame.copy()
        volume = np.full(frame.n_atoms, np.nan)
        colors = _frame_colors(frame)
        points, faces, face_colors = [], [], []
        offset = 0
        for c, verts, tri, vol in polys:
            points.append(frame.positions[verts])
            faces.append(tri + offset)
            face_colors.append(np.tile(colors[c], (len(tri), 1)))
            offset += len(verts)
            volume[c] = vol
        if polys:
            out.meshes["polyhedra"] = Mesh(np.vstack(points), np.vstack(faces), np.vstack(face_colors),
                                           self["opacity"], self["edges"])
        out.properties["Polyhedron volume (Å³)"] = volume
        out.attributes["Polyhedra"] = len(polys)
        return out

    def script(self):
        return ["# polyhedra: coordination_polyhedra(coords, centers, cutoff, neighbor_mask)"]


@register
class SurfaceMeshModifier(Modifier):
    label = "Surface mesh (alpha shape)"
    category = "Global"
    description = ("Envelope of the atoms (alpha shape of the atom centres: Delaunay tetrahedra with circumradius < "
                   "alpha) with its area, enclosed volume and sphericity; alpha = 0 uses 1.3 times the "
                   "nearest-neighbour distance. Optionally only the selected atoms (e.g. one element).")
    params = [
        Param("alpha", "Alpha (Å, 0 = automatic)", "float", 0.0, 0.0, 100.0, 0.1, 2),
        Param("only_selected", "Only selected atoms", "bool", False),
        Param("color", "Color", "color", "#7fb2ff"),
        Param("opacity", "Opacity", "float", 0.35, 0.05, 1.0, 0.05, 2),
        Param("edges", "Draw edges", "bool", False),
    ]
    script_imports = ["from snow.descriptors.surface_mesh import alpha_shape, sphericity"]

    def apply(self, frame, ctx):
        from snow.descriptors.surface_mesh import alpha_shape, sphericity
        from snow.gui.core.frame import Mesh
        pos = frame.positions
        if self["only_selected"]:
            sel = _selection(frame)
            if sel is None:
                raise ValueError("No selection")
            pos = pos[sel]
        alpha = self["alpha"]
        if not alpha:
            alpha = 1.3 * float(np.median(cKDTree(pos).query(pos, k=2)[0][:, 1]))
        faces, volume, area = alpha_shape(pos, alpha)
        hexa = self["color"].lstrip("#")
        rgb = np.array([int(hexa[k:k + 2], 16) / 255 for k in (0, 2, 4)]) if len(hexa) == 6 else np.array([.5, .7, 1])
        out = frame.copy()
        out.meshes["surface"] = Mesh(pos.copy(), faces, rgb,
                                     self["opacity"], self["edges"])
        out.attributes["Surface area (Å²)"] = area
        out.attributes["Enclosed volume (Å³)"] = volume
        out.attributes["Sphericity"] = sphericity(volume, area)
        return out

    def script(self):
        return [f"_faces, attrs['Enclosed volume (Å³)'], attrs['Surface area (Å²)'] = alpha_shape(coords, "
                f"{self['alpha'] or 3.5})"]


def _frame_colors(frame):
    from snow.gui.core.elements import element_colors
    if "Color" in frame.properties:
        return np.asarray(frame.properties["Color"], float).reshape(-1, 3)
    return np.asarray(element_colors(frame.elements), float)


def _scattering_atoms(frame, crystallite_nm):
    """Atoms entering the Debye equation: the frame, or a spherical crystallite for periodic structures."""
    from snow.descriptors.scattering import crystallite
    if frame.box is not None and all(frame.pbc):
        if crystallite_nm <= 0:
            raise ValueError("Periodic structure: give the crystallite diameter (nm)")
        return crystallite(frame.elements, frame.positions, frame.box, 10 * crystallite_nm)
    return frame.elements, frame.positions


def _experiment(path):
    from snow.descriptors.scattering import load_pattern
    key = ("exp", path, os.path.getmtime(path) if os.path.isfile(path) else None)
    if key not in _TRAJ_CACHE:
        _TRAJ_CACHE[key] = load_pattern(path)
    return _TRAJ_CACHE[key]


_RADIATION = Param("radiation", "Radiation", "choice", "X-ray", choices=["X-ray", "neutron"])
_CRYSTALLITE = Param("crystallite", "Crystallite diameter for periodic cells (nm)", "float", 4.0, 0.0, 100.0, 0.5, 2,
                     tooltip="Periodic structures are replaced by a spherical crystallite cut from them: its size "
                             "sets the peak widths (Scherrer)")


@register
class PowderXRD(Modifier):
    label = "Powder diffraction (XRD, Debye)"
    category = "Distributions"
    description = ("Powder X-ray (or neutron) diffraction pattern from the Debye scattering equation, exact for "
                   "nanoparticles (periodic cells are replaced by a spherical crystallite): Waasmaier-Kirfel form "
                   "factors, Debye-Waller factor, polarization and instrumental broadening. Optionally compared with "
                   "an experimental pattern (two columns 2θ, I): scale and polynomial background are fitted and the "
                   "Rwp agreement factor is reported.")
    params = [
        _RADIATION,
        Param("source", "Wavelength", "choice", "Cu Kα",
              choices=["Cu Kα", "Mo Kα", "Co Kα", "Cr Kα", "Fe Kα", "Ag Kα", "custom"]),
        Param("wavelength", "Custom wavelength (Å)", "float", 1.54056, 0.01, 20.0, 0.01, 5),
        Param("tt_min", "2θ min (deg)", "float", 20.0, 0.1, 179.0, 1.0, 2),
        Param("tt_max", "2θ max (deg)", "float", 100.0, 0.2, 179.9, 1.0, 2),
        Param("step", "2θ step (deg)", "float", 0.05, 0.001, 5.0, 0.01, 3),
        Param("debye_waller", "Debye-Waller B (Å²)", "float", 0.5, 0.0, 20.0, 0.1, 3),
        Param("fwhm", "Instrumental FWHM (deg)", "float", 0.1, 0.0, 5.0, 0.01, 3),
        Param("polarization", "Polarization factor (X-rays)", "bool", True),
        _CRYSTALLITE,
        Param("experiment", "Experimental pattern (2θ, I)", "file", "", allow_empty=True),
        Param("background", "Background polynomial degree (-1 = none)", "int", 2, -1, 6, 1),
    ]
    script_imports = ["from snow.descriptors.scattering import powder_pattern, WAVELENGTHS"]

    def wavelength(self):
        from snow.descriptors.scattering import WAVELENGTHS
        return self["wavelength"] if self["source"] == "custom" else WAVELENGTHS[self["source"]]

    def apply(self, frame, ctx):
        from snow.descriptors.scattering import fit_pattern, powder_pattern
        elements, coords = _scattering_atoms(frame, self["crystallite"])
        tt = np.arange(self["tt_min"], self["tt_max"] + 1e-9, self["step"])
        rad = "xray" if self["radiation"] == "X-ray" else "neutron"
        intensity = powder_pattern(elements, coords, tt, self.wavelength(), rad, self["debye_waller"],
                                   self["polarization"], self["fwhm"])
        out = frame.copy()
        out.tables["XRD"] = DataTable("XRD", tt, {"I(2θ)": intensity}, "2θ (deg)", "Intensity")
        out.attributes["XRD wavelength (Å)"] = self.wavelength()
        out.attributes["XRD atoms"] = len(elements)
        if self["experiment"]:
            x, y = _experiment(self["experiment"])
            fit = fit_pattern(x, y, tt, intensity, self["background"])
            out.tables["XRD vs experiment"] = DataTable(
                "XRD vs experiment", fit["x"], {"experiment": fit["y"], "computed": fit["fit"],
                                                "difference": fit["difference"]}, "2θ (deg)", "Intensity")
            out.attributes["XRD Rwp"] = fit["Rwp"]
            out.attributes["XRD scale"] = fit["scale"]
        return out

    def script(self):
        return [f"_tt = np.arange({self['tt_min']}, {self['tt_max']} + 1e-9, {self['step']})",
                f"tables['XRD'] = (_tt, powder_pattern(elements, coords, _tt, {self.wavelength()}, "
                f"{'xray' if self['radiation'] == 'X-ray' else 'neutron'!r}, {self['debye_waller']}, "
                f"{self['polarization']}, {self['fwhm']}))"]


@register
class TotalScattering(Modifier):
    label = "Total scattering S(q) and PDF G(r)"
    category = "Distributions"
    description = ("Total scattering structure factor S(q) (Faber-Ziman), F(q) = q[S(q) - 1] and the reduced pair "
                   "distribution function G(r) = (2/π)∫F(q) sin(qr) dq up to q max, as obtained from X-ray or "
                   "neutron experiments (termination ripples included; the Lorch function damps them). Optionally "
                   "compared with an experimental G(r) (two columns r, G).")
    params = [
        _RADIATION,
        Param("q_min", "q min (1/Å)", "float", 0.5, 0.0, 10.0, 0.1, 3),
        Param("q_max", "q max (1/Å)", "float", 25.0, 1.0, 100.0, 1.0, 2),
        Param("dq", "q step (1/Å)", "float", 0.02, 0.001, 1.0, 0.005, 4),
        Param("r_max", "r max (Å)", "float", 20.0, 1.0, 200.0, 1.0, 2),
        Param("dr", "r step (Å)", "float", 0.01, 0.001, 1.0, 0.005, 4),
        Param("lorch", "Lorch modification", "bool", False),
        Param("debye_waller", "Debye-Waller B (Å²)", "float", 0.5, 0.0, 20.0, 0.1, 3),
        _CRYSTALLITE,
        Param("experiment", "Experimental G(r) (r, G)", "file", "", allow_empty=True),
    ]
    script_imports = ["from snow.descriptors.scattering import total_scattering"]

    def apply(self, frame, ctx):
        from snow.descriptors.scattering import fit_pattern, total_scattering
        elements, coords = _scattering_atoms(frame, self["crystallite"])
        q = np.arange(self["q_min"], self["q_max"] + 1e-9, self["dq"])
        r = np.arange(self["dr"], self["r_max"] + 1e-9, self["dr"])
        s, fq, g = total_scattering(elements, coords, q, r, "xray" if self["radiation"] == "X-ray" else "neutron",
                                    self["lorch"], self["debye_waller"])
        out = frame.copy()
        out.tables["S(q)"] = DataTable("S(q)", q, {"S(q)": s}, "q (1/Å)", "S(q)")
        out.tables["F(q)"] = DataTable("F(q)", q, {"F(q)": fq}, "q (1/Å)", "F(q) (1/Å)")
        out.tables["G(r)"] = DataTable("G(r)", r, {"G(r)": g}, "r (Å)", "G(r) (1/Å²)")
        if self["experiment"]:
            x, y = _experiment(self["experiment"])
            fit = fit_pattern(x, y, r, g, background=-1)
            out.tables["G(r) vs experiment"] = DataTable(
                "G(r) vs experiment", fit["x"], {"experiment": fit["y"], "computed": fit["fit"],
                                                 "difference": fit["difference"]}, "r (Å)", "G(r)")
            out.attributes["G(r) Rw"] = fit["Rwp"]
            out.attributes["G(r) scale"] = fit["scale"]
        return out

    def script(self):
        return [f"_q = np.arange({self['q_min']}, {self['q_max']} + 1e-9, {self['dq']})",
                f"_r = np.arange({self['dr']}, {self['r_max']} + 1e-9, {self['dr']})",
                f"_s, _f, _g = total_scattering(elements, coords, _q, _r, "
                f"{'xray' if self['radiation'] == 'X-ray' else 'neutron'!r}, {self['lorch']}, {self['debye_waller']})",
                "tables['G(r)'] = (_r, _g)"]


@register
class VibrationalDOS(Modifier):
    label = "Vibrational density of states (MD)"
    category = "Trajectory"
    description = ("Vibrational density of states from the velocity autocorrelation of the raw source trajectory "
                   "(velocities from positions by central differences, periodic coordinates unwrapped), total and "
                   "per element, mass weighted (kinetic energy spectrum) or not. Use a run with frames written "
                   "often enough: the highest frequency is 1/(2 Δt).")
    params = [
        Param("dt", "Time per frame (ps, 0 = from frames)", "float", 0.0, 0.0, 1e3, 0.001, 5),
        Param("max_lag", "Correlation length (frames, 0 = half the run)", "int", 0, 0, 10**7, 10),
        Param("mass_weighted", "Mass weighted", "bool", True),
        Param("units", "Frequency units", "choice", "THz", choices=["THz", "cm⁻¹", "meV"]),
    ]
    script_imports = ["from snow.descriptors.vibrational import velocities, vacf, vdos"]

    def apply(self, frame, ctx):
        from snow.descriptors.vibrational import THZ_TO_CM, THZ_TO_MEV, vacf, vdos, velocities
        from snow.misc.constants import mass as atomic_mass
        source = ctx.source
        if source.n_frames < 10:
            raise ValueError("The vibrational DOS needs a trajectory (at least 10 frames)")
        dt = self["dt"]
        frames = range(source.n_frames)
        if not dt:      # MD frames: those with a time (e.g. not the minimization before the MD)
            times = [source.get_frame(i).attributes.get("Time (ps)") for i in range(source.n_frames)]
            frames = [i for i, t in enumerate(times) if t is not None]
            if len(frames) < 10:
                raise ValueError("The frames have no 'Time (ps)': give the time per frame")
            dt = float(np.median(np.diff([times[i] for i in frames])))
        key = ("vdos", source.path, source.n_frames, dt, self["max_lag"], self["mass_weighted"], self["units"])
        if key not in _MSD_CACHE:
            first = source.get_frame(frames[0])
            movie = _source_movie(ctx, frames)
            vel = velocities(movie, dt, first.box, tuple(first.pbc) if first.box is not None else (False,) * 3)
            masses = np.array([atomic_mass.get(e, 1.0) for e in first.elements]) if self["mass_weighted"] else None
            lag = self["max_lag"] or len(movie) // 2
            factor = {"THz": 1.0, "cm⁻¹": THZ_TO_CM, "meV": THZ_TO_MEV}[self["units"]]
            groups = [("total", np.ones(first.n_atoms, bool))]
            if len(first.species()) > 1:        # partial DOS, weighted by the fraction of atoms
                groups += [(el, first.elements == el) for el in first.species()]
            series = {}
            freq = None
            for name, mask in groups:
                c = vacf(vel[:, mask], None if masses is None else masses[mask], lag)
                freq, spec = vdos(c, dt)
                series[name] = spec if name == "total" else spec * mask.mean()
            _MSD_CACHE.clear()
            _MSD_CACHE[key] = (freq * factor, {k: v / factor for k, v in series.items()})
        freq, series = _MSD_CACHE[key]
        out = frame.copy()
        keep = freq <= freq.max()
        out.tables["Vibrational DOS"] = DataTable("Vibrational DOS", freq[keep], {k: v[keep] for k, v in
                                                                                    series.items()},
                                                  f"Frequency ({self['units']})", "DOS")
        out.attributes["VDOS peak"] = float(freq[np.argmax(series["total"])])
        return out

    def script(self):
        return ["# trajectory-level quantity, computed once outside the frame loop:",
                "# freq, dos = vdos(vacf(velocities(coords_list, dt)), dt)"]


_TRAJ_CACHE = {}


def _source_movie(ctx, frames=None):
    """Positions of the raw source frames (all, or the given indices), cached per source."""
    source = ctx.source
    frames = range(source.n_frames) if frames is None else frames
    out = []
    for i in frames:
        key = (source.path, source.n_frames, i)
        if key not in _TRAJ_CACHE:
            ctx.check_cancelled()
            if len(_TRAJ_CACHE) > 20000:
                _TRAJ_CACHE.clear()
            _TRAJ_CACHE[key] = source.get_frame(i).positions
        out.append(_TRAJ_CACHE[key])
    if len({len(m) for m in out}) != 1:
        raise ValueError("This analysis needs the same number of atoms in every frame")
    return out


@register
class ChemicalOrdering(Modifier):
    label = "Chemical ordering (alloys)"
    category = "Global"
    description = ("Warren-Cowley short-range order parameters α(A-B) = 1 - P(B|A)/c_B (negative: A prefers B; "
                   "positive: A avoids B), composition of surface, subsurface and core, radial composition profile, "
                   "per-atom fraction of hetero neighbours, and the excess energy Δ = (E - Σ N_i ε_i)/N^(2/3) when "
                   "the frame has an energy and reference energies per atom are given.")
    params = [
        _cutoff(),
        _PBC,
        Param("surface_cn", "Surface atoms: CN <", "int", 12, 1, 30, 1),
        Param("bins", "Radial bins", "int", 15, 2, 200, 1),
        Param("references", "Reference energies per atom (Δ)", "str", "", allow_empty=True,
              tooltip="e.g. 'Au: -3.81, Cu: -3.49' (energy per atom of the pure elements, same calculator)"),
    ]
    script_imports = ["from snow.descriptors.chemical_order import warren_cowley, surface_core_composition, "
                      "radial_composition"]

    def apply(self, frame, ctx):
        from snow.descriptors import chemical_order as co
        coords, box = frame.pbc_input(self["pbc"])
        alpha, hetero = co.warren_cowley(frame.elements, coords, self["cutoff"], self["pbc"], box)
        shells = co.surface_core_composition(frame.elements, coords, self["cutoff"], self["surface_cn"],
                                             self["pbc"], box)
        out = frame.copy()
        out.properties["Hetero neighbours (fraction)"] = hetero
        out.properties["Shell (0 surface, 1 sub, 2 core)"] = shells["shell"]
        for (a, b), v in alpha.items():
            out.attributes[f"WC α({a}-{b})"] = v
        for name in ("surface", "subsurface", "core"):
            for el, x in shells[name].items():
                out.attributes[f"{el} fraction in {name}"] = x
        if not self["pbc"]:
            r, fractions, total = co.radial_composition(frame.elements, frame.positions, self["bins"])
            keep = total > 0
            out.tables["Radial composition"] = DataTable(
                "Radial composition", r[keep], {el: f[keep] for el, f in fractions.items()},
                "Distance from centre (Å)", "Fraction")
        if self["references"].strip():
            energy = frame.attributes.get("Energy (eV)")
            if energy is None:
                raise ValueError("The excess energy needs the 'Energy (eV)' attribute (e.g. a simulation output)")
            out.attributes["Excess energy Δ (eV)"] = co.excess_energy(energy, frame.elements,
                                                                     co.parse_references(self["references"]))
        return out

    def script(self):
        return [f"_alpha, props['Hetero neighbours'] = warren_cowley(elements, coords, {self['cutoff']}, "
                f"pbc={self['pbc']}, box=box)",
                "attrs.update({f'WC alpha({a}-{b})': v for (a, b), v in _alpha.items()})",
                f"_shells = surface_core_composition(elements, coords, {self['cutoff']}, {self['surface_cn']}, "
                f"pbc={self['pbc']}, box=box)",
                "attrs.update({f'{el} in {k}': x for k in ('surface', 'subsurface', 'core') "
                "for el, x in _shells[k].items()})"]


@register
class SolidLiquid(Modifier):
    label = "Solid / liquid atoms"
    category = "Structure"
    description = ("Solid-like atoms. CNA patterns: atoms whose environment is a recognized CNA pattern (crystal, "
                   "surface, twin, icosahedral; also your named patterns), optionally on positions averaged over "
                   "a few frames of the trajectory to remove thermal noise; works for clusters and crystals. q6 "
                   "bonds (ten Wolde-Frenkel): neighbours with aligned q6 vectors are connected, atoms with at least "
                   "'Min connections' are solid-like; for bulk crystals (7), it fails for icosahedral clusters.")
    params = [
        Param("method", "Method", "choice", "CNA patterns", choices=["CNA patterns", "q6 bonds"]),
        _cutoff(),
        _PBC,
        Param("average", "Average positions over (frames, CNA)", "int", 5, 1, 1000, 1),
        Param("threshold", "q6 connection threshold", "float", 0.5, 0.0, 1.0, 0.05, 2),
        Param("min_bonds", "q6: min connections for solid", "int", 7, 1, 14, 1),
    ]
    script_imports = ["from snow.descriptors.melting import solid_like, solid_like_cna"]

    def apply(self, frame, ctx):
        from snow.descriptors.melting import solid_like, solid_like_cna
        coords, box = frame.pbc_input(self["pbc"])
        if self["method"] == "CNA patterns":
            movie = [coords]
            n = self["average"]
            if n > 1 and ctx is not None and ctx.source is not None and ctx.source.n_frames > 1 and \
                    ctx.source.get_frame(0).n_atoms == frame.n_atoms and not self["pbc"]:
                total = ctx.source.n_frames
                start = max(0, min(ctx.frame_index - n // 2, total - n))
                movie = _source_movie(ctx, range(start, min(total, start + n)))
            solid, bonds = solid_like_cna(movie, self["cutoff"], _cnap_library().extra(), self["pbc"], box)
        else:
            solid, bonds = solid_like(coords, self["cutoff"], self["threshold"], self["min_bonds"],
                                      pbc=self["pbc"], box=box)
        out = frame.copy()
        out.properties["Solid-like"] = solid.astype(int)
        if self["method"] != "CNA patterns":
            out.properties["Solid bonds"] = bonds
        out.attributes["Solid fraction"] = float(solid.mean()) if len(solid) else 0.0
        return out

    def script(self):
        return [f"_solid, props['Solid bonds'] = solid_like(coords, {self['cutoff']}, {self['threshold']}, "
                f"{self['min_bonds']}, pbc={self['pbc']}, box=box)",
                "props['Solid-like'] = _solid.astype(int)", "attrs['Solid fraction'] = float(_solid.mean())"]


@register
class LindemannIndex(Modifier):
    label = "Lindemann index"
    category = "Trajectory"
    description = ("Lindemann index of the raw source trajectory in a window of frames around the current one: "
                   "relative fluctuation of the interatomic distances, per atom and averaged (melting above "
                   "~0.1 in bulk; clusters show a jump at the melting temperature). Compute its time series in the "
                   "data inspector, or use Tools → Melting analysis.")
    params = [Param("window", "Window (frames)", "int", 20, 2, 100000, 1,
                    tooltip="Frames used for the averages, centred on the current frame")]
    script_imports = ["from snow.descriptors.melting import lindemann_index"]

    def apply(self, frame, ctx):
        from snow.descriptors.melting import lindemann_index
        n = ctx.source.n_frames
        w = min(self["window"], n)
        start = max(0, min(ctx.frame_index - w // 2, n - w))
        movie = _source_movie(ctx, range(start, start + w))
        if len(movie) < 2:      # a single structure: no fluctuations
            delta, per_atom = 0.0, np.zeros(len(movie[0]))
        else:
            delta, per_atom = lindemann_index(movie)
        out = frame.copy()
        if len(per_atom) == frame.n_atoms:
            out.properties["Lindemann"] = per_atom
        out.attributes["Lindemann index"] = delta
        return out

    def script(self):
        return ["# trajectory-level quantity, computed once outside the frame loop:",
                f"# delta, per_atom = lindemann_index(coords_list[:{self['window']}])"]


@register
class SurfaceDynamics(Modifier):
    label = "Diffusion & hops"
    category = "Trajectory"
    description = ("Mean squared displacement of groups of atoms (layers, surface/core, elements or the selection) "
                   "over the raw source trajectory (unwrapped across periodic boundaries), diffusion coefficients "
                   "from the MSD slope, and hops of atoms between sites (positions averaged over a window, a hop "
                   "when an atom settles farther than the hop distance from its previous site). Rates per ps use "
                   "the 'Time (ps)' attribute of the frames or the time per frame given here.")
    params = [
        Param("groups", "Groups", "choice", "surface / core", choices=["surface / core", "layers along z",
                                                                      "elements", "selection", "all atoms"]),
        _cutoff(),
        Param("surface_cn", "Surface atoms: CN <", "int", 12, 1, 30, 1),
        Param("hop_distance", "Hop distance (Å, 0 = half nn distance)", "float", 0.0, 0.0, 20.0, 0.1, 2),
        Param("window", "Averaging window (frames)", "int", 5, 1, 1000, 1),
        Param("dims", "Diffusion dimensions", "choice", "3", choices=["3", "2 (in plane xy)"]),
        Param("dt", "Time per frame (ps, 0 = from frames)", "float", 0.0, 0.0, 1e6, 0.001, 4),
    ]
    script_imports = ["from snow.descriptors.diffusion import unwrap, msd_groups, diffusion_coefficient, "
                      "detect_hops"]

    def _groups(self, first, frame):
        from snow.descriptors.coordination import coordination_number
        from snow.descriptors.diffusion import layer_labels
        g = self["groups"]
        if g == "surface / core":
            coords, box = first.pbc_input(first.box is not None and any(first.pbc))
            cn = coordination_number(coords, self["cutoff"], pbc=first.box is not None and any(first.pbc), box=box)
            return np.where(np.asarray(cn) < self["surface_cn"], "surface", "core")
        if g == "layers along z":
            return np.array([f"layer {k}" for k in layer_labels(first.positions)])
        if g == "elements":
            return first.elements.astype(str)
        if g == "selection":
            sel = _selection(frame)
            if sel is None or len(sel) != first.n_atoms:
                raise ValueError("A selection over all atoms is required")
            return np.where(sel, "selected", "other")
        return np.full(first.n_atoms, "all")

    def apply(self, frame, ctx):
        from snow.descriptors.diffusion import detect_hops, diffusion_coefficient, msd_groups, unwrap
        source = ctx.source
        first = source.get_frame(0)
        key = ("dyn", source.path, source.n_frames, json.dumps(self.values, sort_keys=True, default=str),
               frame.properties.get("Selection", np.zeros(0)).tobytes() if self["groups"] == "selection" else b"")
        if key not in _MSD_CACHE:
            movie = unwrap(_source_movie(ctx), first.box, tuple(first.pbc) if first.box is not None else (False,) * 3)
            if self["dims"].startswith("2"):
                movie = [m * np.array([1.0, 1.0, 0.0]) for m in movie]
            labels = self._groups(first, frame)
            msd = msd_groups(movie, labels)
            times = None
            if self["dt"] > 0:
                times = np.arange(len(movie)) * self["dt"]
            else:
                t = [source.get_frame(i).attributes.get("Time (ps)") for i in range(source.n_frames)]
                if all(x is not None for x in t):
                    times = np.asarray(t, float)
                else:       # e.g. a minimization before the MD: the time step of the frames that have one
                    known = np.array([x for x in t if x is not None], float)
                    if len(known) > 2 and np.median(np.diff(known)) > 0:
                        times = np.arange(len(t)) * float(np.median(np.diff(known)))
            d_nn = float(np.median(cKDTree(first.positions).query(first.positions, k=2)[0][:, 1]))
            hop = self["hop_distance"] or 0.5 * d_nn
            events, hops = detect_hops(movie, hop, self["window"])
            dims = 2 if self["dims"].startswith("2") else 3
            coeffs = {}
            if times is not None and len(times) > 3:
                for lab, m in msd.items():
                    coeffs[lab] = diffusion_coefficient(times, m, dims)[0]
            _MSD_CACHE.clear()
            _MSD_CACHE[key] = (msd, times, events, hops, coeffs)
        msd, times, events, hops, coeffs = _MSD_CACHE[key]
        out = frame.copy()
        x = times if times is not None else np.arange(len(msd["all"]), dtype=float)
        out.tables["MSD by group"] = DataTable("MSD by group", x, {str(k): v for k, v in msd.items()},
                                               "Time (ps)" if times is not None else "Frame", "MSD (Å²)")
        if len(hops) == frame.n_atoms:
            out.properties["Hops"] = hops
        out.attributes["Hops (total)"] = int(len(events))
        out.attributes["Hopping atoms"] = int(np.sum(hops > 0))
        if times is not None and times[-1] > times[0]:
            out.attributes["Hop rate (1/ps)"] = len(events) / (times[-1] - times[0])
            mobile = max(1, int(np.sum(hops > 0)))
            out.attributes["Hop rate per hopping atom (1/ps)"] = len(events) / mobile / (times[-1] - times[0])
        for lab, d in coeffs.items():
            out.attributes[f"D {lab} (Å²/ps)"] = float(d)
        if events:
            frames_ = np.array([e[1] for e in events], float)
            out.tables["Hops per frame"] = _counts_table("Hops per frame", frames_.astype(int), "Frame")
        return out

    def script(self):
        return ["# trajectory-level quantities, computed once outside the frame loop:",
                "# movie = unwrap(coords_list, cell, pbc); msd = msd_groups(movie, labels)",
                "# events, hops = detect_hops(movie, hop_distance, window)"]


# ==============================================================================================
# Coloring
# ==============================================================================================

@register
class ColorCoding(Modifier):
    label = "Color coding"
    category = "Coloring"
    description = "Color atoms according to a per-atom property using a colormap."
    params = [
        Param("property", "Property", "property", "CN"),
        Param("colormap", "Colormap", "choice", "viridis", choices=COLORMAPS),
        Param("auto_range", "Automatic range", "bool", True),
        Param("vmin", "Start value", "float", 0.0, -1e9, 1e9, 0.1, 4),
        Param("vmax", "End value", "float", 12.0, -1e9, 1e9, 0.1, 4),
        Param("only_selected", "Only selected atoms", "bool", False),
    ]

    def apply(self, frame, ctx):
        from matplotlib import colormaps
        values = frame.get_scalar(self["property"])
        finite = np.isfinite(values)
        if self["auto_range"]:
            vmin, vmax = (np.min(values[finite]), np.max(values[finite])) if finite.any() else (0.0, 1.0)
        else:
            vmin, vmax = self["vmin"], self["vmax"]
        span = (vmax - vmin) or 1.0
        rgb = colormaps[self["colormap"]](np.clip((values - vmin) / span, 0, 1))[:, :3]
        out = frame.copy()
        base = np.asarray(frame.properties["Color"], float) if "Color" in frame.properties else None
        keep = ~finite
        if self["only_selected"]:
            sel = _selection(frame)
            keep |= ~sel if sel is not None else False
        if keep.any():
            if base is None:
                from snow.gui.core.elements import element_colors
                base = element_colors(frame.elements)
            rgb[keep] = base[keep]
        out.properties["Color"] = rgb
        out.color_legend = {"property": self["property"], "colormap": self["colormap"],
                            "vmin": float(vmin), "vmax": float(vmax)}
        return out


@register
class AssignColor(Modifier):
    label = "Assign color"
    category = "Coloring"
    description = "Give a uniform color to the selected atoms (or to all atoms if there is no selection)."
    params = [Param("color", "Color", "color", "#e8b83a"), Param("clear_selection", "Clear selection", "bool", True)]

    def apply(self, frame, ctx):
        from snow.gui.core.elements import element_colors
        h = self["color"].lstrip("#")
        rgb = np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
        colors = np.asarray(frame.properties["Color"], float).copy() if "Color" in frame.properties \
            else element_colors(frame.elements)
        sel = _selection(frame)
        colors[sel if sel is not None else slice(None)] = rgb
        out = frame.copy()
        out.properties["Color"] = colors
        if self["clear_selection"]:
            out.properties.pop("Selection", None)
        return out


# --------------------------------------------------------------------------------------------
# Porous materials (MOFs, zeolites, COFs)
# --------------------------------------------------------------------------------------------

_PROBE_CHOICES = ["N2", "He", "H2", "CO2", "CH4", "H2O", "Ar", "Xe", "custom"]


def _periodic_cell(frame):
    if frame.box is None or not all(frame.pbc):
        raise ValueError("Needs a crystal periodic in all directions (e.g. a CIF)")
    return frame.positions - frame.origin, frame.box


def _channel_mesh(res, color, opacity):
    """Isosurface (probe-centre accessible region) of a pore analysis as a Mesh, or None without pyvista."""
    from snow.gui.core.frame import Mesh
    try:
        import pyvista as pv
    except ImportError:
        return None
    field = np.where(res.accessible, res.distance, np.minimum(res.distance, res.probe - 0.3)) - res.probe
    na, nb, nc = res.shape
    # pad periodically so that the surface closes across the cell faces
    field = np.pad(field, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    f = np.stack(np.meshgrid((np.arange(na + 1) + 0.5) / na, (np.arange(nb + 1) + 0.5) / nb,
                             (np.arange(nc + 1) + 0.5) / nc, indexing="ij"), axis=-1)
    pts = f.reshape(-1, 3) @ res.cell
    grid = pv.StructuredGrid()
    grid.points = pts.reshape(na + 1, nb + 1, nc + 1, 3).transpose(2, 1, 0, 3).reshape(-1, 3)
    grid.dimensions = (na + 1, nb + 1, nc + 1)
    grid.point_data["f"] = field.transpose(2, 1, 0).ravel()
    surf = grid.contour([0.0], scalars="f").triangulate()
    if surf.n_cells == 0:
        return None
    faces = np.asarray(surf.faces).reshape(-1, 4)[:, 1:]
    return Mesh(np.asarray(surf.points), faces, np.asarray(color), opacity, False)


@register
class PoreAnalysisModifier(Modifier):
    label = "Pore analysis"
    category = "Porous"
    description = ("Geometric pore analysis of a periodic framework (Zeo++-like, on a grid): largest cavity "
                   "diameter (LCD), pore limiting diameter (PLD), geometric void fraction, probe-accessible and "
                   "non-accessible surface area (m²/g, m²/cm³), channels with their dimensionality (percolation) and "
                   "isolated pockets, pore size distribution. The accessible channels can be drawn as a surface. "
                   "The grid PLD underestimates the bottleneck by about half the grid spacing.")
    params = [
        Param("probe", "Probe molecule", "choice", "N2", choices=_PROBE_CHOICES),
        Param("radius", "Custom probe radius (Å)", "float", 1.82, 0.0, 10.0, 0.05, 3),
        Param("spacing", "Grid spacing (Å)", "float", 0.2, 0.05, 1.0, 0.05, 3),
        Param("samples", "Surface samples per atom", "int", 400, 20, 10000, 50),
        Param("psd", "Pore size distribution", "bool", True),
        Param("show_channels", "Draw the accessible channels", "bool", True),
        Param("color", "Channel color", "color", "#3fa7ff"),
        Param("opacity", "Channel opacity", "float", 0.4, 0.05, 1.0, 0.05, 2),
    ]
    script_imports = ["from snow.porous import pores"]

    def probe_radius(self):
        from snow.porous.pores import PROBES
        return self["radius"] if self["probe"] == "custom" else PROBES[self["probe"]]

    def apply(self, frame, ctx):
        from snow.porous import pores
        pos, cell = _periodic_cell(frame)
        key = ("pores-field", frame.elements.tobytes(), np.round(pos, 4).tobytes(), cell.tobytes(), self["spacing"])
        if key not in _TRAJ_CACHE:
            ctx.progress(0.05)
            _TRAJ_CACHE[key] = pores.distance_field(frame.elements, pos, cell, self["spacing"])
        ctx.progress(0.4)
        res = pores.analyse(frame.elements, pos, cell, self.probe_radius(), self["spacing"], self["samples"],
                            field_data=_TRAJ_CACHE[key])
        ctx.progress(0.75)
        if not res.channels:
            ctx.warn(f"No channel percolates for a probe of radius {self.probe_radius():g} Å: the accessible "
                     "surface and channels are empty")
        out = frame.copy()
        for k, v in pores.summary(res, frame.elements).items():
            out.attributes[k] = v
        dims = {0: "pockets only", 1: "1D", 2: "2D", 3: "3D"}
        out.attributes["Channels"] = ", ".join(f"{dims[d]} ({100 * frac:.1f} %)" for _, d, frac in res.channels) \
            or "none (no percolating channel for this probe)"
        if self["psd"]:
            ctx.progress(0.85)
            x, dist, cumulative = pores.pore_size_distribution(res)
            out.tables["Pore size distribution"] = DataTable("Pore size distribution", x,
                                                             {"PSD": dist, "Cumulative": cumulative},
                                                             "Pore diameter (Å)", "Distribution (1/Å)")
        if self["show_channels"] and res.channels:
            hexa = self["color"].lstrip("#")
            rgb = [int(hexa[k:k + 2], 16) / 255 for k in (0, 2, 4)] if len(hexa) == 6 else [0.25, 0.65, 1.0]
            mesh = _channel_mesh(res, rgb, self["opacity"])
            if mesh is not None:
                mesh.points = mesh.points + frame.origin
                out.meshes["channels"] = mesh
        return out

    def script(self):
        return ["_res = pores.analyse(elements, coords, box, "
                f"{self.probe_radius()}, {self['spacing']}, {self['samples']})",
                "attrs.update(pores.summary(_res, elements))"]


_KIND_CODES = {"node": 0, "linker": 1, "terminal": 2, "solvent": 3}
_KIND_COLORS = {0: (0.85, 0.35, 0.25), 1: (0.35, 0.6, 0.95), 2: (0.6, 0.6, 0.6), 3: (0.3, 0.85, 0.5)}


@register
class BuildingBlocks(Modifier):
    label = "Building blocks (SBU / linkers)"
    category = "Porous"
    description = ("Decomposes a metal-organic framework into metal nodes (SBUs: metals with their first "
                   "coordination shell and carboxylate carbons), organic linkers, terminal ligands and free solvent; "
                   "builds the underlying net (nodes and branched linkers as vertices) and identifies its topology "
                   "from the coordination sequences (pcu, dia, fcu, ...). Per-atom properties 'Building block' and "
                   "'Block kind' (0 node, 1 linker, 2 terminal, 3 solvent).")
    params = [
        Param("remove_solvent", "Treat free molecules as solvent", "bool", True),
        Param("color", "Color by", "choice", "kind", choices=["kind", "block", "none"]),
    ]
    script_imports = ["from snow.porous.building_blocks import decompose"]

    def apply(self, frame, ctx):
        from snow.porous.building_blocks import decompose
        pos, cell = _periodic_cell(frame)
        dec = decompose(frame.elements, pos, cell, self["remove_solvent"])
        out = frame.copy()
        out.properties["Building block"] = dec.block.astype(int)
        codes = np.array([_KIND_CODES.get(k, 1) for k in dec.kind])
        for b in dec.blocks:
            if b["kind"] == "terminal":
                codes[b["atoms"]] = 2
        out.properties["Block kind"] = codes
        rows = dec.table()
        n_nodes = sum(1 for r in rows if r[1] == "node")
        n_link = sum(1 for r in rows if r[1] == "linker")
        out.attributes["Nodes (SBUs)"] = n_nodes
        out.attributes["Linkers"] = n_link
        out.attributes["Terminal ligands"] = sum(1 for r in rows if r[1] == "terminal")
        out.attributes["Solvent atoms"] = int(np.sum(codes == 3))
        out.attributes["Topology"] = dec.topology or "no periodic net"
        if not dec.topology:
            ctx.warn("No periodic net found (no metal nodes or no linkers joining them)")
        if any(b["kind"] == "node" and b.get("dimensionality", 0) > 0 for b in dec.blocks):
            ctx.warn("Some nodes are infinite chains or layers (rod SBUs): the net is not well defined")
        nodes = Counter(b["formula"] for b in dec.blocks if b["kind"] == "node")
        links = Counter(b["formula"] for b in dec.blocks if b["kind"] == "linker")
        out.attributes["Node formulas"] = ", ".join(f"{n}×{f}" for f, n in nodes.most_common())
        out.attributes["Linker formulas"] = ", ".join(f"{n}×{f}" for f, n in links.most_common())
        degrees = Counter(d for _, d in dec.net_vertices)
        out.attributes["Net vertices (degree: count)"] = ", ".join(f"{d}-c: {n}" for d, n in sorted(degrees.items()))
        if rows:
            idx = np.array([r[0] for r in rows], float)
            out.tables["Building blocks"] = DataTable(
                "Building blocks", idx, {"Atoms": np.array([r[3] for r in rows], float),
                                         "Connections": np.array([r[4] for r in rows], float),
                                         "Kind (0 node, 1 linker, 2 terminal)":
                                             np.array([_KIND_CODES.get(r[1], 1) for r in rows], float)},
                "Block", "Value", "bar")
        if self["color"] == "kind":
            out.properties["Color"] = np.array([_KIND_COLORS[c] for c in codes])
            out.color_legend = None
        elif self["color"] == "block":
            from matplotlib import colormaps
            cmap = colormaps["tab20"]
            out.properties["Color"] = np.array([cmap(b % 20)[:3] if b >= 0 else (0.3, 0.85, 0.5) for b in dec.block])
        return out

    def script(self):
        return ["_dec = decompose(elements, coords, box)", "props['Building block'] = _dec.block",
                "attrs['Topology'] = _dec.topology"]


@register
class FrameworkChecks(Modifier):
    label = "Framework checks"
    category = "Porous"
    description = ("Sanity checks of a framework structure (e.g. a downloaded CIF): overlapping atoms (unresolved "
                   "disorder), over/under-coordinated C, H, N, O (missing hydrogens), isolated atoms, free solvent, "
                   "open metal sites, dimensionality and interpenetration. The atoms involved in errors and "
                   "warnings are selected.")
    params = [Param("select", "Select the atoms with problems", "bool", True)]
    script_imports = ["from snow.porous.building_blocks import checks"]

    def apply(self, frame, ctx):
        from snow.porous.building_blocks import checks
        pos, cell = _periodic_cell(frame)
        found = checks(frame.elements, pos, cell)
        out = frame.copy()
        sel = np.zeros(frame.n_atoms, int)
        n_err = n_warn = 0
        for k, (severity, message, atoms) in enumerate(found):
            out.attributes[f"Check {k + 1} ({severity})"] = message
            if severity in ("error", "warning"):
                n_err += severity == "error"
                n_warn += severity == "warning"
                sel[np.asarray(atoms, int)] = 1
        out.attributes["Check errors"] = n_err
        out.attributes["Check warnings"] = n_warn
        if not found:
            out.attributes["Checks"] = "no problems found"
        if self["select"]:
            out.properties["Selection"] = sel
        return out

    def script(self):
        return ["for _sev, _msg, _atoms in checks(elements, coords, box):", "    print(_sev, _msg)"]


@register
class RemoveSolvent(Modifier):
    label = "Remove solvent"
    category = "Porous"
    modifies_structure = True
    description = ("Deletes free solvent molecules and isolated atoms/ions from the pores (molecular fragments not "
                   "bonded to the framework and without metals), as for 'activated' frameworks.")
    params = [
        Param("max_atoms", "Largest molecule removed (atoms)", "int", 60, 1, 10000, 1),
        Param("isolated", "Also remove isolated single atoms (incl. metal ions)", "bool", True),
    ]
    script_imports = ["from snow.porous.building_blocks import solvent_atoms"]

    def apply(self, frame, ctx):
        from snow.porous.building_blocks import solvent_atoms
        from snow.porous.periodic import bonds
        pos, cell = _periodic_cell(frame)
        b = bonds(frame.elements, pos, cell)
        mask = solvent_atoms(frame.elements, pos, cell, b, self["max_atoms"])
        if not self["isolated"]:
            cn = np.bincount(np.concatenate([b[0], b[1]]), minlength=frame.n_atoms)
            mask &= cn > 0
        out = frame.subset(~mask)
        out.attributes["Removed solvent atoms"] = int(mask.sum())
        out.attributes["Number of atoms"] = out.n_atoms
        return out

    def script(self):
        return [f"_solv = solvent_atoms(elements, coords, box, max_atoms={self['max_atoms']})",
                "elements, coords = elements[~_solv], coords[~_solv]"]


@register
class SolvationShell(Modifier):
    label = "Solvation shell"
    category = "Modification"
    modifies_structure = True
    description = ("Keeps the solute and the solvent molecules within a distance of it (or the n nearest ones), "
                   "frame by frame: microsolvated clusters from an MD trajectory, e.g. for spectra or conformer "
                   "averaging. Molecules come from the 'Molecule' property (Build → Solvate) or from the bonds; "
                   "periodic images are gathered so that the cluster is whole.")
    params = [
        Param("solute", "Solute (expression)", "expression", "Solvent == 0",
              tooltip="e.g. Solvent == 0 (structures from Build → Solvate), Molecule == 0, Index < 24"),
        Param("radius", "Shell radius (Å)", "float", 4.0, 0.5, 50.0, 0.5, 2),
        Param("nearest", "Or the nearest molecules (0 = radius)", "int", 0, 0, 10000, 1),
        Param("action", "Atoms outside the shell", "choice", "delete", choices=["delete", "select",
                                                                              "make transparent"]),
        Param("whole", "Make the molecules whole (non-periodic cluster)", "bool", True),
    ]

    def apply(self, frame, ctx):
        from snow.build.solvate import gather_shell, molecules, solvation_shell
        note = ""
        if "Solvent" in self["solute"] and "Solvent" not in frame.properties:
            mol = molecules(frame)        # not from Build → Solvate: the largest molecule is the solute
            ids, counts = np.unique(mol, return_counts=True)
            solute = mol == ids[np.argmax(counts)]
            note = "largest molecule (no Solvent property)"
        else:
            solute = np.asarray(expressions.evaluate(frame, self["solute"])).astype(bool)
        keep = solvation_shell(frame, solute, self["radius"], self["nearest"])
        action = self["action"]
        if action == "delete":
            positions = gather_shell(frame, keep) if self["whole"] else frame.positions[keep]
            out = frame.subset(keep)
            out.positions = np.asarray(positions, float)
            if self["whole"]:
                out.box, out.pbc = None, (False, False, False)
        elif action == "select":
            out = frame.copy()
            out.properties["Selection"] = (~keep).astype(int)
        else:
            out = frame.copy()
            old = np.asarray(frame.properties.get("Transparency", np.zeros(frame.n_atoms)), float)
            out.properties["Transparency"] = np.where(keep, old, np.maximum(old, 0.85))
        out.attributes["Shell molecules"] = int(len(np.unique(molecules(frame)[keep])) - 1)
        if note:
            out.attributes["Solute"] = note
        out.attributes["Number of atoms"] = out.n_atoms
        return out


# --------------------------------------------------------------------------------------------
# Volumetric data (densities, orbitals, potentials, ELF)
# --------------------------------------------------------------------------------------------

def _volume(frame, name):
    vols = getattr(frame, "volumes", {})
    if not vols:
        raise ValueError("No volumetric data: open a cube, CHGCAR/LOCPOT/ELFCAR or XSF file")
    if not name:
        return next(iter(vols.values()))
    if name not in vols:
        raise ValueError(f"No volume '{name}' (available: {', '.join(vols)})")
    return vols[name]


def _rgb(hex_color, fallback=(0.5, 0.7, 1.0)):
    h = str(hex_color).lstrip("#")
    return np.array([int(h[k:k + 2], 16) / 255 for k in (0, 2, 4)]) if len(h) == 6 else np.array(fallback)


def isosurface(volume, level):
    """Triangles (points, faces) of the isosurface value = level (pyvista/VTK marching cubes); periodic grids are
    padded so that the surface closes across the cell."""
    import pyvista as pv
    data = volume.data
    if volume.periodic:
        data = np.pad(data, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    n0, n1, n2 = data.shape
    idx = np.stack(np.meshgrid(np.arange(n0), np.arange(n1), np.arange(n2), indexing="ij"), axis=-1)
    pts = volume.origin + idx.reshape(-1, 3) @ volume.steps
    grid = pv.StructuredGrid()
    grid.points = pts.reshape(n0, n1, n2, 3).transpose(2, 1, 0, 3).reshape(-1, 3)
    grid.dimensions = (n0, n1, n2)
    grid.point_data["v"] = data.transpose(2, 1, 0).ravel()
    surf = grid.contour([level], scalars="v").triangulate()
    if surf.n_cells == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    return np.asarray(surf.points), np.asarray(surf.faces).reshape(-1, 4)[:, 1:]


@register
class VolumeIsosurface(Modifier):
    label = "Isosurface (density, orbital, ELF)"
    category = "Electronic"
    description = ("Isosurface of volumetric data (cube, CHGCAR/LOCPOT/ELFCAR, XSF): electron densities, density "
                   "differences, orbitals (positive and negative lobes in two colors), ELF or potentials. The "
                   "isovalue is absolute or a fraction of the largest |value|; the charge enclosed by the surface "
                   "and its volume are reported.")
    params = [
        Param("volume", "Volume", "volume", ""),
        Param("mode", "Isovalue", "choice", "fraction of max", choices=["fraction of max", "absolute"]),
        Param("level", "Isovalue (absolute or fraction)", "float", 0.1, -1e6, 1e6, 0.01, 5),
        Param("sign", "Surfaces", "choice", "positive", choices=["positive", "negative", "both (±)"],
              tooltip="both: +level and -level (orbitals, density differences)"),
        Param("color", "Color (+)", "color", "#f0b030"),
        Param("color_neg", "Color (−)", "color", "#3f8fe0"),
        Param("opacity", "Opacity", "float", 0.55, 0.05, 1.0, 0.05, 2),
    ]

    def apply(self, frame, ctx):
        from snow.gui.core.frame import Mesh
        vol = _volume(frame, self["volume"])
        level = self["level"]
        if self["mode"] == "fraction of max":
            level = level * float(np.max(np.abs(vol.data)))
        out = frame.copy()
        levels = {"positive": [(abs(level), self["color"], "+")], "negative": [(-abs(level), self["color_neg"], "−")],
                  "both (±)": [(abs(level), self["color"], "+"), (-abs(level), self["color_neg"], "−")]}
        if self["mode"] == "absolute" and self["sign"] == "positive":
            levels["positive"] = [(level, self["color"], "+")]       # e.g. negative potentials
        total_faces = 0
        for k, (lv, color, tag) in enumerate(levels[self["sign"]]):
            ctx.progress(0.1 + 0.4 * k)
            pts, faces = isosurface(vol, lv)
            total_faces += len(faces)
            if len(faces):
                out.meshes[f"isosurface {tag}"] = Mesh(pts, faces, _rgb(color), self["opacity"], False, True)
            inside = vol.data >= lv if lv >= 0 else vol.data <= lv
            out.attributes[f"Isovalue ({tag})"] = lv
            out.attributes[f"Integral inside ({tag})"] = vol.integral(inside)
            out.attributes[f"Volume inside ({tag}) (Å³)"] = float(inside.sum() * vol.voxel_volume)
        if not total_faces:
            ctx.warn(f"No isosurface at {level:g} (values from {vol.data.min():.4g} to {vol.data.max():.4g})")
        return out

    def script(self):
        return ["# isosurface: snow.gui.core.modifiers.isosurface(volume, level)"]


_PLANES = {"a-b (cut along c)": (0, 1, 2), "a-c (cut along b)": (0, 2, 1), "b-c (cut along a)": (1, 2, 0)}


@register
class VolumeSlice(Modifier):
    label = "Volume slice (colored plane)"
    category = "Electronic"
    description = ("A lattice plane of the grid colored by the value of the volumetric data (density, potential, "
                   "ELF, orbital), at a fractional position along the third axis; linear or logarithmic colors.")
    params = [
        Param("volume", "Volume", "volume", ""),
        Param("plane", "Plane", "choice", "a-b (cut along c)", choices=list(_PLANES)),
        Param("position", "Position (fraction along the cut axis)", "float", 0.5, 0.0, 1.0, 0.01, 3),
        Param("resolution", "Resolution (Å)", "float", 0.15, 0.02, 2.0, 0.05, 3),
        Param("colormap", "Colormap", "choice", "viridis", choices=COLORMAPS),
        Param("auto_range", "Automatic range", "bool", True),
        Param("vmin", "Min", "float", 0.0, -1e9, 1e9, 0.01, 5),
        Param("vmax", "Max", "float", 1.0, -1e9, 1e9, 0.01, 5),
        Param("log", "Logarithmic colors (|value|)", "bool", False),
        Param("opacity", "Opacity", "float", 0.9, 0.05, 1.0, 0.05, 2),
    ]

    def apply(self, frame, ctx):
        from matplotlib import colormaps
        from snow.gui.core.frame import Mesh
        vol = _volume(frame, self["volume"])
        a, b, c = _PLANES[self["plane"]]
        span = vol.span
        nu = max(2, int(np.linalg.norm(span[a]) / self["resolution"]) + 1)
        nv = max(2, int(np.linalg.norm(span[b]) / self["resolution"]) + 1)
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
        pts = vol.origin + u.reshape(-1, 1) * span[a] + v.reshape(-1, 1) * span[b] + self["position"] * span[c]
        values = vol.interpolate(pts)
        vals = np.log10(np.abs(values) + 1e-12) if self["log"] else values
        lo, hi = (np.percentile(vals, 1), np.percentile(vals, 99)) if self["auto_range"] else (self["vmin"],
                                                                                              self["vmax"])
        if hi <= lo:
            hi = lo + 1e-12
        # two triangles per grid cell, colored by the mean value of their corners
        i = np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]
        i = i.ravel()
        faces = np.vstack([np.stack([i, i + nv, i + nv + 1], 1), np.stack([i, i + nv + 1, i + 1], 1)])
        face_vals = vals[faces].mean(axis=1)
        colors = colormaps[self["colormap"]](np.clip((face_vals - lo) / (hi - lo), 0, 1))[:, :3]
        out = frame.copy()
        out.meshes["slice"] = Mesh(pts, faces, colors, self["opacity"], False)
        out.attributes["Slice min"] = float(values.min())
        out.attributes["Slice max"] = float(values.max())
        out.attributes["Slice color range"] = f"{lo:.4g} … {hi:.4g}" + (" (log10 |value|)" if self["log"] else "")
        return out

    def script(self):
        return ["# slice: volume.interpolate(points of the plane)"]


@register
class PlanarAverage(Modifier):
    label = "Planar average (work function)"
    category = "Electronic"
    description = ("Average of volumetric data over the lattice planes along a cell axis, and its macroscopic "
                   "average over a period (e.g. the interlayer distance). For a LOCPOT (electrostatic potential) of "
                   "a slab, the vacuum level and the work function Φ = V_vacuum − E_Fermi are reported.")
    params = [
        Param("volume", "Volume", "volume", ""),
        Param("axis", "Axis", "choice", "c", choices=["a", "b", "c"]),
        Param("window", "Macroscopic average period (Å, 0 = none)", "float", 0.0, 0.0, 100.0, 0.1, 3),
        Param("fermi", "Fermi energy (eV, for the work function)", "float", 0.0, -1e4, 1e4, 0.01, 4,
              tooltip="0: not given (the work function is not computed)"),
    ]

    def apply(self, frame, ctx):
        from snow.electronic.volumetric import macroscopic_average
        vol = _volume(frame, self["volume"])
        axis = "abc".index(self["axis"])
        x, avg = vol.planar_average(axis)
        columns = {"planar average": avg}
        if self["window"] > 0:
            columns["macroscopic average"] = macroscopic_average(x, avg, self["window"])
        out = frame.copy()
        out.tables[f"Planar average ({self['axis']})"] = DataTable(f"Planar average along {self['axis']}", x,
                                                                   columns, f"Distance along {self['axis']} (Å)",
                                                                   vol.units or "value")
        top = avg.max()
        plateau = avg[avg >= top - 0.02 * max(np.ptp(avg), 1e-12)]
        out.attributes["Vacuum level (plateau)"] = float(plateau.mean())
        out.attributes["Plateau flatness (std)"] = float(plateau.std())
        if self["fermi"]:
            out.attributes["Work function (eV)"] = float(plateau.mean() - self["fermi"])
            if vol.units != "eV":
                ctx.warn("The work function needs the electrostatic potential in eV (e.g. a LOCPOT)")
        return out

    def script(self):
        return [f"_x, _avg = volume.planar_average({'abc'.index(self['axis'])})"]


@register
class VolumeArithmetic(Modifier):
    label = "Volume arithmetic (density difference)"
    category = "Electronic"
    description = ("New volumetric data from the current one: subtract the grids of one or two other files with "
                   "the same grid (charge density difference ρ(AB) − ρ(A) − ρ(B)), add them, take |ψ|² of an "
                   "orbital, the absolute value, or scale it. The result is added as a new volume.")
    params = [
        Param("volume", "Volume", "volume", ""),
        Param("operation", "Operation", "choice", "subtract files",
              choices=["subtract files", "add files", "square (|ψ|²)", "absolute value", "scale"]),
        Param("file1", "File 1", "file", "", allow_empty=True),
        Param("file2", "File 2 (optional)", "file", "", allow_empty=True),
        Param("factor", "Factor (scale)", "float", 1.0, -1e9, 1e9, 0.1, 5),
        Param("name", "Name of the result", "str", "difference"),
    ]

    def _other(self, path, vol):
        from snow.electronic.volumetric import read_volumetric
        key = ("volfile", path, os.path.getmtime(path))
        if key not in _TRAJ_CACHE:
            _TRAJ_CACHE[key] = read_volumetric(path)
        other = next(iter(_TRAJ_CACHE[key].volumes.values()))
        if other.data.shape != vol.data.shape:
            raise ValueError(f"{os.path.basename(path)}: grid {other.data.shape} differs from {vol.data.shape}")
        return other.data

    def apply(self, frame, ctx):
        vol = _volume(frame, self["volume"])
        op = self["operation"]
        data = vol.data
        if op in ("subtract files", "add files"):
            files = [f for f in (self["file1"], self["file2"]) if f]
            if not files:
                raise ValueError("Choose the file(s) to subtract or add")
            for path in files:
                data = data - self._other(path, vol) if op == "subtract files" else data + self._other(path, vol)
        elif op == "square (|ψ|²)":
            data = np.abs(data) ** 2
        elif op == "absolute value":
            data = np.abs(data)
        else:
            data = data * self["factor"]
        out = frame.copy()
        name = self["name"] or "result"
        out.volumes[name] = vol.copy(data, name)
        out.attributes[f"{name}: min"] = float(data.min())
        out.attributes[f"{name}: max"] = float(data.max())
        out.attributes[f"{name}: integral"] = out.volumes[name].integral()
        return out

    def script(self):
        return ["# volume arithmetic on snow.electronic.volumetric.Volume.data"]


@register
class SphereCharges(Modifier):
    label = "Charge in atomic spheres"
    category = "Electronic"
    description = ("Integral of the volumetric data (e.g. the electron density) inside a sphere around each atom "
                   "(radius in Å, or the covalent radius times a factor): per-atom property 'Sphere integral'. A "
                   "simple, radius dependent alternative to Bader charges.")
    params = [
        Param("volume", "Volume", "volume", ""),
        Param("radius", "Radius (Å, 0 = covalent radius × factor)", "float", 0.0, 0.0, 10.0, 0.05, 3),
        Param("factor", "Covalent radius factor", "float", 1.0, 0.1, 5.0, 0.05, 2),
    ]

    def apply(self, frame, ctx):
        from snow.porous.periodic import COVALENT_RADII
        vol = _volume(frame, self["volume"])
        radii = np.array([self["radius"] or COVALENT_RADII.get(e, 1.5) * self["factor"] for e in frame.elements])
        pts = vol.points()
        values = vol.data.ravel()
        out_vals = np.zeros(frame.n_atoms)
        shifts = [np.zeros(3)]
        if vol.periodic:
            span = vol.span
            shifts = [np.array([i, j, k]) @ span for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
        tree = cKDTree(pts)
        for a, (p, r) in enumerate(zip(frame.positions, radii)):
            total = 0.0
            for s in shifts:
                idx = tree.query_ball_point(p + s, r)
                if idx:
                    total += values[idx].sum()
            out_vals[a] = total * vol.voxel_volume
            if a % 50 == 0:
                ctx.progress(a / max(frame.n_atoms, 1))
        out = frame.copy()
        out.properties["Sphere integral"] = out_vals
        out.attributes["Sum of sphere integrals"] = float(out_vals.sum())
        out.attributes["Total integral"] = vol.integral()
        return out

    def script(self):
        return ["# sphere integrals of a snow.electronic.volumetric.Volume"]


# --------------------------------------------------------------------------------------------
# Machine learning of local environments
# --------------------------------------------------------------------------------------------

@register
class EnvironmentLearning(Modifier):
    label = "Environment learning (ML clustering, outliers)"
    category = "Structure"
    description = ("Unsupervised learning of local atomic environments: every atom gets a rotation-invariant "
                   "fingerprint of its neighbourhood (radial distributions per element and bond angles), the "
                   "fingerprints are standardized, projected on their principal components (PCA) and clustered "
                   "(k-means with automatic number of clusters, or Ward). Properties: 'Environment cluster' (0 = most "
                   "common), 'Outlier score' (distance to the nearest learned environments, ~1 for typical atoms; "
                   "defects stand out) and PC1/PC2. Fit on a reference frame to classify all the frames of a "
                   "trajectory with the same clusters (fractions in the time series).")
    params = [
        Param("cutoff", "Cutoff (Å, 0 = 1.45 × nearest neighbour)", "float", 0.0, 0.0, 20.0, 0.1, 3),
        Param("pbc", "Periodic boundaries", "bool", True),
        Param("clusters", "Clusters (0 = automatic)", "int", 0, 0, 30, 1),
        Param("max_clusters", "Maximum clusters (automatic)", "int", 8, 2, 30, 1),
        Param("method", "Clustering", "choice", "kmeans", choices=["kmeans", "ward"]),
        Param("fit_on", "Fit on", "choice", "this frame", choices=["this frame", "reference frame"]),
        Param("reference", "Reference frame", "int", 0, 0, 10 ** 7, 1),
        Param("threshold", "Outlier threshold (score)", "float", 3.0, 0.5, 100.0, 0.5, 2),
        Param("select_outliers", "Select the outliers", "bool", False),
        Param("color", "Color by", "choice", "cluster", choices=["cluster", "outlier score", "none"]),
    ]
    script_imports = ["from snow.descriptors.environments import fingerprints, EnvironmentModel"]

    def _cutoff(self, frame):
        if self["cutoff"] > 0:
            return self["cutoff"]
        pos = frame.positions
        if len(pos) < 2:
            return 3.0
        d, _ = cKDTree(pos).query(pos, k=2)
        return 1.45 * float(np.median(d[:, 1]))

    def _fp(self, frame, cutoff, species):
        from snow.descriptors.environments import fingerprints
        periodic = self["pbc"] and frame.box is not None and any(frame.pbc)
        x, _ = fingerprints(frame.elements, frame.positions - frame.origin, cutoff, species=species,
                            cell=frame.box if periodic else None, pbc=frame.pbc if periodic else (False,) * 3)
        return x

    def apply(self, frame, ctx):
        from snow.descriptors.environments import EnvironmentModel
        if frame.n_atoms < 3:
            raise ValueError("Too few atoms")
        if self["fit_on"] == "reference frame" and ctx.source is not None:
            key = ("env-model", ctx.source.path, self["reference"], self.state_key())
            if key not in _TRAJ_CACHE:
                ref = ctx.source.get_frame(min(self["reference"], ctx.source.n_frames - 1))
                cutoff = self._cutoff(ref)
                species = sorted(set(ref.elements.tolist()) | set(frame.elements.tolist()))
                model = EnvironmentModel(self["clusters"], self["method"], self["max_clusters"]).fit(
                    self._fp(ref, cutoff, species))
                _TRAJ_CACHE[key] = (model, cutoff, species)
            model, cutoff, species = _TRAJ_CACHE[key]
        else:
            cutoff = self._cutoff(frame)
            species = sorted(set(frame.elements.tolist()))
            ctx.progress(0.2)
            model = EnvironmentModel(self["clusters"], self["method"], self["max_clusters"]).fit(
                self._fp(frame, cutoff, species))
        ctx.progress(0.6)
        labels, score, y = model.predict(self._fp(frame, cutoff, species))
        out = frame.copy()
        out.properties["Environment cluster"] = labels.astype(int)
        out.properties["Outlier score"] = score
        out.properties["PC1"] = y[:, 0]
        if y.shape[1] > 1:
            out.properties["PC2"] = y[:, 1]
        outliers = score > self["threshold"]
        out.attributes["Environment clusters"] = int(model.k)
        out.attributes["Clustering silhouette"] = float(model.silhouette)
        out.attributes["Fingerprint cutoff (Å)"] = float(cutoff)
        out.attributes["Outliers"] = int(outliers.sum())
        for k in range(model.k):
            out.attributes[f"Environment {k} (%)"] = 100.0 * float(np.mean(labels == k))
        if self["select_outliers"]:
            out.properties["Selection"] = outliers.astype(int)
        pc2 = y[:, 1] if y.shape[1] > 1 else np.zeros(len(y))
        cols = {f"cluster {k}": np.where(labels == k, pc2, np.nan) for k in range(model.k)}
        order = np.argsort(y[:, 0])
        out.tables["Environment map (PCA)"] = DataTable(
            "Environment map (PCA)", y[order, 0], {k: v[order] for k, v in cols.items()},
            f"PC1 ({100 * model.explained[0]:.0f} %)",
            f"PC2 ({100 * model.explained[1]:.0f} %)" if len(model.explained) > 1 else "PC2", "scatter")
        out.tables["Environment clusters"] = DataTable(
            "Environment clusters", np.arange(model.k, dtype=float),
            {"atoms": np.bincount(labels, minlength=model.k).astype(float)}, "Cluster", "Atoms", "bar")
        if self["color"] == "cluster":
            from matplotlib import colormaps
            cmap = colormaps["tab10" if model.k <= 10 else "tab20"]
            out.properties["Color"] = np.array([cmap(int(c) % cmap.N)[:3] for c in labels])
        elif self["color"] == "outlier score":
            from matplotlib import colormaps
            cmap = colormaps["inferno"]
            out.properties["Color"] = np.array(cmap(np.clip(score / (2 * self["threshold"]), 0, 1)))[:, :3]
        if outliers.any():
            ctx.warn(f"{int(outliers.sum())} atom(s) with an unusual environment (score > {self['threshold']:g})")
        return out

    def script(self):
        return [f"_x, _ = fingerprints(elements, coords, {self['cutoff'] or 3.5})",
                f"_model = EnvironmentModel({self['clusters']}, {self['method']!r}).fit(_x)",
                "props['Environment cluster'], props['Outlier score'], _ = _model.predict(_x)"]


# --------------------------------------------------------------------------------------------
# Bader charges of a density grid
# --------------------------------------------------------------------------------------------

_VALENCE_CHOICES = ["atomic number (all-electron density)", "valences below", "none (populations only)"]


@register
class BaderCharges(Modifier):
    label = "Bader charges"
    category = "Electronic"
    description = ("Atomic charges from the electron density on the grid: every grid point belongs to the density "
                   "maximum reached by steepest ascent (Bader basins, zero-flux surfaces), every maximum to its "
                   "nearest atom. The bader program (Henkelman group) is used when installed, otherwise a numpy "
                   "on-grid partition. Charge = electrons of the atom − electrons in its basin: the atomic number "
                   "for an all-electron density with the cores (GPAW all-electron, QE pp.x plot_num = 21), the "
                   "pseudopotential valences for a valence density (then partition with the all-electron "
                   "density as reference file). Per-atom properties 'Bader charge', 'Bader population' and "
                   "'Bader volume'.")
    params = [
        Param("volume", "Density", "volume", ""),
        Param("reference", "Reference density for the partition (optional file)", "file", "", allow_empty=True,
              tooltip="e.g. the all-electron density (cores included) while the volume is the valence density; "
                      "same grid"),
        Param("method", "Partition", "choice", "auto", choices=["auto", "bader program", "python"]),
        Param("valence", "Electrons of the atoms", "choice", _VALENCE_CHOICES[0], choices=_VALENCE_CHOICES),
        Param("valences", "Valences (e.g. Fe:8 O:6)", "str", "",
              tooltip="Electrons per element in the density, for 'valences below'"),
        Param("periodic", "Periodic grid", "choice", "auto", choices=["auto", "yes", "no"],
              tooltip="auto: the periodic boundaries of the structure, periodic for a cube without a cell "
                      "(the densities of periodic codes cover the cell; for molecules it does not matter)"),
        Param("vacuum", "Vacuum threshold (e/Å³, 0 = none)", "float", 0.0, 0.0, 1.0, 0.001, 4),
    ]

    def _valence(self, frame):
        from snow.electronic.volumetric import _atomic_numbers
        choice = self["valence"]
        if choice == _VALENCE_CHOICES[0]:
            numbers = {v: k for k, v in _atomic_numbers().items()}
            return np.array([numbers.get(e, 0) for e in frame.elements], float)
        if choice == _VALENCE_CHOICES[2]:
            return np.zeros(frame.n_atoms)
        table = {}
        for part in self["valences"].replace(",", " ").split():
            el, _, value = part.partition(":")
            table[el.strip()] = float(value)
        missing = sorted(set(frame.elements.tolist()) - set(table))
        if missing:
            raise ValueError(f"Give the valence of {', '.join(missing)} (e.g. {missing[0]}:4)")
        return np.array([table[e] for e in frame.elements], float)

    def _periodic(self, frame, vol):
        if self["periodic"] != "auto":
            return (self["periodic"] == "yes",) * 3
        if vol.periodic or frame.box is None:
            return (True, True, True)
        return tuple(bool(p) for p in frame.pbc)

    def apply(self, frame, ctx):
        import tempfile
        from snow.electronic import bader
        from snow.electronic.volumetric import read_volumetric, write_cube
        vol = _volume(frame, self["volume"])
        periodic = self._periodic(frame, vol)
        reference = self["reference"]
        key = ("bader", vol.data.shape, float(vol.data.sum()), np.asarray(frame.positions).tobytes(), reference,
               os.path.getmtime(reference) if reference and os.path.exists(reference) else 0, self["method"],
               periodic, self["vacuum"])
        if key not in _TRAJ_CACHE:
            ctx.progress(0.1)
            use_program = self["method"] == "bader program" or (self["method"] == "auto" and
                                                                bader.find_program("bader"))
            if use_program:
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "density.cube")
                    write_cube(path, vol, frame.elements, frame.positions)
                    ref = None
                    if reference:
                        ref = os.path.join(tmp, "reference.cube")
                        rv = next(iter(read_volumetric(reference).volumes.values()))
                        write_cube(ref, vol.copy(rv.data), frame.elements, frame.positions)
                    r = bader.bader_program(path, ref, workdir=tmp, vacuum=self["vacuum"] or None)
                r["method"] = "bader program"
            else:
                ref = None
                if reference:
                    ref = next(iter(read_volumetric(reference).volumes.values())).data
                r = bader.bader_python(vol.data, vol.origin, vol.steps, frame.positions, periodic, ref,
                                       self["vacuum"])
                r["method"] = "numpy near-grid"
            _TRAJ_CACHE[key] = r
        r = _TRAJ_CACHE[key]
        pops = np.asarray(r["populations"], float)
        valence = self._valence(frame)
        out = frame.copy()
        if self["valence"] != _VALENCE_CHOICES[2]:
            out.properties["Bader charge"] = valence - pops
        out.properties["Bader population"] = pops
        out.properties["Bader volume"] = np.asarray(r["volumes"], float)
        out.attributes["Bader: partition"] = r["method"]
        out.attributes["Bader: electrons in the basins"] = float(pops.sum())
        out.attributes["Bader: electrons in the density"] = vol.integral()
        if r.get("n_maxima") is not None:
            out.attributes["Bader: density maxima"] = int(r["n_maxima"])
        if r.get("non_nuclear"):
            ctx.warn(f"{r['non_nuclear']} density maxima farther than 1.6 Å from any atom (non-nuclear "
                     "attractors), assigned to their nearest atom")
        if r.get("vacuum_charge"):
            out.attributes["Bader: vacuum electrons"] = float(r["vacuum_charge"])
        if self["valence"] != _VALENCE_CHOICES[2]:
            q = valence - pops
            out.attributes["Bader: sum of the charges"] = float(q.sum())
            for el in dict.fromkeys(frame.elements.tolist()):
                out.attributes[f"Bader: mean charge of {el}"] = float(q[frame.elements == el].mean())
            out.tables["Bader charges"] = DataTable("Bader charges", np.arange(frame.n_atoms, dtype=float),
                                                    {"charge": q}, "Atom", "Charge (e)", "bar")
        return out

    def script(self):
        return ["from snow.electronic.bader import bader_python",
                "# _r = bader_python(volume.data, volume.origin, volume.steps, coords, (True, True, True))"]


# Modifiers defined in other modules: imported here so that `import snow.gui.core.modifiers` (batch workers, saved
# pipelines, exported notebooks) registers them all.
import snow.gui.core.structure_map  # noqa: E402,F401
