"""Data model flowing through a GUI analysis pipeline.

A `Frame` holds one atomic configuration plus everything the pipeline computed on it:
per-atom properties, global attributes, data tables (for plotting) and sets of
'phantom' points such as adsorption sites. Modifiers never mutate their input frame:
they call `Frame.copy()` and replace (not modify in place) the arrays they change.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class DataTable:
    """A 1D data series (or several sharing the same x axis), e.g. a PDDF or a SAXS spectrum."""

    title: str
    x: np.ndarray
    columns: dict
    x_label: str = "x"
    y_label: str = "y"
    plot_kind: str = "line"  # 'line', 'bar' or 'scatter'
    x_ticklabels: Optional[list] = None
    log_y: bool = False

    def to_csv(self, path):
        names = [self.x_label] + list(self.columns)
        data = np.column_stack([np.asarray(self.x, dtype=float)]
                               + [np.asarray(c, dtype=float) for c in self.columns.values()])
        header = ",".join(names)
        if self.x_ticklabels is not None:
            with open(path, "w") as f:
                f.write("label," + header + "\n")
                for label, row in zip(self.x_ticklabels, data):
                    f.write(f"{label}," + ",".join(f"{v:.10g}" for v in row) + "\n")
        else:
            np.savetxt(path, data, delimiter=",", header=header, comments="")


@dataclass
class SiteSet:
    """A set of points that are not atoms (e.g. bridge/hollow adsorption sites) with one value each."""

    positions: np.ndarray
    values: np.ndarray
    value_name: str = "value"
    members: Optional[list] = None  # indices of the atoms forming each site


@dataclass
class Mesh:
    """Triangle mesh shown with the atoms (coordination polyhedra, surfaces): faces index `points`; `colors` is one
    RGB (0-1) for the whole mesh or one per face."""

    points: np.ndarray
    faces: np.ndarray
    colors: np.ndarray = None
    opacity: float = 0.5
    edges: bool = True              # draw the edges of the faces
    smooth: bool = False            # smooth shading (point normals), e.g. isosurfaces

    def face_colors(self):
        n = len(self.faces)
        c = np.asarray(self.colors if self.colors is not None else (0.6, 0.7, 0.9), float)
        return np.tile(c, (n, 1)) if c.ndim == 1 else c


@dataclass
class Frame:
    elements: np.ndarray
    positions: np.ndarray
    box: Optional[np.ndarray] = None  # (3,3) cell vectors as rows
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pbc: tuple = (False, False, False)
    properties: dict = field(default_factory=dict)
    attributes: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    sites: dict = field(default_factory=dict)
    color_legend: Optional[dict] = None  # set by the color coding modifier, read by the viewport
    index: int = 0
    meshes: dict = field(default_factory=dict)  # {name: Mesh} drawn with the atoms
    volumes: dict = field(default_factory=dict)  # {name: snow.electronic.volumetric.Volume} (densities, orbitals)

    def __post_init__(self):
        self.elements = np.asarray(self.elements).astype(str)
        self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        if self.box is not None:
            self.box = np.asarray(self.box, dtype=float)

    @property
    def n_atoms(self) -> int:
        return len(self.positions)

    def copy(self) -> "Frame":
        """Shallow copy: containers are new, arrays are shared and must be replaced, not mutated."""
        return Frame(
            elements=self.elements,
            positions=self.positions,
            box=self.box,
            origin=self.origin,
            pbc=self.pbc,
            properties=dict(self.properties),
            attributes=dict(self.attributes),
            tables=dict(self.tables),
            sites=dict(self.sites),
            color_legend=self.color_legend,
            index=self.index,
            meshes=dict(self.meshes),
            volumes=dict(self.volumes),
        )

    def subset(self, mask) -> "Frame":
        """New frame keeping only the atoms where `mask` is True (per-atom properties are sliced)."""
        mask = np.asarray(mask, dtype=bool)
        new = self.copy()
        new.elements = self.elements[mask]
        new.positions = self.positions[mask]
        new.properties = {k: np.asarray(v)[mask] for k, v in self.properties.items()}
        return new

    def species(self) -> list:
        return sorted(set(self.elements.tolist()))

    # --- helpers to pass periodic boxes to snow functions ---------------------------------------

    def is_orthorhombic(self) -> bool:
        return self.box is not None and np.allclose(self.box - np.diag(np.diag(self.box)), 0.0)

    def pbc_input(self, pbc: bool):
        """Coordinates and `box` argument in the form expected by snow's neighbour routines (see `pbc_transform`)."""
        coords, box, _ = self.pbc_transform(pbc)
        return coords, box

    def pbc_transform(self, pbc: bool, margin: float = 25.0):
        """Coordinates, `box` argument and offset (original = coords + offset, modulo the box) for snow routines.

        For orthorhombic cells atoms are wrapped into [0, L) and the box is passed as lengths (fast cKDTree
        path). Directions that are not periodic according to `self.pbc` (e.g. z for a slab) are not wrapped:
        the atoms are shifted and the box is enlarged by a vacuum `margin` on both sides, larger than any
        neighbour cutoff. Triclinic cells are passed as (3,3) cell vectors and treated as fully periodic.
        """
        if not pbc:
            return self.positions, None, np.zeros(3)
        if self.box is None:
            raise ValueError("Periodic boundary conditions requested but the frame has no simulation box.")
        if not self.is_orthorhombic():
            return self.positions - self.origin, self.box, np.asarray(self.origin, float)
        lengths = np.diag(self.box).copy()
        offset = np.asarray(self.origin, dtype=float).copy()
        coords = self.positions - offset
        for d in range(3):
            if self.pbc[d]:
                coords[:, d] = np.mod(coords[:, d], lengths[d])
                coords[coords[:, d] >= lengths[d], d] = 0.0  # guard against rounding to exactly L
            else:
                low = coords[:, d].min()
                coords[:, d] += margin - low
                offset[d] += low - margin
                lengths[d] = np.ptp(coords[:, d]) + 2 * margin
        return coords, lengths, offset

    def property_names(self) -> list:
        return list(self.properties)

    def scalar_property_names(self) -> list:
        """Names of per-atom properties usable for coloring/plotting, vector ones expanded as 'name.i'."""
        names = []
        for k, v in self.properties.items():
            v = np.asarray(v)
            if v.ndim == 1 and v.dtype.kind in "biuf":
                names.append(k)
            elif v.ndim == 2 and v.dtype.kind in "biuf" and k != "Color":
                names += [f"{k}.{i}" for i in range(v.shape[1])]
        return names

    def get_scalar(self, name: str) -> np.ndarray:
        """Per-atom scalar array by name; supports 'Position.X', 'name.i' components, 'Index'."""
        builtin = {"Position.X": 0, "Position.Y": 1, "Position.Z": 2}
        if name in builtin:
            return self.positions[:, builtin[name]]
        if name == "Index":
            return np.arange(self.n_atoms, dtype=float)
        if name in self.properties:
            return np.asarray(self.properties[name], dtype=float)
        base, _, comp = name.rpartition(".")
        if base in self.properties and comp.isdigit():
            return np.asarray(self.properties[base], dtype=float)[:, int(comp)]
        raise KeyError(f"Unknown property '{name}'")

    def scalar_choices(self) -> list:
        return ["Position.X", "Position.Y", "Position.Z", "Index"] + self.scalar_property_names()
