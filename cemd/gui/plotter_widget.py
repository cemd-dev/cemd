#
# This file is part of the CEMD distribution
# Copyright (c) 2022-2026 Jérôme Claverie.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
#

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyvista as pv
import vtk
from pyvistaqt import QtInteractor
from scipy.spatial import cKDTree
from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLStickMapper

from .display_settings import BG_CYCLE, DisplaySettings

if TYPE_CHECKING:
    from cemd.core.atomic_system import AtomicSystem

    from .main_window import AtomViewerGUI


class AtomicPlotter(QtInteractor):
    #: Atoms drawn while the view is rotated, panned or zoomed. A larger
    #: system is drawn from a subset of its atoms, and without its bonds,
    #: while it moves, and whole again once it stops. The bonds are what
    #: this saves: with the atoms drawn as sphere impostors, 500 000 atoms
    #: alone take ~30 ms a frame on an integrated GPU.
    LOD_ATOM_BUDGET = 100_000

    #: Types with no more atoms than this are drawn whole even while the
    #: view moves, so that ions and other minor species do not blink out.
    LOD_KEEP_TYPES_UP_TO = 1000

    bg_cycle = BG_CYCLE

    def __init__(
        self, parent: AtomViewerGUI = None, settings: DisplaySettings | None = None
    ):
        super().__init__(parent)
        #: Shared with every other tab's plotter, not copied: a change made
        #: through one is seen by all, with nothing to keep in step.
        self.settings = settings if settings is not None else DisplaySettings()

        self.update_background_style()
        # self.render_window.SetMultiSamples(4)
        # self.enable_anti_aliasing('msaa')
        self.enable_lightkit()
        self.enable_eye_dome_lighting()

        self.add_axes()

        #: The actors hidden for the moving view, to show again once it
        #: stops; see `_on_render_start`.
        self._hidden_while_moving: list = []
        self.render_window.AddObserver("StartEvent", self._on_render_start)

    # The drawing code reads these names; they all lead to the shared
    # settings.

    @property
    def color_map(self) -> dict[str, str]:
        return self.settings.color_map

    @property
    def radius_map(self) -> dict[str, float]:
        return self.settings.radius_map

    @property
    def bond_map(self) -> dict[str, float]:
        return self.settings.bond_map

    @property
    def global_bond_radius(self) -> float:
        return self.settings.global_bond_radius

    def hex_to_rgb(self, h: str) -> list[float]:
        """Converts colors from JSON to 3D format [0, 1]"""
        if h == "gray":
            return [0.5, 0.5, 0.5]
        try:
            h = h.lstrip("#")
            return [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        except (ValueError, AttributeError):
            return [0.5, 0.5, 0.5]

    def add_axes(self) -> None:
        """Adds axes with white titles"""

        # Create axes actor
        axes_actor = vtk.vtkAxesActor()

        # Configure axes geometry
        axes_actor.SetTotalLength(3, 3, 3)
        axes_actor.SetShaftTypeToCylinder()
        axes_actor.SetCylinderRadius(0.1)
        axes_actor.SetConeRadius(1)

        # Configure labels
        for axis in [
            axes_actor.GetXAxisCaptionActor2D(),
            axes_actor.GetYAxisCaptionActor2D(),
            axes_actor.GetZAxisCaptionActor2D(),
        ]:
            prop = axis.GetCaptionTextProperty()
            prop.SetColor(1, 1, 1)

        # Create orientation widget
        self.axes_widget = vtk.vtkOrientationMarkerWidget()
        self.axes_widget.SetOrientationMarker(axes_actor)
        self.axes_widget.SetInteractor(self.interactor)
        self.axes_widget.SetViewport(0.0, 0.0, 0.3, 0.3)
        self.axes_widget.SetEnabled(1)
        self.axes_widget.InteractiveOff()

    def draw_atoms(self, df: pd.DataFrame) -> None:
        """Group atoms by type and draw each type as one actor of spheres."""
        for actor in list(self.renderer.actors.keys()):
            if actor.startswith(("atoms_", "atom_single_", "lod_atoms_")):
                self.remove_actor(actor, render=False)

        if df is None or df.empty:
            return

        # Every stride-th atom of each type makes the moving view.
        stride = -(-len(df) // self.LOD_ATOM_BUDGET)

        for atype, group_df in df.groupby("type"):
            xyz = group_df[["x", "y", "z"]].values
            mesh = pv.PolyData(xyz)
            self._add_atom_mesh(mesh, atype, name=f"atoms_{atype}")

            if stride > 1 and len(xyz) > self.LOD_KEEP_TYPES_UP_TO:
                lod_actor = self._add_atom_mesh(
                    pv.PolyData(xyz[::stride]),
                    atype,
                    name=f"lod_atoms_{atype}",
                    pickable=False,
                )
                lod_actor.visibility = False

    def _on_render_start(self, render_window: Any, event: str) -> None:
        """Swap in the light scene while the view moves, the full one after.

        VTK's interactor styles raise the render window's desired update
        rate for the length of a rotation, pan or zoom, and set it back to
        the still rate for the frame drawn when it ends. Read at the start
        of each render, that rate says which scene the frame needs, whatever
        the interactor style.
        """
        interactor = render_window.GetInteractor()
        if interactor is None:
            return
        moving = render_window.GetDesiredUpdateRate() > interactor.GetStillUpdateRate()

        if not moving:
            # An actor removed since (a redraw) is gone from the scene, and
            # showing it again does nothing.
            for actor in self._hidden_while_moving:
                actor.visibility = True
            self._hidden_while_moving = []
            for name, actor in self.renderer.actors.items():
                if name.startswith("lod_atoms_"):
                    actor.visibility = False
            return

        if self._hidden_while_moving:
            return
        actors = self.renderer.actors
        for name, actor in actors.items():
            if not name.startswith("lod_atoms_"):
                continue
            full = actors.get(name[len("lod_") :])
            if full is not None and full.visibility:
                full.visibility = False
                actor.visibility = True
                self._hidden_while_moving.append(full)
        bonds = actors.get("bonds")
        if self._hidden_while_moving and bonds is not None and bonds.visibility:
            bonds.visibility = False
            self._hidden_while_moving.append(bonds)

    def add_spheres(
        self,
        mesh: pv.PolyData,
        radius: float | np.ndarray,
        name: str,
        pickable: bool = False,
        **kwargs: Any,
    ) -> pv.Actor:
        """Draw a sphere of `radius` Å at each point of `mesh`.

        The spheres are impostors: one screen-facing square per point,
        shaded as a sphere by the GPU, at the cost of a point sprite. They
        used to be point sprites sized in pixels, which kept their size on
        screen while the zoom changed the distances between them: atoms
        shrank to dots up close and overlapped from afar, and the atom
        scale had to be retuned at each zoom. Sized in Å, they keep their
        proportions. `radius` is one value for every sphere, or one per
        point.
        """
        if name in self.renderer.actors:
            self.remove_actor(name, render=False)
        per_point = np.ndim(radius) > 0
        if per_point:
            mesh = mesh.copy()
            mesh.point_data["radius"] = np.asarray(radius, dtype=float)
        actor = self.add_mesh(
            mesh,
            style="points_gaussian",
            render_points_as_spheres=True,
            emissive=False,
            scalars=None,
            name=name,
            pickable=pickable,
            reset_camera=False,
            render=False,
            lighting=True,
            **kwargs,
        )
        mapper = actor.GetMapper()
        mapper.SetScalarVisibility(False)
        if per_point:
            mapper.SetScaleArray("radius")
            mapper.SetScaleFactor(1.0)
        else:
            mapper.SetScaleFactor(float(radius))
        return actor

    def add_sticks(
        self,
        start: np.ndarray,
        end: np.ndarray,
        radius: float,
        name: str,
        colors: np.ndarray | None = None,
        color: str = "red",
    ) -> pv.Actor | None:
        """Draw a cylinder of `radius` Å from each `start` to its `end`.

        Impostors, like the atoms: one primitive per cylinder, shaded by
        the GPU, sized in Å. Bonds used to be tubes (8 sides of real
        geometry each: a second a frame for 750 000 bonds) and, past 8000
        bonds, lines sized in pixels, which grew or thinned against the
        atoms with the zoom. These draw 750 000 bonds in ~36 ms.
        `colors` gives each cylinder its RGB color (0-255), else `color`
        colors them all.
        """
        if name in self.renderer.actors:
            self.remove_actor(name, render=False)
        start = np.asarray(start, dtype=float)
        vector = np.asarray(end, dtype=float) - start
        length = np.linalg.norm(vector, axis=1)
        keep = length > 0
        start, vector, length = start[keep], vector[keep], length[keep]
        if not len(length):
            return None

        sticks = pv.PolyData(start + vector / 2)
        # The mapper's conventions: a unit direction, and a scale of
        # (length, radius, radius).
        sticks.point_data["orient"] = (vector / length[:, None]).astype(np.float32)
        sticks.point_data["scale"] = np.column_stack(
            [length, np.full(len(length), radius), np.full(len(length), radius)]
        ).astype(np.float32)

        # Always a color array: the mapper reads one even with scalar
        # coloring off, and crashed on a single color without it.
        if colors is None:
            rgb = np.array(pv.Color(color).int_rgb, dtype=np.uint8)
            colors = np.tile(rgb, (len(length), 1))
        else:
            colors = np.asarray(colors)[keep]
        sticks.point_data["colors"] = colors.astype(np.uint8)

        mapper = vtkOpenGLStickMapper()
        mapper.SetOrientationArray("orient")
        mapper.SetScaleArray("scale")
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray("colors")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = pv.Actor()
        mapper.SetInputData(sticks)
        actor.SetMapper(mapper)
        self.add_actor(
            actor, name=name, reset_camera=False, pickable=False, render=False
        )
        return actor

    def _add_atom_mesh(
        self,
        mesh: pv.PolyData,
        atype: str | int,
        name: str,
        pickable: bool = True,
    ) -> pv.Actor:
        """Draw the atoms of one type in its color and radius."""
        atype_str = str(atype).strip()
        return self.add_spheres(
            mesh,
            self.settings.drawn_radius(atype_str),
            name=name,
            pickable=pickable,
            color=self.color_map.get(atype_str, "gray"),
            ambient=0.5,
        )

    def add_bonds_smart(
        self,
        xyz: np.ndarray,
        types: np.ndarray | list,
        exceptions: dict[str, Any] | None = None,
    ) -> None:
        """Find the bonds the distance rules give, and draw them.

        `exceptions` maps "A-B" (the two types sorted) to a cutoff in Å;
        a pair of atoms is bonded when it is no farther apart. A zero
        cutoff means the two types are never bonded.
        """
        if not exceptions or len(xyz) < 2:
            return

        if "bonds" in self.renderer.actors:
            self.remove_actor("bonds", render=False)

        bond_thickness = exceptions.get("global_bond_radius", 0.1)
        xyz = np.asarray(xyz, dtype=float)
        codes, names = _type_codes(types)
        first, second = _find_bonds(xyz, codes, names, exceptions)
        if len(first) == 0:
            return

        # Two half-bonds per pair, so each half can carry its own atom's
        # color: atom 1 -> midpoint, midpoint -> atom 2.
        start, end = xyz[first], xyz[second]
        middle = (start + end) / 2.0
        rgb_table = np.array(
            [self.hex_to_rgb(self.color_map.get(t, "gray")) for t in names]
        )
        colors = np.concatenate([rgb_table[codes[first]], rgb_table[codes[second]]])

        self.add_sticks(
            np.concatenate([start, middle]),
            np.concatenate([middle, end]),
            bond_thickness,
            name="bonds",
            colors=colors * 255,
        )

    @staticmethod
    def find_bonds(
        xyz: np.ndarray, types: np.ndarray | list, rules: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of atoms (indices into `xyz`) the distance rules bond.

        `rules` maps "A-B" (the two type names sorted) to a cutoff in Å; a
        pair no farther apart is bonded, a zero cutoff bonds nothing.
        """
        codes, names = _type_codes(types)
        return _find_bonds(np.asarray(xyz, dtype=float), codes, names, rules)

    @staticmethod
    def _box_corners(system: AtomicSystem) -> np.ndarray:
        """The eight corners of the cell, in VTK hexahedron order."""
        v = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ]
        )
        return (v @ np.array(system._box_vectors)) + np.array(
            [system._box_lmp[0][0], system._box_lmp[1][0], system._box_lmp[2][0]]
        )

    def draw_box(self, system: AtomicSystem) -> None:
        """Draws the simulation box with thickness and adaptive color"""
        if system is None or not hasattr(system, "_box_vectors"):
            return
        try:
            pts = self._box_corners(system)

            faces = np.hstack(
                [
                    [4, 0, 1, 2, 3],
                    [4, 4, 5, 6, 7],
                    [4, 0, 1, 5, 4],
                    [4, 1, 2, 6, 5],
                    [4, 2, 3, 7, 6],
                    [4, 3, 0, 4, 7],
                ]
            )

            # Dark edges on a light background, light ones on a dark one.
            box_color = "black" if self.settings.is_light_background else "white"

            mesh = pv.PolyData(pts, faces)
            # box_tubes = mesh.extract_all_edges().tube(radius=0.03)

            self.add_mesh(
                mesh,
                color=box_color,
                style="wireframe",
                line_width=2,  # Thicker for visibility
                opacity=0.5,  # A little more opaque to clearly see the edges
                pickable=False,
                name="box",  # CRUCIAL NAME for update
                reset_camera=False,
                render=False,
            )
        except Exception as e:
            print(f"Could not draw the box: {e}")

    def draw_cut_preview(
        self,
        system: AtomicSystem,
        normal: np.ndarray,
        coordinate: float,
        broken: np.ndarray | None = None,
        shifted: np.ndarray | None = None,
    ) -> None:
        """Show a split plane and the bonds it would sever.

        The plane is the set of points whose projection on the unit vector
        `normal` equals `coordinate` (the convention of `Splitter`),
        clipped to the cell. `broken` holds one (start, end) segment per
        severed bond, shape (n, 2, 3). `shifted` holds the positions of
        the atoms a cut that follows the molecules puts on the other side
        of the plane, haloed in orange.
        """
        self.clear_cut_preview()

        corners = self._box_corners(system)
        cell = pv.UnstructuredGrid(
            {pv.CellType.HEXAHEDRON: np.arange(8)[None]}, corners
        )
        normal = np.asarray(normal, dtype=float)
        # A plane lying on a face of the cell slices nothing: the best cut
        # often sits right on the periodic boundary, so nudge it inside.
        projections = corners @ normal
        low, high = projections.min(), projections.max()
        tolerance = 1e-6 * (high - low)
        plane = None
        if low - tolerance <= coordinate <= high + tolerance:
            coordinate = np.clip(coordinate, low + tolerance, high - tolerance)
            plane = cell.slice(normal=normal, origin=coordinate * normal)
        if plane is not None and plane.n_points:
            self.add_mesh(
                plane,
                color="#3b82f6",
                opacity=0.35,
                show_edges=True,
                edge_color="#3b82f6",
                name="cut_plane",
                pickable=False,
                reset_camera=False,
                render=False,
            )

        # Halos a little larger than the largest atom drawn.
        halo = 1.4 * max(
            (self.settings.drawn_radius(t) for t in self.radius_map),
            default=0.5,
        )
        if shifted is not None and len(shifted):
            self.add_spheres(
                pv.PolyData(np.asarray(shifted, dtype=float)),
                halo,
                name="cut_shifted",
                color="orange",
                opacity=0.6,
            )

        if broken is not None and len(broken):
            segments = np.asarray(broken, dtype=float)
            # Well thicker than the regular bonds, and the atoms at both
            # ends haloed like a selection: the atom spheres hide a stick
            # of bond thickness.
            radius = max(0.25, 2.5 * self.settings.global_bond_radius)
            self.add_spheres(
                pv.PolyData(segments.reshape(-1, 3)),
                halo,
                name="cut_atoms",
                color="red",
                opacity=0.6,
            )
            self.add_sticks(
                segments[:, 0], segments[:, 1], radius, name="cut_bonds", color="red"
            )

        self.render()

    def clear_cut_preview(self) -> None:
        """Remove what `draw_cut_preview` drew."""
        for name in ("cut_plane", "cut_bonds", "cut_atoms", "cut_shifted"):
            if name in self.renderer.actors:
                self.remove_actor(name, render=False)

    def update_bonds_only(
        self, df: pd.DataFrame, bond_settings: dict[str, Any]
    ) -> None:
        """Updates bindings only"""
        if df is None or df.empty:
            return

        xyz = df[["x", "y", "z"]].values
        atom_types = df["type"].values

        self.add_bonds_smart(xyz, atom_types, bond_settings)

    def update_background_style(self, render: bool = True) -> None:
        """Changes the background and forces the box to change color"""
        self.set_background(self.settings.bg_color)

        # The same rule as the box in `draw_box`. This one used to check
        # for "white" alone, so on the light blue background the axis
        # labels turned white while the box was drawn black.
        contrast_color = (0, 0, 0) if self.settings.is_light_background else (1, 1, 1)

        # Axes Update
        if hasattr(self, "axes_widget"):
            axes_actor = self.axes_widget.GetOrientationMarker()
            for ax in [
                axes_actor.GetXAxisCaptionActor2D(),
                axes_actor.GetYAxisCaptionActor2D(),
                axes_actor.GetZAxisCaptionActor2D(),
            ]:
                ax.GetCaptionTextProperty().SetColor(contrast_color)

        # REAL box color update
        if "box" in self.renderer.actors:
            box_actor = self.renderer.actors["box"]

            # force the color via the mapper object (deeper in VTK)
            box_actor.prop.SetColor(contrast_color)

            # deactivate the scalar mode which could block the fixed color
            box_actor.mapper.scalar_visibility = False

            # reset the thickness just in case
            box_actor.prop.line_width = 2

        if render:
            self.render()

    def update_atom_sizes(self) -> None:
        """Give the atom actors the radius the settings now set."""
        for name, actor in self.renderer.actors.items():
            for prefix in ("atoms_", "lod_atoms_"):
                if name.startswith(prefix):
                    radius = self.settings.drawn_radius(name[len(prefix) :])
                    actor.GetMapper().SetScaleFactor(radius)

    def update_atom_visibility(self, visible_types: set[str]) -> None:
        """Show/hide whole per-type atom actors without rebuilding geometry."""
        for actor_name, actor in self.renderer.actors.items():
            if actor_name.startswith("atoms_"):
                atype = actor_name[len("atoms_") :]
                actor.visibility = atype in visible_types

    def update_atom_colors(self) -> None:
        """Give the atom actors the color the settings now set."""
        # One pass over the actors: `renderer.actors` rebuilds its mapping
        # at each access, and asking it once per known color cost 0.1 s.
        for name, actor in self.renderer.actors.items():
            for prefix in ("atoms_", "lod_atoms_"):
                if name.startswith(prefix):
                    actor.prop.color = self.color_map.get(name[len(prefix) :], "gray")


def _type_codes(types: np.ndarray | list) -> tuple[np.ndarray, list[str]]:
    """Each atom's type as a code, and the type name of each code.

    Grouped on the values as stored: turning 500 000 types into strings
    first cost more than the grouping itself.
    """
    codes, uniques = pd.factorize(np.asarray(types, dtype=object))
    return codes, [str(t).strip() for t in uniques]


def _neighbours(
    tree: cKDTree, points: np.ndarray, cutoff: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (point index, tree index) no farther apart than `cutoff`.

    A k-nearest query on every core, where the ball and pair searches of
    SciPy run on one. It is exact: k doubles until no point has all its k
    neighbours within the cutoff, i.e. until none can have more.
    """
    # Slightly past the cutoff, then filtered on it: the bound itself is
    # exclusive, and a pair exactly at the cutoff is bonded.
    bound = cutoff * (1 + 1e-9) + 1e-12
    k = 8
    while True:
        k = min(k, tree.n)
        dist, index = tree.query(points, k=k, distance_upper_bound=bound, workers=-1)
        dist, index = dist.reshape(len(points), k), index.reshape(len(points), k)
        if k == tree.n or not np.isfinite(dist[:, -1]).any():
            break
        k *= 2
    rows, cols = np.nonzero(dist <= cutoff)
    return rows, index[rows, cols]


def _find_bonds(
    xyz: np.ndarray, codes: np.ndarray, names: list[str], rules: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """The bonded pairs: one neighbour search per rule.

    Among the atoms of its two types only, and with its own cutoff.
    Searching every atom with the longest cutoff, then sorting out the
    pairs, put most of the work into pairs no rule wanted: Ca-O at 2.6 Å
    made every O-O, Si-Si, ... pair within 2.6 Å a candidate.
    """
    members = [np.flatnonzero(codes == c) for c in range(len(names))]
    trees: dict[int, cKDTree] = {}

    def tree(c: int) -> cKDTree:
        if c not in trees:
            trees[c] = cKDTree(xyz[members[c]])
        return trees[c]

    firsts, seconds = [], []
    for a in range(len(names)):
        for b in range(a, len(names)):
            # Keys are "-".join(sorted([a, b])), which keeps a type name
            # holding a dash unambiguous.
            cutoff = rules.get("-".join(sorted([names[a], names[b]])), 0)
            if not isinstance(cutoff, (int, float)) or cutoff <= 0:
                continue
            if len(members[a]) == 0 or len(members[b]) == 0:
                continue
            # The tree on the smaller set (built on one core), the query
            # from the larger one (on all of them).
            small, large = sorted((a, b), key=lambda c: len(members[c]))
            rows, cols = _neighbours(tree(small), xyz[members[large]], cutoff)
            i, j = members[large][rows], members[small][cols]
            if a == b:
                keep = i < j  # each pair once, and no atom with itself
                i, j = i[keep], j[keep]
            firsts.append(i)
            seconds.append(j)
    if not firsts:
        empty = np.empty(0, dtype=int)
        return empty, empty
    return np.concatenate(firsts), np.concatenate(seconds)
