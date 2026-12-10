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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyvista as pv
from PySide6 import QtCore, QtWidgets

from .plotter_widget import AtomicPlotter
from .ui.atom_table import AtomTable

if TYPE_CHECKING:
    from PySide6.QtGui import QKeyEvent

    from ..core.atomic_system import AtomicSystem
    from .main_window import AtomViewerGUI


class StructureTabWidget(QtWidgets.QWidget):
    def __init__(
        self, system: AtomicSystem, parent_gui: AtomViewerGUI, file_path: str = None
    ) -> None:
        super().__init__()
        self.system = system
        self.file_path = file_path
        self.parent_gui = parent_gui
        self.df_visible = pd.DataFrame()
        self.selected_real_indices = []
        #: What the bonds on screen were drawn from; see `refresh_tab_view`.
        self._bonds_key = None
        #: Positions and type codes of the visible atoms, built at the first
        #: click after `df_visible` changes; see `pick_atom`.
        self._pick_cache = None
        #: Where the left button went down, to tell a click from a drag.
        self._press_position = None
        #: True while the structure has changes that are not saved. The
        #: main window sets it; see `AtomViewerGUI.set_tab_modified`.
        self.modified = False

        self.setup_ui()

    def setup_ui(self) -> None:
        """Initializes the user interface components, splitter, plotter, and atom table."""
        layout = QtWidgets.QVBoxLayout(self)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)

        # move the creation of the plotter and the table here
        self.plotter = AtomicPlotter(self, settings=self.parent_gui.display)
        # A click selects on release, and only if the mouse did not move:
        # a press that starts a rotation used to select the atom under it,
        # or clear the selection. PyVista's point picking is not used: it
        # ran a second search over every atom on each press.
        # PyVista's interactor style captures the release, which then never
        # reaches an observer of the interactor itself (pyvista#4976):
        # `iren.add_observer` puts it on the style instead.
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_left_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_left_release)

        # Add the keyboard listener (for the Del key)
        self.plotter.render_window.GetInteractor().AddObserver(
            "KeyPressEvent", self._handle_plotter_key
        )

        self.table = AtomTable()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)

        self.splitter.addWidget(self.plotter)
        self.splitter.addWidget(self.table)
        self.splitter.setSizes([700, 300])
        layout.addWidget(self.splitter)

    def _handle_plotter_key(self, obj: Any, event: str) -> None:
        """Intercepts keyboard keys coming from the 3D Plotter"""
        key = self.plotter.interactor.GetKeySym()
        if key in ["Delete", "BackSpace"]:
            self.delete_selected()

    #: Mouse travel, in pixels, past which a press and release is a drag.
    CLICK_TOLERANCE = 4

    # `obj` is the interactor or its style, as PyVista registered the
    # observer: the position is read from the interactor in both cases.

    def _event_position(self) -> tuple[int, int]:
        return self.plotter.iren.interactor.GetEventPosition()

    def _on_left_press(self, obj: Any, event: str) -> None:
        self._press_position = self._event_position()

    def _on_left_release(self, obj: Any, event: str) -> None:
        if self._press_position is None:
            return
        x, y = self._event_position()
        x0, y0 = self._press_position
        self._press_position = None
        if abs(x - x0) <= self.CLICK_TOLERANCE and abs(y - y0) <= self.CLICK_TOLERANCE:
            self.click_at(x, y)

    def click_at(self, x: int, y: int) -> None:
        """Select the atom drawn at display position (`x`, `y`).

        A click on nothing clears the selection, unless Ctrl is held.
        """
        row = self.pick_atom(x, y)
        if row is not None:
            self.select_row(row)
            return
        mods = QtWidgets.QApplication.keyboardModifiers()
        if mods != QtCore.Qt.ControlModifier and self.selected_real_indices:
            self.selected_real_indices = []
            self.update_selection_plot()
            self.sync_table_selection()

    def pick_atom(self, x: int, y: int) -> int | None:
        """The row in `df_visible` of the atom drawn at (`x`, `y`), if any.

        The ray from the eye through the pixel is tested against every
        visible atom as the sphere it is drawn as, and the hit nearest to
        the eye wins: the atom in front, not one behind it. This is a few
        numpy operations, ~10 ms for 500 000 atoms. The VTK point picker
        it replaces walked every point of the scene in turn, twice per
        click, and the click then searched all atoms again for the one
        nearest to the point picked.
        """
        if self.df_visible.empty:
            return None
        if self._pick_cache is None or self._pick_cache[0] is not self.df_visible:
            codes, types = pd.factorize(self.df_visible["type"].to_numpy())
            xyz = self.df_visible[["x", "y", "z"]].to_numpy(dtype=float)
            self._pick_cache = (self.df_visible, xyz, codes, [str(t) for t in types])
        _, xyz, codes, types = self._pick_cache

        renderer = self.plotter.renderer
        ends = []
        for depth in (0.0, 1.0):
            renderer.SetDisplayPoint(x, y, depth)
            renderer.DisplayToWorld()
            px, py, pz, w = renderer.GetWorldPoint()
            ends.append(np.array([px, py, pz]) / (w or 1.0))
        origin, direction = ends[0], ends[1] - ends[0]
        direction /= np.linalg.norm(direction)

        settings = self.plotter.settings
        radius = np.array([settings.drawn_radius(t) for t in types])[codes]
        offset = xyz - origin
        along = offset @ direction
        across2 = np.einsum("ij,ij->i", offset, offset) - along**2
        hit = (across2 <= radius**2) & (along > 0)
        if not hit.any():
            return None
        candidates = np.flatnonzero(hit)
        # The front of each sphere hit: the first one the ray enters.
        entry = along[candidates] - np.sqrt(
            radius[candidates] ** 2 - across2[candidates]
        )
        return int(candidates[np.argmin(entry)])

    def on_pick(self, point: np.ndarray | Sequence[float]) -> None:
        """Select the visible atom nearest to `point`."""
        if self.df_visible.empty:
            return
        xyz = self.df_visible[["x", "y", "z"]].to_numpy(dtype=float)
        self.select_row(int(np.argmin(np.linalg.norm(xyz - point, axis=1))))

    def select_row(self, row: int) -> None:
        """Select the atom at `row` of `df_visible`; Ctrl adds or removes it."""
        real_idx = int(self.df_visible.index[row])

        # Selection logic (CTRL or simple selection)
        mods = QtWidgets.QApplication.keyboardModifiers()
        if mods == QtCore.Qt.ControlModifier:
            if real_idx in self.selected_real_indices:
                self.selected_real_indices.remove(real_idx)
            else:
                self.selected_real_indices.append(real_idx)
        else:
            self.selected_real_indices = [real_idx]

        # Update of the TABLE (3D Sense -> Table)
        # block the signals to prevent the table from sending a refresh order to 3D
        self.table.blockSignals(True)
        self.sync_table_selection()
        self.table.blockSignals(False)
        self.table.setFocus()

        # Updated 3D HIGHLIGHT (Variable Direction -> Plotter)
        self.update_selection_plot()

        if hasattr(self.parent_gui, "update_protonate_state"):
            self.parent_gui.update_protonate_state()

        # Display in status bar
        atom = self.system.atoms.loc[real_idx]
        self.parent_gui.statusBar().showMessage(
            f"Atom {real_idx} | Type: {atom['type']} | Pos: ({atom['x']:.2f}, {atom['y']:.2f}, {atom['z']:.2f})",
            3000,
        )

    def on_table_selection_changed(
        self, selected: QtCore.QItemSelection, deselected: QtCore.QItemSelection
    ) -> None:
        """Synchronizes the 3D plotter selection highlight when rows are selected or deselected in the data table."""
        model = self.table.model()
        if model is None:
            return

        rows = self.table.selectionModel().selectedRows()
        # Tab Truth List Update
        self.selected_real_indices = [
            int(model.system_obj.atoms.index[r.row()]) for r in rows
        ]

        # Visual update (the pink halo)
        self.update_selection_plot()

        # ---CRUCIAL CALL (NOW VIA PARENT) ---
        # tell the MainWindow: "Hey, my selection has changed, check if you need to activate the button"
        if hasattr(self.parent_gui, "update_protonate_state"):
            self.parent_gui.update_protonate_state()

        # Visual refresh of the table
        self.table.viewport().update()

    def update_selection_plot(self) -> None:
        """Updates the 3D visualization by adding or removing highlight halos around selected atoms."""
        # retrieve all the actor names present in the renderer
        for actor_name in list(self.plotter.renderer.actors.keys()):
            if actor_name.startswith("sel_") or actor_name == "selection_highlight":
                self.plotter.remove_actor(actor_name, render=False)

        if hasattr(self, "topo_win") and self.topo_win.isVisible():
            self.topo_win.highlight_atoms_in_tables(self.selected_real_indices)

        if not self.selected_real_indices:
            self.plotter.render()
            return

        selected = self.system.atoms.loc[self.selected_real_indices]
        mesh = pv.PolyData(selected[["x", "y", "z"]].to_numpy(dtype=float))

        # One halo per atom, a little larger than the atom it surrounds.
        settings = self.plotter.settings
        radius_of = {t: settings.drawn_radius(t) for t in selected["type"].unique()}
        radii = 1.4 * selected["type"].map(radius_of).to_numpy(dtype=float)

        self.plotter.add_spheres(
            mesh,
            np.maximum(radii, 0.2),
            name="selection_highlight",
            color="pink",
            opacity=0.9,
        )

        self.plotter.render()

    def sync_table_selection(self) -> None:
        """Synchronizes the table's visual selection and scroll position based on the current list of selected atom indices."""
        model = self.table.model()
        sel_model = self.table.selectionModel()
        if model is None or sel_model is None:
            return

        sel_model.blockSignals(True)
        sel_model.clearSelection()

        selected_set = set(self.selected_real_indices)
        if not selected_set:
            sel_model.blockSignals(False)
            return

        rows = np.flatnonzero(model.system_obj.atoms.index.isin(list(selected_set)))

        # One selection range per run of consecutive rows, not one per row:
        # selecting a whole molecule or a half of the system then costs a
        # handful of ranges instead of tens of thousands.
        selection = QtCore.QItemSelection()
        last_col = model.columnCount() - 1
        breaks = np.flatnonzero(np.diff(rows) != 1) + 1
        for run in np.split(rows, breaks):
            if len(run):
                selection.select(
                    model.index(int(run[0]), 0), model.index(int(run[-1]), last_col)
                )
        first_index = model.index(int(rows[0]), 0) if len(rows) else None

        sel_model.select(selection, QtCore.QItemSelectionModel.SelectionFlag.Select)

        # ---THE CRUCIAL ADDITION: Scroll to the atom ---
        if first_index:
            self.table.scrollTo(
                first_index, QtWidgets.QAbstractItemView.PositionAtCenter
            )

        sel_model.blockSignals(False)
        self.table.viewport().update()

    def delete_selected(self) -> None:
        """Removes the currently selected atoms from the atomic system and triggers a global UI synchronization."""
        # Retrieving selected rows
        selection = self.table.selectionModel().selectedRows()
        if not selection:
            return

        # Retrieving real IDs from the DataFrame
        model = self.table.model()
        indices_to_remove = [model.system_obj.atoms.index[s.row()] for s in selection]

        # Delete action in Data object
        self.parent_gui.push_undo()
        self.system.remove_atoms(indices_to_remove)

        # The deleted ids would otherwise linger: Protonate stayed enabled
        # and the next highlight looked up atoms that no longer exist.
        self.selected_real_indices = []
        self.parent_gui.update_protonate_state()

        # put full_rebuild=True because the number of atoms has changed,
        # you must therefore update the FilterPanel counters if necessary.
        self.parent_gui.sync_ui(full_rebuild=True)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Handles keyboard shortcuts, specifically intercepting the Delete and Backspace keys for atom removal."""
        # Security: If are editing a cell, let the table do its work
        if self.table.state() == QtWidgets.QAbstractItemView.EditingState:
            super().keyPressEvent(event)
            return

        # intercept Del (and Backspace for Mac/Laptop keyboards)
        if event.key() in [QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace]:
            if self.selected_real_indices:
                self.delete_selected()
            else:
                self.parent_gui.statusBar().showMessage("No atom selected.", 2000)
        else:
            # Very important for other keys (Escape, etc.) to work
            super().keyPressEvent(event)

    def on_data_changed(self, top_left, bottom_right=None):
        """Processes manual edits in the table cells to update atom coordinates or types within the underlying atomic system."""
        # Basic security
        if getattr(self.parent_gui, "_is_syncing", False) or self.system is None:
            return

        # CASE A: Forced refresh (exit BEFORE reading .row())
        if top_left is None:
            # request global synchronization (which will do the update_info)
            self.parent_gui.sync_ui(full_rebuild=True)
            return

        # CASE B: Modification of a specific cell
        try:
            # Now can read .row() and .column() safely
            row = top_left.row()
            col = top_left.column()
            model = self.table.model()

            # Retrieving the real ID via column 0 (hidden or not)
            # From the index itself, not the ID column: that column displays
            # the id as text, and `.loc["5"]` on the integer index raised a
            # KeyError -- swallowed below, so an edited coordinate or type
            # never reached the 3D view.
            real_idx = model.system_obj.atoms.index[row]

            cols_map = {1: "type", 2: "x", 3: "y", 4: "z", 5: "charge"}
            col_name = cols_map.get(col)
            if not col_name:
                return

            # setData has already written the new value into the system.
            self.parent_gui.set_tab_modified(self, True)

            # ---UPDATE LOGIC ---
            if col_name in ["x", "y", "z"]:
                # `set_atom_position` takes a single atom index and the
                # full (x, y, z) position, not a per-axis keyword -- start
                # from the atom's current position and only change the
                # edited axis.
                new_val = model.data(top_left, QtCore.Qt.ItemDataRole.EditRole)
                position = self.system.atoms.loc[real_idx, ["x", "y", "z"]].to_numpy(
                    dtype=float, copy=True
                )
                position["xyz".index(col_name)] = float(new_val)
                self.system.set_atom_position(real_idx, position)
                # The atom moved: its bonds must be searched again.
                self._bonds_key = None
                QtCore.QTimer.singleShot(
                    10, lambda: self.parent_gui.sync_ui(full_rebuild=False)
                )

            elif col_name == "type":
                new_val = model.data(top_left, QtCore.Qt.ItemDataRole.EditRole)
                new_type = str(new_val)
                self.system.set_type2atoms([real_idx], new_type)
                # Gray by default [2026-03-08]
                if new_type not in self.plotter.color_map:
                    self.plotter.color_map[new_type] = "gray"
                QtCore.QTimer.singleShot(
                    10, lambda: self.parent_gui.sync_ui(full_rebuild=True)
                )

            # NOTE: For 'charge', do nothing!
            # The model (setData) has already written to the DataFrame.

            # ---DELAYED UI SYNC ---
            # call sync_ui which contains the single call to update_info

        except Exception as e:
            print(f"Error while editing the table: {e}")

    def refresh_tab_view(
        self,
        full_rebuild: bool = False,
        reset_camera: bool = False,
        refresh_bonds: bool = True,
    ) -> None:
        """Manages 3D drawing and synchronization between the UI and the Plotter."""
        if self.system is None or self.system.atoms.empty:
            return

        # # ---UI TABLE UPDATE ---
        if full_rebuild:
            self.table.update_data(self.system)
            try:
                self.table.model().dataChanged.disconnect()
            except (RuntimeError, TypeError):  # nothing connected yet
                pass
            self.table.model().dataChanged.connect(self.on_data_changed)
            try:
                self.table.selectionModel().selectionChanged.disconnect()
            except (RuntimeError, TypeError):  # nothing connected yet
                pass
            self.table.selectionModel().selectionChanged.connect(
                self.on_table_selection_changed
            )

        # The plotter reads colors, radii and the style from the shared
        # settings, which the panels have already updated. Only the bond
        # rules are narrowed to this structure's types.
        settings = self.plotter.settings
        bond_settings = settings.bond_rules_for(self.system.atom_types)
        bond_settings["global_bond_radius"] = settings.global_bond_radius

        # Visible atoms filter
        f_panel = self.parent_gui.filter_panel
        sel_types = [str(t) for t, cb in f_panel.checkboxes.items() if cb.isChecked()]
        atoms = self.system.atoms
        # Filtered on the types as stored, not on every type turned into a
        # string (~50 ms for 500 000 atoms, at every refresh): only the few
        # distinct ones are converted to compare with the panel's names.
        stored = atoms["type"].unique()
        if not sel_types:
            sel_types = [str(t) for t in stored]
        wanted = set(sel_types)
        shown = [t for t in stored if str(t) in wanted]
        if len(shown) == len(stored):
            self.df_visible = atoms.copy()
        else:
            self.df_visible = atoms[atoms["type"].isin(shown)].copy()

        # --- 3D RENDERING ---
        if full_rebuild:
            # Draw every type, hidden ones included: an actor that a
            # rebuild never creates cannot be shown again later by simply
            # toggling its checkbox back on.
            self.plotter.clear()
            self._bonds_key = None
            self.plotter.draw_atoms(self.system.atoms)
            self.plotter.draw_box(self.system)
        else:
            self.plotter.update_atom_sizes()
            self.plotter.update_atom_colors()

        self.plotter.update_atom_visibility(set(sel_types))

        # Bonds depend on the style, the visible types, the bond rules (and
        # radius) and the type colors, not on atom radii. Rebuilding them
        # costs a neighbour search, so a light refresh skips it when none
        # of those changed. A full rebuild has
        # just cleared the scene and must always redraw.
        show_bonds = settings.atom_style.show_bonds
        bonds_key = (
            show_bonds,
            frozenset(sel_types),
            tuple(sorted(bond_settings.items())),
            tuple(sorted((t, self.plotter.color_map.get(t)) for t in sel_types)),
        )
        bonds_stale = full_rebuild or bonds_key != self._bonds_key
        if refresh_bonds and bonds_stale and not self.df_visible.empty:
            if show_bonds:
                self.plotter.update_bonds_only(self.df_visible, bond_settings)
            elif "bonds" in self.plotter.renderer.actors:
                # A style without bonds (space filling) skips the neighbour
                # search too, the costliest step on a large system.
                self.plotter.remove_actor("bonds", render=False)
            self._bonds_key = bonds_key

        if reset_camera:
            self.plotter.reset_camera()

        self.plotter.render()
