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

import warnings

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6Qlementine import ColorButton, ColorMode

from ..display_settings import DEFAULT_RADIUS, DEFAULT_STYLE, STYLES, load_defaults
from .gui_utils import create_icon_button


class SystemSummaryPanel(QtWidgets.QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(2)

        # Physical Properties
        self.lbl_stats = QtWidgets.QLabel()
        layout.addWidget(self.lbl_stats)

        # Separator
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        layout.addWidget(line)

        # Box Parameters (HTML table)
        self.lbl_box = QtWidgets.QLabel()
        layout.addWidget(self.lbl_box)

    def update_info(self, system):
        """Updates the frame from an AtomicSystem object"""
        if not system:
            self.lbl_stats.setText("No system loaded")
            self.lbl_box.clear()
            return

        charge = system.total_charge
        is_neutral = abs(charge) < 1e-3
        charge_style = (
            "color: #d32f2f; font-weight: bold;"
            if not is_neutral
            else "color: #263238;"
        )

        # --- Stats part (Uses your @property) ---
        stats_html = f"""
        <div style="line-height: 140%;">
            <span style="font-size: 10pt;">
                <b>Total charge:</b> 
                <span style="{charge_style}">{charge:.4f} e</span> 
            </span><br>
            <b>Volume:</b> {system.volume / 1e3:.2f} nm³<br>
            <b>Density:</b> {system.density:.2f} g/cm³<br>
            <span style="color: #607d8b; font-size: 9pt; display: block; margin-top: 5px;">
                &lt;AtomicSystem with {system.num_atoms} atoms, {system.num_bonds} bonds, {system.num_angles} angles&gt;
            </span>
        </div>
        """
        self.lbl_stats.setText(stats_html)

        # ---Box part (Uses system.box) ---
        b = system.box  # [a, b, c, alpha, beta, gamma]
        box_html = f"""
        <b style="color: #455a64; font-size: 9pt;">Box Parameters</b>
        <table width="100%" style="margin-top: 2px; border-collapse: collapse; line-height: 100%;">
            <tr style="color: #90a4ae; font-size: 8pt;">
                <th align="left" style="padding: 0px;">a (Å)</th>
                <th align="left" style="padding: 0px;">b (Å)</th>
                <th align="left" style="padding: 0px;">c (Å)</th>
            </tr>
            <tr style="font-size: 9pt;">
                <td style="padding: 0px 0px 2px 0px;">{b[0]:.2f}</td>
                <td style="padding: 0px 0px 2px 0px;">{b[1]:.2f}</td>
                <td style="padding: 0px 0px 2px 0px;">{b[2]:.2f}</td>
            </tr>
            <tr style="color: #90a4ae; font-size: 8pt;">
                <th align="left" style="padding: 0px;">α (°)</th>
                <th align="left" style="padding: 0px;">β (°)</th>
                <th align="left" style="padding: 0px;">γ (°)</th>
            </tr>
            <tr style="font-size: 9pt;">
                <td style="padding: 0px;">{b[3]:.2f}</td>
                <td style="padding: 0px;">{b[4]:.2f}</td>
                <td style="padding: 0px;">{b[5]:.2f}</td>
            </tr>
        </table>
        """
        self.lbl_box.setText(box_html)


class BaseManagerPanel(QtWidgets.QGroupBox):
    """Parent class that manages the look and structure Scroll + Button"""

    def __init__(self, title, height):
        super().__init__(title)
        self.setFixedHeight(height)

        # Main layout
        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.setContentsMargins(8, 15, 8, 8)

        # White scroll area (the central rectangle)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)

        self.scroll_content = QtWidgets.QWidget()
        self.list_layout = QtWidgets.QVBoxLayout(self.scroll_content)
        self.list_layout.setAlignment(QtCore.Qt.AlignTop)
        self.list_layout.setContentsMargins(5, 5, 5, 5)
        self.list_layout.setSpacing(2)

        self.scroll.setWidget(self.scroll_content)
        self.main_layout.addWidget(self.scroll)

    def add_action_button(self, text):
        """Adds the standard button at the bottom, outside the scroll"""
        btn = QtWidgets.QPushButton(text)
        self.main_layout.addWidget(btn)
        return btn


class FilterPanel(BaseManagerPanel):
    type_changed = QtCore.Signal(dict)

    def __init__(self):
        # We initialize the base with the title and the height
        super().__init__("Types View Manager", 400)

        self.checkboxes = {}
        self.radius_spinboxes = {}
        self.color_buttons = {}
        #: Type to element of the structure shown, for the default radii.
        self._elements: dict[str, str] = {}

        # Spinbox steps and slider moves arrive in bursts. Each one used to
        # refresh the whole 3D view; the timer folds a burst into a single
        # refresh once the user pauses.
        self._emit_timer = QtCore.QTimer(self)
        self._emit_timer.setSingleShot(True)
        self._emit_timer.setInterval(60)
        self._emit_timer.timeout.connect(self._emit_everything)

        # ---STYLE ---
        # One choice of how atoms are drawn rather than a size to tune per
        # type: the radii are van der Waals radii in Å, and the style says
        # what fraction of them to draw and whether to draw bonds.
        style_row = QtWidgets.QWidget()
        style_layout = QtWidgets.QHBoxLayout(style_row)
        style_layout.setContentsMargins(5, 5, 5, 0)
        style_layout.addWidget(QtWidgets.QLabel("Style:"))
        self.style_combo = QtWidgets.QComboBox()
        for key, style in STYLES.items():
            self.style_combo.addItem(style.label, key)
        self.style_combo.setToolTip(
            "Ball and stick: atoms at 0.3 x their van der Waals radius, with bonds\n"
            "Space filling: atoms at their van der Waals radius, no bonds"
        )
        self.style_combo.currentIndexChanged.connect(self._on_style_changed)
        style_layout.addWidget(self.style_combo, stretch=1)
        self.layout().insertWidget(self.layout().count() - 1, style_row)

        # Per-type radii are for the odd case (a larger Ca, a united-atom
        # CH3); hidden by default so the panel stays a list of types.
        self.show_radii = QtWidgets.QCheckBox("Edit radii per type")
        self.show_radii.setToolTip(
            "Van der Waals radius of each type, in Å. By default, that of the\n"
            "element the type's mass identifies."
        )
        self.show_radii.toggled.connect(self._show_radius_boxes)
        self.layout().insertWidget(self.layout().count() - 1, self.show_radii)

        # Action button inherited from BaseManagerPanel
        self.btn_reset_vdw = self.add_action_button("Reset")
        self.btn_reset_vdw.clicked.connect(self.reset_to_config)

    def _on_style_changed(self, index):
        self._emit_everything()

    def set_style(self, key):
        """Show the style `key` without emitting a change."""
        index = self.style_combo.findData(key if key in STYLES else DEFAULT_STYLE)
        with QtCore.QSignalBlocker(self.style_combo):
            self.style_combo.setCurrentIndex(index)

    def style(self):
        return self.style_combo.currentData()

    def _show_radius_boxes(self, visible):
        for sp in self.radius_spinboxes.values():
            sp.setVisible(visible)

    def default_radius(self, atype, defaults):
        """The radius of `atype` in `defaults`: its own, or its element's."""
        if atype in defaults:
            return defaults[atype]
        element = self._elements.get(atype)
        return defaults.get(element, DEFAULT_RADIUS)

    def refresh(self, data, color_map, radius_map):
        """
        Reconstructs the content from the AtomicSystem (data) object.
        Adds atom count by type.
        """
        # Remember which types were hidden so a rebuild (undo, a type/bond
        # edit, ...) does not silently bring every hidden type back.
        previous_visibility = {k: cb.isChecked() for k, cb in self.checkboxes.items()}

        # Clean up the legacy layout
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.checkboxes = {}
        self.radius_spinboxes = {}
        self.color_buttons = {}

        # ---NEW: Calculation of the number of atoms by type ---
        # We count the occurrences in the atoms DataFrame
        counts = data.atoms["type"].value_counts()
        counts.index = counts.index.astype(str)

        # We retrieve the properties of the data object
        types = data.atom_types
        # The element, from the mass, gives a type it has no radius for
        # the element's. A mass that matches nothing is left out, with a
        # warning meant for scripts, not for every redraw.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self._elements = {str(t): e for t, e in data.elements.items()}
            except Exception:  # no masses at all
                self._elements = {}

        # Adding lines for each type
        for i, atype in enumerate(types):
            atype_str = str(atype)

            row_widget = QtWidgets.QWidget()
            row_layout = QtWidgets.QHBoxLayout(row_widget)
            row_layout.setContentsMargins(5, 2, 5, 2)
            row_layout.setSpacing(5)  # Reduced spacing between elements on the left

            # Checkbox (Tight left) ---
            cb = QtWidgets.QCheckBox(atype_str)
            cb.setChecked(previous_visibility.get(atype_str, True))
            cb.stateChanged.connect(self._emit_everything)
            # Prevent the checkbox from taking up the full width
            cb.setSizePolicy(
                QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Preferred
            )
            self.checkboxes[atype_str] = cb

            # The number (Paste right after) ---
            n_atoms = counts.get(atype_str, 0)
            count_label = QtWidgets.QLabel(f"[{n_atoms}]")
            count_label.setSizePolicy(
                QtWidgets.QSizePolicy.Maximum, QtWidgets.QSizePolicy.Preferred
            )

            # Tooltip on both for added comfort
            tip = f"{n_atoms} atoms of type {atype_str}"
            cb.setToolTip(tip)
            count_label.setToolTip(tip)

            # Color (Default Gray [2026-03-08]) ---
            color_btn = ColorButton(row_widget)
            color_btn.setFixedSize(16, 16)
            color_btn.setColorMode(ColorMode.RGB)
            current_color = color_map.get(atype_str, "#808080")
            color_btn.setColor(QtGui.QColor(current_color))
            # The button opens its own color dialog when clicked; connecting
            # a second picker to `clicked` showed the dialog twice.
            color_btn.colorChanged.connect(self._emit_everything)
            self.color_buttons[atype_str] = color_btn

            # Spinbox (VdW Radius) ---
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(0.1, 5.0)
            sp.setSingleStep(0.1)
            sp.setSuffix(" Å")
            sp.setValue(self.default_radius(atype_str, radius_map))
            sp.setFixedWidth(70)
            sp.setVisible(self.show_radii.isChecked())
            sp.valueChanged.connect(self._schedule_emit)
            self.radius_spinboxes[atype_str] = sp

            row_layout.addWidget(cb)
            row_layout.addWidget(count_label)
            row_layout.addStretch()
            row_layout.addWidget(color_btn)
            row_layout.addWidget(sp)

            self.list_layout.addWidget(row_widget)

    def get_settings(self):
        """The radii, visibility and color of each type, and the style."""
        radii = {}
        visibility = {}
        colors_instat = {t: btn.color().name() for t, btn in self.color_buttons.items()}

        # Recover the raw values ​​of the spinboxes
        for atype, sp in self.radius_spinboxes.items():
            radii[atype] = sp.value()

        for atype, cb in self.checkboxes.items():
            visibility[atype] = cb.isChecked()

        return {
            "radii": radii,
            "visibility": visibility,
            "colors": colors_instat,
            "style": self.style(),
        }

    def reset_to_config(self):
        """Put the radii back to the shipped defaults.

        A type gets the radius of its element when the defaults have none
        for the type itself. This used to look for default_config.json in
        ui/, where it is not: every radius was reset to 1.0.
        """
        defaults = load_defaults()
        default_radii = defaults.get("radius_map", {})

        # Block the signals to avoid refreshing the plotter at each iteration
        self.blockSignals(True)

        for atype, sp in self.radius_spinboxes.items():
            with QtCore.QSignalBlocker(sp):
                sp.setValue(self.default_radius(atype, default_radii))

        self.blockSignals(False)
        self._emit_everything()

    def _schedule_emit(self, *args):
        """Refresh the view once the current burst of changes is over."""
        self._emit_timer.start()

    def _emit_everything(self, *args):
        """Sends the complete dictionary to the Plotter"""
        self._emit_timer.stop()
        settings = self.get_settings()
        self.type_changed.emit(settings)


class BondManagerPanel(BaseManagerPanel):
    bond_settings_changed = QtCore.Signal(dict)

    def __init__(self):
        # Base initialization (Title, Height)
        super().__init__("Bonds View Manager", 400)

        self.available_types = []
        self.pair_rules = []

        # ---THICKNESS CONTROL (Slider) ---
        self.scale_container = QtWidgets.QWidget()
        scale_layout = QtWidgets.QHBoxLayout(self.scale_container)
        scale_layout.setContentsMargins(5, 5, 5, 5)

        lbl_title = QtWidgets.QLabel("Bond Radius:")

        self.bond_radius_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.bond_radius_slider.setRange(1, 50)  # From 0.01 to 0.5
        self.bond_radius_slider.setValue(10)  # 0.1 by default
        self.bond_radius_slider.valueChanged.connect(self._on_slider_move)
        # Follow every move, not only a drag release (a click on the
        # groove, the wheel and the arrow keys move it without one), and
        # fold a burst into one rebuild.
        self._emit_timer = QtCore.QTimer(self)
        self._emit_timer.setSingleShot(True)
        self._emit_timer.setInterval(60)
        self._emit_timer.timeout.connect(self.emit_changes)
        self.bond_radius_slider.valueChanged.connect(self._emit_timer.start)

        self.lbl_radius_val = QtWidgets.QLabel("x0.10")
        self.lbl_radius_val.setFixedWidth(40)

        scale_layout.addWidget(lbl_title)
        scale_layout.addWidget(self.bond_radius_slider)
        scale_layout.addWidget(self.lbl_radius_val)

        # Insertion above the “Add Bond” button
        self.main_layout.insertWidget(0, self.scale_container)

        # Action button via BaseManagerPanel
        self.btn_add_pair = self.add_action_button("Add bond")
        self.btn_add_pair.clicked.connect(lambda: self.add_pair_row())

    def _on_slider_move(self, value):
        """Updates the text next to the slider without launching heavy rendering"""
        scale_float = value / 100.0
        self.lbl_radius_val.setText(f"x{scale_float:.2f}")

    def get_bond_radius(self):
        """Returns the real value of the radius (ex: 0.15)"""
        return self.bond_radius_slider.value() / 100.0

    def set_bond_radius(self, value):
        """Show `value` on the slider without asking for a redraw."""
        with QtCore.QSignalBlocker(self.bond_radius_slider):
            self.bond_radius_slider.setValue(int(round(value * 100)))
        self.lbl_radius_val.setText(f"x{value:.2f}")

    def refresh(self, system, bond_map):
        if system is not None and hasattr(system, "atom_types"):
            self.available_types = [str(t) for t in system.atom_types]
        else:
            self.available_types = []

        self._is_refreshing = True
        try:
            self.set_settings(bond_map)
        finally:
            self._is_refreshing = False

    def add_pair_row(self, t1=None, t2=None, dist_val=1.5):
        """Adds a linking rule line"""
        if not self.available_types:
            return

        row_widget = QtWidgets.QWidget()
        row_widget.setFixedHeight(35)
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(5, 2, 5, 2)
        row_layout.setSpacing(6)

        # Combo 1 & 2
        c1 = QtWidgets.QComboBox(row_widget)
        c2 = QtWidgets.QComboBox(row_widget)

        for c in [c1, c2]:
            c.blockSignals(True)
            c.addItems(self.available_types)
            c.blockSignals(False)

        if t1 in self.available_types:
            c1.setCurrentText(t1)
        if t2 in self.available_types:
            c2.setCurrentText(t2)

        # Distance SpinBox
        dist = QtWidgets.QDoubleSpinBox()
        dist.setRange(0.1, 10.0)
        dist.setSingleStep(0.1)
        dist.blockSignals(True)
        dist.setValue(dist_val)
        dist.blockSignals(False)
        dist.setSuffix(" Å")
        dist.setFixedWidth(85)

        # Delete button
        btn_del = create_icon_button("", "trash")
        btn_del.setFixedWidth(30)

        # Layout
        for w in [c1, c2, dist, btn_del]:
            row_layout.addWidget(w)

        self.list_layout.addWidget(row_widget)
        row_widget.show()

        rule = {"c1": c1, "c2": c2, "dist": dist, "widget": row_widget}
        self.pair_rules.append(rule)

        # Connections
        c1.currentIndexChanged.connect(self.emit_changes)
        c2.currentIndexChanged.connect(self.emit_changes)
        dist.valueChanged.connect(self._emit_timer.start)
        btn_del.clicked.connect(lambda: self.remove_pair_row(rule))

    def remove_pair_row(self, rule):
        rule["widget"].deleteLater()
        if rule in self.pair_rules:
            self.pair_rules.remove(rule)
        self.emit_changes()

    def get_settings(self):
        """Reads the UI and returns the current bond_map"""
        settings = {}
        for r in self.pair_rules:
            try:
                t1 = r["c1"].currentText()
                t2 = r["c2"].currentText()
                if t1 and t2:
                    key = "-".join(sorted([t1, t2]))
                    settings[key] = r["dist"].value()
            except RuntimeError:
                continue
        settings["global_bond_radius"] = self.get_bond_radius()
        return settings

    def set_settings(self, bond_map):

        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            widget = item.widget()
            if widget:
                # widget.setParent(None)
                widget.deleteLater()
        self.pair_rules = []

        current_types = set(self.available_types)
        for pair_str, dist_value in bond_map.items():
            elements = pair_str.split("-")
            if len(elements) == 2:
                t1, t2 = elements[0], elements[1]
                if t1 in current_types and t2 in current_types:
                    self.add_pair_row(t1, t2, dist_value)

    def emit_changes(self, *args):
        self._emit_timer.stop()
        # We do not transmit if the panel is emptying (signals blocked)
        if not getattr(self, "_is_refreshing", False):
            self.bond_settings_changed.emit(self.get_settings())
