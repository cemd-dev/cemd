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

import warnings
from collections.abc import Sequence
from itertools import combinations, combinations_with_replacement
from typing import Any

import numpy as np

from .._constants import MASSES_DICT
from ..forcefield.forcefield_database import ForceFieldDatabase
from ..forcefield.models import LJParams
from ._format import canonical_ff_type

# Below this absolute total charge, a system is considered charge-neutral;
# above it, set_charges/set_ff_from_database warn about the residual charge.
_CHARGE_NEUTRALITY_TOL = 1e-6



def _mixed_14(p1: LJParams, p2: LJParams, rule: str) -> tuple[float | None, float | None]:
    """Mixed CHARMM 1-4 LJ of two types, or (None, None) when neither has one.

    A type without special 1-4 values uses its normal ones (CHARMM rule).
    """
    if p1.epsilon14 is None and p2.epsilon14 is None:
        return None, None
    e1 = p1.epsilon if p1.epsilon14 is None else p1.epsilon14
    e2 = p2.epsilon if p2.epsilon14 is None else p2.epsilon14
    s1 = p1.sigma if p1.sigma14 is None else p1.sigma14
    s2 = p2.sigma if p2.sigma14 is None else p2.sigma14
    sig = (s1 * s2) ** 0.5 if rule == "geometric" else (s1 + s2) / 2.0
    return (e1 * e2) ** 0.5, sig

class ForceFieldMixin:
    """Mixin for force field operations on AtomicSystem."""

    def set_ff_keys(
        self,
        atom: dict[str, str] | None = None,
        bond: dict[str, str] | None = None,
        angle: dict[str, str] | None = None,
        dihedral: dict[str, str] | None = None,
        improper: dict[str, str] | None = None,
        overwrite: bool = True,
    ) -> None:
        """Set or update force-field keys for atom and connectivity types.

        Parameters
        ----------
        atom, bond, angle, dihedral, improper
            Mapping between system types and force-field keys.
        overwrite
            If True, existing assignments are replaced.
        """

        mappings = {
            "atom": atom,
            "bond": bond,
            "angle": angle,
            "dihedral": dihedral,
            "improper": improper,
        }

        for kind, values in mappings.items():
            if not values:
                continue

            target = getattr(self._ff_keys, kind)

            if overwrite:
                target.update(values)
            else:
                for system_type, ff_key in values.items():
                    if system_type not in target:
                        target[system_type] = ff_key

    def set_ff_from_database(
        self,
        atom_assignments: dict[str, str] = None,
        bond_assignments: dict[str, str] = None,
        angle_assignments: dict[str, str] = None,
        dihedral_assignments: dict[str, str] = None,
        improper_assignments: dict[str, str] = None,
        overwrite: bool = True,
    ) -> None:
        """Assign masses, charges and force-field terms from the database.

        Parameters
        ----------
        atom_assignments : dict, optional
            System atom type -> database type, preferably ``"model.type"``
            (``{"Ow": "spc.ospc"}``). Without it, the types recorded by a
            previous assignment or by the topology rules are used.
        bond_assignments, angle_assignments, dihedral_assignments, improper_assignments : dict, optional
            Explicit database keys for bonded types; by default they are
            found from the atom assignments.
        overwrite : bool, optional
            Replace parameters already set. Default True.

        Notes
        -----
        Pair terms listed by the model of both types are taken as is. A
        missing cross pair is mixed from the two LJ self terms with the
        rule the model declares (``mixing`` in its TOML file): arithmetic
        (Lorentz-Berthelot) or geometric; a pair-specific model
        (``mixing = "none"``) leaves its unlisted pairs to Coulomb. Two
        types from models with different rules are mixed arithmetically,
        with a warning.
        """

        db = ForceFieldDatabase()

        atom_assignments = atom_assignments or {}
        bond_assignments = bond_assignments or {}
        angle_assignments = angle_assignments or {}
        dihedral_assignments = dihedral_assignments or {}
        improper_assignments = improper_assignments or {}

        resolved_atom_assignments = self._resolve_atom_assignments(
            atom_assignments,
            db,
        )

        # A connectivity key set earlier (e.g. the GROMOS water packed by
        # `SolutionBuilder`) would otherwise outlive the re-typing of its
        # atoms and keep supplying the old model's parameters: drop it, so
        # that it is derived again from the new atom keys.
        if overwrite and resolved_atom_assignments:
            explicit = {
                "bond": bond_assignments,
                "angle": angle_assignments,
                "dihedral": dihedral_assignments,
                "improper": improper_assignments,
            }
            for kind, assigned in explicit.items():
                keys = getattr(self._ff_keys, kind)
                for topo_str in list(keys):
                    members = [t.strip() for t in topo_str.split("-")]
                    if topo_str not in assigned and any(
                        m in resolved_atom_assignments for m in members
                    ):
                        del keys[topo_str]

        self.set_ff_keys(
            atom=resolved_atom_assignments,
            bond=bond_assignments,
            angle=angle_assignments,
            dihedral=dihedral_assignments,
            improper=improper_assignments,
            overwrite=overwrite,
        )

        self._update_masses_and_charges(db)
        self._set_pair_params_from_db(resolved_atom_assignments, db, overwrite)
        self._set_topology_params_from_db("bond", bond_assignments, db, overwrite)
        self._set_topology_params_from_db("angle", angle_assignments, db, overwrite)
        self._set_topology_params_from_db(
            "dihedral", dihedral_assignments, db, overwrite
        )
        self._set_topology_params_from_db(
            "improper", improper_assignments, db, overwrite
        )

        # Class2 cross terms: they apply to an existing angle/dihedral/
        # improper, so they piggyback on that category's ff-key assignments
        # rather than taking their own.
        self._set_topology_params_from_db(
            "bondbond",
            {},
            db,
            overwrite,
            types_attr="angle_types",
            ff_keys_attr="angle",
            optional=True,
        )
        self._set_topology_params_from_db(
            "bondangle",
            {},
            db,
            overwrite,
            types_attr="angle_types",
            ff_keys_attr="angle",
            optional=True,
        )
        self._set_topology_params_from_db(
            "angleangletorsion",
            {},
            db,
            overwrite,
            types_attr="dihedral_types",
            ff_keys_attr="dihedral",
            optional=True,
        )
        self._set_topology_params_from_db(
            "angleangle",
            {},
            db,
            overwrite,
            types_attr="improper_types",
            ff_keys_attr="improper",
            optional=True,
        )

    def set_atom_ff_keys(self, value: Sequence[str] | dict[str | int, str]) -> None:
        self._apply_topology_ff_keys("atom", value)

    def set_bond_ff_keys(self, value: Sequence[str] | dict[str, str]) -> None:
        self._apply_topology_ff_keys("bond", value)

    def set_angle_ff_keys(self, value: Sequence[str] | dict[str, str]) -> None:
        self._apply_topology_ff_keys("angle", value)

    def set_dihedral_ff_keys(self, value: Sequence[str] | dict[str, str]) -> None:
        self._apply_topology_ff_keys("dihedral", value)

    def set_improper_ff_keys(self, value: Sequence[str] | dict[str, str]) -> None:
        self._apply_topology_ff_keys("improper", value)

    def explore_ff_database(self, visible_rows: int = 20) -> None:
        """
        Interactive Forcefield Explorer using the prompt_toolkit UI pattern.

        Launches an interactive terminal user interface (TUI) that allows the user
        to browse and select force field parameters for each element and atom type
        present in the system. The explorer reads a force field database from an
        TOML files and presents matching parameter sets for user selection via
        keyboard navigation.

        Parameters
        ----------
        ff_database_dir : str, optional
            Path to the directory containing the force field database.
            The file must contain a sheet named 'list' with force field parameters.
            Defaults to get_ff_db_path() (global constant).

        visible_rows : int, optional
            Number of rows visible in the interactive table. Default is 20.

        Returns
        -------
        None
            The method updates the system's force field parameters in-place via
            successive calls to `set_ff_from_database()` as each selection is made.

        Raises
        ------
        FileNotFoundError
            If the database file does not exist.
        ValueError
            If required sheets are missing from the database.

        Notes
        -----
        The interactive UI provides:
            -Up/Down arrows: Navigate through parameter options
            -Enter/Space: Select the highlighted parameter
            -Ctrl+C/Escape/q: Cancel selection and skip element
            -p: Open the reference DOI in a web browser

        The function filters the database for parameters matching each element
        present in the system (self.elements). For each unique element, the user is
        presented with a list of available parameter sets to choose from.

        Examples
        --------
        >>> system = AtomicSystem(...)
        >>> system.explore_ff_database()
        Assigned: H -> clayff.h*
        Assigned: O -> clayff.o_star

        >>> # Using custom database
        >>> system.explore_ff_database('/path/to/database')
        """

        import webbrowser

        from prompt_toolkit import Application
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import HSplit, Layout, ScrollOffsets, Window
        from prompt_toolkit.layout.controls import FormattedTextControl

        db = ForceFieldDatabase()
        dfs = db.to_dataframes()

        if "atoms" not in dfs or dfs["atoms"].empty:
            print("No atom types found in database.")
            return

        df_list = dfs["atoms"]

        assignments = {}

        # `.items()`, not `zip(dict, list)`: iterating the mapping yields its
        # keys, which are the atom *types*, so the lookup below searched the
        # database for element "Ow" or "Hw" and matched nothing. The explorer
        # only ever worked on a structure whose type names happened to be
        # element symbols. Types with no identifiable element are skipped
        # rather than silently misaligned.
        for t, el in self.elements.items():
            subset = df_list[df_list["element"] == el]
            if subset.empty:
                print(f"No parameters for element {el}. Skipping.")
                continue

            types = []
            for _, row in subset.iterrows():
                types.append(
                    {
                        "type": row["type"],
                        "full_type": row["full_type"],
                        "model": row["model"],
                        "environment": row["environment"],
                        "ref": row["ref"],
                    }
                )

            index = 0
            selected = None
            scroll_top = 0
            kb = KeyBindings()

            row_format = "{cursor} {type:<20} {model:<15} | {env:<45.45}"

            def render():
                header = row_format.format(
                    cursor=" ", type="TYPE", model="MODEL", env="ENVIRONMENT"
                )
                separator = "-" * len(header)

                lines = [
                    f"--- Select Forcefield Parameters for type {t} [{index + 1}/{len(types)}] ---",
                    f"Found {len(types)} options  [{index + 1}/{len(types)}]",
                    "↑↓ Move   [Enter] Assign   [p] Open DOI   [q] Quit",
                    "",
                    header,
                    separator,
                ]

                # Show only the visible window
                visible = types[scroll_top : scroll_top + visible_rows]

                for i, r in enumerate(visible):
                    real_index = scroll_top + i
                    cursor = "➜" if real_index == index else " "
                    lines.append(
                        row_format.format(
                            cursor=cursor,
                            type=r["type"],
                            model=r["model"],
                            env=r["environment"][:45] if r["environment"] else "",
                        )
                    )

                # Scroll indicator
                if len(types) > visible_rows:
                    lines.append(
                        f"\n  ↕ {scroll_top + 1}-{min(scroll_top + visible_rows, len(types))} of {len(types)}"
                    )

                return "\n".join(lines)

            text = FormattedTextControl(render)
            window = Window(
                content=text,
                always_hide_cursor=True,
                scroll_offsets=ScrollOffsets(top=1, bottom=1),
                allow_scroll_beyond_bottom=False,
                dont_extend_height=False,
            )

            @kb.add("up")
            def _(e):
                nonlocal index, scroll_top
                if index > 0:
                    index -= 1
                    if index < scroll_top:
                        scroll_top = index
                    e.app.invalidate()

            @kb.add("down")
            def _(e):
                nonlocal index, scroll_top
                if index < len(types) - 1:
                    index += 1
                    if index >= scroll_top + visible_rows:
                        scroll_top = index - visible_rows + 1
                    e.app.invalidate()

            @kb.add("enter")
            def _(e):
                nonlocal selected
                selected = types[index]
                e.app.exit()

            @kb.add("p")
            def _(e):
                ref = types[index].get("ref", "")
                if ref and ref.startswith("http"):
                    webbrowser.open(ref)

            @kb.add("q")
            @kb.add("escape")
            def _(e):
                e.app.exit()

            app = Application(
                layout=Layout(HSplit([window])),
                key_bindings=kb,
                full_screen=True,
            )

            app.run()

            if selected:
                assignments[t] = selected["full_type"]
                print(f"Assigned: {t} -> {selected['full_type']} ({selected['model']})")

                self.set_ff_from_database(atom_assignments=assignments)
            else:
                print(f"Selection cancelled for type {t}. Skipping.")
                continue

    def set_masses(self, value: Sequence[float] | dict[str | int, float]) -> None:
        """Set or update the atomic masses for the system and the atoms DataFrame."""
        self._apply_property_mapping("mass", value, self._masses)

    def set_charges(self, value: Sequence[float] | dict[str | int, float]) -> None:
        """Set or update the charges for the atomic system and the atoms DataFrame."""
        self._apply_property_mapping("charge", value, self._charges)

    def neutralize_charge(
        self,
        atom_types: dict[str, float] | None = None,
        tol: float = 1e-8,
    ) -> None:
        """Neutralize the system by spreading its excess charge over atom types.

        The current :attr:`total_charge` is subtracted back into the
        system as a per-atom offset, split across the given atom types.
        The offset for a type is added to every atom of that type, so any
        charge variation between individual atoms of the same type (e.g.
        per-atom ReaxFF/EEM charges) is preserved rather than overwritten.

        Parameters
        ----------
        atom_types
            Mapping from atom type to a relative *per-atom* weight: every
            atom of type ``t`` receives the offset
            ``-excess * w_t / sum(w_i * n_i)``, where ``n_i`` is the number
            of atoms of type ``i``. Equal weights therefore give the same
            offset to every atom of the listed types, whatever their
            number (only the ratio between weights matters, they need not
            sum to 1). Types absent from the mapping are left untouched.
            If omitted, the excess is divided uniformly over every atom in
            the system.
        tol
            Below this absolute total charge, the system is already
            considered neutral and nothing is done.
        """
        if "charge" not in self.atoms:
            return

        excess = self.total_charge
        if abs(excess) <= tol:
            return

        counts = self.atoms["type"].value_counts()

        if atom_types is None:
            weights = {t: 1.0 for t in self.atom_types}
        else:
            unknown_types = [t for t in atom_types if t not in self.atom_types]
            if unknown_types:
                warnings.warn(
                    f"Weight given for atom types not present in the system: "
                    f"{unknown_types}",
                    UserWarning,
                )
            weights = {t: w for t, w in atom_types.items() if t in self.atom_types}

        # per-atom weights: the normalization runs over atoms, not types
        total_weight = sum(
            w * counts.get(t, 0) for t, w in weights.items() if w > 0
        )
        if total_weight <= 0:
            raise ValueError(
                "Cannot neutralize charge: no atom type available to absorb "
                "the excess charge (empty system, or all weights are zero)."
            )

        for atom_type, weight in weights.items():
            if weight <= 0:
                continue
            n_atoms_type = counts.get(atom_type, 0)
            if n_atoms_type == 0:
                continue
            delta = -excess * weight / total_weight
            type_mask = self.atoms["type"] == atom_type
            self.atoms.loc[type_mask, "charge"] += delta
            self._charges[atom_type] = self._charges.get(atom_type, 0.0) + delta

    def set_pair_params(
        self,
        atom_type1: str | int,
        atom_type2: str | int = None,
        params: Any = None,
    ) -> None:
        """Set pair-interaction parameters for two atom types."""

        if atom_type2 is None:
            atom_type2 = atom_type1

        if atom_type1 not in self.atom_types:
            raise ValueError(f"Atom type '{atom_type1}' does not exist in the system.")

        if atom_type2 not in self.atom_types:
            raise ValueError(f"Atom type '{atom_type2}' does not exist in the system.")

        pair_key = self._normalize_binary_key(atom_type1, atom_type2)
        self._ff_params.pair[pair_key] = params

    def _apply_topology_param(self, kind: str, topo_type: str, params: Any) -> None:
        """Store force-field parameters for a single bond/angle/dihedral/improper type.

        "bond", "angle" and "improper" type strings are canonicalized via
        ``canonical_ff_type`` first, matching the convention the system
        itself uses when generating them (see
        ``TopologyMixin._set_connection``) so a caller-supplied type in a
        different atom order still resolves to the right entry. Dihedrals
        keep their given (chain) order, since they are directional.
        """
        current_types = getattr(self, f"{kind}_types", [])

        if kind in ("bond", "angle", "improper"):
            canonical_type = canonical_ff_type(tuple(topo_type.split("-")), kind)
        else:
            canonical_type = topo_type

        if canonical_type not in current_types:
            warnings.warn(
                f"Target {kind} type '{topo_type}' not present in the system.",
                UserWarning,
            )

        getattr(self._ff_params, kind)[canonical_type] = params

    def set_bond_params(self, bond_type: str, params: Any) -> None:
        self._apply_topology_param("bond", bond_type, params)

    def set_angle_params(self, angle_type: str, params: Any) -> None:
        self._apply_topology_param("angle", angle_type, params)

    def set_dihedral_params(self, dihedral_type: str, params: Any) -> None:
        self._apply_topology_param("dihedral", dihedral_type, params)

    def set_improper_params(self, improper_type: str, params: Any) -> None:
        self._apply_topology_param("improper", improper_type, params)

    def apply_pair_mixing_rules(
        self,
        rule: str | None = None,
        overwrite: bool = False,
    ) -> None:
        """Calculate missing Lennard-Jones cross-interaction parameters.

        Parameters
        ----------
        rule : {None, "arithmetic", "geometric"}, optional
            Combination rule. ``"arithmetic"`` is Lorentz-Berthelot
            (sigma arithmetic, epsilon geometric), ``"geometric"`` takes the
            geometric mean of both. With ``None`` (default), each pair uses
            the rule declared by the database model its two types come from
            (``mixing`` in the model's TOML file):

            - a type assigned from a ``"none"`` model (pair-specific terms,
              e.g. ``raiteri2015``) needs no LJ self term, and its pairs with
              types of the same model are left to Coulomb;
            - two types from models with different rules (``arithmetic`` and
              ``geometric``) are mixed arithmetically, with a warning;
            - a type not assigned from the database uses ``"arithmetic"``.

            Given explicitly, the rule applies to every pair and every type
            must have an LJ self term.
        overwrite : bool, optional
            Recompute pairs that already have parameters. Default False.
        """
        if rule is not None and rule not in ("arithmetic", "geometric"):
            raise ValueError(
                f"Unknown mixing rule: '{rule}'. "
                "Supported rules: 'arithmetic', 'geometric'."
            )

        type_rules = self._model_mixing_rules() if rule is None else {}

        def type_rule(atom_type):
            return rule or type_rules.get(atom_type, "arithmetic")

        # Types of "none" models may lack an LJ self term: they are simply
        # left out of mixing. Every other type must have one.
        missing_self_params = []
        for atom_type in self.atom_types:
            key = self._normalize_binary_key(atom_type, atom_type)
            if key not in self._ff_params.pair and type_rule(atom_type) != "none":
                missing_self_params.append(atom_type)

        if missing_self_params:
            raise ValueError(
                "Missing parameters for self-interaction of the following types: "
                f"{missing_self_params}. "
                "You must set these parameters with 'set_pair_params' "
                "before blending."
            )

        for atom_type in self.atom_types:
            key = self._normalize_binary_key(atom_type, atom_type)
            params = self._ff_params.pair.get(key)

            if params is not None and not isinstance(params, LJParams):
                if type_rule(atom_type) == "none":
                    continue
                raise ValueError(
                    f"Self-interaction for type '{atom_type}' is not LJ "
                    f"parameters (got {type(params).__name__}). "
                    "Mixing rules only apply to LJ parameters."
                )

        conflicts = []
        for atom_type1, atom_type2 in combinations(self.atom_types, 2):
            pair_key = self._normalize_binary_key(atom_type1, atom_type2)

            if pair_key in self._ff_params.pair and not overwrite:
                continue

            params1 = self._ff_params.pair.get(
                self._normalize_binary_key(atom_type1, atom_type1)
            )
            params2 = self._ff_params.pair.get(
                self._normalize_binary_key(atom_type2, atom_type2)
            )
            if not (isinstance(params1, LJParams) and isinstance(params2, LJParams)):
                continue

            rules = {type_rule(atom_type1), type_rule(atom_type2)} - {"none"}
            if not rules:
                # Both types come from pair-specific ("none") models
                continue
            if len(rules) > 1:
                conflicts.append(pair_key)
                pair_rule = "arithmetic"
            else:
                pair_rule = rules.pop()

            eps1, sig1 = params1.epsilon, params1.sigma
            eps2, sig2 = params2.epsilon, params2.sigma

            eps_mixed = (eps1 * eps2) ** 0.5
            if pair_rule == "arithmetic":
                sig_mixed = (sig1 + sig2) / 2.0
            else:
                sig_mixed = (sig1 * sig2) ** 0.5

            e14, s14 = _mixed_14(params1, params2, pair_rule)
            self._ff_params.pair[pair_key] = LJParams(
                epsilon=eps_mixed,
                sigma=sig_mixed,
                ref="mixed",
                model="mixed",
                epsilon14=e14,
                sigma14=s14,
            )

        if conflicts:
            warnings.warn(
                "Pairs of types from models with different mixing rules were "
                f"mixed arithmetically: {conflicts}. Set them with "
                "'set_pair_params' if another rule applies.",
                stacklevel=2,
            )

    @staticmethod
    def _model_rule(db: ForceFieldDatabase, model_name: str | None) -> str:
        """Mixing rule declared by a database model ("arithmetic" if none)."""
        model = db.models.get(model_name) if model_name else None
        return (model.mixing if model is not None else "") or "arithmetic"

    def _model_mixing_rules(self) -> dict[str, str]:
        """Mixing rule of the database model of each assigned atom type."""
        ff_atoms = getattr(self._ff_keys, "atom", None) or {}
        if not ff_atoms:
            return {}
        db = ForceFieldDatabase()
        rules = {}
        for sys_type, ff_key in ff_atoms.items():
            if isinstance(ff_key, str) and "." in ff_key:
                model, _ = db._extract_short_name(ff_key)
                rules[sys_type] = self._model_rule(db, model)
        return rules

    def _apply_property_mapping(
        self,
        property_name: str,
        value: dict[str | int, float],
        storage: dict[str | int, float],
    ) -> None:
        """Validate and apply a mass or charge mapping to the given storage dict."""
        if not isinstance(value, dict):
            raise TypeError(
                f"Unsupported argument type for {property_name}: "
                f"{type(value).__name__}. Expected a dict."
            )

        # Atom types are always exposed as strings (see `atom_types`); keep
        # dict keys consistent so a numeric key (e.g. LAMMPS-style type 1)
        # actually matches instead of silently missing.
        value = {str(k): v for k, v in value.items()}

        current_types = set(self.atom_types)
        missing_types = [t for t in value if t not in current_types]
        if missing_types:
            warnings.warn(
                f"Targeted types missing from current system for {property_name}: {missing_types}",
                UserWarning,
            )

        if property_name == "mass":
            try:
                invalid = any(float(m) <= 0 for m in value.values())
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Invalid mass value detected. All masses must be numbers. Details: {e}"
                ) from e
            if invalid:
                raise ValueError("All masses must be strictly positive (> 0).")

        storage.update(value)

        # Charges live per-atom in the atoms DataFrame; masses are per-type only.
        if property_name == "charge" and getattr(self, "atoms", None) is not None:
            if "charge" in self.atoms.columns:
                # Only the types being set: the other atoms keep their own
                # charges, which may differ within a type (INTERFACE FF O next
                # to an Al defect, EEM charges). Mapping the whole `storage`
                # here reset every such type to its one stored value.
                self.atoms["charge"] = (
                    self.atoms["type"].map(value).fillna(self.atoms["charge"])
                )
            else:
                self.atoms["charge"] = self.atoms["type"].map(storage)

            unassigned = self.atoms.loc[self.atoms["charge"].isna(), "type"].unique()
            if len(unassigned):
                warnings.warn(
                    f"Certain types of atoms have no assigned charge: {list(unassigned)}",
                    UserWarning,
                )

            total_charge = float(self.atoms["charge"].sum())
            if abs(total_charge) > _CHARGE_NEUTRALITY_TOL:
                warnings.warn(
                    f"System is not charge-neutral: total charge = "
                    f"{total_charge:.6g} e. Use 'neutralize_charge' to "
                    "redistribute the excess.",
                    UserWarning,
                )

    def _apply_topology_ff_keys(
        self, kind: str, value: Sequence[str] | dict[str, str]
    ) -> None:
        """Helper method to set or update force field keys for a given topology kind.

        "atom" and "dihedral" keys are stored as given (an atom type is a
        single name; a dihedral is a directional chain). "bond", "angle"
        and "improper" keys are canonicalized via ``canonical_ff_type`` so
        they match the type strings the system itself generates (see
        ``TopologyMixin._set_connection``), regardless of the atom order
        the caller used.
        """
        current_types_list = getattr(self, f"{kind}_types", [])
        current_types = set(current_types_list)
        target_dict = getattr(self._ff_keys, kind)

        def canonicalize(topo_type: str) -> str:
            if kind in ("bond", "angle", "improper"):
                return canonical_ff_type(tuple(topo_type.split("-")), kind)
            return topo_type

        if isinstance(value, dict):
            canonical_value = {canonicalize(t): ff_key for t, ff_key in value.items()}

            missing_types = [t for t in canonical_value if t not in current_types]
            if missing_types:
                warnings.warn(
                    f"Target {kind} types not present: {missing_types}", UserWarning
                )

            target_dict.update(canonical_value)

        elif isinstance(value, (list, np.ndarray, tuple)):
            if len(value) != len(current_types_list):
                raise ValueError(
                    f"Sequence length ({len(value)}) does not match {kind} types count ({len(current_types_list)})."
                )
            target_dict.update(dict(zip(current_types_list, value)))
        else:
            raise TypeError(f"Unsupported argument type: {type(value).__name__}.")

    def _resolve_pair_parameters(
        self,
        db: ForceFieldDatabase,
        ff_t1: str,
        ff_t2: str,
        orig_t1: str,
        orig_t2: str,
        is_self_interaction: bool,
    ) -> Any:
        """Helper method to find or derive pair parameters from the database.

        An explicit cross term is only taken from the model both types belong
        to. Two types of different models ("clayff.cao" with "clayff.o*" is
        one model, "cshff2014.ob" with "clayff.oh" two) are mixed from their
        own self terms: the lookup used to search the model of the first type
        with the short name of the second (Ob-Oh got CSH-FF's "ob-oh", where
        "oh" is a silanol O), then every model by short name (Ca-Ow got the
        calcite-water "Ca-Ow" of raiteri2015). The short names of the system
        types are only searched when the assignment names no model.
        """
        model1, _ = db._extract_short_name(ff_t1)
        model2, _ = db._extract_short_name(ff_t2)
        no_model = model1 is None and model2 is None

        if model1 == model2:
            params = db.get_lj(ff_t1, ff_t2) or db.get_buckingham(ff_t1, ff_t2)
            if params is not None:
                return params
        elif not is_self_interaction:
            # A CHARMM NBFIX pair may join two models (CHARMM36 ion with a
            # CGenFF oxygen); it replaces the mixed value, as in CHARMM.
            params = db.get_lj(ff_t1, ff_t2)
            if params is not None and params.ref == "NBFIX":
                return params

        if no_model:
            params = db.get_lj(orig_t1, orig_t2) or db.get_buckingham(orig_t1, orig_t2)
            if params is not None:
                return params

        # If not found, derive it from each atom's own self-interaction LJ
        # parameters, with the mixing rule of the model(s) the types come
        # from. A "none" model lists all its pairs: its unlisted pairs stay
        # Coulomb only.
        rules = {self._model_rule(db, model1), self._model_rule(db, model2)}
        rules.discard("none")

        self1 = db.get_lj(ff_t1, ff_t1) or (
            db.get_lj(orig_t1, orig_t1) if model1 is None else None
        )
        self2 = db.get_lj(ff_t2, ff_t2) or (
            db.get_lj(orig_t2, orig_t2) if model2 is None else None
        )

        if rules and self1 is not None and self2 is not None:
            conflict = len(rules) > 1
            rule = "arithmetic" if conflict else rules.pop()
            eps_mixed = (self1.epsilon * self2.epsilon) ** 0.5
            if rule == "geometric":
                sig_mixed = (self1.sigma * self2.sigma) ** 0.5
            else:
                sig_mixed = (self1.sigma + self2.sigma) / 2.0
            e14, s14 = _mixed_14(self1, self2, rule)
            return LJParams(
                epsilon=eps_mixed,
                sigma=sig_mixed,
                ref=(
                    "mixed arithmetically (models with different mixing rules)"
                    if conflict
                    else f"mixed from self-interaction ({rule})"
                ),
                model="mixed",
                epsilon14=e14,
                sigma14=s14,
            )

        # Fallback: if still not found and it is a self-interaction, default to zero
        if is_self_interaction:
            return LJParams(
                epsilon=0.0,
                sigma=0.0,
                ref="zero (not found in DB)",
                model="gromos",
            )

        return None

    def _set_pair_params_from_db(
        self, atom_assignments: dict, db: ForceFieldDatabase, overwrite: bool
    ) -> None:
        """Set pair parameters by searching the database or applying mixing rules."""
        if not self._ff_keys.atom:
            return

        missing_pairs = []
        conflicting_pairs = []

        # Using a "dictionary comprehension" to do this in 1 line
        original_types = {atype: atype.split("_")[0] for atype in self._ff_keys.atom}

        for atom_type1, atom_type2 in combinations_with_replacement(
            self._ff_keys.atom, 2
        ):
            pair_key = self._normalize_binary_key(atom_type1, atom_type2)

            if pair_key in self._ff_params.pair and not overwrite:
                continue

            ff_t1 = self._ff_keys.atom[atom_type1]
            ff_t2 = self._ff_keys.atom[atom_type2]

            orig_t1 = original_types[atom_type1]
            orig_t2 = original_types[atom_type2]

            is_self_interaction = atom_type1 == atom_type2

            # We call our new method tool for doing research
            params = self._resolve_pair_parameters(
                db, ff_t1, ff_t2, orig_t1, orig_t2, is_self_interaction
            )

            if params is not None:
                self._ff_params.pair[pair_key] = params
                if str(getattr(params, "ref", "")).startswith("mixed arithmetically"):
                    conflicting_pairs.append(pair_key)
            elif is_self_interaction:
                missing_pairs.append((atom_type1, ff_t1))

        if missing_pairs:
            warnings.warn(
                f"Missing pair parameters for atomic types:{missing_pairs}",
                category=UserWarning,
                stacklevel=2,
            )
        if conflicting_pairs:
            warnings.warn(
                "Pairs of types from models with different mixing rules were "
                f"mixed arithmetically: {conflicting_pairs}. Set them with "
                "'set_pair_params' if another rule applies.",
                category=UserWarning,
                stacklevel=2,
            )

    def _set_topology_params_from_db(
        self,
        topo_type: str,
        assignments: dict,
        db: ForceFieldDatabase,
        overwrite: bool,
        types_attr: str | None = None,
        ff_keys_attr: str | None = None,
        optional: bool = False,
    ) -> None:
        """Generic method to retrieve topology parameters (bonds, angles, etc.) from the DB.

        Parameters
        ----------
        types_attr, ff_keys_attr
            By default, both are derived from ``topo_type`` (e.g. "bond" ->
            ``self.bond_types`` / ``self._ff_keys.bond``). Class2 cross
            terms (bondbond, bondangle, angleangletorsion, angleangle) have
            no connectivity or ff-key category of their own: they apply to
            an existing angle/dihedral/improper, so they reuse that
            category's type list and ff-key assignments instead.
        optional
            Class2 cross terms only exist for class2 force fields (e.g.
            COMPASS); class1 force fields such as clayff never define
            bondbond/bondangle/etc. entries at all. When True, a missing
            entry is only reported if the assigned model defines *some*
            entries for this category -- meaning it is a class2 force
            field with a genuine gap -- rather than for every model that
            simply doesn't use cross terms.
        """
        missing_items = []

        types_list = getattr(self, types_attr or f"{topo_type}_types", [])
        ff_keys_dict = getattr(self._ff_keys, ff_keys_attr or topo_type)
        db_attr = getattr(db, topo_type, None)
        db_get_method = getattr(db, f"get_{topo_type}", None)
        params_storage = getattr(self._ff_params, topo_type)

        # Models that actually define at least one entry for this category,
        # used by `optional` below to tell "this model has no such terms at
        # all" (nothing to warn about) from "this model has some, but not
        # this particular one" (a genuine gap).
        db_attr_models = {key.split(".", 1)[0] for key in db_attr} if db_attr else set()

        for topo_str in types_list:
            params = None
            attempted_models = set()

            ff_key = ff_keys_dict.get(topo_str)
            if ff_key:
                ff_key = db.canonical_key(ff_key)
                attempted_models.add(ff_key.split(".", 1)[0])
                if db_attr:
                    params = db_attr.get(ff_key)

            if params is None and topo_str in assignments:
                target_key = assignments[topo_str]
                if target_key:
                    target_key = db.canonical_key(target_key)
                    attempted_models.add(target_key.split(".", 1)[0])
                if db_attr:
                    params = db_attr.get(target_key)

            if params is None and db_get_method:
                elements = [e.strip() for e in topo_str.split("-")]
                ff_types = [self._get_ff_key_for_type(e) for e in elements]

                if all(ff_types):
                    attempted_models.update(ft.split(".", 1)[0] for ft in ff_types)
                    params = db_get_method(*ff_types)

            if params is not None:
                if topo_str not in params_storage or overwrite:
                    params_storage[topo_str] = params
            elif optional and attempted_models and not (
                attempted_models & db_attr_models
            ):
                # None of the models involved define any entry at all for
                # this cross-term category (a class1 force field), so there
                # is nothing to warn about -- it was never expected to
                # provide one.
                continue
            else:
                missing_items.append(topo_str)

        if missing_items:
            warnings.warn(
                f"{topo_type.capitalize()} parameters not found for: {missing_items}",
                category=UserWarning,
                stacklevel=2,
            )

    def _resolve_atom_assignments(
        self, assignments: dict, db: ForceFieldDatabase
    ) -> dict:
        """Resolves atom abbreviations (ex: 'h*' -> 'clayff.h*')."""
        resolved = {}
        for sys_type, db_type in assignments.items():
            if "." in db_type:
                # "SPC.ospc" -> "spc.ospc": every later lookup (pair, bond,
                # angle...) takes its model from this key.
                full_type = db.canonical_key(db_type)
                if full_type not in db.atom:
                    warnings.warn(
                        f"Atom type '{db_type}' not found in database.",
                        category=UserWarning,
                        stacklevel=3,
                    )
                    continue
                resolved[sys_type] = full_type
            else:
                found = next(
                    (
                        full_type
                        for full_type in db.atom.keys()
                        if full_type.endswith(f".{db_type}")
                    ),
                    None,
                )

                if found is None:
                    warnings.warn(
                        f"Atom type '{db_type}' not found in database.",
                        category=UserWarning,
                        stacklevel=3,
                    )
                    continue

                resolved[sys_type] = found
        return resolved

    @staticmethod
    def _normalize_binary_key(type1: str | int, type2: str | int) -> str:
        """Return a canonical key for a two-type interaction."""
        return "-".join(sorted((str(type1), str(type2))))

    def _update_masses_and_charges(self, db: ForceFieldDatabase) -> None:
        """Updates masses and charges from atoms and their ff_key."""

        masses_update = {}
        charges_update = {}
        missing_types = []

        for sys_type, db_type in self.ff_keys.atom.items():
            if db_type is None:
                continue

            atom_type = db.get_atom_type(db_type)

            if atom_type:
                if atom_type.mass is not None:
                    masses_update[sys_type] = atom_type.mass
                elif (
                    sys_type not in self._masses
                    and sys_type not in MASSES_DICT
                    and atom_type.element in MASSES_DICT
                ):
                    # No database carries per-type masses: a type whose name
                    # is not an element symbol (IFF `o_silica_siloxide`...)
                    # takes the mass of its element, instead of the 1.0
                    # fallback of `AtomicSystem.masses`. A mass the system
                    # already has (united atoms, a topology file) is kept.
                    masses_update[sys_type] = MASSES_DICT[atom_type.element]
                # Guarded like the mass: a force field that defines no
                # per-type charge (GROMOS, the CHARMM Interface files)
                # reports None, and applying that as 0.0 silently wiped the
                # partial charges the system already carried -- a molecule
                # solvated from an ATB topology lost all its electrostatics
                # the moment its parameters were looked up.
                if atom_type.charge is not None:
                    charges_update[sys_type] = atom_type.charge
            else:
                missing_types.append((sys_type, db_type))

        if missing_types:
            warnings.warn(
                f"Mass and charge not found for: {missing_types}",
                category=UserWarning,
                stacklevel=2,
            )

        if masses_update:
            self.set_masses(masses_update)
        if charges_update:
            self.set_charges(charges_update)

    def _get_ff_key_for_type(self, sys_type: str) -> str | None:
        if hasattr(self._ff_keys, "atom") and self._ff_keys.atom:
            return self._ff_keys.atom.get(sys_type)
        return None

    @staticmethod
    def _remap_interaction_key(
        interaction_type: str, kind: str, type_mapping: dict[str, str]
    ) -> str:
        """Rebuild a canonical interaction key after atom types are renamed."""
        old_types = interaction_type.split("-")
        new_types = tuple(
            type_mapping.get(atom_type, atom_type) for atom_type in old_types
        )

        # For dihedrals, keep the original (chain) order.
        if kind == "dihedral":
            return "-".join(new_types)

        return canonical_ff_type(new_types, kind)

    def _remap_ff_keys(self, type_mapping: dict[str, str]) -> None:
        """Remap force-field keys and already-resolved parameters after
        atom types have been renamed.

        Both ``_ff_keys`` (type -> database key) and ``_ff_params``
        (type -> resolved parameter object, including the class2 cross
        terms) are keyed by interaction-type strings built from atom type
        names. Without this remap, a rename would silently orphan every
        already-resolved parameter: its key would no longer match any
        current bond/angle/dihedral/improper type, so it would simply
        disappear from the active (filtered) view used when writing files.
        """

        # Atom FF keys
        old_atom_keys = dict(self._ff_keys.atom)
        new_atom_keys = {}
        for old_type, ff_key in old_atom_keys.items():
            new_type = type_mapping.get(old_type, old_type)
            new_atom_keys[new_type] = ff_key
        self._ff_keys.atom = new_atom_keys

        # Interaction FF keys
        for kind in ["bond", "angle", "dihedral", "improper"]:
            old_keys = dict(getattr(self._ff_keys, kind))
            new_keys = {
                self._remap_interaction_key(interaction_type, kind, type_mapping): (
                    ff_key
                )
                for interaction_type, ff_key in old_keys.items()
            }
            setattr(self._ff_keys, kind, new_keys)

        # Pair parameters (keyed like a bond: two atom types, symmetric).
        old_pairs = dict(self._ff_params.pair)
        self._ff_params.pair = {
            self._normalize_binary_key(
                *(type_mapping.get(t, t) for t in pair_type.split("-"))
            ): params
            for pair_type, params in old_pairs.items()
        }

        # Interaction parameters, including the class2 cross terms, which
        # piggyback on their parent category's key convention (bondbond and
        # bondangle apply to an angle, angleangletorsion to a dihedral,
        # angleangle to an improper).
        param_kind_for = {
            "bond": "bond",
            "angle": "angle",
            "dihedral": "dihedral",
            "improper": "improper",
            "bondbond": "angle",
            "bondangle": "angle",
            "angleangletorsion": "dihedral",
            "angleangle": "improper",
        }
        for param_attr, kind in param_kind_for.items():
            old_params = dict(getattr(self._ff_params, param_attr))
            new_params = {
                self._remap_interaction_key(interaction_type, kind, type_mapping): (
                    params
                )
                for interaction_type, params in old_params.items()
            }
            setattr(self._ff_params, param_attr, new_params)

    def _validate_and_convert_coeffs(self, coeffs, expected_len, name):
        """Validates and converts a list of coefficients."""
        if len(coeffs) != expected_len:
            raise ValueError(
                f"Invalid number of coefficients for {name}: "
                f"expected {expected_len}, got {len(coeffs)}."
            )
        try:
            return [float(c) for c in coeffs]
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid coefficient values for {name}: expected numbers, got {coeffs}"
            ) from e
