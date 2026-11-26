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

"""Hand an AtomicSystem to OVITO as a ready-to-render pipeline.

cemd stops at the scene: it gives OVITO what only cemd knows -- the bonds of
the force field rather than a guessed cutoff, the element behind each type
label, the charges, the molecules -- and leaves the camera, slices and
renderer to the user's script, where OVITO's own API already says them in a
few lines.

The module is named ``ovito_scene`` rather than ``ovito`` so that reading it
never leaves a doubt about which ``ovito`` an import refers to.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import VMD_ELEMENT_COLORS

if TYPE_CHECKING:
    from ..atomic_system import AtomicSystem

_INSTALL_HINT = (
    "to_ovito() needs the OVITO Python module. Install it with "
    "`pip install ovito`, or in a conda environment with "
    "`conda install --strict-channel-priority -c https://conda.ovito.org "
    "-c conda-forge ovito`."
)


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    """Convert ``#RRGGBB`` to an RGB triple in [0, 1]."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _type_codes(labels: np.ndarray, order: list) -> np.ndarray:
    """Map each label to its 1-based position in ``order``."""
    lookup = {label: i for i, label in enumerate(order, start=1)}
    return np.fromiter((lookup[v] for v in labels), dtype=np.int32, count=len(labels))


def _molecule_ids(n_atoms: int, topology: np.ndarray) -> np.ndarray:
    """Number the bonded fragments 1..N, in order of their first atom."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix(
        (np.ones(len(topology)), (topology[:, 0], topology[:, 1])),
        shape=(n_atoms, n_atoms),
    )
    _, labels = connected_components(graph, directed=False)
    # connected_components already numbers components by first atom reached,
    # scanning atoms in order, so atom 0 is in molecule 1, and so on.
    return labels.astype(np.int64) + 1


def to_ovito(system: AtomicSystem) -> Any:
    """Build an OVITO pipeline holding ``system``.

    See :meth:`cemd.core.atomic_system.AtomicSystem.to_ovito`.
    """
    try:
        # OVITO warns when its pip wheel sits in a conda interpreter; whether
        # that is a problem is the user's call, and cemd repeating it on
        # every conversion would only be noise.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")
            from ovito.data import BondType, DataCollection, ParticleType
            from ovito.pipeline import Pipeline, StaticSource
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    atoms = system.atoms
    n_atoms = len(atoms)
    elements = dict(system.elements)
    masses = dict(system.masses)

    data = DataCollection()

    # -- Cell: OVITO takes the three cell vectors as columns, then the origin.
    (xlo, _), (ylo, _), (zlo, _), _ = system._box_lmp
    cell = np.zeros((3, 4))
    cell[:, :3] = np.asarray(system._box_vectors, dtype=float).T
    cell[:, 3] = (xlo, ylo, zlo)
    data.create_cell(cell, pbc=(True, True, True))

    # -- Particles
    particles = data.create_particles(count=n_atoms)
    positions = atoms[["x", "y", "z"]].to_numpy(dtype=float)
    particles.create_property("Position", data=positions)
    particles.create_property(
        "Particle Identifier", data=atoms.index.to_numpy(dtype=np.int64)
    )
    particles.create_property("Charge", data=atoms["charge"].to_numpy(dtype=float))

    labels = atoms["type"].to_numpy()
    type_order = list(dict.fromkeys(labels))
    ptypes = particles.create_property(
        "Particle Type", data=_type_codes(labels, type_order)
    )
    for code, label in enumerate(type_order, start=1):
        element = elements.get(label)
        # OVITO's defaults (radius, color) are keyed by element name, so the
        # type is first named after its element to pick them up, then given
        # its force-field label: an ``ob`` oxygen is drawn as an oxygen.
        ptype = ParticleType(id=code, name=element or str(label))
        ptype.load_defaults()
        ptype.name = str(label)
        if element in VMD_ELEMENT_COLORS:
            # Same palette as view(), so a VMD session and an OVITO image of
            # one system agree.
            ptype.color = _hex_to_rgb(VMD_ELEMENT_COLORS[element])
        if label in masses:
            ptype.mass = masses[label]
        ptypes.types.append(ptype)

    # Element as a typed property of its own, so a selection can say "all
    # oxygens" whatever their force-field labels:
    # SelectTypeModifier(property="Element", types={"O"}).
    atom_elements = [elements.get(t, "X") for t in labels]
    element_order = list(dict.fromkeys(atom_elements))
    element_prop = particles.create_property(
        "Element",
        dtype=int,
        components=1,
        data=_type_codes(np.asarray(atom_elements), element_order),
    )
    for code, symbol in enumerate(element_order, start=1):
        element_prop.types.append(ParticleType(id=code, name=symbol))

    # -- Bonds, from the topology rather than from a distance cutoff
    bonds_df = system.bonds
    if len(bonds_df):
        pairs = bonds_df[["atom_1", "atom_2"]].to_numpy()
        topology = atoms.index.get_indexer(pairs.ravel()).reshape(-1, 2)
        if (topology < 0).any():
            raise ValueError("A bond refers to an atom id absent from `atoms`.")

        bonds = particles.create_bonds(count=len(topology))
        bonds.create_property("Topology", data=topology)

        # A bond whose atoms sit on opposite faces of the cell would be drawn
        # straight across it. Recording which periodic image of its second
        # atom it reaches lets OVITO draw it as two half-bonds at the faces.
        delta = positions[topology[:, 1]] - positions[topology[:, 0]]
        frac = delta @ np.linalg.inv(cell[:, :3]).T
        bonds.create_property("Periodic Image", data=-np.rint(frac).astype(np.int32))

        bond_labels = bonds_df["type"].to_numpy()
        bond_order = list(dict.fromkeys(bond_labels))
        btypes = bonds.create_property(
            "Bond Type", data=_type_codes(bond_labels, bond_order)
        )
        for code, label in enumerate(bond_order, start=1):
            btypes.types.append(BondType(id=code, name=str(label)))

        molecules = _molecule_ids(n_atoms, topology)
    else:
        molecules = np.arange(1, n_atoms + 1, dtype=np.int64)

    particles.create_property("Molecule Identifier", data=molecules)

    return Pipeline(source=StaticSource(data=data))
