"""AtomicSystem.to_ovito(): the scene cemd hands to OVITO."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest

from conftest import make_water_system


def test_to_ovito_without_ovito_says_how_to_install(monkeypatch):
    # Runs whether or not OVITO is installed: a None entry in sys.modules
    # makes the import fail as if the package were absent.
    monkeypatch.setitem(sys.modules, "ovito", None)
    monkeypatch.setitem(sys.modules, "ovito.data", None)
    monkeypatch.setitem(sys.modules, "ovito.pipeline", None)
    with pytest.raises(ImportError, match="pip install ovito"):
        make_water_system().to_ovito()


with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")
    ovito = pytest.importorskip("ovito")


@pytest.fixture
def water_data():
    return make_water_system().to_ovito().compute()


def test_particles_keep_ids_positions_and_charges(water_data):
    system = make_water_system()
    particles = water_data.particles
    assert particles.count == system.num_atoms
    np.testing.assert_array_equal(
        particles.identifiers[...], system.atoms.index.to_numpy()
    )
    np.testing.assert_allclose(
        particles.positions[...], system.atoms[["x", "y", "z"]].to_numpy()
    )
    np.testing.assert_allclose(
        particles["Charge"][...], system.atoms["charge"].to_numpy()
    )


def test_types_keep_labels_but_take_element_radius_and_color(water_data):
    from cemd.core._view.config import VMD_ELEMENT_COLORS
    from cemd.core._view.ovito_scene import _hex_to_rgb

    types = water_data.particles.particle_types
    ow = types.type_by_name("Ow")
    hw = types.type_by_name("Hw")
    # Drawn as an oxygen and a hydrogen, not as unknown "Ow"/"Hw" particles.
    assert ow.radius > hw.radius > 0
    np.testing.assert_allclose(ow.color, _hex_to_rgb(VMD_ELEMENT_COLORS["O"]))
    names = [types.type_by_id(i).name for i in types[...]]
    assert names == ["Ow", "Hw", "Hw", "Ow", "Hw", "Hw"]


def test_element_property_selects_across_type_labels():
    from ovito.modifiers import SelectTypeModifier

    pipeline = make_water_system().to_ovito()
    pipeline.modifiers.append(SelectTypeModifier(property="Element", types={"H"}))
    selection = pipeline.compute().particles.selection[...]
    np.testing.assert_array_equal(selection, [0, 1, 1, 0, 1, 1])


def test_bonds_come_from_topology(water_data):
    system = make_water_system()
    bonds = water_data.particles.bonds
    assert bonds.count == system.num_bonds
    ids = water_data.particles.identifiers[...]
    pairs = {tuple(sorted(ids[list(b)])) for b in bonds.topology[...]}
    assert pairs == {(1, 2), (1, 3), (4, 5), (4, 6)}
    np.testing.assert_array_equal(bonds["Periodic Image"][...], 0)


def test_molecules_are_the_bonded_fragments(water_data):
    np.testing.assert_array_equal(
        water_data.particles["Molecule Identifier"][...], [1, 1, 1, 2, 2, 2]
    )


def test_bond_across_a_cell_face_records_its_periodic_image():
    system = make_water_system()
    # Move hydrogen 3 to the far side of the 30 Å cell: its bond to oxygen 1
    # now reaches it through the -x face.
    system.atoms.loc[3, "x"] = 29.5
    image = system.to_ovito().compute().particles.bonds["Periodic Image"][...]
    np.testing.assert_array_equal(image[1], [-1, 0, 0])
    np.testing.assert_array_equal(image[0], [0, 0, 0])


def test_triclinic_cell_and_origin_are_kept():
    system = make_water_system()
    system.set_box(((-2.0, 8.0), (1.0, 11.0), (0.5, 12.5), (3.0, -1.0, 2.5)))
    cell = system.to_ovito().compute().cell[...]
    np.testing.assert_allclose(cell[:, :3], np.asarray(system._box_vectors).T)
    np.testing.assert_allclose(cell[:, 3], [-2.0, 1.0, 0.5])
    assert all(system.to_ovito().compute().cell.pbc)


def test_system_without_bonds_gives_one_molecule_per_atom():
    system = make_water_system()
    system.bonds = system.bonds.iloc[0:0]
    system.angles = system.angles.iloc[0:0]
    particles = system.to_ovito().compute().particles
    assert particles.bonds is None or particles.bonds.count == 0
    np.testing.assert_array_equal(particles["Molecule Identifier"][...], range(1, 7))


def test_renders_an_image_offscreen(tmp_path):
    from ovito.vis import TachyonRenderer, Viewport

    pipeline = make_water_system().to_ovito()
    pipeline.add_to_scene()
    try:
        vp = Viewport(type=Viewport.Type.Ortho, camera_dir=(0, 0, -1))
        vp.zoom_all(size=(80, 60))
        out = tmp_path / "water.png"
        vp.render_image(size=(80, 60), filename=str(out), renderer=TachyonRenderer())
    finally:
        pipeline.remove_from_scene()
    assert out.stat().st_size > 0
