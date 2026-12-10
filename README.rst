.. The icon of the GUI. A full URL rather than a relative path: the README
   is also the project's description on PyPI, where a relative path breaks.
.. image:: https://raw.githubusercontent.com/cemd-dev/cemd/main/cemd/gui/icons/cemd.svg
   :width: 120
   :alt: CEMD icon

====
cemd
====

|doi| |pypi| |tests| |docs| |python| |licence| |mdanalysis| |qlementine|

**cemd** builds atomistic models of **cements, clays, carbonates and oxide
glasses**, and writes them out ready for
`LAMMPS <https://www.lammps.org/>`__.

It covers the whole path from a crystal structure to a simulation input:
assembling the solid, cutting surfaces and pores, filling them with a
solution, assigning atom types from force-field rules, resolving the
parameters, and analyzing the result.

Whether the system is a clay interlayer, a calcite surface in brine, an
oxide glass or a cement hydrate, the pieces are the same: a solid, a
solution, a set of atom types and a LAMMPS data file at the end.


What it does
============

**Build.** Every builder is a blueprint you configure once and reuse:

- ``CSHBuilder`` — C-S-H and C-A-S-H from tobermorite, at a target Ca/Si
  and H2O/Si ratio
- ``AFBuilder`` — AFm/AFt phases
- ``SurfaceBuilder`` — surface slabs from Miller indices, ranked by how
  many bonds each termination breaks
- ``SolutionBuilder`` — electrolytes from molarities or explicit counts,
  packed to a target density
- ``GlassBuilder`` — amorphous oxide melts
- ``Splitter`` — cut a system open along an axis and fill the gap with a
  solution

**Type and parameterize.** ``set_topology()`` applies force-field typing
rules (ClayFF, CSHFF and your own), ``set_ff_from_database()`` resolves
the parameters. The bundled database, checked against the source papers,
holds ClayFF and ClayFF-MOH, CSH-FF, IFF (clinker phases, silica, calcium
sulfates, portlandite, tobermorite; plus the original CHARMM and CVFF
files), AFFF (ettringite, AFm), Freitas 2015 (clinker phases and glasses),
Sadat 2016 (geopolymers), the carbonate models of Raiteri 2015, SolCon and
Wang 2009, Guillot & Sator 2007, the ion sets of Joung-Cheatham 2008 and
Madrid-2019, GROMOS 54A7/ATB, and the usual water models (SPC, SPC/E,
SPC/Fw, TIP3P, TIP4P-2005, TIP4P-EW).

**Analyse.** Silicate network statistics (Ca/Si, H2O/Si, Q\ :sup:`n`
distribution, mean chain length), radial distribution functions, density
and diffusion profiles, mean-squared displacement, electrostatic
potential.

**Read and write.** Reads LAMMPS data files (``.data``, ``.lmp``), PDB,
CIF, moltemplate (``.lt``) and SDF; writes LAMMPS data files and PDB. It
also fetches structures directly from
`PubChem <https://pubchem.ncbi.nlm.nih.gov/>`__ and the
`COD <https://www.crystallography.net/cod/>`__, builds them from SMILES,
and converts to and from `MDAnalysis <https://www.mdanalysis.org/>`__ and
`pymatgen <https://pymatgen.org/>`__ objects.

**Inspect.** An optional PySide6/PyVista interface for viewing and editing
structures interactively.


Two examples
============

A mineral surface in contact with an electrolyte -- the archetypal
interface problem:

.. code-block:: python

   from cemd import AtomicSystem
   from cemd.build import SolutionBuilder, SurfaceBuilder

   calcite = AtomicSystem.from_file("calcite.cif")
   slabs, *_ = SurfaceBuilder(calcite).build((1, 0, 4), min_slab_size=12.0)

   brine = SolutionBuilder(density=1.0, molarities={"Na": 0.5, "Cl": 0.5})
   system = slabs[0].add_liquid_layer(brine, thickness=20.0)

   system.set_topology("clayff")
   system.write("calcite_brine.data")

And a cement hydrate, where cemd does what nothing else does -- build the
C-S-H at a target Ca/Si, then measure where it can be cut before opening
a pore, since under CSHFF the silicate framework carries no explicit bond
to guide you:

.. code-block:: python

   from cemd.build import CSHBuilder, SolutionBuilder, Splitter

   csh = CSHBuilder(cs_ratio=1.5, ws_ratio=1.0).build(model="tob11a_merlino.cif")
   csh.set_types_from_elements()
   csh.set_topology("cshff")

   pore = SolutionBuilder(density=1.0, counts={"Na": 8, "HO": 8})
   system = Splitter(csh, coordinate=17.0, axis="z", gap_size=25.0) \
       .add_solution(pore, padding=2.0) \
       .split()

   system.write("csh_nanopore.data")


Installation
============

Python 3.11 or later. Install into an environment of its own: cemd pulls in
pymatgen, MDAnalysis and RDKit, which pin versions of their own, and keeping
them apart from your other work avoids resolving one project's constraints
against another's.

.. code-block:: bash

   conda create -n cemd python=3.11
   conda activate cemd

   pip install cemd

A plain virtual environment works just as well if you do not use conda:

.. code-block:: bash

   python -m venv cemd
   source cemd/bin/activate              # cemd\Scripts\activate on Windows

   pip install cemd

For the graphical interface, which then opens with ``cemd-gui``:

.. code-block:: bash

   pip install "cemd[gui]"
   cemd-gui

To add CEMD, with its icon, to the applications menu (Linux, Windows,
macOS), run once ``cemd-gui --install-launcher``.

To work on cemd itself, clone it and install editable, which points the
environment at your working copy rather than copying the code:

.. code-block:: bash

   git clone https://github.com/cemd-dev/cemd.git
   cd cemd
   pip install -e ".[dev,gui,docs]"

The `installation guide <https://cemd-dev.github.io/cemd/installation.html>`__
covers conda environments and the prerequisites in more detail.

Everything comes with it, including
`Packmol <https://github.com/m3g/packmol>`__ -- every builder that packs
molecules into a volume shells out to that binary, and pip puts it in the
environment alongside the Python dependencies (MDAnalysis, pymatgen,
RDKit, NumPy, SciPy, pandas, matplotlib, Dask). Should no wheel match your
platform, install Packmol yourself and put it on your ``$PATH``.


Citing cemd
===========

If cemd contributes to work you publish, please cite it. The archive is on
Zenodo:

   Claverie, J. cemd. Zenodo. https://doi.org/10.5281/zenodo.22675363

That DOI is the *concept* DOI: it always resolves to the most recent release,
so the citation stays valid as cemd evolves. To cite the exact version you ran,
take the version DOI from the Zenodo page for that release.

``CITATION.cff`` in the repository carries the same metadata, which is what
GitHub's "Cite this repository" button reads.


Documentation
=============

**https://cemd-dev.github.io/cemd/**

The user guide covers building, analysis, the force-field database and
visualization, and six worked tutorials go from a calcite surface to a
C-S-H nanopore filled with a NaCl solution, a C-A-S-H and a kaolinite with
ClayFF-MOH. Every output shown in them was captured from a real run.

To build the documentation locally:

.. code-block:: bash

   sphinx-build -b html docs docs/_build/html


Tests
=====

.. code-block:: bash

   pytest

The suite runs against the real bundled data and force fields rather than
mocks. Tests that shell out to Packmol are skipped when it is not
installed.


Citing
======

See ``CITATION.cff``.


Credits
=======

The graphical interface is styled with
`Qlementine <https://github.com/oclero/qlementine>`__, through its
`PySide6 bindings <https://github.com/pyapp-kit/PyQlementine>`__, and uses
icons from `Qlementine Icons <https://github.com/oclero/qlementine-icons>`__,
both by Olivier Cléro under the MIT licence.


License
=======

GPL-3.0-only. See ``LICENCE``.


.. Served by shields.io rather than by zenodo.org/badge/: the badge then
   renders whether or not Zenodo itself is reachable, which it was not on the
   day this release went out. The link still points at the DOI.
.. |doi| image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22675363-blue.svg
   :target: https://doi.org/10.5281/zenodo.22675363
   :alt: DOI: 10.5281/zenodo.22675363

.. |pypi| image:: https://img.shields.io/pypi/v/cemd.svg
   :target: https://pypi.org/project/cemd/
   :alt: PyPI

.. |tests| image:: https://github.com/cemd-dev/cemd/actions/workflows/tests.yml/badge.svg
   :target: https://github.com/cemd-dev/cemd/actions/workflows/tests.yml
   :alt: Tests

.. |docs| image:: https://github.com/cemd-dev/cemd/actions/workflows/docs.yml/badge.svg
   :target: https://cemd-dev.github.io/cemd/
   :alt: Documentation

.. |python| image:: https://img.shields.io/badge/python-3.11%2B-blue.svg
   :target: https://www.python.org/downloads/
   :alt: Python 3.11+

.. |licence| image:: https://img.shields.io/badge/licence-GPL--3.0-blue.svg
   :target: https://github.com/cemd-dev/cemd/blob/main/LICENCE
   :alt: Licence: GPL-3.0-only

.. |mdanalysis| image:: https://img.shields.io/badge/powered%20by-MDAnalysis-orange.svg?logoWidth=16&logo=data:image/x-icon;base64,AAABAAEAEBAAAAEAIAAoBAAAFgAAACgAAAAQAAAAIAAAAAEAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJD+XwCY/fEAkf3uAJf97wGT/a+HfHaoiIWE7n9/f+6Hh4fvgICAjwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACT/yYAlP//AJ///wCg//8JjvOchXly1oaGhv+Ghob/j4+P/39/f3IAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJH8aQCY/8wAkv2kfY+elJ6al/yVlZX7iIiI8H9/f7h/f38UAAAAAAAAAAAAAAAAAAAAAAAAAAB/f38egYF/noqAebF8gYaagnx3oFpUUtZpaWr/WFhY8zo6OmT///8BAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgICAn46Ojv+Hh4b/jouJ/4iGhfcAAADnAAAA/wAAAP8AAADIAAAAAwCj/zIAnf2VAJD/PAAAAAAAAAAAAAAAAICAgNGHh4f/gICA/4SEhP+Xl5f/AwMD/wAAAP8AAAD/AAAA/wAAAB8Aov9/ALr//wCS/Z0AAAAAAAAAAAAAAACBgYGOjo6O/4mJif+Pj4//iYmJ/wAAAOAAAAD+AAAA/wAAAP8AAABhAP7+FgCi/38Axf4fAAAAAAAAAAAAAAAAiIiID4GBgYKCgoKogoB+fYSEgZhgYGDZXl5e/m9vb/9ISEjpEBAQxw8AAFQAAAAAAAAANQAAADcAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAjo6Mb5iYmP+cnJz/jY2N95CQkO4pKSn/AAAA7gAAAP0AAAD7AAAAhgAAAAEAAAAAAAAAAACL/gsAkv2uAJX/QQAAAAB9fX3egoKC/4CAgP+NjY3/c3Nz+wAAAP8AAAD/AAAA/wAAAPUAAAAcAAAAAAAAAAAAnP4NAJL9rgCR/0YAAAAAfX19w4ODg/98fHz/i4uL/4qKivwAAAD/AAAA/wAAAP8AAAD1AAAAGwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAALGxsVyqqqr/mpqa/6mpqf9KSUn/AAAA5QAAAPkAAAD5AAAAhQAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAADkUFBSuZ2dn/3V1df8uLi7bAAAATgBGfyQAAAA2AAAAMwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB0AAADoAAAA/wAAAP8AAAD/AAAAWgC3/2AAnv3eAJ/+dgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9AAAA/wAAAP8AAAD/AAAA/wAKDzEAnP3WAKn//wCS/OgAf/8MAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIQAAANwAAADtAAAA7QAAAMAAABUMAJn9gwCe/e0Aj/2LAP//AQAAAAAAAAAA
   :target: https://www.mdanalysis.org
   :alt: Powered by MDAnalysis

.. |qlementine| image:: https://img.shields.io/badge/GUI-Qlementine-blueviolet.svg
   :target: https://github.com/oclero/qlementine
   :alt: GUI styled with Qlementine
