# Changelog

## 0.4.0 — 2026-12-10

### Added

- A CEMD icon (a cement grain under a magnifying glass that shows its
  atoms), used by the GUI window, the documentation's logo and favicon.
- `cemd-gui --install-launcher`: adds CEMD with its icon to the
  applications menu (Linux `.desktop` entry, Windows Start menu, macOS
  `~/Applications/CEMD.app`), running the Python of the current
  environment; `--uninstall-launcher` removes it. `python -m cemd.gui`
  also opens the GUI. Tested on Linux; the Windows and macOS launchers are
  experimental.
- `cemd-gui` without the `gui` extra now says to install `cemd[gui]`
  instead of failing on an `ImportError`.
- **CGenFF 4.6** and the **CHARMM36 ions** (CHARMM TIP3P and ions with their
  NBFIX), from the CHARMM36 toppar of July 2024, as the `cgenff` and
  `charmm36_ions` models of the database. A CHARMM parser reads them:
  Urey-Bradley angles, multi-term dihedrals, wildcard dihedrals and
  impropers, special 1-4 LJ, NBFIX pairs. The LAMMPS writer writes these
  forms (`angle_style charmm`, one dihedral type per cosine term, pair
  lines with the 1-4 LJ) and the reader reads them back. Energies
  cross-checked against ParmEd/OpenMM to 1e-4 kcal/mol.
- `cemd.build.cgenff.cgenff_molecule(smiles)`: an organic molecule typed
  and parametrized with CGenFF, with additive group charges, for alkanes,
  carboxylates, esters and ethers. Bonded terms missing from CGenFF are
  taken by analogy and listed in `system.cgenff_analogies`.
- `AtomicSystem.types_without_mass()`: the atom types whose mass is
  unknown. Writing a LAMMPS data file warns about them, since 1.0 is
  written for them.
- INTERFACE FF, CVFF file: the `#equivalence` table is read and resolved at
  lookup time (LJ, bonds, angles, torsions, impropers), so the types that
  borrow the parameters of another one are complete: `ayt1`/`ayt2` (Al
  defects of the silicate sheet), `oc24` (surface O of silica), `oy2`-`oy9`,
  and the organic CVFF types (`c2`, `c3`, ...).
- `iff.toml`: siloxide groups of silica (`si_silica_siloxide` +0.725,
  `o_silica_siloxide` -0.9) and their Na+ counter-ion (`na_silica`), with
  bonds and angles (Emami 2014).
- `set_topology("iff_silica")` / `IFF_SILICA_RULES`: types and bonds silica
  for `iff.toml` from its elements, ionized surfaces included. Checked atom
  by atom against the IFF 1.5 silica database (8 models, Q2 to Q4, 0 to 50 %
  ionization): types, charges, bond and angle counts all match.
- `AtomicSystem.to_ovito()`: an OVITO pipeline of the system, to render
  images from a script. It carries the cell and its origin, the bonds of the
  topology (half-bonds across cell faces), the type labels drawn with the
  radius and color of their element, and the `Charge`, `Element` and
  `Molecule Identifier` properties. Needs the `ovito` module, which stays
  optional.
- GUI, Types View Manager: a **Style** menu -- *Ball and stick* (atoms at
  0.3 x their van der Waals radius, with bonds), *Space filling* (full
  radius, no bonds, and no bond search). The per-type radii are behind
  *Edit radii per type*: a type takes by default the radius of the element
  its mass identifies (`Ow` gets O's 1.52 Å, where an unknown name used to
  get 1.0).

### Changed

- GUI: atoms are drawn as spheres sized in Å in the scene (GPU impostors),
  not as points sized in pixels. They keep their proportions at any zoom,
  so nothing has to be retuned each time the camera moves, and the *Atom
  Scale* slider, there for that, is gone: a type drawn larger or smaller is
  a matter of its radius.
  Faster too: 500 000 atoms alone draw in ~30 ms a frame instead of ~180;
  with their bonds, a still frame of a 500 000-atom C-S-H takes 134 ms
  instead of 220. Selection halos now fit each atom instead of all taking
  the largest one.
- GUI: switching tabs no longer rebuilds the incoming view (bond search
  included) nor resets its camera: each tab keeps its view, and only
  catches up with display settings changed meanwhile. 3.1 s -> 0.4 s for
  500 000 atoms.
- GUI: a click selects the atom drawn under the mouse, the one in front,
  by a ray cast against the spheres as drawn: 0.9 s -> 0.15 s for 500 000
  atoms. It selects on release, and only if the mouse did not move, so
  starting a rotation no longer selects an atom or clears the selection.
- GUI: the view is drawn once per update instead of after every actor
  added or removed (13 renders to open a structure, now 4).
- GUI: bonds are drawn as cylinders sized in Å (GPU impostors, like the
  atoms) at every system size. They were tubes up to 8000 bonds, then
  lines sized in pixels that thickened or thinned against the atoms with
  the zoom. 750 000 bonds draw in ~50 ms a frame instead of ~130.
- GUI: the bond search runs one neighbour search per rule, among the atoms
  of its two types and with its own cutoff, on every core: 1.7 s -> 0.4 s
  for 500 000 atoms, the same bonds. A 500 000-atom C-S-H opens in 2.3 s
  instead of 4.7, and takes 170 MB less memory.
- `AtomicSystem.total_mass` (and `density`) counts the atoms once: it
  rebuilt the list of types once per type.

### Fixed

- GUI: *Reset* in the Types View Manager read the default radii from a path
  that does not exist and set every radius to 1.0 Å.
- GUI: the desktop launcher (and any start without an activated conda
  environment) failed on "Could not find the Qt platform plugin" when the
  environment also holds Qt 5, whose `qt.conf` sits next to `python`.
- LAMMPS writer: CHARMM dihedrals (`dihedral_style charmm`) were written
  with their phase as +1/-1, which LAMMPS reads in degrees: a phase of 180°
  was written -1°. It is now written 0 or 180. Data files written by
  earlier versions are still read correctly.
- `set_ff_from_database` left at 1.0 the mass of atom types whose name is
  not an element symbol (`o_silica_siloxide`, ...) when the system did not
  already have it, as for a template without masses: no database carries
  per-type masses, and 1.0 was written in the `Masses` section. They now
  take the mass of their element; a mass already set is kept.
- Packmol 21.2 stopped the solution and glass builders (return code 171):
  they asked for `center` on molecules that are not fixed, which Packmol now
  rejects and earlier versions ignored. When Packmol writes no output, the
  error now quotes Packmol's own error lines, and names the version problem
  for an input with `pbc` (Packmol >= 20.15 is needed).
- CIF files whose axes are reindexed after refinement by an odd permutation
  (the "Axes reindexed with mapping [0, 2, 1]" warning, as for
  `tob11a_hamid.cif`): the atoms came out one cell below the box along c
  (z from -20.8 to 0 for a box from 0 to 22.8 Å). They are now inside it.
  `CSHBuilder` was not affected: it wraps the atoms back into the box.
- `set_charges` (and so `set_ff_from_database`) reset the per-atom charges of
  every type to one stored value per type, not only those of the types being
  set: atoms of one type with different charges (IFF O next to an Al defect,
  EEM charges) were overwritten.
- INTERFACE FF, CVFF file: the charge read from the type comment is kept only
  when the comment gives one value; environment-dependent ones (`oy1`, `sc4`,
  `oc24`, ...) and lists (`ay1`) are now `None` instead of 0.0 or the first
  value. Hydrogens without LJ (`ha1`, `hop`, `h*`, ...) are kept with
  epsilon 0 instead of being reported missing.
- INTERFACE FF, CHARMM file: types missing from the mass table (`AY1`, `AY2`,
  `AYT1`, `AYT2`, `AC1`, ...) had mass 0, which `set_ff_from_database`
  rejects; they now take their element's mass.

### Results to redo

Results from earlier versions are wrong in these cases:

- **INTERFACE FF systems written with the CHARMM file
  (`charmm27_interface_v1_5.prm`)**: the 272 dihedrals with a phase of 180°
  were written with a phase of -1°, which flips the sign of their torsion
  term. Write the data file again.
- **LAMMPS data files with a mass of 1.0 in their `Masses` section** for a
  type that is not hydrogen: that type's mass was never set. Assign the
  force field again and write the data file again; the dynamics, and
  anything computed from it (diffusion, densities over time), are wrong.
- **Systems read from a CIF with the "Axes reindexed" warning**, since
  0.2.0, and then split or solvated (`Splitter`, Packmol regions) or
  analysed by position along c: their atoms lay below the box. Read the
  CIF again. `SurfaceBuilder` works from the CIF's own structure and was
  not affected. LAMMPS itself maps the atoms back into a periodic box, so
  a data file written straight from the CIF is right.
- **Systems typed with `iff_cvff` types whose charges were taken from the
  database**: `oy*`, `sc4`, `oc24`, `hoy`, `na+`, `ce1`, `oe1`, `he1` were
  given 0.0. Set the charges from the topology or the typing rules.
- **Systems mixing per-atom charges within a type** (EEM/ReaxFF charges,
  hand-set charges) passed through `set_ff_from_database` or `set_charges`:
  check that their charges were not flattened.

## 0.3.0 — 2026-11-13

### Breaking changes

- Force-field models renamed after their paper: `cshff_duque` -> `duque2018`,
  `sperinck` -> `sadat2016`, `wang2008` -> `wang2009`.
- Cross pairs missing from the database are mixed by the rule each model
  declares (`mixing` in its TOML), not always Lorentz-Berthelot; pairs of
  pair-specific models (`raiteri2015`, `solcon`, `freitas2015`, ...) left
  unlisted stay Coulomb only. `apply_pair_mixing_rules()` defaults to
  `rule=None` accordingly; pass `rule=` to keep the 0.2.0 behaviour.
- Builders return a new system and leave their input unchanged:
  `Splitter.split()` no longer cuts in place, `CSHBuilder.from_system()` copies.
- `density_profile`, `density_map`, `compute_rdf`, `minmax_position` and
  `write_dcd` take `start`/`stop`/`step` as a Python slice; `end` and `skip`
  are gone.
- `Splitter.repair_report` no longer has `skipped`; `msd_profile` returns
  `None` as third result unless `coords_var=True`.

### Results to redo

Results from earlier versions are wrong in these cases:

- **C-S-H typed with `CSHFF_RULES` since 2026-09-01**: Ca/Cw was decided by
  the nearest water and mistyped 26-50 % of the Cw. Ca/Cw are now typed by
  position in the layer (`LayerRule`). Retype.
- **Systems typed with `cshff2014`**: the o/ob charges were swapped. Reassign
  the charges.
- **Triclinic or monoclinic CIFs**: atoms were placed in the wrong Cartesian
  frame (up to a quarter of a cell in kaolinite). Read them again.
- **`msd_profile` with several blocks**: only the first block was used.
  Recompute.
- **`density_map` / `minmax_position` with the default range** dropped the
  last frame.

### Fixed

- Force-field database checked against the source papers: `spc_fw` (water O
  never loaded), `raiteri2015` (O-H bond stored as Ow-Ow), `clayff` (Mg sigma,
  missing `ohs` LJ), `iff` (silanol/aluminol terms, swapped silica charges),
  `sadat2016` (SPC/Fw twice too stiff), `tip4p_ew` (TIP4P charges),
  `cshff2014` (charges), `solcon` (replaced by Armstrong et al. 2023).
- Pair parameters of types from two different models are no longer taken from
  an unrelated model by short name (`clayff.cao`-`clayff.o*` got raiteri2015's
  Ca-Ow); a cross term comes only from a model both types belong to.
- C-A-S-H: `to_cash()` finds bridging Si locally, so it works on relaxed,
  buckled sheets; it no longer creates Al-O-Al across the interlayer, spreads
  Al at random over the replicas, and accepts a C-S-H straight from `build()`.
- `analyze_silicates`: mean chain length follows Richardson's formula with
  bridging Al (new `"Q2(1Al)"` entry).
- `set_type2atoms` / `substitute_atoms` update the labels of the bonds and
  angles around retyped atoms, and keep the new type's mass and charge (a Si
  turned Al had the mass of H).
- PDB: bond types from CONECT were shifted by one (every Packmol output);
  files over 9 999 atoms are read and written (hybrid-36).
- LAMMPS data: mixed bond styles written and read in hybrid form;
  "PairIJ Coeffs" read correctly; mixed-length coefficient lines read.
- `SurfaceBuilder` handles partially occupied sites (majority species), no
  longer cuts a stale cached crystal after edits, and refuses an edited
  crystal or a slab.
- GUI builder: H2O/Si was 0 for a C-S-H straight from the builder.

### Added

- Force-field models `clayff_moh` (Cygan 2021), `afff` (AFt/AFm/C3A, Honorio
  2020), `freitas2015` (clinker, CAS glasses), `madrid2019` (Zeron 2019),
  `joung2008` (alkali and halide ions), `duque2018`; `iff` gains silica,
  calcium sulfates, portlandite and tobermorite 14 A. Morse bonds
  (`[bond.morse]`); `category` and `mixing` in every `[model]`.
- `CSHBuilder.to_cash(al_si=..., compensation="OH", seed=...)`.
- `AtomicSystem.substitute_atoms()`: random isomorphic substitution,
  respecting Loewenstein's rule.
- `analyze_coordination()`: cation coordination distribution, to compare with
  27Al NMR.
- `LayerRule` for typing by position in a lamellar solid.
- `Splitter(repair=True)` rebuilds severed bonds by hydrolysis (silanols,
  Ca-OH) with typed caps, and reports what it did; `Splitter.describe_cut()`
  and `best_in_scan()`.
- `msd_profile(edges=...)` for explicit, uneven bins.
- Packmol runs can be cancelled (`run_packmol(cancel=...)`,
  `cancel_packmol_on`).
- Docs: tutorials "From C-S-H to C-A-S-H" and "Kaolinite with ClayFF-MOH",
  a visualisation page, API pages for `cemd.topology` and `cemd.forcefield`;
  force-field tables generated from the database.

### Performance

- `set_topology` on 24 000 atoms: 70 s -> 1 s (5 s on 120 000).
- `set_types` 100x, `guess_connections` 7x, PDB writing 10x and LAMMPS data
  writing 9x faster.
- `msd_profile` memory no longer grows with the trajectory (3 TB -> a few
  hundred MB on 300 000 frames), and it runs about 20x faster.

### GUI

- Split dialog: live 3D preview of the cut and the bonds it severs, a scan of
  every position that opens on the best cut, and the three cut modes (plane,
  repaired, molecules kept whole).
- Long builds (solution, glass, liquid layer, droplet, channel, surface
  search) run in the background with a Cancel button that stops Packmol.
- Systems over 100 000 atoms stay fluid while rotating (about 3x faster);
  faster atom table and selection.
- Unsaved tabs are marked and saving is offered on close or quit; atom
  translation and deletion can be undone; closing a tab frees its memory.
- Fixes: table edits now reach the 3D view, glass tabs no longer save to a
  stray file, settings are no longer reset on close, deleted bond rules stay
  deleted, slider clicks and wheel apply, and more.
- `PySide6-Qlementine` 1.5.1.0 (stable) replaces 1.4.3.0rc7.

## 0.2.0 — 2026-10-05

### Breaking changes

- Force-field entries are keyed by the database file name: `clayff.st`,
  `cshff2014.si`, `spc.ospc`. The model prefix is case-insensitive, so
  `ClayFF.st` and `SPC.ospc` still work. Two kinds of type name changed:
  ClayFF's `h_star` / `o_star` are now `h*` / `o*`, and the CSHFF types
  dropped their suffix (`si_cshff2014` → `si`).
- `AtomicSystem.write(path, **kwargs)` passes its keyword arguments straight
  to the writer chosen by the extension. An argument that writer does not
  know raises `TypeError`, and the PDB writer takes none.
- `dask` is no longer a dependency.

### Added

- `AtomicSystem.neutralize_charge()` spreads the excess charge over every
  atom, or over chosen types with relative weights. `set_charges` and
  `set_ff_from_database` warn when the system is left charged.
- `Splitter(keep_molecules=True)` moves whole covalent units instead of a
  half-space, so opening a pore in a disordered solid breaks no covalent
  bond. `coordinate=None` picks the cut that breaks the fewest bonds and
  then the fewest ionic contacts (`ionic_dict`, `best_coordinate`,
  `count_broken_ionic`).
- `com(..., unwrap=True)` and `shift2com(..., unwrap=True)` make the
  reference group whole across the periodic boundaries before taking its
  centre of mass. Use it for a slab the boundary cuts through. Without it,
  that slab's centre lands in the middle of the pore.
- `.lmp` is accepted as a LAMMPS data file extension by `write`.
- The element mass table now runs up to bismuth, plus Th, Pa and U.

### Fixed

- A force-field key written with the display name (`SPC.ospc`,
  `CSHFF2014.ca`) silently took the mass and charge of another model that
  defines a type with the same short name (IFF-CVFF, ClayFF).
- `density_profile` could return different profiles for two identical calls:
  the frames were counted by threads sharing one trajectory reader. It now
  reads the trajectory once, for all types together, and is faster.
- `density_map` no longer keeps every position in memory until the end.
- Analyses run on a trajectory without a periodic box raise a clear
  `ValueError` instead of a `TypeError`, or of an `inf` RDF.
- `analyze_silicates` reported H2O/Si = 0: its hydrogen selection missed
  water hydrogens, and a bare `except` hid the error. The other bare
  `except` clauses in the package are gone too.
- LAMMPS data files store charges with 10 decimals. With 6, rounding left a
  neutralised system about 1e-3 e off neutral.
- CIF/pymatgen import: a reindexed cell (a, b, c reordered) mirrored or
  distorted the structure. The lattice and the fractional coordinates are
  now permuted together.
- `tcf.bondcorr` counted each atom paired with itself when both types are
  the same, so an Ow–Ow curve plateaued about 0.16 too high instead of
  decaying. It also ignored `nblocks`, and a `corrlength` too long for the
  trajectory raised `IndexError` instead of `ValueError`. The box is now
  read at every frame, which matters in NPT.
- `velocity_profile` returned noise: speeds were paired with the wrong
  atoms, and a list of types selected nothing. It now returns the mean speed
  `|v|` per z bin, and accepts a string or a list of types.
- `mean_pos` returned x, y, z as object columns and failed when called twice
  on the same universe. `minmax_position` raised `UnboundLocalError` for an
  unknown axis instead of `ValueError`.
- `AtomicSystem.copy()` lost the `.box` attribute.
- `set_ff_from_database` dropped stale bond and angle keys when atoms are
  re-typed, and no longer warns about missing class2 cross-terms for class1
  force fields such as ClayFF.
- Element guessing from GROMOS and CHARMM type names: `CL`, `BR`, `FE`, `SI`
  and `NA+` were read as one-letter elements.
- C-S-H builder: the Packmol tolerance adapts to each interlayer's packing
  density. A full Ca/Si 1.2–1.7 sweep goes from about 10 min with Packmol
  warnings to 3 min without. The periodic seam is moved into a dense
  silicate sheet.
- ClayFF/CSHFF typing rules: the Si–O and Al–O cutoffs for bridging and
  non-bridging oxygens went from 1.85 to 2.0 Å, so stretched bonds are
  still detected.

### GUI

- Undo now covers the type and connectivity managers, neutralisation and
  type guessing.
- Tooltips are readable with the dark theme.
