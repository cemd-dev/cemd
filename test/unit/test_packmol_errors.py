"""The error raised when Packmol fails says why, when the cause is known."""

from unittest import mock

from cemd.build import _packmol


def test_failure_hint_quotes_packmol_and_flags_a_version_without_pbc(tmp_path):
    log = tmp_path / "packmol.log"
    log.write_text(" Packmol banner\n ERROR: Keyword not recognized: pbc\n")
    with mock.patch.object(_packmol, "packmol_version", return_value=(20, 14, 3)):
        hint = _packmol._packmol_failure_hint(log, uses_pbc=True)
    assert "Keyword not recognized: pbc" in hint
    assert "20.15.0" in hint and "20.14.3" in hint


def test_failure_hint_says_nothing_about_the_version_when_it_is_recent(tmp_path):
    log = tmp_path / "packmol.log"
    log.write_text("")
    with mock.patch.object(_packmol, "packmol_version", return_value=(21, 1, 0)):
        assert _packmol._packmol_failure_hint(log, uses_pbc=True) == ""


def test_center_is_written_only_with_fixed():
    # Packmol >= 21.2 rejects `center` without `fixed` (return code 171)
    free = _packmol.PackmolStructure("w.pdb", 3, center=True, inside_box=(0, 0, 0, 10, 10, 10))
    assert "center" not in free.to_input("w.pdb")
    fixed = _packmol.PackmolStructure("s.pdb", 1, center=True, fixed=(5, 5, 5, 0, 0, 0))
    assert "  center\n" in fixed.to_input("s.pdb")
