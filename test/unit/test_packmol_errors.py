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
