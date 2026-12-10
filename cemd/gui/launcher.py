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
"""The ``cemd-gui`` command, and the desktop launcher it can install.

pip cannot add an entry to the applications menu: a wheel runs no code
when it is installed. So the launcher is installed by a command run once
afterwards, ``cemd-gui --install-launcher``, and removed by
``cemd-gui --uninstall-launcher``.

The launcher starts ``<this python> -m cemd.gui`` by its absolute path.
A launcher started from the menu gets no activated conda or virtual
environment, so a bare ``cemd-gui`` would not be found there, or would
be another environment's. Reinstall the launcher after moving to another
environment.

This module imports nothing from Qt at the top: ``cemd-gui`` is installed
even without the ``gui`` extra, and has to be able to say so.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

APP_ID = "cemd"
APP_NAME = "CEMD"
COMMENT = "Atomistic models of cements, clays, carbonates and oxide glasses, for LAMMPS"
ICON_SVG = Path(__file__).parent / "icons" / "cemd.svg"


def _python() -> Path:
    """The interpreter to run, without a console window on Windows."""
    exe = Path(sys.executable)
    if sys.platform == "win32":
        pythonw = exe.with_name("pythonw.exe")
        if pythonw.exists():
            return pythonw
    return exe


def _render_icon(dest: Path, fmt: str, size: int = 256) -> bool:
    """Render the SVG icon to a bitmap format with Qt. False if Qt cannot."""
    try:
        from PySide6 import QtGui, QtSvg
    except ImportError:
        return False
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication([])  # noqa: F841
    image = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QtGui.QPainter(image)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    QtSvg.QSvgRenderer(str(ICON_SVG)).render(painter)
    painter.end()
    dest.parent.mkdir(parents=True, exist_ok=True)
    return image.save(str(dest), fmt)


# -- Linux ----------------------------------------------------------------


def _xdg_data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def _linux_paths() -> tuple[Path, Path]:
    data = _xdg_data_home()
    return (
        data / "applications" / f"{APP_ID}.desktop",
        data / "icons" / "hicolor" / "scalable" / "apps" / f"{APP_ID}.svg",
    )


def _install_linux() -> list[Path]:
    desktop, icon = _linux_paths()
    icon.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ICON_SVG, icon)
    desktop.parent.mkdir(parents=True, exist_ok=True)
    # StartupWMClass and the Wayland app id (set by main_window.main with
    # setDesktopFileName) tie the running window to this entry, so the
    # dock shows the CEMD icon rather than a generic one.
    desktop.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={APP_NAME}\n"
        f"Comment={COMMENT}\n"
        f'Exec="{_python()}" -m cemd.gui\n'
        f"Icon={icon}\n"
        "Terminal=false\n"
        "Categories=Science;Chemistry;Physics;\n"
        "Keywords=molecular dynamics;LAMMPS;cement;clay;glass;\n"
        f"StartupWMClass={APP_ID}\n"
        "StartupNotify=true\n",
        encoding="utf-8",
    )
    desktop.chmod(0o755)
    if shutil.which("update-desktop-database"):
        subprocess.run(
            ["update-desktop-database", str(desktop.parent)],
            check=False,
            capture_output=True,
        )
    return [desktop, icon]


def _uninstall_linux() -> list[Path]:
    return [p for p in _linux_paths() if _unlink(p)]


# -- Windows --------------------------------------------------------------


def _windows_paths() -> tuple[Path, Path]:
    appdata = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    return (
        appdata
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
        / f"{APP_NAME}.lnk",
        local / APP_ID / f"{APP_ID}.ico",
    )


def _install_windows() -> list[Path]:
    shortcut, icon = _windows_paths()
    has_icon = _render_icon(icon, "ICO")
    shortcut.parent.mkdir(parents=True, exist_ok=True)

    def ps(s: object) -> str:
        return "'" + str(s).replace("'", "''") + "'"

    script = (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut("
        f"{ps(shortcut)});"
        f"$s.TargetPath = {ps(_python())};"
        "$s.Arguments = '-m cemd.gui';"
        f"$s.WorkingDirectory = {ps(Path.home())};"
        f"$s.Description = {ps(COMMENT)};"
        + (f"$s.IconLocation = {ps(icon)};" if has_icon else "")
        + "$s.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        check=True,
    )
    return [shortcut] + ([icon] if has_icon else [])


def _uninstall_windows() -> list[Path]:
    shortcut, icon = _windows_paths()
    removed = [p for p in (shortcut, icon) if _unlink(p)]
    _rmdir_if_empty(icon.parent)
    return removed


# -- macOS ----------------------------------------------------------------


def _macos_app() -> Path:
    return Path.home() / "Applications" / f"{APP_NAME}.app"


def _install_macos() -> list[Path]:
    app = _macos_app()
    if app.exists():
        shutil.rmtree(app)
    macos = app / "Contents" / "MacOS"
    macos.mkdir(parents=True)
    runner = macos / APP_NAME
    runner.write_text(
        f'#!/bin/sh\nexec "{_python()}" -m cemd.gui "$@"\n', encoding="utf-8"
    )
    runner.chmod(0o755)
    has_icon = _render_icon(
        app / "Contents" / "Resources" / f"{APP_ID}.icns", "ICNS", 512
    )
    (app / "Contents" / "Info.plist").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>\n'
        f"<key>CFBundleName</key><string>{APP_NAME}</string>\n"
        f"<key>CFBundleExecutable</key><string>{APP_NAME}</string>\n"
        "<key>CFBundleIdentifier</key><string>org.cemd.gui</string>\n"
        "<key>CFBundlePackageType</key><string>APPL</string>\n"
        + (
            f"<key>CFBundleIconFile</key><string>{APP_ID}.icns</string>\n"
            if has_icon
            else ""
        )
        + "</dict></plist>\n",
        encoding="utf-8",
    )
    return [app]


def _uninstall_macos() -> list[Path]:
    app = _macos_app()
    if app.exists():
        shutil.rmtree(app)
        return [app]
    return []


# -- Helpers and command --------------------------------------------------


def _unlink(path: Path) -> bool:
    if path.exists():
        path.unlink()
        return True
    return False


def _rmdir_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def install_launcher() -> list[Path]:
    """Add CEMD, with its icon, to the system's applications menu.

    Returns the files written. Linux: a ``.desktop`` entry and the icon
    under ``~/.local/share``. Windows: a Start menu shortcut. macOS: a
    ``CEMD.app`` in ``~/Applications``.
    """
    if sys.platform == "win32":
        return _install_windows()
    if sys.platform == "darwin":
        return _install_macos()
    return _install_linux()


def uninstall_launcher() -> list[Path]:
    """Remove what :func:`install_launcher` wrote. Returns the files removed."""
    if sys.platform == "win32":
        return _uninstall_windows()
    if sys.platform == "darwin":
        return _uninstall_macos()
    return _uninstall_linux()


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``cemd-gui`` command."""
    parser = argparse.ArgumentParser(
        prog="cemd-gui", description="Open the CEMD graphical interface."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--install-launcher",
        action="store_true",
        help="add CEMD, with its icon, to the applications menu, then exit",
    )
    group.add_argument(
        "--uninstall-launcher",
        action="store_true",
        help="remove the launcher added by --install-launcher, then exit",
    )
    args, qt_args = parser.parse_known_args(argv)

    if args.install_launcher:
        for path in install_launcher():
            print(f"written: {path}")
        print(f"{APP_NAME} is now in the applications menu.")
        return 0
    if args.uninstall_launcher:
        removed = uninstall_launcher()
        for path in removed:
            print(f"removed: {path}")
        if not removed:
            print("no launcher was installed.")
        return 0

    try:
        from cemd.gui.main_window import main as gui_main
    except ModuleNotFoundError as err:
        if err.name and err.name.split(".")[0] in {
            "PySide6",
            "PySide6Qlementine",
            "pyvista",
            "pyvistaqt",
            "vtk",
        }:
            print(
                f"The graphical interface needs the gui extra ({err.name} is "
                "missing):\n\n    pip install 'cemd[gui]'",
                file=sys.stderr,
            )
            return 1
        raise
    return gui_main([sys.argv[0], *qt_args])
