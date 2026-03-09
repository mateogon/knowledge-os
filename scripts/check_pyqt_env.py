from __future__ import annotations

import os
import sys
import traceback


def main() -> None:
    print("executable:", sys.executable)
    print("version:", sys.version)
    print("PATH head:")
    for entry in os.environ.get("PATH", "").split(";")[:12]:
        print(" ", entry)
    try:
        import PyQt6  # noqa: F401

        print("PyQt6 import: ok")
        from PyQt6 import QtCore, QtWidgets

        print("QtCore:", QtCore.__file__)
        print("QtWidgets:", QtWidgets.__file__)
        qt_bin_path = QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.LibraryPath.BinariesPath)
        print("QLibraryInfo path:", qt_bin_path)
    except Exception as exc:
        print("PyQt6 import failed:", repr(exc))
        traceback.print_exc()


if __name__ == "__main__":
    main()
