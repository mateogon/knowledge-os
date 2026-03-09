from __future__ import annotations

import sys

from knowledge_os.config import load_settings


def run() -> int:
    # Import torch before Qt to avoid Windows DLL init failures when
    # sentence-transformers gets loaded lazily from GUI actions.
    try:  # pragma: no cover - depends on local runtime
        import torch  # noqa: F401
    except Exception:
        pass

    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError as exc:
        raise RuntimeError(
            "PyQt6 no esta instalado. Instala requirements-gui.txt para usar la GUI."
        ) from exc

    from knowledge_os.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow(load_settings())
    window.show()
    return app.exec()
