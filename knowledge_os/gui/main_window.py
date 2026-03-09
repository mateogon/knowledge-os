from __future__ import annotations

from pathlib import Path

from knowledge_os.config import Settings
from knowledge_os.services.catalog_service import CatalogService
from knowledge_os.services.chunk_service import ChunkService
from knowledge_os.services.embedding_service import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SEARCH_MAX_RESULTS,
    DEFAULT_SEARCH_SCORE_THRESHOLD,
    EmbeddingService,
)
from knowledge_os.services.import_service import ImportService

try:
    from PyQt6.QtCore import QObject, QThread
    from PyQt6.QtCore import pyqtSignal as Signal
    from PyQt6.QtWidgets import (
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QPushButton,
        QSplitter,
        QTreeWidget,
        QTreeWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError:  # pragma: no cover
    def _missing_signal(*args, **kwargs):
        return None

    QObject = object  # type: ignore[assignment]
    QThread = object  # type: ignore[assignment]
    Signal = _missing_signal  # type: ignore[misc,assignment]


class ImportWorker(QObject):
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, settings: Settings, source_path: str) -> None:
        super().__init__()
        self.settings = settings
        self.source_path = source_path

    def run(self) -> None:
        try:
            importer = ImportService(self.settings)
            chunker = ChunkService(self.settings)
            embedder = EmbeddingService(self.settings)

            imported = importer.import_source(self.source_path)
            chunker.chunk_book(imported.book_id, target_tokens=220, overlap_tokens=40)
            embedder.embed_book(imported.book_id, model_name=DEFAULT_EMBEDDING_MODEL, batch_size=8)
            self.finished.emit(imported.to_dict())
        except Exception as exc:  # pragma: no cover - GUI path
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.catalog = CatalogService(settings)
        self.embedding_service = EmbeddingService(settings)
        self._threads: list[QThread] = []

        self.setWindowTitle("Knowledge OS")
        self.resize(1320, 860)
        self._build_ui()
        self._apply_styles()
        self.refresh_library()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        header_layout = QHBoxLayout()
        self.import_button = QPushButton("Import File")
        self.import_button.clicked.connect(self.handle_import)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh_library)
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("statusLabel")
        header_layout.addWidget(self.import_button)
        header_layout.addWidget(self.refresh_button)
        header_layout.addStretch(1)
        header_layout.addWidget(self.status_label)

        splitter = QSplitter()

        library_panel = QWidget()
        library_layout = QVBoxLayout(library_panel)
        library_layout.setContentsMargins(0, 0, 0, 0)
        library_layout.setSpacing(10)
        library_layout.addWidget(QLabel("Library"))
        self.book_tree = QTreeWidget()
        self.book_tree.setHeaderHidden(True)
        self.book_tree.currentItemChanged.connect(self.render_selected_book)
        library_layout.addWidget(self.book_tree)

        search_panel = QWidget()
        search_layout = QVBoxLayout(search_panel)
        search_layout.setContentsMargins(0, 0, 0, 0)
        search_layout.setSpacing(12)

        search_header = QGridLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search ideas, terms, or concepts")
        self.search_input.returnPressed.connect(self.handle_search)
        self.search_selected_button = QPushButton("Search Selected Book")
        self.search_selected_button.clicked.connect(self.handle_search_selected)
        self.search_all_button = QPushButton("Search Whole Library")
        self.search_all_button.clicked.connect(self.handle_search_all)
        search_header.addWidget(QLabel("Search"), 0, 0)
        search_header.addWidget(self.search_input, 1, 0, 1, 2)
        search_header.addWidget(self.search_selected_button, 2, 0)
        search_header.addWidget(self.search_all_button, 2, 1)

        self.book_detail = QPlainTextEdit()
        self.book_detail.setReadOnly(True)
        self.book_detail.setPlaceholderText("Select a book to inspect metadata.")

        self.results_view = QPlainTextEdit()
        self.results_view.setReadOnly(True)
        self.results_view.setPlaceholderText("Search results will appear here.")

        search_layout.addLayout(search_header)
        search_layout.addWidget(QLabel("Book Detail"))
        search_layout.addWidget(self.book_detail, stretch=1)
        search_layout.addWidget(QLabel("Semantic Search Results"))
        search_layout.addWidget(self.results_view, stretch=2)

        splitter.addWidget(library_panel)
        splitter.addWidget(search_panel)
        splitter.setSizes([360, 900])

        layout.addLayout(header_layout)
        layout.addWidget(splitter)
        self.setCentralWidget(root)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #f3efe6;
                color: #1f1a17;
                font-family: "Segoe UI";
                font-size: 14px;
            }
            QLabel {
                font-weight: 600;
                color: #5a3d2b;
            }
            QTreeWidget, QPlainTextEdit, QLineEdit {
                background: #fffaf2;
                border: 1px solid #d6c3a6;
                border-radius: 14px;
                padding: 10px;
                selection-background-color: #be6a3c;
                selection-color: white;
            }
            QPushButton {
                background: #be6a3c;
                color: white;
                border: none;
                border-radius: 14px;
                padding: 10px 16px;
                font-weight: 700;
            }
            QPushButton:hover {
                background: #a7562a;
            }
            #statusLabel {
                color: #7a6a5e;
                font-weight: 500;
            }
            """
        )

    def refresh_library(self) -> None:
        self.book_tree.clear()
        root_books = QTreeWidgetItem(["Books"])
        root_documents = QTreeWidgetItem(["Documents"])
        self.book_tree.addTopLevelItem(root_books)
        self.book_tree.addTopLevelItem(root_documents)

        count = 0
        for book in self.catalog.list_books():
            parent = root_books if book.get("kind") == "book" else root_documents
            item = QTreeWidgetItem([f"{book['title']}  |  {book['author']}"])
            item.setData(0, 256, book)
            parent.addChild(item)
            count += 1

        root_books.setExpanded(True)
        root_documents.setExpanded(True)
        self.status_label.setText(f"{count} items")
        first_leaf = root_books.child(0) or root_documents.child(0)
        if first_leaf is not None:
            self.book_tree.setCurrentItem(first_leaf)

    def render_selected_book(self) -> None:
        item = self.book_tree.currentItem()
        if item is None:
            self.book_detail.clear()
            return
        book = item.data(0, 256)
        if not book:
            self.book_detail.clear()
            return
        self.book_detail.setPlainText(
            "\n".join(
                [
                    f"Kind: {book.get('kind', 'book')}",
                    f"Title: {book['title']}",
                    f"Author: {book['author']}",
                    f"Language: {book['language'] or 'Unknown'}",
                    f"Chapters: {book['chapters']}",
                    f"Status: {book['status']}",
                    f"Book ID: {book['book_id']}",
                ]
            )
        )

    def handle_import(self) -> None:
        source_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import File",
            str(Path.home()),
            "Documents (*.epub *.mobi *.azw3 *.txt *.md)",
        )
        if not source_path:
            return
        self.status_label.setText("Importing...")
        self.import_button.setEnabled(False)

        thread = QThread(self)
        worker = ImportWorker(self.settings, source_path)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(lambda payload: self._on_import_finished(thread, payload))
        worker.failed.connect(lambda message: self._on_import_failed(thread, message))
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        self._threads.append(thread)
        thread.start()

    def _on_import_finished(self, thread: QThread, payload: dict[str, object]) -> None:
        if thread in self._threads:
            self._threads.remove(thread)
        self.import_button.setEnabled(True)
        self.status_label.setText(f"Imported {payload.get('title', 'book')}")
        self.refresh_library()

    def _on_import_failed(self, thread: QThread, message: str) -> None:
        if thread in self._threads:
            self._threads.remove(thread)
        self.import_button.setEnabled(True)
        self.status_label.setText("Import failed")
        QMessageBox.critical(self, "Import Error", message)

    def handle_search(self) -> None:
        self.handle_search_selected()

    def handle_search_selected(self) -> None:
        item = self.book_tree.currentItem()
        if item is None:
            QMessageBox.information(self, "Search", "Select an item first.")
            return
        book = item.data(0, 256)
        if not book:
            QMessageBox.information(self, "Search", "Select a document item first.")
            return
        query = self.search_input.text().strip()
        if not query:
            return
        result = self.embedding_service.search_book(
            book_id=str(book["book_id"]),
            query=query,
            model_name=DEFAULT_EMBEDDING_MODEL,
            top_k=DEFAULT_SEARCH_MAX_RESULTS,
            min_score=DEFAULT_SEARCH_SCORE_THRESHOLD,
        )
        self._render_search_result(result)

    def handle_search_all(self) -> None:
        query = self.search_input.text().strip()
        if not query:
            return
        result = self.embedding_service.search_library(
            query=query,
            model_name=DEFAULT_EMBEDDING_MODEL,
            top_k=DEFAULT_SEARCH_MAX_RESULTS,
            min_score=DEFAULT_SEARCH_SCORE_THRESHOLD,
        )
        self._render_search_result(result)

    def _render_search_result(self, result: dict | object) -> None:
        hits = result.hits if hasattr(result, "hits") else result["hits"]
        if not hits:
            self.results_view.setPlainText("No results above the current relevance threshold.")
            return
        lines: list[str] = []
        for index, hit in enumerate(hits, start=1):
            score = float(hit.get("score", 0.0))
            lines.append(
                f"[{index}] score={score:.3f} {hit.get('book_id', '')} {hit['chapter_name']}"
            )
            lines.append(hit["text"])
            lines.append("")
        self.results_view.setPlainText("\n".join(lines).strip())
