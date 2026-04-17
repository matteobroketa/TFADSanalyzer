"""Application entry point."""

import sys

from PySide6.QtWidgets import QApplication

from tfads.ui.main_window import MainWindow


def main():
    """Launch the TFADS-Analysis Desktop Application."""
    app = QApplication(sys.argv)
    app.setApplicationName("TFADS-Analysis")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("TFADS")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
