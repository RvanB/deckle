import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication

from deckle.ui import theme


class ThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        self.app.setStyleSheet("")
        self.app.setPalette(QPalette())

    def test_every_theme_has_the_same_colours(self):
        roles = set(theme.THEMES[theme.DEFAULT])
        for name, colours in theme.THEMES.items():
            self.assertEqual(set(colours), roles, name)
            self.assertIn(name, theme.LABELS)

    def test_apply_sets_style_palette_and_stylesheet(self):
        for name in theme.THEMES:
            self.assertEqual(theme.apply(self.app, name), name)
            self.assertEqual(self.app.palette().color(QPalette.ColorRole.Window).name(),
                             theme.THEMES[name]["window"])
            sheet = self.app.styleSheet()
            self.assertNotIn("$", sheet)
            self.assertIn(theme.THEMES[name]["accent"], sheet)
            self.assertEqual(theme.color("warning"), theme.THEMES[name]["warning"])

    def test_unknown_name_falls_back_to_remembered_theme(self):
        settings = QSettings("Deckle", "Deckle")
        before = settings.value("theme")
        try:
            settings.setValue("theme", "light")
            self.assertEqual(theme.apply(self.app, "no such theme"), "light")
            settings.setValue("theme", "bogus")
            self.assertEqual(theme.remembered(), theme.DEFAULT)
        finally:
            if before is None:
                settings.remove("theme")
            else:
                settings.setValue("theme", before)


if __name__ == "__main__":
    unittest.main()
