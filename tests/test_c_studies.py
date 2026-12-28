"""Portable tools stay usable without any archived score."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tinghua import studies
from tinghua.model import Canvas
from tinghua.sheet import Sheet
from tinghua.studies import brushes


class Studies(TestCase):
    def test_no_bundled_works(self):
        self.assertEqual(studies.catalog(), [])
        root = Path(studies.__file__).parent
        self.assertFalse((root / "techniques" / "data").exists())
        self.assertFalse(any(root.rglob("*.gz")))

    def test_borrow_actions_without_registering_private_work(self):
        original = studies.catalog()
        c = Canvas(240, 120, pixels=(240, 120))
        xy = [25, 98, 112, 37, 212, 34]
        args = {
            "pen": (xy, 2, .6),
            "pencil": (xy, 2, [.7, .4], "hb"),
            "flat": ([30, 40, 180, 80], [4, 6], [.5, .8], [.5, .8, .8, .4], "395242"),
            "silk": (xy, 24, "395242", "close"),
            "blade": (xy, 3, "395242", "刮"),
            "shade": (xy, [6, 12, 8], 2, [.2, .6, .3], "side", (100, 105)),
        }
        self.assertEqual({r["name"] for r in studies.brush_catalog()}, set(args))
        rows = []
        for name, params in args.items():
            group = tuple(getattr(brushes, name)(c, name, "private", *params))
            self.assertTrue(group)
            rows.extend(group)
        with TemporaryDirectory() as folder, patch.dict(os.environ, TINGHUA_DEVICE="cpu"):
            path = Path(folder) / "private.th"
            work = Sheet.create(path, rows, canvas=c)
            work.reject(work.preview(rows[:-1]))
            again = Sheet.open(path)
            self.assertEqual(again.current.strokes, tuple(rows))
            extra = tuple(brushes.pen(c, "next", "private", [8, 8, 20, 10], 2, .7))
            again.accept(again.preview(again.current.strokes + extra))
            self.assertEqual(Sheet.open(path).current.strokes, tuple(rows) + extra)
        self.assertEqual(studies.catalog(), original)
