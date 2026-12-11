"""Guard against missing figures and stale generated LaTeX."""
import tempfile
import unittest
from pathlib import Path

from scripts.check_report_assets import validate


class ReportAssetsTests(unittest.TestCase):
    def test_detects_missing_and_stale_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'draft.md').write_text('![Example](chart.svg)\n', encoding='utf8')
            (root / 'baocao.tex').write_text('\\includegraphics{chart.pdf}\n', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'missing or invalid'):
                validate(root)
            (root / 'chart.svg').write_text('<svg/>', encoding='utf8')
            self.assertEqual(validate(root), 1)
            (root / 'baocao.tex').write_text('\\includegraphics{old.pdf}\n', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'figure mismatch'):
                validate(root)


if __name__ == '__main__':
    unittest.main()
