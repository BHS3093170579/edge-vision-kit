"""界面冒烟：用 AppTest 起一次页面，确认没有异常、控件齐全。

    python -m tests.test_web
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # streamlit 版本太旧
    AppTest = None  # type: ignore


@unittest.skipIf(AppTest is None, "streamlit 未安装或版本过低")
class TestWeb(unittest.TestCase):
    def test_page_renders(self) -> None:
        at = AppTest.from_file(str(ROOT / "web" / "app.py"), default_timeout=120)
        at.run()
        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertTrue(at.title)
        self.assertIn("Edge Vision Kit", at.title[0].value)
        self.assertTrue(any(b.label == "开始处理" for b in at.button))

    def test_controls_present(self) -> None:
        at = AppTest.from_file(str(ROOT / "web" / "app.py"), default_timeout=120)
        at.run()
        labels = [c.label for c in at.checkbox]
        self.assertIn("数量阈值", labels)
        self.assertIn("区域停留", labels)


if __name__ == "__main__":
    unittest.main(verbosity=2)
