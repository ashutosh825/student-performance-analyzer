import unittest
from streamlit.testing.v1 import AppTest
from model import ROOT


class AppTests(unittest.TestCase):
    def test_app_renders_and_predicts(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.slider), 5)
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 2)
        value = float(app.metric[0].value.split("/")[0])
        self.assertTrue(0 <= value <= 100)
        self.assertIn(app.metric[1].value, {"Excellent", "Good", "Average", "Needs Improvement"})


if __name__ == "__main__":
    unittest.main()
