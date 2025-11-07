import unittest

class TestApp(unittest.TestCase):
    def test_import(self):
        try:
            import app
        except ImportError:
            self.fail("Failed to import the Streamlit application.")

if __name__ == '__main__':
    unittest.main()
