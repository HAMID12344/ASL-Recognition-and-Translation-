import unittest

from app.translation import apply_sign


class ApplySignTests(unittest.TestCase):
    def test_letters_build_text(self):
        self.assertEqual(apply_sign(apply_sign("", "H"), "I"), "HI")

    def test_space_is_only_added_after_text(self):
        self.assertEqual(apply_sign("", "space"), "")
        self.assertEqual(apply_sign("HELLO", "space"), "HELLO ")
        self.assertEqual(apply_sign("HELLO ", "space"), "HELLO ")

    def test_delete_removes_one_character_and_nothing_is_ignored(self):
        self.assertEqual(apply_sign("HELLO", "del"), "HELL")
        self.assertEqual(apply_sign("", "del"), "")
        self.assertEqual(apply_sign("HELLO", "nothing"), "HELLO")

    def test_unknown_class_is_rejected(self):
        with self.assertRaises(ValueError):
            apply_sign("HELLO", "?")


if __name__ == "__main__":
    unittest.main()
