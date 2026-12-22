import json
import unittest

from common import parse_calls


class ParseCallsTests(unittest.TestCase):
    def test_empty_list(self):
        self.assertEqual(parse_calls("[]"), [])

    def test_preserves_types(self):
        calls = [{"name": "f", "arguments": {"n": 5, "code": "5", "ok": True}}]
        self.assertEqual(parse_calls(json.dumps(calls)), calls)

    def test_fenced_json_is_rejected(self):
        calls = [{"name": "f", "arguments": {"n": 5}}]
        self.assertIsNone(parse_calls("```json\n" + json.dumps(calls) + "\n```"))

    def test_invalid_shapes_and_extra_prose(self):
        for value in ("invalid", "{}", '[{"name":"f","arguments":1}]', "text []"):
            with self.subTest(value=value):
                self.assertIsNone(parse_calls(value))


if __name__ == "__main__":
    unittest.main()

