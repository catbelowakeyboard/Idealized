"""The .cmd launchers (Setup.cmd, Idealized.cmd): Windows line endings (with Unix ones cmd loses its labels:
"The system cannot find the batch label specified"), plain ASCII, and every goto / call :label defined."""
import re
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


class LauncherTest(unittest.TestCase):
    def test_every_launcher_is_crlf_ascii_with_its_labels(self):
        cmds = sorted(PROJECT.glob("*.cmd"))
        self.assertTrue(cmds)
        for p in cmds:
            raw = p.read_bytes()
            with self.subTest(p.name):
                self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"), "Unix line endings")
                text = raw.decode("ascii")
                labels = set(re.findall(r"(?m)^:(\w+)", text))
                used = set(re.findall(r"(?i)(?:goto|call) :(\w+)", text)) - {"eof"}
                self.assertEqual(used - labels, set(), "jumps to labels that are not there")


if __name__ == "__main__":
    unittest.main()
