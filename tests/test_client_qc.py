import io
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import client_qc


class ClientQCPrintTests(unittest.TestCase):
    def test_prints_full_filename_without_truncation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            long_name = "very_long_filename_for_printing_output_" + "x" * 40 + ".bvh"
            path = os.path.join(tmpdir, long_name)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("dummy")

            stdout = io.StringIO()
            row = {c: "" for c in client_qc.COLS + client_qc.EXTRA_COLS}
            row["Overall Passed"] = "PASS"
            with patch.object(client_qc, "evaluate", return_value=row), \
                 patch.object(sys, "argv", ["client_qc.py", path, "-o", os.path.join(tmpdir, "out.csv")]), \
                 patch("sys.stdout", stdout):
                with self.assertRaises(SystemExit) as exc:
                    client_qc.main()

            self.assertEqual(exc.exception.code, 0)
            output = stdout.getvalue()
            self.assertIn(path, output)


if __name__ == "__main__":
    unittest.main()
