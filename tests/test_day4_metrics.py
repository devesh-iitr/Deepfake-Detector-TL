import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from experiments.benchmark_day4 import labelled_files, summary


class MetricsTests(unittest.TestCase):
    def test_confusion(self):
        rows = [dict(truth=t, decision=d) for t, d in
                [('real','real'), ('real','fake'), ('fake','fake'), ('fake','real')]]
        self.assertEqual(summary(rows)["decided_only"]["f1"], 0.5)

    def test_coverage(self):
        rows = [dict(truth='fake', decision=d) for d in ('fake','no_face','inconclusive')]
        s = summary(rows)
        self.assertEqual(s["coverage"], 1/3)
        self.assertEqual(s["decided_only"]["recall"], 1)
        self.assertEqual(s["fake_detection_rate_all_fake_inputs"], 1/3)

    def test_no_decisions(self):
        self.assertIsNone(summary([dict(truth='real', decision='multiple_faces')])["decided_only"]["accuracy"])

    def test_duplicate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in ('real','fake'):
                (root/label).mkdir()
                (root/label/'image.jpg').write_bytes(b'same')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                list(labelled_files(root))

    def test_latency(self):
        rows = [dict(truth='real', decision='real', ms=x) for x in (2, 4, 10)]
        self.assertEqual(summary(rows)["median_warm_face_ms"], 4)
