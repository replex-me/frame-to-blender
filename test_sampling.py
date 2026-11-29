import tempfile
import unittest
from pathlib import Path

from dance import observations, pagefile, write


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        (self.run / "pages").mkdir()
        self.job = dict(frames=3, stride=2, size=[100, 100])
        self.record(0)
        self.record(2)

    def record(self, i, **fields):
        write(
            pagefile(self.run, i),
            dict(frame=i, actors={"0": {"9": [10 + i, 10, "visible"]}}, **fields),
        )

    def test_interpolation_keeps_direct_coverage(self):
        pages, direct = observations(self.job, self.run)
        self.assertEqual(direct, [0, 2])
        self.assertTrue(pages[1]["interpolated"])
        self.assertEqual(pages[1]["actors"]["0"]["9"][0], 11)

    def test_cut_requires_intermediate_read(self):
        self.record(2, cut=True)
        with self.assertRaises(ValueError):
            observations(self.job, self.run)
        self.record(1)
        self.assertEqual(observations(self.job, self.run)[1], [0, 1, 2])

    def test_full_read_cannot_skip(self):
        with self.assertRaises(ValueError):
            observations(dict(self.job, stride=1), self.run)
