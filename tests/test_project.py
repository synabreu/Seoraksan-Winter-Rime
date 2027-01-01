"""Run with python3 -m unittest discover -s tests. No third-party modules needed."""
from pathlib import Path
import ast
import json
import re
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import winter
from src import archive


class TestWinterProject(unittest.TestCase):
    def test_timeline_and_gait(self):
        shots = winter.read_shots()
        walking = {i for i, row in enumerate(shots) if row['kind']=='walk'}
        self.assertEqual(set(range(24))-walking, {3, 6, 10, 14, 17, 20, 23})
        self.assertEqual([int(r['id']) for r in shots if r['caption']], [0,5,7,11,14,16,18,22])
        for row in shots:
            ass = winter.overlays(row)
            self.assertIn('synabreu', ass)
            self.assertNotIn('#NUMBER#',ass)
            self.assertEqual('SEORAKSAN' in ass, bool(row['caption']))
        # Parse only the literal table so no numerical package is needed.
        tree = ast.parse((ROOT/'audio/synthesize.py').read_text(encoding='utf-8'))
        steps = next(ast.literal_eval(n.value) for n in tree.body
                     if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'STEPS')
        self.assertEqual(set(steps), walking)
        self.assertEqual(sum(map(len,steps.values())), 165)
        for cues in steps.values():
            self.assertEqual(cues, sorted(set(cues)))
            self.assertTrue(all(0 < x < 750 for x in cues))

    def test_chapters(self):
        metadata = (ROOT/'project/chapters.ffmeta').read_text(encoding='utf-8')
        self.assertEqual(list(map(int,re.findall(r'^START=(\d+)',metadata,re.M))),
                         [0,30000,52500,82500,105000,120000,135000,150000,165000])
        self.assertEqual(list(map(int,re.findall(r'^END=(\d+)',metadata,re.M))),
                         [30000,52500,82500,105000,120000,135000,150000,165000,180000])

    def test_geometry(self):
        for i in range(24):
            with self.subTest(shot=i):
                blob = (ROOT/f'assets/depth/{i:02}.f32').read_bytes()
                data = struct.unpack(f'<{216*122}f',blob)
                self.assertTrue(all(0 <= x <= 1 for x in data))
                self.assertGreater(max(data)-min(data), .1)

    def test_archive_inputs(self):
        sources = json.loads((ROOT/archive.MANIFEST).read_text(encoding='utf-8'))['sources']
        for name, expected in sources.items():
            path = ROOT/name
            if name == 'assets/shots/02.mp4' and not path.exists():
                continue
            with self.subTest(path=name):
                self.assertEqual(archive.fingerprint(path), expected)

    @unittest.skipUnless((ROOT/'assets/shots/02.mp4').is_file(),
                         'Full restoration requires shot 02 from the original source ZIP')
    def test_restoration(self):
        ref = json.loads((ROOT/archive.MANIFEST).read_text(encoding='utf-8'))['master']
        self.assertEqual(ref['bytes'], 175800177)
        self.assertEqual(ref['sha256'],'89ed49c1617e2fcead31b55010f59b533df7c02a4d02873689cfca2dd19b70b5')
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'test release.mp4'
            self.assertEqual(archive.assemble(ROOT,target),ref['sha256'])
            with self.assertRaises(ValueError):
                archive.restore(target,False)


if __name__=='__main__':
    unittest.main()
