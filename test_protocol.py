"""CPU checks for evaluation and the schedule used by the GPU patch."""
import unittest
from score import measure, KEYS
import numpy as np
from pathlib import Path
from fit import BASE


class Protocol(unittest.TestCase):
    def test_equal_family_weight(self):
        data = [dict(source_file=k,satisfied_points=g,total_points=n)
                for k,g,n in zip(KEYS,[3,0,1],[3,100,2])]
        self.assertEqual(measure(data)[1],0.5)
        with self.assertRaises(ValueError):
            measure(data[:2])
        with self.assertRaises(ValueError):
            measure(data+[{**data[0],'satisfied_points':4}])

    def test_weight_schedule(self):
        class Values(np.ndarray):
            def square(self):
                return self**2
            def mean(self):
                class Scalar(float):
                    def clamp_min(self, x):
                        return max(self,x)
                return Scalar(super().mean())
        # Run the weight function exactly as the shipped patch defines it.
        patch = Path(__file__).with_name('adaptive.patch').read_text()
        body = patch[patch.index('+def _adaptive_track_weights('):]
        body = body[:body.index('weights.mean().clamp_min(1.e-6)')] + 'weights.mean().clamp_min(1.e-6)'
        scope = {}
        exec('\n'.join(l[1:] for l in body.splitlines()),scope)
        weigh = scope['_adaptive_track_weights']
        Values.detach = Values.abs = lambda self: self
        Values.clamp_min = lambda self, x: np.maximum(self,x).view(Values)
        loss, spacing = (np.array(v).view(Values) for v in ([0.,.5,1.,3.],[1.]))
        for step in (0,5000,7500,10000,30000,34999):
            w = weigh(loss,spacing,step)
            self.assertAlmostEqual(float(w.mean()),1)
            self.assertTrue((w>0).all())
            if step <= 5000:
                np.testing.assert_allclose(w,1)
            else:
                self.assertTrue((np.diff(w)<0).all())
            if step>=10000:
                self.assertAlmostEqual(w[1]/w[0],0.625)

    def test_window(self):
        self.assertEqual((BASE['z_begin'],BASE['z_end']),(13400,14400))


if __name__=='__main__':
    unittest.main()
