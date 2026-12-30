"""Dry-run the fitter interface. No network, GPU or external repository required."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import fit


class BranchTest(unittest.TestCase):
    def test_fork(self):
        with TemporaryDirectory() as tmp, patch.object(fit,'R',Path(tmp)), \
             patch.object(fit,'S',Path(tmp)/'villa/spiral-fitting'), \
             patch.object(fit.subprocess,'run') as invoke,patch.dict(os.environ,clear=True):
            fit.run('none',30000)
            self.assertNotIn('FIT_SPIRAL_RESUME_PATH',invoke.call_args.kwargs['env'])
            for arm in ('all','adaptive','none'):
                fit.run(arm,35000)
                args=invoke.call_args.kwargs
                env=args['env']
                cfg=json.loads(env['FIT_SPIRAL_CONFIG_OVERRIDES'])
                self.assertEqual(env['FIT_SPIRAL_RESUME_PATH'],tmp+'/none-30000-1/checkpoint_fitted.ckpt')
                self.assertEqual(cfg['input_use_tracks'],arm!='none')
                self.assertEqual(cfg.get('track_adaptive_weighting',False),arm=='adaptive')
                self.assertEqual(cfg['optimizer_num_training_steps'],35000)
                self.assertEqual(args['cwd'].name=='adaptive-fit',arm=='adaptive')
                for k in ('input_use_pcl_same_winding','input_use_pcl_relative','input_use_fibers'):
                    self.assertFalse(cfg[k])
                if arm!='none':
                    self.assertEqual(cfg['track_exclusion_radius'],0)
