import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import run_all
from settings import defaults_for


class LearningRateTuningTests(unittest.TestCase):
    def test_defaults_match_train_only_confirmed_selection(self):
        report = json.loads(Path(__file__).with_name('learning_rate_validation.json').read_text())
        self.assertFalse(report['test_accessed_for_selection'])
        self.assertEqual(report['epochs'], 49)
        for method, result in report['methods'].items():
            self.assertEqual(defaults_for(method, 'texture-mini')['lr'], result['selected_lr'])
            confirmed = [r for r in result['candidates'] if len(r['seeds'])==5]
            best = min(confirmed, key=lambda r:
                       (-r['mean_validation_accuracy'], r['mean_validation_cross_entropy'], r['lr']))
            self.assertEqual(best['lr'], result['selected_lr'])
            self.assertEqual(defaults_for(method, 'texture-mini')['epochs'], 49)

    def test_method_specific_launcher_overrides(self):
        rates = {'rnn': .02, 'ann': .03, 'rsnn': .004, 'snnsurrogate': .005}
        argv = ['run_all', '--cpu']
        for method, rate in rates.items():
            argv += ['--'+method+'-lr', str(rate)]
        with (patch.object(sys, 'argv', argv),
              patch.object(run_all.subprocess, 'run') as run,
              contextlib.redirect_stdout(io.StringIO())):
            run.return_value.returncode = 0
            self.assertEqual(run_all.main(), 0)
        for call in run.call_args_list[1:]:
            command = call.args[0]
            method = Path(command[1]).stem
            if method in rates:
                self.assertEqual(float(command[command.index('--lr')+1]), rates[method])
            else:
                self.assertNotIn('--lr', command)

    def test_search_can_run_without_any_test_arrays(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.savez(folder/'train_only.npz', X_train=np.zeros((24, 3, 9), dtype=np.float32),
                     Y_train=np.arange(24)%12)
            output = folder/'report.json'
            script = Path(__file__).with_name('tune_learning_rates.py')
            command = [sys.executable, str(script), '--method', 'ann', '--device', 'cpu',
                       '--epochs', '1', '--lrs', '.001', '.003', '--seeds', '57',
                       '--data-root', str(folder/'train_only.npz'), '--output', str(output)]
            env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
            result = subprocess.run(command, env=env, capture_output=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
            report = json.loads(output.read_text())
            self.assertFalse(report['test_accessed'])
            self.assertEqual(report['method'], 'ann')
            self.assertFalse(set(report['fit_indices']) & set(report['validation_indices']))
            self.assertEqual(len(report['fit_indices'])+len(report['validation_indices']), 24)
            self.assertEqual(len(report['trials']), 2)
            self.assertTrue(all(row['completed_epochs']==1 for row in report['trials']))
            best = min(report['candidates'], key=lambda r:
                       (-r['mean_validation_accuracy'], r['mean_validation_cross_entropy'], r['lr']))
            self.assertEqual(report['selected_lr'], best['lr'])


if __name__ == '__main__':
    unittest.main()
