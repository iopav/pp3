import contextlib
import io
import sys
import unittest
from unittest.mock import patch
from settings import defaults_for
import run_all


class TrainingSettingsTests(unittest.TestCase):
    def test_launcher_49_budget_excludes_bdnn_and_lr_is_rnn_only(self):
        with (patch.object(sys, 'argv', ['run_all', '--cpu', '--rnn-lr', '.02']),
              patch.object(run_all.subprocess, 'run') as run,
              contextlib.redirect_stdout(io.StringIO())):
            run.return_value.returncode = 0
            self.assertEqual(run_all.main(), 0)
        for call in run.call_args_list[1:]:
            command = call.args[0]
            if command[1].endswith('bdnn.py'):
                self.assertNotIn('--epochs', command)
            else:
                self.assertEqual(command[command.index('--epochs')+1], '49')
            if command[1].endswith('rnn.py') and not command[1].endswith('rsnn.py'):
                self.assertEqual(command[command.index('--lr')+1], '0.02')
            else:
                self.assertNotIn('--lr', command)

    def test_dataset_specific_learning_rate_and_other_methods(self):
        self.assertEqual(defaults_for('rnn', 'texture-mini')['epochs'], 49)
        self.assertNotEqual(defaults_for('rnn', 'texture-mini')['lr'], .001)
        for method, dataset in [('rnn', 'shd'), ('rnn', 'texture'),
                                ('ann', 'texture-mini'), ('rsnn', 'texture-mini'),
                                ('snnsurrogate', 'texture-mini')]:
            self.assertEqual(defaults_for(method, dataset)['lr'], .001)

    def test_gatezo_entry_applies_epoch_override_to_native_budget(self):
        import gatezo
        with (patch.object(sys, 'argv', ['gatezo', '--device', 'cpu', '--epochs', '7']),
              patch('startup_power.report_startup_power'),
              patch.object(gatezo, 'native_settings', side_effect=RuntimeError('stop before training')) as settings):
            with self.assertRaisesRegex(RuntimeError, 'stop before training'):
                gatezo.main()
        self.assertEqual(settings.call_args.kwargs['rounds'], 7)


if __name__ == '__main__':
    unittest.main()
