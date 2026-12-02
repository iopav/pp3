"""Run the copied Spike/Texture FFSNN with 10 summed time windows using PP3's controller."""
import copy
from pathlib import Path
import constants
import run_experiments as controller


def main():
    baselines = {d: constants.make_config('ffsnn', d) for d in ('spike', 'texture')}
    original = (constants.METHODS, constants.DATASETS, constants.SMOKE,
                constants.make_config, controller.entrypoint)

    def config(method, dataset):
        if method != 'ffsnn10' or dataset not in baselines:
            raise ValueError('This entry supports ffsnn10 on spike or texture')
        result = copy.deepcopy(baselines[dataset])
        result.update(method='ffsnn10', backend=f'ffsnn_{dataset}10_sum_v1',
            temporal_compression=dict(source_steps=result['data']['steps'], target_steps=10,
                                      reduction='sum',
                                      window_boundaries=[i * result['data']['steps'] // 10 for i in range(11)]))
        result['model']['time_steps'] = 10
        return result

    constants.METHODS = {'ffsnn10': {d: copy.deepcopy(c['model']) for d, c in baselines.items()}}
    constants.DATASETS = {d: copy.deepcopy(c['data']) for d, c in baselines.items()}
    constants.SMOKE = dict(constants.SMOKE, steps=None, layers=2)
    constants.make_config = config
    controller.entrypoint = lambda _: Path(__file__).resolve().parent/'ffsnn_spike10/SNNFF_SPIKE10.py'
    try:
        return controller.main()
    finally:
        (constants.METHODS, constants.DATASETS, constants.SMOKE,
         constants.make_config, controller.entrypoint) = original


if __name__ == '__main__':
    raise SystemExit(main())
