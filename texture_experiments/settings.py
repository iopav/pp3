"""Resolve defaults without leaking dataset-specific tuning to other datasets."""
import json
from pathlib import Path


def defaults_for(method, dataset):
    config = json.loads(Path(__file__).with_name('defaults.json').read_text())
    overrides = config.pop('dataset_method_overrides', {})
    config.update(overrides.get(dataset, {}).get(method, {}))
    return config
