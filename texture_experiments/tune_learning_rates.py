"""Select Adam learning rate on a training-only split, holding model and epoch budget fixed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from data import default_data_root, labels
from models import Classifier
from settings import defaults_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['rnn', 'ann', 'rsnn', 'snnsurrogate'], default='rnn')
    parser.add_argument('--data-root', type=Path, default=default_data_root())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=49)
    parser.add_argument('--lrs', type=float, nargs='+', default=[0.0003, 0.001, 0.003, 0.01, 0.03])
    parser.add_argument('--seeds', type=int, nargs='+', default=[57, 58, 59])
    args = parser.parse_args()
    if args.epochs < 1 or not all(np.isfinite(lr) and lr > 0 for lr in args.lrs):
        parser.error('epochs and finite learning rates must be positive')
    if len(set(args.lrs)) != len(args.lrs) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Learning rates and seeds must be unique')
    if args.output.exists():
        parser.error('Output already exists; select a new path')
    path = args.data_root if args.data_root.is_file() else args.data_root/'texture_spikesT450_T77.npz'
    # Deliberately never load X_test or Y_test.
    with np.load(path, allow_pickle=False) as source:
        x = np.asarray(source['X_train'], dtype=np.float32)
        y = labels(source['Y_train'], 12)
    rng = np.random.RandomState(57)
    fit, validation = [], []
    for category in range(12):
        indices = rng.permutation(np.flatnonzero(y == category))
        n = max(1, int(round(len(indices)*0.2)))
        validation.extend(indices[:n].tolist())
        fit.extend(indices[n:].tolist())
    if not fit or set(fit) & set(validation) or len(fit)+len(validation) != len(y):
        raise ValueError('Invalid training/validation split')
    config = defaults_for(args.method, 'texture-mini')
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    dataset = TensorDataset(torch.from_numpy(x[fit]), torch.from_numpy(y[fit]))
    vx, vy = torch.from_numpy(x[validation]).to(device), torch.from_numpy(y[validation]).to(device)
    report = dict(method=args.method, protocol='train_only_stratified_80_20_final_epoch_v1', epochs=args.epochs,
                  model_config=config, selection='highest_mean_final_validation_accuracy_then_lowest_cross_entropy',
                  source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ['models.py', 'tune_learning_rates.py', 'settings.py']},
                  batch_size=config['batch_size'], split_seed=57, fit_indices=fit,
                  validation_indices=validation, test_accessed=False, device=str(device),
                  device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                  train_sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest(),
                  torch_version=torch.__version__, trials=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for lr in args.lrs:
        for seed in args.seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = Classifier(args.method, config, inputs=x.shape[2], classes=12).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            for epoch in range(args.epochs):
                model.train()
                correct = count = 0
                for bx, by in loader:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(bx)
                    loss = F.cross_entropy(logits, by)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f'Nonfinite loss: lr={lr}, seed={seed}')
                    loss.backward()
                    optimizer.step()
                    correct += (logits.detach().argmax(-1) == by).sum().item()
                    count += len(by)
            model.eval()
            with torch.no_grad():
                logits = model(vx)
                acc = (logits.argmax(-1) == vy).float().mean().item()
                loss = F.cross_entropy(logits, vy).item()
            row = dict(lr=lr, seed=seed, completed_epochs=args.epochs, train_accuracy=correct/count,
                       validation_accuracy=acc, validation_cross_entropy=loss)
            report['trials'].append(row)
            args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps(row), flush=True)
    report['candidates'] = [dict(lr=lr,
        mean_validation_accuracy=float(np.mean([r['validation_accuracy'] for r in report['trials'] if r['lr']==lr])),
        mean_validation_cross_entropy=float(np.mean([r['validation_cross_entropy'] for r in report['trials'] if r['lr']==lr])))
        for lr in args.lrs]
    report['selected_lr'] = min(report['candidates'], key=lambda r:
        (-r['mean_validation_accuracy'], r['mean_validation_cross_entropy'], r['lr']))['lr']
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(dict(selected_lr=report['selected_lr'], candidates=report['candidates'])), flush=True)


if __name__ == '__main__':
    main()
