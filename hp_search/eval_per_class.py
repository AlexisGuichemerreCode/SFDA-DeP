"""
Per-class test accuracy of trained STD_CL models (PixelCAM / ResNet50).

For each experiment folder, rebuild the model from the checkpoint folder
<exp>/*-cp_<checkpoint_type> (config_model.yaml + encoder.pt,
classification_head.pt, pixel_wise_classification_head.pt), run it on the
split of the experiment's dataset/fold and report, per class:
  n (ground-truth count), accuracy (= recall), precision, F1,
  number of images predicted as that class,
plus the overall accuracy and macro F1 (sanity check against
performance_log_<checkpoint_type>.txt) and the confusion matrix.

Must run where the dataset is reachable (on CC: inside a job, after the
dataset tar is extracted into $SLURM_TMPDIR/datasets/wsol-done-right).

  python hp_search/eval_per_class.py --checkpoint_type best_f1 \
      --exp name1=/path/to/exp1 --exp name2=/path/to/exp2 \
      --out ~/per_class.json
"""
import argparse
import glob
import json
import os
import sys
from os.path import join, dirname, abspath, expanduser

import numpy as np
import torch
import yaml

ROOT = dirname(dirname(abspath(__file__)))
sys.path.insert(0, ROOT)

from dlib.configure import constants  # noqa: E402
from dlib.configure import config  # noqa: E402
from dlib.datasets.wsol_loader import get_data_loader  # noqa: E402
from dlib.process.instantiators import get_model  # noqa: E402
from dlib.utils.tools import Dict2Obj, get_cpu_device  # noqa: E402
from dlib.utils.reproducibility import set_seed  # noqa: E402
import dlib.dllogger as DLLogger  # noqa: E402
from dlib.dllogger import ArbStdOutBackend, Verbosity  # noqa: E402


class _Loader(yaml.SafeLoader):
    pass


def _mapping_without_tau(loader, node):
    node.value = [kv for kv in node.value
                  if kv[0].value != 'best_valid_tau_cl']
    return loader.construct_mapping(node)


def _numpy_scalar(loader, node):
    try:
        return float(loader.construct_scalar(node))
    except Exception:
        return None


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
                        _mapping_without_tau)
for _t in ('numpy._core.multiarray.scalar', 'numpy.core.multiarray.scalar'):
    _Loader.add_constructor(f'tag:yaml.org,2002:python/object/apply:{_t}',
                            _numpy_scalar)


def class_names(metadata_root, k):
    """Class name per label id, read from the image paths (.../<cls>/image/)."""
    names = {}
    with open(join(metadata_root, 'class_labels.txt')) as f:
        for line in f:
            path, lab = line.strip().rsplit(',', 1)
            parts = path.split('/')
            if 'image' in parts:
                names.setdefault(int(lab), parts[parts.index('image') - 1])
    return [names.get(i, str(i)) for i in range(k)]


def load_model(exp, ckpt, cudaid):
    cps = glob.glob(join(exp, f'*-cp_{ckpt}'))
    assert len(cps) == 1, (exp, cps)
    cp = cps[0]
    with open(join(cp, 'config_model.yaml')) as f:
        d = yaml.load(f, Loader=_Loader)
    pixel = 'PixelCAM' in d['method']
    d['pixel_wise_classification'] = pixel
    for k in ['anchors_ortogonal', 'batch_norm_pixel_classifier', 'low_res',
              'multiple_layer_pixel_classifier', 'detach_pixel_classifier',
              'one_layer_pixel_classifier', 'cpt_cam_entropy', 'ttda']:
        d[k] = False
    args = Dict2Obj(d)
    args.distributed = False
    args.sf_uda = False
    args.eval_checkpoint_type = ckpt
    args.model['folder_pre_trained_cl'] = None
    args.outd = join(expanduser('~'), 'tmp_eval_per_class')
    os.makedirs(args.outd, exist_ok=True)

    model = get_model(args)[0]
    cpu = get_cpu_device()
    model.encoder.super_load_state_dict(
        torch.load(join(cp, 'encoder.pt'), map_location=cpu), strict=True)
    model.classification_head.load_state_dict(
        torch.load(join(cp, 'classification_head.pt'), map_location=cpu),
        strict=True)
    if pixel:
        model.pixel_wise_classification_head.load_state_dict(
            torch.load(join(cp, 'pixel_wise_classification_head.pt'),
                       map_location=cpu), strict=True)
    model = model.cuda(cudaid)
    model.eval()
    return model, args


@torch.no_grad()
def evaluate(exp, ckpt, split, cudaid):
    model, args = load_model(exp, ckpt, cudaid)
    bc = config.get_config(ds=args.dataset, fold=args.fold,
                           magnification=args.magnification)
    loader = get_data_loader(
        data_roots=bc['data_paths'], metadata_root=bc['metadata_root'],
        batch_size=32, eval_batch_size=32, workers=args.num_workers,
        resize_size=args.resize_size, crop_size=args.crop_size,
        proxy_training_set=False, num_val_sample_per_class=0,
        std_cams_folder=None, get_splits_eval=[split])[split]

    k = int(args.num_classes)
    cm = np.zeros((k, k), dtype=np.int64)  # rows: GT, cols: prediction
    for batch in loader:
        images, targets = batch[0], batch[1]
        logits = model(images.cuda(cudaid))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        pred = logits.argmax(dim=1).cpu().numpy()
        for t, p in zip(targets.numpy(), pred):
            cm[int(t), int(p)] += 1

    n = cm.sum(1)
    npred = cm.sum(0)
    tp = np.diag(cm)
    acc = np.where(n > 0, tp / np.maximum(n, 1), 0.0)
    prec = np.where(npred > 0, tp / np.maximum(npred, 1), 0.0)
    f1 = np.where(acc + prec > 0, 2 * acc * prec / np.maximum(acc + prec,
                                                             1e-12), 0.0)
    names = class_names(join(bc['metadata_root'], split), k)
    return {
        'exp': exp, 'checkpoint': ckpt, 'split': split,
        'dataset': args.dataset, 'fold': args.fold,
        'overall_acc': float(tp.sum() / max(cm.sum(), 1) * 100),
        'macro_f1': float(f1.mean()),
        'classes': [{'id': i, 'name': names[i], 'n': int(n[i]),
                     'acc': float(acc[i] * 100),
                     'precision': float(prec[i] * 100),
                     'f1': float(f1[i]), 'n_pred': int(npred[i])}
                    for i in range(k)],
        'confusion': cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', action='append', required=True,
                    help='name=path to an experiment folder')
    ap.add_argument('--checkpoint_type', default='best_f1')
    ap.add_argument('--split', default=constants.TESTSET)
    ap.add_argument('--cudaid', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    # get_model() logs through DLLogger: initialize it (stdout only).
    DLLogger.init_arb(backends=[ArbStdOutBackend(Verbosity.DEFAULT)],
                      master_pid=os.getpid())
    set_seed(seed=0, verbose=False)

    res = {}
    for item in a.exp:
        name, path = item.split('=', 1)
        r = evaluate(expanduser(path), a.checkpoint_type, a.split, a.cudaid)
        res[name] = r
        print(f"\n== {name}  ({r['dataset']} fold {r['fold']}, "
              f"{a.checkpoint_type}, {a.split})  overall acc "
              f"{r['overall_acc']:.2f}  macro F1 {r['macro_f1']:.3f}")
        print(f"{'class':18s} {'n':>4s} {'acc':>7s} {'prec':>7s} "
              f"{'F1':>6s} {'#pred':>6s}")
        for c in r['classes']:
            print(f"{c['name']:18s} {c['n']:4d} {c['acc']:7.2f} "
                  f"{c['precision']:7.2f} {c['f1']:6.3f} {c['n_pred']:6d}")
        print('confusion (rows GT, cols pred):')
        for row in r['confusion']:
            print('  ', row)
    with open(expanduser(a.out), 'w') as f:
        json.dump(res, f, indent=1)
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
