"""
Compare methods on EBHI target folds (source fold 0), under two model
selection criteria:
  best_classification: checkpoint + config picked on validation accuracy,
  best_f1:             checkpoint + config picked on validation F1.
For each (method, fold) the config with the best validation score is kept and
the test metrics of the matching checkpoint are reported.

Each method is given as name=glob of exp dirs (relative to --root), e.g.
  python hp_search/compare_ebhi.py \
      --root $SCRATCH/benchmark_wsol_histo/exps/EBHI/resnet50/STD_CL \
      --method shot='PixelCAM/id_shot_ebhi0_to_ebhi{fold}_*' \
      --method uniform='PixelCAM-V1-TMI/id_esfda_redist_rs1_uniform_ebhi0_to_ebhi{fold}_*' \
      --method uniform_all='PixelCAM-V1-TMI/id_esfda_redist_rs1_uniform_all_ebhi0_to_ebhi{fold}_*' \
      --folds 1 5 6 --csv ~/ebhi_compare.csv
"""
import argparse
import csv
import glob
import re
from os.path import join, isfile, expandvars, expanduser

CRITERIA = {'best_classification': 'classification', 'best_f1': 'F1'}


def val_best(log_txt, metric):
    """Last '_best' validation value of `metric` (the selection score)."""
    if not isfile(log_txt):
        return None
    best = None
    pat = rf'split: valcl/metric {re.escape(metric)}: ([0-9.]+)_best'
    for m in re.finditer(pat, open(log_txt).read()):
        best = float(m.group(1))
    return best


def test_metrics(perf_txt):
    d = {}
    if not isfile(perf_txt):
        return d
    txt = open(perf_txt).read()
    for k in ['classification', 'F1', 'localization']:
        m = re.search(rf'split: test/metric {k}: ([0-9.]+) ', txt)
        if m:
            d[k] = float(m.group(1))
    for k in ['PXAP', 'Dice foreground', 'MIOU']:
        m = re.search(rf'^{k}: ([0-9.]+)', txt, flags=re.M)
        if m:
            d[k] = float(m.group(1))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--method', action='append', required=True,
                    help='name=glob (may contain {fold})')
    ap.add_argument('--folds', nargs='+', type=int, required=True)
    ap.add_argument('--csv', default=None)
    a = ap.parse_args()
    root = expanduser(expandvars(a.root))
    methods = [m.split('=', 1) for m in a.method]

    rows = []
    for crit, metric in CRITERIA.items():
        for name, pat in methods:
            for fold in a.folds:
                dirs = sorted(d for d in glob.glob(join(root, pat.format(fold=fold)))
                              if isfile(join(d, 'passed.txt')))
                n_all = len(glob.glob(join(root, pat.format(fold=fold))))
                cands = []
                for d in dirs:
                    v = val_best(join(d, 'log.txt'), metric)
                    if v is not None:
                        cands.append((v, d))
                if not cands:
                    rows.append({'criterion': crit, 'method': name,
                                 'fold': fold, 'done': f'0/{n_all}'})
                    continue
                v, d = max(cands)
                t = test_metrics(join(d, f'performance_log_{crit}.txt'))
                cfg = re.search(r'config(\d+)', d)
                rows.append({
                    'criterion': crit, 'method': name, 'fold': fold,
                    'done': f'{len(cands)}/{n_all}',
                    'config': cfg.group(1) if cfg else '',
                    f'val_{metric}': v,
                    'test_cls': t.get('classification'),
                    'test_f1': t.get('F1'),
                    'test_pxap': t.get('PXAP', t.get('localization')),
                    'test_dice_fg': t.get('Dice foreground'),
                    'test_miou': t.get('MIOU'),
                    'dir': d})

    def f(x, p=2):
        return f'{x:.{p}f}' if isinstance(x, float) else 'n/a'

    for crit, metric in CRITERIA.items():
        print(f'\n== {crit} (selection on val {metric}) ==')
        print(f"{'method':12s} {'fold':>4s} {'done':>6s} {'cfg':>4s} "
              f"{'val':>7s} {'test_cls':>8s} {'F1':>6s} {'PxAP':>6s} "
              f"{'DiceFG':>6s} {'mIoU':>6s}")
        for r in rows:
            if r['criterion'] != crit:
                continue
            print(f"{r['method']:12s} {r['fold']:4d} {r['done']:>6s} "
                  f"{r.get('config', ''):>4s} "
                  f"{f(r.get(f'val_{metric}'), 4 if metric == 'F1' else 2):>7s} "
                  f"{f(r.get('test_cls')):>8s} {f(r.get('test_f1'), 3):>6s} "
                  f"{f(r.get('test_pxap')):>6s} {f(r.get('test_dice_fg')):>6s} "
                  f"{f(r.get('test_miou')):>6s}")
    if a.csv:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(expanduser(a.csv), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f'\nwrote {a.csv}')


if __name__ == '__main__':
    main()
