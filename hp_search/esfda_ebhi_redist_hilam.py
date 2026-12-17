"""
HP search: SFDA-SPF (ESFDA + forget redistribution) on EBHI, source fold 0 ->
target folds 1..11, with LARGER forget / retain loss weights.

Same as hp_search/esfda_ebhi_redist_grid.py (random_select_ratio 1.0,
default variant uniform_all here) except:
  CEForget_lambda in {0.5, 1.0}   (was {0.1, 0.3})
  CERetain_lambda in {0.5, 1.0}   (was {0.1, 0.5, 1.0})
-> resample_every {5,10,20} x forget 2 x retain 2 x ratio 4 = 48 configs/fold.
exp_id prefix esfda_redist_rs1hl_ so these never mix with the earlier grid.

  python hp_search/esfda_ebhi_redist_hilam.py list
  python hp_search/esfda_ebhi_redist_hilam.py slurm --cluster nibi \
      --accounts def-egranger rrg-josedolz --time 1:30:00 --submit
  python hp_search/esfda_ebhi_redist_hilam.py collect \
      --exps-root $SCRATCH/benchmark_wsol_histo
Variants via env ESFDA_VARIANTS (default uniform_all).
"""
import os
import sys
from os.path import dirname, abspath

os.environ.setdefault('ESFDA_VARIANTS', 'uniform_all')
sys.path.insert(0, dirname(abspath(__file__)))
import esfda_ebhi  # noqa: E402
import esfda_ebhi_redist_grid as grid  # noqa: E402
import litrico_ucon_c17 as base  # noqa: E402

esfda_ebhi.HPS['CEForget_lambda'] = [0.5, 1.0]
esfda_ebhi.HPS['CERetain_lambda'] = [0.5, 1.0]

TARGET_FOLDS = list(range(1, 12))


def jobs(methods=None, folds=None):
    folds = TARGET_FOLDS if folds is None else folds
    out = grid.jobs(methods, folds)
    for j in out:
        new = j['exp_id'].replace('esfda_redist_rs1_', 'esfda_redist_rs1hl_')
        j['args'][j['args'].index('--exp_id') + 1] = new
        j['exp_id'] = new
    return out


base.TAG = 'ebhi_esfda_redist_rs1hl_f1_f11'
base.SLURM_TAG = 'ebhi_esfda_redist_rs1hl_f1_f11'
base.TARGET_FOLDS = TARGET_FOLDS
base.jobs = jobs

if __name__ == '__main__':
    base.main()
