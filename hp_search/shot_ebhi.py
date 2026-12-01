"""
HP search: SHOT baseline on EBHI, source fold 0 (PixelCAM / ResNet50,
best_localization source checkpoint) -> target folds 1, 5, 6.

Same main.py arguments as configs_cc/python_script/create_pxcam_shot_EBHI.py
(same key order, so the same config index). Only the 3 SHOT loss lambdas are
searched: ce_pseudo_lb, ent_pseudo_lb, div_pseudo_lb in {0.5, 1.0}
-> 2^3 = 8 configs per target fold.

  python hp_search/shot_ebhi.py list
  python hp_search/shot_ebhi.py slurm --cluster nibi \
      --accounts def-egranger rrg-josedolz --time 1:00:00 --submit
  python hp_search/shot_ebhi.py collect \
      --exps-root $SCRATCH/benchmark_wsol_histo
"""
import itertools
import sys
from os.path import dirname, abspath

sys.path.insert(0, dirname(abspath(__file__)))
import litrico_ucon_c17 as base  # noqa: E402

SOURCE_DS = 'EBHI'
SOURCE_FOLD = 0
TARGET_FOLDS = [1, 5, 6]
METHOD = 'PixelCAM'
STEP = 20

# same insertion order as create_pxcam_shot_EBHI.py (method hps, common hps,
# then shot hps) -> identical itertools.product order / config indices.
HPS = {
    'spatial_pooling': ['WGAP'],
    'support_background': [True],
    'mil_gated': [False],
    'pixel_wise_classification': [True],
    'opt__lr': [0.0001],
    'opt__weight_decay': [0.0001],
    'opt__gamma': [0.9],
    'shot_freq_epoch': [1],
    'shot_dist_type': ['cosine'],
    'ent_pseudo_lb': [True],
    'ent_pseudo_lb_lambda': [0.5, 1.0],
    'div_pseudo_lb': [True],
    'div_pseudo_lb_lambda': [0.5, 1.0],
    'ce_pseudo_lb': [True],
    'ce_pseudo_lb_lambda': [0.5, 1.0],
    'ce_pseudo_lb_smooth': [0.1],
    'freeze_classifier_sfda': [True],
}

SEARCHED = ['ce_pseudo_lb_lambda', 'ent_pseudo_lb_lambda',
            'div_pseudo_lb_lambda']


def jobs(methods=None, folds=None):
    folds = TARGET_FOLDS if folds is None else folds
    keys, values = zip(*HPS.items())
    grid = [dict(zip(keys, v)) for v in itertools.product(*values)]
    out = []
    for fold in folds:
        for ind, hp in enumerate(grid):
            lr_str = str(hp['opt__lr']).replace('.', 'p')
            exp_id = (f"shot_ebhi{SOURCE_FOLD}_to_ebhi{fold}_"
                      f"ce{hp['ce_pseudo_lb_lambda']}_"
                      f"ent{hp['ent_pseudo_lb_lambda']}_"
                      f"div{hp['div_pseudo_lb_lambda']}_"
                      f"config{ind}_{METHOD}_lr{lr_str}_step{STEP}")
            args = [
                '--task', 'STD_CL', '--encoder_name', 'resnet50',
                '--arch', 'STDClassifier', '--runmode', 'search-mode',
                '--opt__name_optimizer', 'sgd', '--batch_size', '32',
                '--eval_checkpoint_type', 'best_classification',
                '--opt__step_size', str(STEP), '--max_epochs', '100',
                '--freeze_cl', 'False', '--method', METHOD,
                '--dataset', 'EBHI', '--fold', str(fold),
                '--cudaid', '0', '--debug_subfolder', 'None', '--amp', 'True',
                '--sf_uda', 'True', '--shot', 'True',
                '--sf_uda_source_ds', SOURCE_DS,
                '--sf_uda_source_ds_fold', str(SOURCE_FOLD),
                '--sf_uda_source_encoder_name', 'resnet50',
                '--sf_uda_source_checkpoint_type', 'best_localization',
                '--sf_uda_source_wsol_method', METHOD,
                '--sf_uda_source_wsol_arch', 'STDClassifier',
                '--sf_uda_source_wsol_spatial_pooling', 'WGAP',
                '--exp_id', exp_id,
            ]
            for k, v in hp.items():
                args += [f'--{k}', str(v)]
            out.append({'method': 'shot', 'fold': fold, 'config': ind,
                        'hp': {k: hp[k] for k in SEARCHED},
                        'exp_id': exp_id, 'args': args})
    return out


base.TAG = 'ebhi_shot_f1_f5_f6'
base.SLURM_TAG = 'ebhi_shot_f1_f5_f6'
base.DATASET = 'EBHI'
base.METHODS = ['shot']
base.TARGET_FOLDS = TARGET_FOLDS
base.jobs = jobs

if __name__ == '__main__':
    base.main()
