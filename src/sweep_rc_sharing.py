'''
Coverage performance against the communication radius r_c, with and without waypoint sharing.

For every sharing setting s in {off, on}, every r_c and every training seed, this script
 1. trains a policy with train_distributed_ppo.py at that r_c (skipped if the checkpoint already exists), then
 2. evaluates it at the same r_c with eval_ppo.rollout over the evaluation seeds (skipped if already in the output JSON).
So each point measures a policy trained for its own r_c, not one policy tested under shifted communication (that is sweep_rc.py).

Run from the repository root. The full sweep is long: it trains len(r_c) * 2 * len(train seeds) policies.
    python src/sweep_rc_sharing.py
    python src/sweep_rc_sharing.py --plot-only results/eval/sweep_rc_sharing.json
To split the sweep over processes, give each a different --r-c subset (and/or --settings) and its own --out, then plot them together:
    python src/sweep_rc_sharing.py --settings wp --r-c 0 5 --out results/eval/sweep_a.json
    python src/sweep_rc_sharing.py --settings wp --r-c 10 20 --out results/eval/sweep_b.json
    python src/sweep_rc_sharing.py --plot-only results/eval/sweep_a.json results/eval/sweep_b.json --out results/eval/sweep_wp.json
The script can be stopped and restarted: finished trainings and evaluations are reused.

Reported per point, with the hard sensing indicator and the time average over each rollout:
    mean coverage (1/|G|) sum_g h_g c_g (higher is better) and CVaR_alpha of u_g = h_g (1 - c_g) (lower is better).
Mean over training seeds of the mean over evaluation seeds. The error band is the sample standard deviation over training seeds,
or over evaluation seeds when there is only one training seed (then it omits the variation between training runs).
'''
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import torch
from eval_ppo import T_MAX, load_policy
from sweep_rc import evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, 'results', 'saved_models')
SETTINGS = {False: 'no sharing', True: 'waypoint sharing'}
COLORS = {False: '#257de0', True: '#f47230'} # Categorical slots 1 and 2 of the reference palette


def model_name(prefix, share, r_c, seed):
    '''
    Checkpoint name of one training run. train_distributed_ppo.py saves model_<name>.tar (best mean_reward) and model_<name>_last.tar.
    '''
    return f"{prefix}_{'wp' if share else 'nowp'}_rc{r_c:g}_s{seed}"


def train(name, share, r_c, seed, epochs, decisions):
    '''
    Run train_distributed_ppo.py in a subprocess with the given settings. Raises if training fails.
    '''
    cmd = [sys.executable, os.path.join('src', 'train_distributed_ppo.py'), '--r-c', str(r_c), '--seed', str(seed), '--model-name', name,
           '--epochs', str(epochs), '--decisions-per-rollout', str(decisions)] + (['--share-waypoints'] if share else [])
    print('Training:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def aggregate(entries):
    '''
    Combine the evaluations of one (sharing, r_c) point over training seeds. Returns {metric: (mean, std, std_over)}.
    '''
    out = {}
    for metric in ('mean_coverage', 'cvar_uncovered', 'mean_degree', 'connected_frac'):
        key = f'{metric}/all'
        means = [e['report'][key]['mean'] for e in entries]
        if len(means) > 1:
            out[metric] = (float(np.mean(means)), float(np.std(means, ddof=1)), 'training seeds')
        else:
            out[metric] = (means[0], entries[0]['report'][key]['std'], 'evaluation seeds')
    return out


def plot(results, path):
    '''
    Two panels sharing the r_c axis (mean coverage, CVaR), one line per sharing setting, with a +-1 std band.
    Two panels rather than two y-axes, because the metrics have different scales and directions.
    '''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    alpha = results[0]['alpha']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    titles = {'mean_coverage': 'Mean coverage  mean(h·c)  (higher is better)',
              'cvar_uncovered': f'CVaR$_{{{alpha}}}$ of h·(1−c)  (lower is better)'}
    std_over = set()
    for ax, metric in zip(axes, titles):
        for share in (False, True):
            radii = sorted({e['r_c'] for e in results if e['share'] == share})
            if not radii:
                continue
            stats = [aggregate([e for e in results if e['share'] == share and e['r_c'] == r])[metric] for r in radii]
            mean, std = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
            std_over |= {s[2] for s in stats}
            ax.fill_between(radii, mean - std, mean + std, color=COLORS[share], alpha=0.15, linewidth=0)
            ax.plot(radii, mean, color=COLORS[share], linewidth=2, marker='o', markersize=6, label=SETTINGS[share])
        ax.axvline(30 * np.sqrt(2), color='#9c9c9c', linewidth=1, linestyle='--')
        ax.set_title(titles[metric], fontsize=10)
        ax.set_xlabel('Communication radius $r_c$ (training and evaluation)')
        ax.grid(alpha=0.3, linewidth=0.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    # A legend rather than end-of-line labels, because the two curves can end at the same point and the labels would overlap
    axes[0].legend(fontsize=8, frameon=False, loc='best')
    fig.suptitle(f'Band: ±1 std over {" / ".join(sorted(std_over))}. Dashed line: world diagonal 42.4', fontsize=9, color='#6b6b6b')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f'Saved {path}')


def print_table(results):
    '''
    Print one row per (sharing, r_c) point.
    '''
    print(f"\n{'sharing':>17} {'r_c':>5} {'degree':>7} {'connected':>9} {'coverage':>17} {'CVaR':>17}")
    for share in (False, True):
        for r in sorted({e['r_c'] for e in results if e['share'] == share}):
            a = aggregate([e for e in results if e['share'] == share and e['r_c'] == r])
            print(f"{SETTINGS[share]:>17} {r:5g} {a['mean_degree'][0]:7.2f} {a['connected_frac'][0]:9.2f} "
                  f"{a['mean_coverage'][0]:.4f} ± {a['mean_coverage'][1]:.4f} {a['cvar_uncovered'][0]:.4f} ± {a['cvar_uncovered'][1]:.4f}")


def main():
    '''
    Train and evaluate every (sharing, r_c, training seed) combination that is not done yet, then print and plot the results.
    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--r-c', type=float, nargs='+', default=[0, 3, 6, 10, 20, 50], help='Communication radii')
    parser.add_argument('--settings', nargs='+', choices=['nowp', 'wp'], default=['nowp', 'wp'],
                        help="Sharing settings to train and evaluate: 'nowp' without and 'wp' with waypoint sharing")
    parser.add_argument('--train-seeds', type=int, nargs='+', default=[1], help='One training run per seed and per point')
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--epochs', type=int, default=40, help='Training epochs per run (the baseline value)')
    parser.add_argument('--decisions-per-rollout', type=int, default=1024, help='Decisions per training epoch (the baseline value)')
    parser.add_argument('--n-steps', type=int, default=50 * T_MAX, help='MPC steps per evaluation rollout')
    parser.add_argument('--alpha', type=float, default=0.1, help='Tail fraction of CVaR')
    parser.add_argument('--checkpoint-kind', choices=['last', 'best'], default='last',
                        help="'last': final epoch (as in Phase 0). 'best': highest training mean_reward, which is a noisy selection")
    parser.add_argument('--prefix', default='rcsweep', help='Prefix of the checkpoint names, so separate sweeps do not reuse each other')
    parser.add_argument('--out', default=None,
                        help='Results JSON. Default: results/eval/sweep_rc_sharing.json, or sweep_rc_sharing_merged.json when merging --plot-only files')
    parser.add_argument('--plot-only', nargs='+', default=None,
                        help='Redraw the figure from these JSON files without training or evaluating. Several files are merged')
    args = parser.parse_args()

    if args.plot_only:
        results = []
        for path in args.plot_only:
            with open(path) as f:
                results += json.load(f)['results']
        # The same (setting, r_c, seed) in two files would be counted twice as if it were two training seeds
        keys = [(e['share'], e['r_c'], e['train_seed']) for e in results]
        assert len(keys) == len(set(keys)), 'The files contain the same (setting, r_c, training seed) more than once'
        if len(args.plot_only) == 1:
            out = args.plot_only[0]
        else:
            out = args.out or os.path.join('results', 'eval', 'sweep_rc_sharing_merged.json')
            if os.path.abspath(out) in {os.path.abspath(p) for p in args.plot_only}:
                parser.error('--out must not be one of the --plot-only files')
            os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
            with open(out, 'w') as f:
                json.dump({'results': results, 'merged_from': args.plot_only}, f)
            print(f'Saved {out}')
        print_table(results)
        plot(results, os.path.splitext(out)[0] + '.png')
        return

    args.out = args.out or os.path.join('results', 'eval', 'sweep_rc_sharing.json')
    results = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            results = json.load(f)['results']
    done = {(e['share'], e['r_c'], e['train_seed']) for e in results}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    for share in [s == 'wp' for s in args.settings]:
        for r_c in args.r_c:
            for seed in args.train_seeds:
                if (share, r_c, seed) in done:
                    continue
                name = model_name(args.prefix, share, r_c, seed)
                ckpt = os.path.join(MODEL_DIR, f'model_{name}' + ('_last' if args.checkpoint_kind == 'last' else '') + '.tar')
                if not os.path.exists(ckpt):
                    train(name, share, r_c, seed, args.epochs, args.decisions_per_rollout)
                net, net_share = load_policy(ckpt, dev)
                assert net_share == share, f'{ckpt} has the wrong number of input channels'
                _, report = evaluate(net, dev, r_c, args.eval_seeds, args.n_steps, args.alpha, share)
                results.append({'share': share, 'r_c': r_c, 'train_seed': seed, 'checkpoint': ckpt, 'alpha': args.alpha,
                                'n_steps': args.n_steps, 'eval_seeds': args.eval_seeds, 'report': report})
                # Save after every point, so a restarted sweep skips it
                with open(args.out, 'w') as f:
                    json.dump({'results': results}, f)

    print_table(results)
    plot(results, os.path.splitext(args.out)[0] + '.png')


if __name__ == '__main__':
    main()
