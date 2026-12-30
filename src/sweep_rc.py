'''
Sweep the communication radius r_c for one trained checkpoint and plot coverage performance against r_c.

Run from the repository root:
    python src/sweep_rc.py --checkpoint results/saved_models/<model>.tar
    python src/sweep_rc.py --plot-only results/eval/sweep_rc_<model>.json     (redraw the figure from saved results)

For each r_c and each seed, one rollout runs with the same loop as eval_ppo.py. Metrics, with the hard sensing indicator:
    mean coverage:  (1/|G|) * sum_g h_g * c_g(t)                     (higher is better)
    CVaR_alpha:     CVaR of the empirical distribution of u_g(t) = h_g * (1 - c_g(t))   (lower is better)
    mean degree:    (1/n) * sum_i |{j != i : ||p_i - p_j|| <= r_c}|, the average number of neighbors
    connected frac: fraction of steps at which the communication graph is connected
Each is time-averaged per seed, then reported as mean and sample standard deviation over seeds.
The same seeds are used for every r_c, so all r_c start from the same initial states (common random numbers).

The checkpoint is evaluated as is: a policy trained at one r_c is tested at others. To measure policies trained at each r_c,
train with `python src/train_distributed_ppo.py --r-c <value>` and pass each checkpoint here with a single --r-c value.
'''
import argparse
import json
import os
import time
import numpy as np
import torch
from eval_ppo import R_C, T_MAX, load_policy, make_world, rollout, summarize

# 0: each agent only uses its own maps. 42.4 = 30*sqrt(2) is the world diagonal; any r_c above it gives a complete graph
DEFAULT_R_C = [0, 3, 6, 10, 15, 20, 30, R_C]
METRICS = ('mean_coverage', 'cvar_uncovered', 'mean_degree', 'connected_frac')


def evaluate(net, dev, r_c, seeds, n_steps, alpha, share_waypoints=False):
    '''
    Run one rollout per seed at communication radius r_c. Returns per-seed summaries and the mean and std over seeds of each metric.
    '''
    per_seed = {}
    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        world = make_world(net, dev, r_c, share_waypoints)
        start = time.perf_counter()
        traj = rollout(world, n_steps, alpha, dev)
        per_seed[seed] = {'mean_coverage': summarize(traj['coverages']), 'cvar_uncovered': summarize(traj['cvars']),
                          'mean_degree': summarize(traj['degrees']), 'connected_frac': summarize(traj['connected']),
                          'seconds_per_step': (time.perf_counter() - start) / n_steps}
        print(f"r_c {r_c:g}, seed {seed}: mean_coverage {per_seed[seed]['mean_coverage']['all']:.4f}, "
              f"CVaR_{alpha} {per_seed[seed]['cvar_uncovered']['all']:.4f}, mean degree {per_seed[seed]['mean_degree']['all']:.2f}")
    report = {}
    for metric in METRICS:
        for window in ('all', 'second_half'):
            values = [per_seed[s][metric][window] for s in seeds]
            report[f'{metric}/{window}'] = {'mean': float(np.mean(values)),
                                            'std': float(np.std(values, ddof=1)) if len(values) > 1 else float('nan')}
    return per_seed, report


def plot(results, path, window='all'):
    '''
    Two panels sharing the r_c axis: mean coverage and CVaR, each with +- one sample standard deviation over seeds.
    Two panels rather than two y-axes, because the metrics have different scales and directions.
    '''
    import matplotlib
    matplotlib.use('Agg') # No display needed, and robot_unicycle_local_map sets tkagg
    import matplotlib.pyplot as plt
    r_c = np.array([e['r_c'] for e in results])
    order = np.argsort(r_c)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    titles = {'mean_coverage': 'Mean coverage  mean(h·c)  (higher is better)',
              'cvar_uncovered': f'CVaR$_{{{results[0]["alpha"]}}}$ of h·(1−c)  (lower is better)'}
    for ax, metric in zip(axes, titles):
        mean = np.array([e['report'][f'{metric}/{window}']['mean'] for e in results])[order]
        std = np.array([e['report'][f'{metric}/{window}']['std'] for e in results])[order]
        ax.fill_between(r_c[order], mean - std, mean + std, color='#257de0', alpha=0.15, linewidth=0)
        ax.plot(r_c[order], mean, color='#257de0', linewidth=2, marker='o', markersize=6)
        ax.axvline(30 * np.sqrt(2), color='#9c9c9c', linewidth=1, linestyle='--')
        ax.text(30 * np.sqrt(2), ax.get_ylim()[1], ' world diagonal', color='#6b6b6b', fontsize=8, va='top')
        ax.set_title(titles[metric], fontsize=10)
        ax.set_xlabel('Communication radius $r_c$')
        ax.grid(alpha=0.3, linewidth=0.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.suptitle(f'Window: {window}. Band: ±1 std over {len(results[0]["seeds"])} seeds', fontsize=9, color='#6b6b6b')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f'Saved {path}')


def main():
    '''
    Evaluate the checkpoint at every r_c, save all results as one JSON, and plot both metrics against r_c.
    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', help='Checkpoint saved by train_distributed_ppo.py')
    parser.add_argument('--r-c', type=float, nargs='+', default=DEFAULT_R_C, help='Communication radii to evaluate')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--n-steps', type=int, default=50 * T_MAX, help='MPC steps per seed')
    parser.add_argument('--alpha', type=float, default=0.1, help='Tail fraction of CVaR')
    parser.add_argument('--out', default=None, help='Output JSON path. Default: results/eval/sweep_rc_<checkpoint name>.json')
    parser.add_argument('--plot-only', default=None, help='Redraw the figure from this sweep JSON without running rollouts')
    args = parser.parse_args()

    if args.plot_only:
        with open(args.plot_only) as f:
            results = json.load(f)['results']
        for window in ('all', 'second_half'):
            plot(results, os.path.splitext(args.plot_only)[0] + f'_{window}.png', window)
        return
    if args.checkpoint is None:
        parser.error('--checkpoint is required unless --plot-only is given')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # An 8-channel checkpoint was trained with waypoint sharing, so the sweep turns it on
    net, share_waypoints = load_policy(args.checkpoint, dev)

    out = args.out or os.path.join('results', 'eval', 'sweep_rc_' + os.path.splitext(os.path.basename(args.checkpoint))[0] + '.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    results = []
    for r_c in args.r_c:
        per_seed, report = evaluate(net, dev, r_c, args.seeds, args.n_steps, args.alpha, share_waypoints)
        results.append({'r_c': r_c, 'alpha': args.alpha, 'n_steps': args.n_steps, 'seeds': args.seeds, 'report': report, 'per_seed': per_seed})
        # Save after every r_c, so a stopped sweep keeps the finished radii
        with open(out, 'w') as f:
            json.dump({'checkpoint': args.checkpoint, 'share_waypoints': share_waypoints, 'results': results}, f)

    print(f"\n{'r_c':>6} {'degree':>7} {'connected':>9} {'coverage':>17} {'CVaR':>17}")
    for e in results:
        rep = e['report']
        print(f"{e['r_c']:6g} {rep['mean_degree/all']['mean']:7.2f} {rep['connected_frac/all']['mean']:9.2f} "
              f"{rep['mean_coverage/all']['mean']:.4f} ± {rep['mean_coverage/all']['std']:.4f} "
              f"{rep['cvar_uncovered/all']['mean']:.4f} ± {rep['cvar_uncovered/all']['std']:.4f}")
    print(f'Saved {out}')
    for window in ('all', 'second_half'):
        plot(results, os.path.splitext(out)[0] + f'_{window}.png', window)


if __name__ == '__main__':
    main()
