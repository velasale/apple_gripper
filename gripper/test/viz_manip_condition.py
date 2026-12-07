"""
Plot the two singularity checks of score_wedge_by_manipulability over a servo run, from a
manipulability CSV. Both use the full 6x6 Jacobian; when either fails, every manipulability weight is
0 and servoing stops.
Top:    Yoshikawa manipulability w = prod(singular values) = |det J| (volume of the velocity
        ellipsoid). Fails below --w_limit (controller default 0.01).
Bottom: condition number sigma_max / sigma_min. Fails above --cond_limit (controller default 80).
        MoveIt Servo uses the same measure: slows down at 100, stops at 200.

CSV formats:
    new (has q_0..q_5): the logged Jacobian is correct and used as is.
    old (before the Jacobian fix): the logged Jacobian has the joint axes shifted by one frame, so
        the true J is rebuilt from it: columns 1..5 of the logged J are columns 0..4 of the true J,
        and joint 6's axis is recovered from the logged column 5. The plot then shows what the
        fixed checks would have done on that run.

The CSV has no timestamps, so the x axis is the servo step (one row per wedge evaluation).

Usage:
    python3 viz_manip_condition.py [CSV] [--pdf [PATH]] [--w_limit 0.01] [--cond_limit 80]
    CSV defaults to the newest ../data/manipulability_*.csv. --pdf saves next to the CSV as
    <csv stem>_condition.pdf unless PATH is given; without --pdf the plot is shown.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
D6 = 0.0996                       # [m] UR5e d6
SERVO_SLOW, SERVO_STOP = 100.0, 200.0   # ur_servo.yaml lower / hard_stop_singularity_threshold

SERIES = '#257de0'
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'

parser = argparse.ArgumentParser()
parser.add_argument('csv', nargs='?', default=None, help='manipulability CSV (default: newest)')
parser.add_argument('--pdf', nargs='?', const='', default=None,
                    help='save as PDF (default: <csv stem>_condition.pdf next to the CSV)')
parser.add_argument('--w_limit', type=float, default=0.01,
                    help='servo_manipulability_threshold (default 0.01)')
parser.add_argument('--cond_limit', type=float, default=80.0,
                    help='servo_condition_threshold (default 80)')
args = parser.parse_args()

csv_path = Path(args.csv) if args.csv else max(DATA_DIR.glob('manipulability_*.csv'),
                                               key=lambda p: p.stat().st_mtime)
df = pd.read_csv(csv_path)
cols = [f'J_{r}{c}' for r in range(6) for c in range(6)]


def true_jacobian(J_logged):
    """Rebuild the correct 6x6 Jacobian from one logged (axis-shifted) Jacobian."""
    J = np.zeros((6, 6))
    J[:, :5] = J_logged[:, 1:6]
    J[3:, 5] = np.cross(J_logged[:3, 5] / D6, J_logged[3:, 5])    # joint 6 axis
    return J


def cond(A):
    s = np.linalg.svd(A, compute_uv=False)
    return s[0] / s[-1]


step = df['call_index'].to_numpy()
J_logged = df[cols].to_numpy(float).reshape(-1, 6, 6)
fixed_format = 'q_0' in df.columns
J_all = J_logged if fixed_format else np.array([true_jacobian(J) for J in J_logged])
yoshikawa = np.array([np.prod(np.linalg.svd(J, compute_uv=False)) for J in J_all])
cond_full = np.array([cond(J) for J in J_all])

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXT_2, 'axes.labelcolor': TEXT,
                     'xtick.color': TEXT_2, 'ytick.color': TEXT_2})
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True)


def panel(ax, y, title, limits, ymax, ylabel='condition number', fmt='{:.1f}'):
    ax.plot(step, y, color=SERIES, lw=2)
    for value, label in limits:
        ax.axhline(value, color=TEXT_2, lw=1, ls='--')
        ax.text(step[0] + 0.5, value, f'{label} ({value:g})', color=TEXT_2, fontsize=8,
                ha='left', va='bottom')
    ax.set_ylim(0, ymax)
    ax.set_title(title, loc='left', color=TEXT, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color=GRID, lw=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.annotate(fmt.format(y[-1]), (step[-1], y[-1]), xytext=(-2, 4), textcoords='offset points',
                color=TEXT, fontsize=8, ha='right', va='bottom')


panel(ax1, yoshikawa, 'Check 1: Yoshikawa manipulability of the full Jacobian (ellipsoid volume)',
      [(args.w_limit, 'controller stops below')], max(yoshikawa.max(), args.w_limit) * 1.25,
      ylabel='w = |det J|', fmt='{:.3f}')
panel(ax2, cond_full, 'Check 2: condition number of the full Jacobian (same measure as MoveIt Servo)',
      [(args.cond_limit, 'controller stops above'), (SERVO_SLOW, 'Servo slows down'),
       (SERVO_STOP, 'Servo stops')], max(cond_full.max(), SERVO_STOP) * 1.15)
ax2.set_xlabel('servo step')
ax2.set_xlim(step[0], step[-1] + max(1, 0.06 * (step[-1] - step[0])))
fig.align_ylabels()
fig.tight_layout()

if args.pdf is not None:
    out = Path(args.pdf) if args.pdf else csv_path.with_name(f'{csv_path.stem}_condition.pdf')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    print(f'saved {out}')
else:
    plt.show()
