"""
Visualize weight_wedge_pressure() for each weight type.

Two cases: one suction cup engaged and two suction cups engaged.
Frame: 'gripper_scups_link' axes, top view of the suction-cup plane. Each candidate rotation
axis is drawn through the center of rotation with its length and colour scaled by its weight.

Usage:
    python3 viz_weights.py [--one 223,1000,1000] [--two 223,223,1000] [--d_theta 5]
                           [--scale DEG] [--wedge_angle 60] [--save out.png] [--pdf [PATH]]
    Pressures are given as pA,pB,pC [hPa] (engaged < 400).

    One figure with two rows of subplots (one engaged, two engaged).
    --save out.png : save it as an image instead of showing it.
    --pdf [PATH]   : save it as a PDF cropped to the figure. Default PATH is ../data/viz_weights.pdf
                     (the gripper package's data folder).
"""
import argparse
from pathlib import Path
import sys

from matplotlib import cm
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np

# air_functions.py lives in ../gripper relative to this script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gripper'))
from air_functions import (axis_of_rotation, center_of_rotation,  # noqa: E402, I100
                           net_air_pressure, wedge_of_axes, weight_wedge_pressure)

R = 0.032                # [m] cup distance to gripper center
THR = 400                # [hPa] engage threshold
CUP_ANGLES = {'A': np.pi / 3, 'B': np.pi, 'C': -np.pi / 3}
DATA_DIR = Path(__file__).resolve().parents[1] / 'data'    # gripper package data folder
TYPES = ['linear', 'gaussian', 'laplace']
CMAP = cm.viridis
NORM = Normalize(0, 1)
L = 0.05                 # [m] display length of an axis with weight 1
RING = np.linspace(0, 2 * np.pi, 200)
PAD = 0.02               # [in] margin around each cropped PDF


def parse_pressures(s):
    """Parse 'pA,pB,pC' into a list of three floats."""
    p = [float(x) for x in s.split(',')]
    if len(p) != 3:
        raise argparse.ArgumentTypeError('expected pA,pB,pC')
    return p


parser = argparse.ArgumentParser()
parser.add_argument('--one', type=parse_pressures, default=[223, 1000, 1000],
                    help='pressures for the one-engaged case, pA,pB,pC [hPa]')
parser.add_argument('--two', type=parse_pressures, default=[223, 223, 1000],
                    help='pressures for the two-engaged case, pA,pB,pC [hPa]')
parser.add_argument('--d_theta', type=float, default=5, help='wedge spacing [deg]')
parser.add_argument('--wedge_angle', type=float, default=60, help='passed to wedge_of_axes [deg]')
parser.add_argument('--scale', type=float, default=None,
                    help='weight spread [deg] (default: from wedge)')
parser.add_argument('--save', type=str, default=None,
                    help='save the combined figure to this path instead of showing')
parser.add_argument('--pdf', nargs='?', const=str(DATA_DIR / 'viz_weights.pdf'), default=None,
                    help='save the figure as a PDF cropped to the figure '
                         '(default: <gripper package>/data/viz_weights.pdf)')
args = parser.parse_args()


def case_data(pressures):
    """Wedge, weights and geometry for one set of pressures (None if there is no wedge)."""
    W = wedge_of_axes(pressures, d_theta=args.d_theta, wedge_angle=args.wedge_angle)
    if len(W) == 0:
        return None
    vsum = net_air_pressure(pressures)
    best = axis_of_rotation(vsum)
    w = W[:, 3:5]
    return {
        'pressures': pressures,
        'vsum': vsum,
        'cr': np.array(center_of_rotation(pressures)),
        'w': w,
        'offsets': np.degrees((np.arctan2(w[:, 1], w[:, 0]) - best + np.pi) % (2 * np.pi) - np.pi),
        'weights': {t: weight_wedge_pressure(pressures, W, t, scale=args.scale) for t in TYPES},
        'engaged': {k: p < THR for k, p in zip('ABC', pressures)},
    }


def draw_top(ax, d, t):
    """Top view of the cup plane with each axis scaled and coloured by its weight of type t."""
    wt, w, cr, pressures = d['weights'][t], d['w'], d['cr'], d['pressures']
    ax.plot(R * np.cos(RING), R * np.sin(RING), color='0.8', lw=1)
    for k, a in CUP_ANGLES.items():
        p = np.array([R * np.cos(a), R * np.sin(a)])
        ax.add_patch(plt.Circle(p, 0.009, color='tab:green' if d['engaged'][k] else 'tab:red',
                                alpha=0.4))
        ax.text(*p, f'{k}\n{pressures["ABC".index(k)]:.0f}', ha='center', va='center',
                fontsize=8)
    # Draw low weights first so the best axes sit on top
    for i in np.argsort(wt):
        if wt[i] <= 1e-3:
            ax.plot(*(cr + 0.006 * w[i]), 'x', color='0.6', ms=4)   # zero-weight marker
            continue
        ax.annotate('', xy=cr + L * wt[i] * w[i], xytext=cr,
                    arrowprops={'arrowstyle': '-|>', 'color': CMAP(NORM(wt[i])),
                                'lw': 0.6 + 2.4 * wt[i], 'alpha': 0.35 + 0.65 * wt[i],
                                'mutation_scale': 8})
    vs = 0.025 * d['vsum'] / np.linalg.norm(d['vsum'])
    ax.annotate('', xy=vs[:2], xytext=(0, 0),
                arrowprops={'arrowstyle': '-|>', 'color': 'k', 'lw': 1.5})
    ax.text(vs[0], vs[1], ' vSum', fontsize=8)
    ax.plot(*cr, 'k*', ms=12)
    ax.set_aspect('equal')
    ax.set_xlim(-0.07, 0.07)
    ax.set_ylim(-0.07, 0.07)
    ax.set_title(t)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.grid(alpha=0.3)


def draw_curves(ax, d):
    """Weight against offset from the best axis for every weight type."""
    for t, style in zip(TYPES, ['-o', '-s', '-^']):
        ax.plot(d['offsets'], d['weights'][t], style, ms=3, lw=1.8, label=t)
    ax.axvline(0, color='0.5', ls='--', lw=0.8)
    ax.set_xlabel('offset from best axis [deg]')
    ax.set_ylabel('weight')
    ax.set_ylim(-0.03, 1.05)
    ax.set_title('Weights across the wedge')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


def draw_none(ax, pressures, label):
    ax.axis('off')
    n = sum(p < THR for p in pressures)
    ax.text(0, 0.5, f'{label}\nNo wedge ({n} cups engaged)', fontsize=11)


CASES = [('one', 'One engaged', args.one), ('two', 'Two engaged', args.two)]
DATA = {key: case_data(p) for key, _, p in CASES}
weight_bar = cm.ScalarMappable(norm=NORM, cmap=CMAP)

# Combined figure: one row per case, three top views + the weight curves
fig, axes = plt.subplots(2, 4, figsize=(21, 11),
                         gridspec_kw={'width_ratios': [1, 1, 1, 1.25]})
for row, (key, label, pressures) in zip(axes, CASES):
    d = DATA[key]
    if d is None:
        for ax in row:
            ax.axis('off')
        draw_none(row[0], pressures, label)
        continue
    for ax, t in zip(row[:3], TYPES):
        draw_top(ax, d, t)
        ax.set_ylabel('')
    row[0].set_ylabel(f'{label}\n\ny [m]')
    draw_curves(row[3], d)
fig.colorbar(weight_bar, ax=list(axes[:, :3].ravel()), label='weight', shrink=0.6, pad=0.01)
if args.pdf:
    out = Path(args.pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches='tight', pad_inches=PAD)   # page cropped to the figure
    print(f'saved {out}')
if args.save:
    fig.savefig(args.save, dpi=90, bbox_inches='tight')
    print(f'saved {args.save}')
if not (args.save or args.pdf):
    plt.show()
