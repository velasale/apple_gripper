"""
Visualize wedge_of_axes() for: cup A engaged, cups B and C at the same pressure.

Frame: 'gripper_scups_link' axes. Cups lie in the z = 0 plane, +z points toward the apple,
'tool0' sits at (0, 0, -GRIPPER_HEIGHT).

Usage:
    python3 viz_wedge.py [--pa 223] [--pbc 1000] [--two 223,223,1000] [--d_theta 5] [--wedge_angle 60] [--save out.png]
                         [--pdf [PATH]]

Opens three windows: top view (one cup engaged next to two cups engaged, set with --two),
3D twists and cup z-velocity (both for the one-cup case). With --save out.png it writes
out_top.png, out_3d.png and out_zvel.png instead. With --pdf it writes one PDF per plot, each
cropped to the plot: viz_wedge_top.pdf, viz_wedge_3d.pdf and viz_wedge_zvel.pdf, by default in
../data (the gripper package's data folder); --pdf PATH uses PATH's folder and stem.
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
                           net_air_pressure, wedge_of_axes)

R = 0.032                # [m] cup distance to gripper center (same as center_of_rotation)
H = 0.19                 # [m] GRIPPER_HEIGHT
THR = 400                # [hPa] engage threshold
CUP_ANGLES = {'A': np.pi / 3, 'B': np.pi, 'C': -np.pi / 3}
DATA_DIR = Path(__file__).resolve().parents[1] / 'data'    # gripper package data folder

parser = argparse.ArgumentParser()
parser.add_argument('--pa', type=float, default=223, help='pressure at A [hPa] (engaged < 400)')
parser.add_argument('--pbc', type=float, default=1000, help='pressure at B and C [hPa]')
parser.add_argument('--two', type=lambda t: [float(x) for x in t.split(',')],
                    default=[223.0, 223.0, 1000.0],
                    help='pressures pA,pB,pC for the two-engaged top view [hPa]')
parser.add_argument('--d_theta', type=float, default=5, help='wedge spacing [deg]')
parser.add_argument('--wedge_angle', type=float, default=60, help='passed to wedge_of_axes [deg]')
parser.add_argument('--save', type=str, default=None,
                    help='save the figures as <stem>_top/_3d/_zvel next to this path '
                         'instead of showing them')
parser.add_argument('--pdf', nargs='?', const=str(DATA_DIR / 'viz_wedge.pdf'), default=None,
                    help='save one cropped PDF per plot as <stem>_top/_3d/_zvel.pdf '
                         '(default: <gripper package>/data/viz_wedge.pdf)')
args = parser.parse_args()

pressures = [args.pa, args.pbc, args.pbc]
vsum = net_air_pressure(pressures)
best = axis_of_rotation(vsum)
cr = np.array([*center_of_rotation(pressures), 0.0])
tool0 = np.array([0.0, 0.0, -H])
W = wedge_of_axes(pressures, d_theta=args.d_theta, wedge_angle=args.wedge_angle,
                  gripper_height=H)
if len(W) == 0:
    sys.exit(f'No wedge for pressures {pressures} (need exactly 1 or 2 cups engaged).')
v, w = W[:, :3], W[:, 3:]

cups = {k: np.array([R * np.cos(a), R * np.sin(a), 0.0]) for k, a in CUP_ANGLES.items()}
engaged = {k: p < THR for k, p in zip('ABC', pressures)}

# Offset of each candidate from the best axis [deg] -> colour
offsets = np.degrees((np.arctan2(w[:, 1], w[:, 0]) - best + np.pi) % (2 * np.pi) - np.pi)
norm = Normalize(offsets.min(), offsets.max())
colors = cm.coolwarm(norm(offsets))
mid = len(W) // 2
colors[mid] = (0, 0, 0, 1)                 # best axis drawn in black

# Velocity of each cup for every candidate twist: v_cup = v_tool0 + w x (p_cup - p_tool0)
cup_vel = {k: v + np.cross(w, p - tool0) for k, p in cups.items()}

header = (f'pA = {args.pa:.0f} hPa, pB = pC = {args.pbc:.0f} hPa  |  '
          f'best axis = {np.degrees(best):.1f} deg, pivot = ({cr[0]:.4f}, {cr[1]:.4f}) m, '
          f'{len(W)} candidates')
offset_bar = cm.ScalarMappable(norm=norm, cmap='coolwarm')
ring = np.linspace(0, 2 * np.pi, 200)

# ---------- 1. Top view of the cup plane: one cup engaged | two cups engaged ----------
L = 0.045                # [m] display half-length of each axis line
CUP_R = 0.009            # [m] drawn cup radius


def top_case(p):
    """Wedge geometry for the top view of pressures p (None if there is no wedge)."""
    Wp = wedge_of_axes(p, d_theta=args.d_theta, wedge_angle=args.wedge_angle, gripper_height=H)
    if len(Wp) == 0:
        return None
    vsum_p = net_air_pressure(p)
    w_p = Wp[:, 3:]
    return {'p': p, 'w': w_p, 'cr': np.array(center_of_rotation(p)),
            'vs': 0.03 * vsum_p / np.linalg.norm(vsum_p),
            'offsets': np.degrees((np.arctan2(w_p[:, 1], w_p[:, 0]) - axis_of_rotation(vsum_p)
                                   + np.pi) % (2 * np.pi) - np.pi)}


def draw_top(ax, d, top_norm):
    """Top view: cups, the wedge of axes through the pivot (best axis in black) and vSum."""
    p, w_p, cr_p, vs_p = d['p'], d['w'], d['cr'], d['vs']
    cols = cm.coolwarm(top_norm(d['offsets']))
    m = len(w_p) // 2
    cols[m] = (0, 0, 0, 1)                 # best axis drawn in black
    ax.plot(R * np.cos(ring), R * np.sin(ring), color='0.8', lw=1)
    for k, c in cups.items():
        ax.add_patch(plt.Circle(c[:2], CUP_R, color='tab:green' if p['ABC'.index(k)] < THR
                                else 'tab:red', alpha=0.5))
        ax.text(c[0], c[1], f'{k}\n{p["ABC".index(k)]:.0f}', ha='center', va='center',
                fontsize=9)
    for i in range(len(w_p)):
        ax.plot([cr_p[0] - L * w_p[i, 0], cr_p[0] + L * w_p[i, 0]],
                [cr_p[1] - L * w_p[i, 1], cr_p[1] + L * w_p[i, 1]],
                color=cols[i], lw=2.5 if i == m else 0.8, alpha=1 if i == m else 0.6)
        ax.arrow(cr_p[0], cr_p[1], L * w_p[i, 0], L * w_p[i, 1], color=cols[i], width=0.0001,
                 head_width=0.0015, length_includes_head=True, alpha=0.6)
    ax.arrow(0, 0, vs_p[0], vs_p[1], color='k', width=0.0004, head_width=0.003,
             length_includes_head=True)
    ax.text(vs_p[0], vs_p[1], ' vSum', fontsize=9)
    ax.plot(*cr_p, 'k*', ms=14, label='center of rotation')
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.legend(loc='lower left', fontsize=8)
    ax.grid(alpha=0.3)


top_cases = [('One cup engaged', top_case(pressures)), ('Two cups engaged', top_case(args.two))]
top_cases = [(t, d) for t, d in top_cases if d is not None]
# One colour scale for both panels, so a colour means the same offset in each
all_offsets = np.concatenate([d['offsets'] for _, d in top_cases])
top_norm = Normalize(all_offsets.min(), all_offsets.max())
# One square view for both panels that fits everything drawn: axis lines, cups and vSum
ends = np.vstack([np.vstack([d['cr'] + L * d['w'][:, :2], d['cr'] - L * d['w'][:, :2],
                             d['vs'][:2]]) for _, d in top_cases]
                 + [c[:2] + s * CUP_R for c in cups.values() for s in (1, -1)])
lim = np.max(np.abs(ends)) + 0.006

fig1, axes1 = plt.subplots(1, len(top_cases), figsize=(6.5 * len(top_cases) + 1.5, 6),
                           squeeze=False)
for ax, (title, d) in zip(axes1[0], top_cases):
    draw_top(ax, d, top_norm)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_title(title)
fig1.colorbar(cm.ScalarMappable(norm=top_norm, cmap='coolwarm'), ax=list(axes1[0]),
              label='offset from best axis [deg]', shrink=0.8)

# ---------- 2. 3D view: w at the pivot, v at tool0 ----------
fig2 = plt.figure(figsize=(7.5, 7.5))
fig2.suptitle(header, fontsize=9)
ax2 = fig2.add_subplot(1, 1, 1, projection='3d')
ax2.plot(R * np.cos(ring), R * np.sin(ring), 0, color='0.6')
for k, p in cups.items():
    ax2.scatter(*p, s=120, color='tab:green' if engaged[k] else 'tab:red')
    ax2.text(*p, f' {k}')
ax2.plot([0, 0], [0, 0], [0, -H], color='0.6', ls='--')
ax2.scatter(*tool0, s=60, color='k')
ax2.text(*tool0, ' tool0')
ax2.scatter(*cr, s=150, color='k', marker='*')
WS, VS = 0.04, 0.15                      # display scales: w [m per rad/s], v [m per m/s]
for i in range(len(W)):
    lw = 2.5 if i == mid else 1
    ax2.quiver(*cr, *(WS * w[i]), color=colors[i], lw=lw, arrow_length_ratio=0.15)
    ax2.quiver(*tool0, *(VS * v[i]), color=colors[i], lw=lw, arrow_length_ratio=0.1)
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_zlabel('z (toward apple)', labelpad=14)
ax2.set_title(f'Unit twists\nw at pivot (x{WS}), v at tool0 (x{VS})')
ax2.set_box_aspect((1, 1, 1.6))
fig2.colorbar(offset_bar, ax=ax2, label='offset from best axis [deg]', shrink=0.6, pad=0.1)

# ---------- 3. Cup z-velocity per candidate ----------
fig3, ax3 = plt.subplots(figsize=(7.5, 5.5))
fig3.suptitle(header, fontsize=9)
for k, style in zip('ABC', ['-', '--', ':']):
    state = 'engaged' if engaged[k] else 'free'
    ax3.plot(offsets, cup_vel[k][:, 2], style, lw=2, label=f'{k} ({state})')
ax3.axhline(0, color='k', lw=0.8)
ax3.axvline(0, color='0.5', lw=0.8, ls='--')
ax3.set_xlabel('candidate offset from best axis [deg]')
ax3.set_ylabel('z-velocity per 1 rad/s [m/s]')
ax3.set_title('Cup z-velocity per candidate\n(+ closes, - lifts)')
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)

if args.pdf:
    out = Path(args.pdf)
    out.parent.mkdir(parents=True, exist_ok=True)
    for fig, name in ((fig1, 'top'), (fig2, '3d'), (fig3, 'zvel')):
        path = out.with_name(f'{out.stem}_{name}.pdf')
        fig.savefig(path, bbox_inches='tight', pad_inches=0.02)   # page cropped to the plot
        print(f'saved {path}')
if args.save:
    # out.png -> out_top.png, out_3d.png, out_zvel.png
    out = Path(args.save)
    suffix = out.suffix or '.png'
    for fig, name in ((fig1, 'top'), (fig2, '3d'), (fig3, 'zvel')):
        path = out.with_name(f'{out.stem}_{name}{suffix}')
        fig.savefig(path, dpi=110, bbox_inches='tight')
        print(f'saved {path}')
if not (args.save or args.pdf):
    plt.show()
