"""score_wedge_by_manipulability(): Jacobian correctness and the singularity stop."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'gripper'))
from air_functions import score_wedge_by_manipulability, wedge_of_axes  # noqa: E402, I100

WEDGE = wedge_of_axes([223.0, 1000.0, 1000.0], d_theta=5, gripper_height=0.195)
R = np.eye(3)
HEALTHY = np.array([0.0, -1.2, 1.5, -1.9, -1.57, 0.0])     # elbow bent, wrist 2 at -90 deg

DH = np.array([[0, 0, 0.1625], [np.pi / 2, 0, 0], [0, -0.4250, 0], [0, -0.3922, 0.1333],
               [np.pi / 2, 0, 0.0997], [-np.pi / 2, 0, 0.0996]])


def flange(q):
    T = np.eye(4)
    for (al, a, d), qi in zip(DH, q):
        ct, st, ca, sa = np.cos(qi), np.sin(qi), np.cos(al), np.sin(al)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d],
                          [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]])
    return T


def numeric_jacobian(q, h=1e-6):
    J, T0 = np.zeros((6, 6)), flange(q)
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = h
        T1 = flange(q + dq)
        J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / h
        dR = (T1[:3, :3] - T0[:3, :3]) / h @ T0[:3, :3].T
        J[3:, i] = [dR[2, 1], dR[0, 2], dR[1, 0]]
    return J


def logged_row(tmp_path, q, **kw):
    path = tmp_path / 'm.csv'
    weights = score_wedge_by_manipulability(WEDGE, q, R, csv_path=path, call_index=0, **kw)
    with open(path) as f:
        row = next(csv.DictReader(f))
    J = np.array([float(row[f'J_{r}{c}']) for r in range(6) for c in range(6)]).reshape(6, 6)
    return weights, row, J


def test_jacobian_matches_numeric(tmp_path):
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(-np.pi, np.pi, 6)
        (tmp_path / 'm.csv').unlink(missing_ok=True)
        _, _, J = logged_row(tmp_path, q, condition_threshold=np.inf, manipulability_threshold=0)
        assert np.allclose(J, numeric_jacobian(q), atol=1e-5)


def test_healthy_pose_keeps_normalized_weights(tmp_path):
    weights, row, _ = logged_row(tmp_path, HEALTHY)
    assert float(row['condition']) < 80 and float(row['yoshikawa']) > 0.01
    assert np.isclose(weights.max(), 1.0) and np.isclose(weights.min(), 0.0)   # min-max kept
    assert np.allclose([float(row[f'q_{i}']) for i in range(6)], HEALTHY)


def test_elbow_singularity_zeroes_all_weights(tmp_path):
    q = HEALTHY.copy()
    q[2] = 0.02                                        # arm almost straight
    weights, row, _ = logged_row(tmp_path, q)
    assert float(row['condition']) > 80
    assert np.all(weights == 0)


def test_wrist_singularity_zeroes_all_weights(tmp_path):
    q = HEALTHY.copy()
    q[4] = 0.01                                        # wrist 1 and wrist 3 axes almost parallel
    weights, _, _ = logged_row(tmp_path, q)
    assert np.all(weights == 0)


def test_linear_rows_alone_miss_the_elbow_singularity():
    # Why the check uses the full Jacobian: J[:3, :] stays well conditioned near the elbow singularity
    q = HEALTHY.copy()
    q[2] = 0.02
    s = np.linalg.svd(numeric_jacobian(q)[:3], compute_uv=False)
    assert s[0] / s[-1] < 20
