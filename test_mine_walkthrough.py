import numpy as np

from mine_walkthrough import DRIFT_RADIUS, LEVEL_DEPTHS, build_mine, walk_path


def test_path_stays_inside_the_drifts():
    drifts, blocks, segments = build_mine()
    path, dist = walk_path(segments)
    assert np.isclose(path[0, 2], 0) and np.isclose(path[-1, 2], LEVEL_DEPTHS[1])
    assert np.diff(dist).max() <= 2.0 + 1e-9
    # every camera point is closer to some drift wall than the drift radius
    centers = np.vstack([s.points for s in segments.values()])
    gap = np.min(np.linalg.norm(path[:, None, :] - centers[None, ::3, :], axis=2), axis=1)
    assert gap.max() < DRIFT_RADIUS


def test_ore_body_exists():
    _, blocks, _ = build_mine()
    assert blocks.threshold(1.0, scalars="grade").n_cells > 100
