"""First-person walkthrough of a synthetic underground mine with PyVista.

Everything is invented: a spiral ramp, three levels, an exhaust raise and an
ore body as a grade block model. Scale and values are realistic, the mine is not.

    python mine_walkthrough.py              # overview.png + walkthrough.mp4
    python mine_walkthrough.py --gif        # small walkthrough.gif preview instead
"""

import argparse

from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pyvista as pv

DRIFT_RADIUS = 2.5  # 5 m x 5 m heading, as a tube
EYE_OFFSET = -0.8  # eye 1.7 m above the floor of a 5 m drift
RAMP_RADIUS = 40.0
LEVEL_DEPTHS = (-30.0, -60.0, -90.0)  # one ramp turn per level, ~12 % grade
RAISE_X = 200.0
CUTOFF = 1.0  # % Cu
# waste rock grey, ore copper to red; walls outside the block model sample as 0 -> grey
ROCK = LinearSegmentedColormap.from_list("rock", ["#7a7a7a", "#8a7a66", "#b87333", "#d4381e"])


def ramp_points(z_end, step=1.0):
    """Counter-clockwise helix from (R, 0, 0) down to z_end; every turn ends at angle 0."""
    turns = -z_end / 30.0
    length = turns * np.hypot(2 * np.pi * RAMP_RADIUS, 30.0)
    t = np.linspace(0, turns * 2 * np.pi, int(length / step) + 1)
    return np.c_[RAMP_RADIUS * np.cos(t), RAMP_RADIUS * np.sin(t), z_end * t / t[-1]]


def build_mine():
    """Return (drifts, block_model, segments). Drifts carry an 'air velocity' array."""
    segments = {
        "Access": pv.Line((RAMP_RADIUS, -60, 0), (RAMP_RADIUS, 0, 0), resolution=60),
        "Ramp": pv.Spline(ramp_points(LEVEL_DEPTHS[-1]), 1200),
        "Raise": pv.Line((RAISE_X, 0, LEVEL_DEPTHS[-1]), (RAISE_X, 0, 0), resolution=45),
    }
    for i, z in enumerate(LEVEL_DEPTHS, 1):
        segments[f"Level {i}"] = pv.Line((RAMP_RADIUS, 0, z), (RAISE_X, 0, z), resolution=160)

    velocity = {"Access": 2.5, "Ramp": 2.0, "Raise": 6.0, "Level 1": 1.6, "Level 2": 1.1, "Level 3": 0.7}
    rng = np.random.default_rng(7)
    tubes = []
    for name, line in segments.items():
        tube = line.tube(radius=DRIFT_RADIUS, n_sides=28, capping=False)
        tube["air velocity"] = np.full(tube.n_points, velocity[name])
        tube.points += tube.point_normals * rng.normal(0, 0.25, (tube.n_points, 1))  # rough rock walls
        c = tube.cell_centers().points
        if name == "Ramp":  # open the ramp's outer wall where each level leaves it
            hole = np.zeros(len(c), bool)
            for z in LEVEL_DEPTHS:
                hole |= (c[:, 0] > RAMP_RADIUS) & (np.abs(c[:, 1]) < DRIFT_RADIUS) & (np.abs(c[:, 2] - z) < DRIFT_RADIUS)
            tube = tube.extract_cells(~hole).extract_surface(algorithm="dataset_surface")
        elif name.startswith("Level"):  # drop the stub of the level tube that sits inside the ramp
            tube = tube.extract_cells(c[:, 0] > RAMP_RADIUS + DRIFT_RADIUS).extract_surface(algorithm="dataset_surface")
        tubes.append(tube)
    drifts = pv.merge(tubes)

    blocks = pv.ImageData(dimensions=(25, 17, 19), spacing=(5, 5, 5), origin=(140, -40, -110))
    c = blocks.points
    rng = np.random.default_rng(7)  # own seed, so the ore body does not depend on the wall noise
    d2 = ((c[:, 0] - 200) / 45) ** 2 + (c[:, 1] / 25) ** 2 + ((c[:, 2] + 60) / 35) ** 2
    blocks["grade"] = np.clip(2.5 * np.exp(-d2) + rng.normal(0, 0.25, blocks.n_points), 0, None)
    return drifts, blocks, segments


def walk_path(segments, step=2.0):
    """Portal -> ramp down to Level 2 -> along Level 2 until 10 m before the raise."""
    ramp = ramp_points(LEVEL_DEPTHS[1])
    level = np.c_[np.arange(RAMP_RADIUS, RAISE_X - 10, 1.0), np.zeros(int(RAISE_X - 10 - RAMP_RADIUS)), np.full(int(RAISE_X - 10 - RAMP_RADIUS), LEVEL_DEPTHS[1])]
    pts = np.vstack([segments["Access"].points[:-1], ramp[:-1], level])
    # resample at a constant walking step
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    targets = np.arange(0, s[-1], step)
    return np.c_[[np.interp(targets, s, pts[:, k]) for k in range(3)]].T, targets


def zone(p):
    if p[2] > -0.5 and p[1] < 0:
        return "Access"
    if np.isclose(p[2], LEVEL_DEPTHS[1]) and p[0] > RAMP_RADIUS + 1:
        return "Level 2"
    return "Ramp"


def overview(drifts, blocks, filename="overview.png"):
    ore = blocks.threshold(CUTOFF, scalars="grade")
    pl = pv.Plotter(off_screen=True, window_size=(1280, 800))
    pl.add_mesh(drifts, scalars="air velocity", cmap="viridis", smooth_shading=True,
                scalar_bar_args={"title": "Air velocity (m/s)"})
    pl.add_mesh(ore, scalars="grade", cmap="autumn_r", opacity=0.25, show_scalar_bar=False)
    pl.add_text(f"Synthetic mine, ore above {CUTOFF} % Cu", font_size=12)
    pl.camera_position = [(-260, -380, 160), (110, 0, -50), (0, 0, 1)]
    pl.screenshot(filename)
    pl.close()


def walkthrough(drifts, blocks, segments, filename="walkthrough.mp4", fps=30, size=(960, 544), step=2.0):
    # walls show the grade of the rock they cut, sampled from the block model
    walls = drifts.sample(blocks)
    path, dist = walk_path(segments, step)
    pl = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    # cap lamp: a spotlight at the eye that fades with distance
    lamp = pv.Light(light_type="headlight", intensity=1.6, positional=True, cone_angle=80)
    lamp.attenuation_values = (0.6, 0.04, 0.0006)
    pl.add_light(lamp)
    pl.add_mesh(walls, scalars="grade", cmap=ROCK, clim=(0, 2.5), smooth_shading=True, ambient=0.2, diffuse=0.9,
                scalar_bar_args={"title": "Grade (% Cu)", "color": "white"})
    pl.set_background("black")
    if filename.endswith(".gif"):
        pl.open_gif(filename, fps=fps)
    else:
        pl.open_movie(filename, framerate=fps, quality=7)
    cam = pl.camera
    cam.view_angle = 75
    hud = pl.add_text("", position="upper_left", font_size=11, color="white")
    ahead = max(1, round(8 / step))  # look 8 m ahead along the path
    for i, p in enumerate(path[:-ahead]):
        eye = p + (0, 0, EYE_OFFSET)
        cam.position = eye
        cam.focal_point = path[i + ahead] + (0, 0, EYE_OFFSET)
        cam.up = (0, 0, 1)
        cam.clipping_range = (0.2, 1500)
        hud.set_text("upper_left", f"{zone(p)}   depth {-p[2]:.0f} m   walked {dist[i]:.0f} m")
        pl.write_frame()
    pl.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gif", action="store_true", help="write a small walkthrough.gif preview instead of the mp4")
    args = ap.parse_args()
    drifts, blocks, segments = build_mine()
    overview(drifts, blocks)
    if args.gif:  # light preview: small, 10 fps, 6 m per frame
        walkthrough(drifts, blocks, segments, "walkthrough.gif", fps=10, size=(480, 272), step=6.0)
    else:
        walkthrough(drifts, blocks, segments)


if __name__ == "__main__":
    main()
