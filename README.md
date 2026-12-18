# mine-walkthrough

A first-person walkthrough of a synthetic underground mine, built with [PyVista](https://pyvista.org).

![walkthrough](walkthrough.gif)

![overview](overview.png)

Everything is invented. The scale and values are realistic, but the mine itself is synthetic:

- a portal access and a spiral ramp with a grade of about 12 %, made with `pv.Spline`;
- three levels and an exhaust raise, made with `pv.Line`. Each line becomes a 5 m x 5 m heading with `tube()`, and the walls get some rock roughness;
- a copper ore body, as a grade block model (`pv.ImageData`).

The overview colors the drifts by air velocity. It also shows the blocks above the cut-off grade, which `threshold()` selects.

In the walkthrough, the camera walks down the ramp to Level 2 and then along the level into the ore body. The walls are colored by the grade of the rock they cut, which `sample()` takes from the block model. A positional light at the eye works as a cap lamp.

## Run

```bash
pip install -r requirements.txt
python mine_walkthrough.py          # overview.png + walkthrough.mp4 (about 8 s)
python mine_walkthrough.py --gif    # small walkthrough.gif preview
pytest -q
```

To walk your own mine, replace the lines in `build_mine()` with your drift centerlines. They can be polylines exported from a mine design package, in local coordinates. Then build the camera path in `walk_path()` from the same points.

## License

MIT
