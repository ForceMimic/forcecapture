"""Run an unmodified ForceCapture script headless.

Usage: python docker/fc_shim.py <script.py> [script args...]

The repository root is put on sys.path (the scripts import ``configs.pose`` and ``utils``),
``open3d.visualization.draw_geometries`` is replaced by a no-op (tare_pyft.py opens a blocking
viewer at the end of its offline branch), and the script is executed with ``runpy`` as
``__main__``. pynput needs an X server at import time; run_demo.py starts Xvfb for that.
"""
import os
import runpy
import sys

import open3d as o3d

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _no_viewer(geometries, *args, **kwargs):
    print(f"[shim] skipped open3d viewer with {len(geometries)} geometries")


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: fc_shim.py <script.py> [args...]")
    script = os.path.abspath(sys.argv[1])
    sys.path.insert(0, REPO)
    o3d.visualization.draw_geometries = _no_viewer
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
