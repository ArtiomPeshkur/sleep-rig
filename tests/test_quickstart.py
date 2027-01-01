"""The README quickstart must run without data and land most clicks near the up-state."""
import os, runpy

EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples",
                  "quickstart_synthetic.py")


def test_quickstart_runs():
    n, hit = runpy.run_path(EX)["main"]()
    assert n > 30
    assert hit > 50   # chance is 25%
