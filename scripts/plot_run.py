#!/usr/bin/env python3
"""Plot a run log (.npz) as the standard 6-panel PNG (path_plots.plot_path_run).

    python scripts/plot_run.py logs/sim_20261128_101500.npz
    python scripts/plot_run.py logs/real_....npz --save figure.png

Runs already get this PNG when they finish; use this to redraw an old log (e.g. after the
plot code changed).
"""
import argparse

from path_plots import plot_path_run


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path")
    parser.add_argument("--save", help="save the figure to this image file (default: next to the log)")
    args = parser.parse_args()
    print(plot_path_run(args.path, save=args.save))


if __name__ == "__main__":
    main()
