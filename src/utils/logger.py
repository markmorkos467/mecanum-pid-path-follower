"""Per-step run logging to NPZ (for Python analysis) and CSV (for Excel or anything else).

Log everything, every step. When a real run goes wrong, the log is the only way
to find out why, and you can't go back and record it afterward.

NPZ is numpy's zipped array format: np.load(path)["x"] gives the x column as an array.
"""
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

from config import LOG_DIR


class RunLogger(object):

    def __init__(self):
        self._columns = {}   # name -> list of values, one per step

    def log(self, **fields):
        """Record one step. Call with the same field names every step, e.g. log(t=0.1, x=0.5)."""
        for name, value in fields.items():
            self._columns.setdefault(name, []).append(float(value))

    def add_column(self, name, values):
        """Add a whole column computed after the run (e.g. the cross-track error)."""
        self._columns[name] = [float(v) for v in values]

    def as_arrays(self):
        return {name: np.array(values) for name, values in self._columns.items()}

    def save(self, prefix="run", meta=None, directory=None, tag=""):
        """Write logs/<prefix>_<date>_<time>[_<tag>].npz and .csv. Returns the .npz path.

        meta: dict of extra information (configs, command-line options) saved alongside the
        data, so months from now you can tell what settings produced a run.
        tag: the run's --tag, added to the END of the name (see tag_for_filename) so the
        date still comes first and sorting by name is still sorting by date. The tag is
        also in meta exactly as typed; the file name only has a filesystem-safe copy.
        """
        directory = Path(directory) if directory is not None else LOG_DIR
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = "{}_{}".format(prefix, stamp)
        safe = tag_for_filename(tag)
        if safe:
            name += "_" + safe
        base = directory / name
        n = 2
        while Path(str(base) + ".npz").exists():   # same second, same tag: don't overwrite
            base = directory / ("%s_%d" % (name, n))
            n += 1
        arrays = self.as_arrays()

        np.savez(str(base) + ".npz", meta_json=json.dumps(meta or {}), **arrays)

        names = list(arrays)
        with open(str(base) + ".csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(names)
            for row in zip(*(arrays[n] for n in names)):
                writer.writerow(["{:.6g}".format(v) for v in row])
        return str(base) + ".npz"


def tag_for_filename(tag, max_len=40):
    """A tag made safe for a file name: "tangent kp2/fast" -> "tangent-kp2-fast".

    Letters, digits, '.', '+' and '-' are kept; anything else (spaces, slashes, quotes, ...)
    becomes '-', so the name works on every OS and in a shell without quoting.
    """
    s = re.sub(r"[^A-Za-z0-9.+-]+", "-", str(tag or "")).strip("-.")
    return s[:max_len].rstrip("-.")


def load_run(path):
    """Load a saved run. Returns (arrays dict, meta dict)."""
    data = np.load(path)
    arrays = {k: data[k] for k in data.files if k != "meta_json"}
    meta = json.loads(data["meta_json"].item()) if "meta_json" in data.files else {}
    return arrays, meta
