"""Cold stream trials in independent processes, then resume the regular campaign."""

import os
import sys
from demand import LAB


def follow(e, folder, data, cases, original):
    if not (LAB / "capacity48-outside3/scores.json").exists():
        os.execv(sys.executable, [sys.executable, "-Bu", "elastic.py"])
