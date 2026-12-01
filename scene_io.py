"""Scene folder layout and result files.

Everything is expressed in the camera-0 frame, like the ground truth:

    scene/
      point_clouds/000.ply, 001.ply, ...   camera i = i-th file by name
      ground_truth.json                    optional

    result.json (written by write_result) has the same format as the ground truth:
      {"cameras": [{"image": "000", "T_camera0_camera": 4x4}, ...],
       "boxes":   [{"T_camera0_box": 4x4, "length": .., "width": .., "height": ..}, ...]}
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

CLOUDS_SUBDIR = "point_clouds"
GT_FILENAME = "ground_truth.json"
RESULT_FILENAME = "result.json"


def cloud_files(scene: Path) -> list[Path]:
    """Point clouds of a scene. Camera i is the i-th file by name (000.ply -> 0, ...)."""
    return sorted((Path(scene) / CLOUDS_SUBDIR).glob("*.ply"))


def camera_names(scene: Path) -> list[str]:
    """Image names ("000", "001", ...), in the same order as the camera poses."""
    return [f.stem for f in cloud_files(scene)]


def is_scene(path: Path) -> bool:
    path = Path(path)
    return path.is_dir() and bool(cloud_files(path))


def has_ground_truth(scene: Path) -> bool:
    return (Path(scene) / GT_FILENAME).is_file()


def _compact_numbers(text: str) -> str:
    """Put innermost number arrays on one line, so each matrix row stays on one line."""

    def squash(m: re.Match) -> str:
        return "[" + re.sub(r"\s+", " ", m.group(1)).strip() + "]"

    return re.sub(r"\[\s*([-+0-9.eE,\s]+?)\s*\]", squash, text)


def write_result(path: Path, names, poses, boxes) -> Path:
    """Write cameras and boxes in the ground-truth format (camera-0 frame).

    names  image name of each camera ("000", ...), in the order of `poses`
    poses  (n, 4, 4) T_camera0_camera, poses[0] = identity
    boxes  objects with .pose (4x4 T_camera0_box) and .dims (length, width, height)
    """
    data = {
        "cameras": [
            {"image": name, "T_camera0_camera": np.asarray(T, dtype=float).tolist()}
            for name, T in zip(names, poses)
        ],
        "boxes": [
            {
                "T_camera0_box": np.asarray(b.pose, dtype=float).tolist(),
                "length": float(b.dims[0]),
                "width": float(b.dims[1]),
                "height": float(b.dims[2]),
            }
            for b in boxes
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_compact_numbers(json.dumps(data, indent=2)), encoding="utf-8")
    return path
