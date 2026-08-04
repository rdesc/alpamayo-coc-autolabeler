"""Minimal TruckDrive ``gt_trajectory.txt`` pose parsing for meta-action labeling.

Independent, lightweight reimplementation of the pose parsing used by
``alpamayo-recipes``' ``alpamayo.data.truckdrive._ScenePoses`` (not imported
directly, to avoid pulling in that repo's torch/hydra/alpamayo_r1 dependency
chain just to read a text file). Column format and interpolation semantics
match that module.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from meta_action.utils.constant import DELTA_TIMESTAMP


class TruckDrivePoses:
    """Parsed ego pose track for one TruckDrive scene.

    ``gt_trajectory.txt`` columns (whitespace-separated, header lines
    starting with ``#`` or non-numeric junk are skipped)::

        SYNC_KEY  t_sec  x  y  z  qx  qy  qz  qw
    """

    def __init__(self, text: str) -> None:
        t: list = []
        xyz: list = []
        quat: list = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("refined"):
                continue
            fields = line.split()
            if len(fields) < 9:
                continue
            try:
                row_t = float(fields[1])
                row_xyz = [float(fields[2]), float(fields[3]), float(fields[4])]
                row_quat = [float(fields[5]), float(fields[6]), float(fields[7]), float(fields[8])]
            except ValueError:
                continue
            t.append(row_t)
            xyz.append(row_xyz)
            quat.append(row_quat)

        if len(t) < 2:
            raise ValueError("pose file has fewer than 2 valid rows")

        self.t = np.asarray(t, dtype=np.float64)
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.quat = np.asarray(quat, dtype=np.float64)  # x, y, z, w
        self._rot = Rotation.from_quat(self.quat)
        self._slerp = Slerp(self.t, self._rot)

    @property
    def t_min(self) -> float:
        return float(self.t[0])

    @property
    def t_max(self) -> float:
        return float(self.t[-1])

    def resample_uniform(self, dt: float = DELTA_TIMESTAMP) -> Tuple[np.ndarray, np.ndarray]:
        """Resample onto a uniform ``dt``-spaced grid spanning the full scene.

        Returns ``(xyz (T, 3), rot_matrices (T, 3, 3))``, body orientation
        from the quaternion (not the position-tangent heading used by the
        Alpamayo SFT loader -- see module docstring).
        """
        num_steps = int(np.floor((self.t_max - self.t_min) / dt)) + 1
        ts = self.t_min + dt * np.arange(num_steps)
        ts = np.clip(ts, self.t_min, self.t_max)

        xyz = np.stack([np.interp(ts, self.t, self.xyz[:, d]) for d in range(3)], axis=-1)
        rot = self._slerp(ts).as_matrix()  # (T, 3, 3)
        return xyz, rot


def build_ego_agent_trajdata(poses: TruckDrivePoses, dt: float = DELTA_TIMESTAMP) -> Dict[str, object]:
    """Build the single-agent ``agent_trajdata`` dict the meta-action classifiers expect.

    Mirrors the fields ``meta_action.utils.trajdata.agents.get_agent_data``
    extracts from a real trajdata ``SceneBatch``, but built directly from a
    resampled TruckDrive pose track. Ego-only (agent index 0, name "ego").
    """
    xyz, rot = poses.resample_uniform(dt)

    # Quaternion/body heading: yaw of the body-forward (rotation matrix x-axis)
    # projected onto the ground plane, per the requested heading_source="quaternion".
    body_fwd_xy = rot[:, :2, 0]
    body_fwd_xy = body_fwd_xy / (np.linalg.norm(body_fwd_xy, axis=1, keepdims=True) + 1e-9)
    heading = np.arctan2(body_fwd_xy[:, 1], body_fwd_xy[:, 0])  # (T,)

    xy = xyz[:, :2]
    vel_xy = np.gradient(xy, dt, axis=0)  # (T, 2) m/s, central differences
    speed = np.linalg.norm(vel_xy, axis=1)  # (T,)
    # Signed speed along heading: vx*cos(h) + vy*sin(h) (same formula as
    # meta_action.utils.trajdata.agents.get_agent_data's agent_speed_along_heading).
    speed_along_heading = vel_xy[:, 0] * np.cos(heading) + vel_xy[:, 1] * np.sin(heading)

    agent_xyh = np.concatenate([xy, heading[:, None]], axis=1)  # (T, 3)
    ego_xyzh = np.concatenate([xyz, heading[:, None]], axis=1)  # (T, 4)

    return {
        "agent_names": ["ego"],
        "agent_xyh": torch.from_numpy(agent_xyh).float().unsqueeze(0),  # (1, T, 3)
        "agent_speed": torch.from_numpy(speed).float().unsqueeze(0),  # (1, T)
        "agent_speed_along_heading": torch.from_numpy(speed_along_heading).float().unsqueeze(0),
        "agent_type": torch.zeros(1, dtype=torch.int64),
        "ego_xyzh": torch.from_numpy(ego_xyzh).float(),  # (T, 4)
    }
