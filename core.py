"""Shared SE(2), bounded candidate ranking, and frame consensus."""
from math import atan2, cos, isfinite, pi, sin
import numpy as np

POSITION_TOLERANCE = .30
YAW_TOLERANCE = np.radians(5.)
CANDIDATE_LIMIT = 3
LOCAL_THRESHOLD = .47
GLOBAL_THRESHOLD = .51
RADIUS = 1.25


def wrap(angle):
    return (angle + pi) % (2*pi) - pi


def rotation(yaw):
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


def compose(pose, relative):
    x, y, yaw = pose
    dx, dy, dyaw = relative
    c, s = cos(yaw), sin(yaw)
    return (x + c*dx - s*dy, y + s*dx + c*dy, wrap(yaw + dyaw))


def inverse(pose):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    return (-c*x - s*y, s*x - c*y, -yaw)


def independent_view(pose, previous):
    return all(np.hypot(p[0]-pose[0], p[1]-pose[1]) >= .09 or
               abs(wrap(p[2]-pose[2])) >= np.radians(11.) for p in previous)


class FrameConsensus:
    def __init__(self):
        self.evidence = {}
        self.locked = None
        self.support = []

    def add(self, frame_id, start_pose):
        if self.locked is not None or frame_id in self.evidence or not all(map(isfinite, start_pose)):
            return
        self.evidence[frame_id] = start_pose
        self.support = [fid for fid, p in self.evidence.items()
                        if np.hypot(p[0]-start_pose[0], p[1]-start_pose[1]) < POSITION_TOLERANCE
                        and abs(wrap(p[2]-start_pose[2])) < YAW_TOLERANCE]
        if len(self.support) >= 3:
            samples = np.array([self.evidence[fid] for fid in self.support])
            yaw = atan2(np.sin(samples[:, 2]).mean(), np.cos(samples[:, 2]).mean())
            self.locked = (float(samples[:, 0].mean()), float(samples[:, 1].mean()), yaw)


class ReferenceSearch:
    def __init__(self, reference):
        self.ids = np.asarray(reference.ids)
        if self.ids.size == 0:
            raise ValueError("S1 contains no reference keyframes")
        self.poses = reference.poses_array()
        self.gallery = reference.desc("eigen")
        if self.gallery.shape != (len(self.ids), 2048) or not np.isfinite(self.gallery).all():
            raise ValueError("S1 EigenPlaces row count or descriptor values do not match poses")

    def rank(self, description, offset, priors, use_local=True):
        indices = np.arange(len(self.ids))
        boost = np.zeros(len(indices), dtype=float)
        local = False
        if priors and use_local:
            selected = np.zeros(len(indices), dtype=bool)
            for p in priors:
                x, y, yaw = compose((p["x"], p["y"], p["yaw"]), offset)
                eligible = np.hypot(self.poses[:, 0]-x, self.poses[:, 1]-y) <= RADIUS
                selected |= eligible
                confidence = .025*(1+np.cos(self.poses[:, 2]-yaw))
                boost = np.maximum(boost, np.where(eligible, confidence, 0.))
            if int(np.count_nonzero(selected)) >= 5:
                indices = np.flatnonzero(selected)
                local = True
        ranked = description @ self.gallery[indices].T
        accepted = np.flatnonzero(ranked >= (LOCAL_THRESHOLD if local else GLOBAL_THRESHOLD))
        scores = ranked[accepted] + (boost[indices[accepted]] if local else 0.)
        selected = accepted[np.argsort(-scores, kind="stable")[:CANDIDATE_LIMIT]]
        return [(int(self.ids[indices[j]]), float(ranked[j])) for j in selected], local, len(indices)

