"""Adapt SAM 3.1 RGB-D observations and an S1 map to the official SemRayLoc matcher."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from core import rotation

HERE = Path(__file__).resolve().parent
SIZE = (640, 360)

SEM_RAY_LOC = HERE / "third_party" / "semrayloc"
if not (SEM_RAY_LOC / "utils/localization_utils.py").is_file():
    raise FileNotFoundError("SemRayLoc is missing. Run python3 fetch_semrayloc.py first.")
sys.path.insert(0, str(SEM_RAY_LOC))
from evaluation.candidate_extractor import extract_top_k_locations
from evaluation.localization_helpers import combine_prob_volumes, get_max_over_orientation
from modules.semantic.semantic_mapper import ObjectType
from utils.localization_utils import localize

CLASSES = (ObjectType.WALL.value, ObjectType.DOOR.value, ObjectType.WINDOW.value)
UNKNOWN = ObjectType.UNKNOWN.value
BINS = 36
STEP = .25
RASTER = .05
ANGLE = 2 * np.pi / BINS
RADIUS = 1.25


def local_points(m, depth, mask, stride):
    sx, sy = SIZE[0] / depth.shape[1], SIZE[1] / depth.shape[0]
    cx, cy = (m.cx + .5) * sx - .5, (m.cy + .5) * sy - .5
    depth = cv2.resize(depth, SIZE, interpolation=cv2.INTER_NEAREST)
    y, x = np.where(mask[::stride, ::stride])
    y, x = y * stride, x * stride
    z = depth[y, x] * .001
    good = (z > .24) & (z < 7.8)
    x, y, z = x[good], y[good], z[good]
    optic = np.column_stack(((x-cx)*z/(m.fx*sx), (y-cy)*z/(m.fy*sy), z))
    return optic @ m.T_base_camera[:3, :3].T + m.T_base_camera[:3, 3]


def structural_points(m, depth, masks):
    cleaned = [masks[0] & ~(masks[1] | masks[2]), masks[1], masks[2]]
    for label, mask in zip(CLASSES, cleaned):
        points = local_points(m, depth, mask, stride=5)
        floor_cut = .50 if label == ObjectType.WALL.value else .22
        yield label, points[(points[:, 2] > floor_cut) & (points[:, 2] < 2.8)]


class SemanticSpin:
    def __init__(self, camera, template, expected_digest):
        self.m = camera
        if not Path(template).is_file():
            raise FileNotFoundError(f"Missing {template}. Run prepare-s1 on the current map.")
        with np.load(template, allow_pickle=False) as data:
            if "map_sha256" not in data or str(data["map_sha256"]) != expected_digest:
                raise ValueError("Semantic rays do not match this S1. Run prepare-s1 on the current map.")
            self.origin = data["origin"].copy()
            self.position = data["position"].copy()
            self.allowed = data["allowed"].copy()
            self.reference_depth = torch.from_numpy(data["reference_depth"].copy())
            self.reference_semantic = torch.from_numpy(data["reference_semantic"].copy())
        self.reset()


    def reset(self):
        self.rays = [[] for _ in range(BINS)]
        self.accepted_frames = 0
        self.fresh_rays = []

    def project(self, depth, masks, relative_yaw):
        by_sector = [[] for _ in range(BINS)]
        for label, points in structural_points(self.m, depth, masks):
            points = points @ rotation(relative_yaw).T
            angles = np.arctan2(points[:, 1], points[:, 0])
            r = np.linalg.norm(points[:, :2], axis=-1)
            matching = np.rint(angles/ANGLE).astype(int) % BINS
            for sector in np.unique(matching):
                samples = r[matching == sector]
                if len(samples) >= 4:
                    by_sector[sector].append((label, float(np.median(samples)), len(samples)))
        fresh = []
        for sector, samples in enumerate(by_sector):
            if samples:
                label, distance, support = max(samples, key=lambda x: x[2] * (1.6 if x[0] else 1))
                self.rays[sector].append((label, distance))
                fresh.append([sector, label, round(distance, 3), support])
        self.fresh_rays = fresh
        if fresh:
            self.accepted_frames += 1
        return fresh

    def estimate(self, include_heat=False):
        observed = {}
        for sector, samples in enumerate(self.rays):
            if samples:
                cls = int(np.bincount([c for c, _ in samples], minlength=4).argmax())
                observed[sector] = cls, np.median([d for c, d in samples if c == cls])
        if len(observed) < 5 or self.accepted_frames < 2:
            return [], len(observed), []
        depth, semantics = [], []
        # One-ray calls handle unsampled sectors without inventing a depth or label.
        # Rotate the resulting orientation dimension to the shared start heading.
        for sector, (label, distance) in observed.items():
            dv, *_ = localize(self.reference_depth, torch.tensor([distance], dtype=torch.float32),
                              orn_slice=BINS, return_np=False, lambd=.60)
            sv, *_ = localize(self.reference_semantic, torch.tensor([label]),
                              orn_slice=BINS, return_np=False, lambd=2.0,
                              localize_type="semantic", semantic_weights=[1., 3., 3., 1.5])
            depth.append(torch.roll(dv, -sector, dims=2))
            semantics.append(torch.roll(sv, -sector, dims=2) * (1.0 if label == 0 else 2.0))
        structure = torch.stack(depth).mean(0)
        semantic = torch.stack(semantics).sum(0)/sum(1 if label == 0 else 2 for label, _ in observed.values())
        joint = combine_prob_volumes(structure, semantic, .72, .28)
        probability, headings = get_max_over_orientation(joint)
        pm = probability.numpy().copy()
        pm[~self.allowed] = -1
        rows = extract_top_k_locations(pm, headings.numpy(), K=3, min_dist_m=1.8,
                                       resolution_m_per_pixel=STEP, num_orientations=BINS)
        champs = []
        for row in rows:
            if row["prob_value"] < 0:
                continue
            x, y = self.origin + STEP*np.array([row["x"], row["y"]])
            champs.append(dict(x=float(x), y=float(y), yaw=row["orientation_radians"],
                               score=row["prob_value"], radius=RADIUS))
        grid = [[round(float(x), 3), round(float(y), 3), round(float(v), 3)]
                for (x, y), v in zip(self.position[self.allowed], pm[self.allowed])] if include_heat else []
        return champs, len(observed), grid
