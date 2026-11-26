"""Build SemRayLoc reference rays from this session's S1 RGB-D keyframes."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cv2
import numpy as np

from core import ReferenceSearch, rotation
from map_folder import MapFolder, map_digest

ROOT = Path(__file__).resolve().parent


def sample_ids(reference, count):
    poses = reference.poses_array()
    current = 0
    nearest = np.full(len(poses), np.inf)
    for _ in range(min(count, len(poses))):
        yield reference.ids[current]
        delta = poses - poses[current]
        angle = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
        distance = np.linalg.norm(delta[:, :2], axis=1) + .8 * np.abs(angle)
        np.minimum(nearest, distance, out=nearest)
        nearest[current] = -np.inf
        current = nearest.argmax()


def build_template(reference, reference_ids, mask_for_id):
    from scipy.spatial import cKDTree
    from semantic import ANGLE, BINS, CLASSES, RASTER, SIZE, STEP, UNKNOWN, structural_points

    poses = reference.poses_array()[:, :2]
    clouds = {label: [] for label in CLASSES}
    for keyframe in reference_ids:
        depth = reference.depth(keyframe)
        if depth is None or depth.dtype != np.uint16 or depth.shape != (reference.height, reference.width):
            raise ValueError(f"Invalid millimetre depth for S1 keyframe {keyframe}")
        masks = mask_for_id(keyframe)
        if masks.shape != (len(CLASSES), SIZE[1], SIZE[0]):
            raise ValueError(f"Invalid SAM masks for S1 keyframe {keyframe}")
        x, y, yaw = reference.poses[keyframe]
        for label, points in structural_points(reference, depth, masks):
            world = points @ rotation(yaw).T + [x, y, 0.]
            clouds[label].append(world[:, :2])

    clouds = {label: np.concatenate(points) for label, points in clouds.items()}
    world = np.concatenate(list(clouds.values()))
    if not world.size:
        raise ValueError("SAM 3.1 found no usable wall, door or window depth in this S1")
    lo = np.minimum(poses.min(0) - 1.4, world.min(0) - .2)
    hi = np.maximum(poses.max(0) + 1.4, world.max(0) + .2)
    width, height = np.ceil((hi - lo) / RASTER).astype(int) + 1
    raster = np.full((height, width), UNKNOWN, dtype=np.uint8)
    for label, points in clouds.items():
        ix, iy = np.rint((points - lo) / RASTER).astype(int).T
        counts = np.zeros_like(raster, dtype=np.int32)
        np.add.at(counts, (iy, ix), 1)
        threshold = 2 if label == CLASSES[0] else 1
        mask = (counts >= threshold).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        raster[mask != 0] = label
    if not np.any(raster != UNKNOWN):
        raise ValueError("No semantic cells survived rasterization")

    origin = poses.min(0) - .60
    upper = poses.max(0) + .60
    xs, ys = (np.arange(a, b + STEP / 2, STEP) for a, b in zip(origin, upper))
    position = np.stack(np.meshgrid(xs, ys), axis=-1)
    allowed = cKDTree(poses).query(position)[0] <= .85
    if reference.occ is not None:
        ij = np.floor((position - reference.occ_origin) / reference.occ_res).astype(int)
        ox = ij[..., 0].clip(0, reference.occ.shape[1] - 1)
        oy = ij[..., 1].clip(0, reference.occ.shape[0] - 1)
        allowed &= reference.occ[oy, ox] < 50
    if not allowed.any():
        raise ValueError("No S1 localization candidates near the recorded trajectory")

    # Cast the same range bins as the simulator, in bounded batches of grid cells.
    phi = np.arange(BINS) * ANGLE
    beams = np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    ranges = np.arange(.30, 8.02, RASTER)
    offsets = beams[:, None, :] * ranges[None, :, None]
    flat = position.reshape(-1, 2)
    depth = np.empty((len(flat), BINS), dtype=np.float32)
    semantic = np.empty((len(flat), BINS), dtype=np.int64)
    for start in range(0, len(flat), 128):
        batch = slice(start, start + 128)
        endpoints = flat[batch, None, None, :] + offsets
        x, y = np.moveaxis(np.rint((endpoints - lo) / RASTER).astype(int), -1, 0)
        within = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        labels = raster[y.clip(0, height - 1), x.clip(0, width - 1)]
        hit = within & (labels != UNKNOWN)
        first = hit.argmax(-1)
        any_hit = hit.any(-1)
        depth[batch] = np.where(any_hit, ranges[first], 8.)
        hit_type = np.take_along_axis(labels, first[..., None], axis=-1)[..., 0]
        semantic[batch] = np.where(any_hit, hit_type, UNKNOWN)

    shape = (*allowed.shape, BINS)
    return dict(origin=origin, position=position, allowed=allowed,
                reference_depth=depth.reshape(shape), reference_semantic=semantic.reshape(shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-map", required=True, type=Path)
    parser.add_argument("--sam-checkpoint", type=Path, default=ROOT / "weights/sam3.1_multiplex.safetensors")
    parser.add_argument("--max-frames", type=int, default=26)
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")

    import torch
    from sam_runtime import load_predictor, segment_image
    from semantic import SIZE

    directory = args.reference_map.expanduser().resolve(strict=True)
    reference = MapFolder(str(directory))
    ReferenceSearch(reference)
    digest = map_digest(directory)
    ids = list(sample_ids(reference, args.max_frames))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with torch.inference_mode(), TemporaryDirectory() as image_dir:
        predictor, _ = load_predictor(args.sam_checkpoint.expanduser().resolve(strict=True))

        def mask_for_id(keyframe):
            color = reference.image(keyframe)
            if color is None or color.shape[:2] != (reference.height, reference.width):
                raise ValueError(f"Invalid color image for S1 keyframe {keyframe}")
            image = cv2.resize(color, SIZE, interpolation=cv2.INTER_AREA)
            masks, timings = segment_image(predictor, image, image_dir)
            print(f"SAM 3.1 S1 keyframe {keyframe}: {sum(timings):.2f} s", flush=True)
            return masks

        template = build_template(reference, ids, mask_for_id)
    if map_digest(directory) != digest:
        raise RuntimeError("The S1 map changed during ray construction")
    output = directory / "semantic_rays.npz"
    with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        np.savez_compressed(staging, **template, map_sha256=digest, reference_ids=ids)
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"Prepared {len(ids)} S1 keyframes: {output}", flush=True)


if __name__ == "__main__":
    main()
