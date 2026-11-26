"""Run the geometry and optional GPU model self-check without ROS or a camera."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from core import FrameConsensus, ReferenceSearch, compose, inverse, wrap
from map_folder import MapFolder, map_digest
from native_bridge import NativeGeometry

ROOT = Path(__file__).resolve().parent


def geometry_test(args, reference):
    expected = json.loads((args.fixture_dir/"manifest.json").read_text(encoding="utf-8"))
    consensus = FrameConsensus()
    geometry = NativeGeometry(args.binary,reference,ROOT/"geometry.json",timeout=8.)
    try:
        for i, frame in enumerate(expected["frames"], 1):
            color = cv2.imread(str(args.fixture_dir/frame["rgb"]))
            depth = cv2.imread(str(args.fixture_dir/frame["depth"]),cv2.IMREAD_UNCHANGED)
            geometry.write_query(color,depth)
            pair = geometry.match(i,frame["ref_id"],float(i),(reference.fx,reference.fy,reference.cx,reference.cy),
                                  reference.T_base_camera)
            if not pair["success"]:
                raise RuntimeError(f"sample {i} failed native geometry: {pair['message']}")
            query_pose = compose(reference.poses[frame["ref_id"]],pair["transform"])
            relative = (*frame["relative_xy"],frame["relative_yaw"])
            consensus.add(i,compose(query_pose,inverse(relative)))
    finally:
        geometry.close()
    if consensus.locked is None or len(consensus.support) != 3:
        raise RuntimeError("geometry smoke check did not find three agreeing views")
    error = np.linalg.norm(np.asarray(consensus.locked[:2])-expected["truth"][:2])
    yaw = abs(np.degrees(wrap(consensus.locked[2]-expected["truth"][2])))
    if error > .10 or yaw > 5:
        raise RuntimeError(f"smoke check pose is out of bounds: {error:.3f} m, {yaw:.2f} deg")
    print(f"Native RGB-D and 3-frame check OK ({error:.3f} m, {yaw:.2f} deg)",flush=True)


def single_pair_test(args, reference):
    frame = reference.ids[0]
    geometry = NativeGeometry(args.binary, reference, ROOT/"geometry.json", timeout=8.)
    try:
        geometry.write_query(reference.image(frame), reference.depth(frame))
        pair = geometry.match(1, frame, 1., (reference.fx, reference.fy, reference.cx, reference.cy),
                              reference.T_base_camera)
        if not pair["success"]:
            raise RuntimeError(f"S1 native self-match failed: {pair['message']}")
    finally:
        geometry.close()
    print("Native RGB-D self-match OK", flush=True)


def models_test(args, reference):
    import torch
    from eigenplaces_model import EigenPlaces, describe_rgb
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    torch.set_num_threads(2)
    module = EigenPlaces().eval().to(device)
    module.load_state_dict(torch.load(args.eigen_weights,map_location="cpu",weights_only=True),strict=True)
    bgr = reference.image(reference.ids[0])
    description = describe_rgb(module,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),device)
    if description.shape != (2048,) or not np.isfinite(description).all():
        raise RuntimeError("EigenPlaces produced invalid descriptors")
    score = float(description @ reference.desc("eigen")[0])
    if score < .98:
        raise RuntimeError(f"EigenPlaces and this S1 gallery disagree: cosine={score:.4f}")
    print(f"EigenPlaces OK, reference cosine {score:.4f}",flush=True)
    if args.visual_only:
        return
    from sam_runtime import load_predictor, segment_image
    from semantic import SemanticSpin
    semantic = SemanticSpin(reference, args.reference_map/"semantic_rays.npz", map_digest(args.reference_map))
    with torch.inference_mode(), TemporaryDirectory() as stage:
        predictor, loaded = load_predictor(args.sam_checkpoint.resolve(strict=True))
        masks, durations = segment_image(predictor,cv2.resize(bgr,(640,360),interpolation=cv2.INTER_AREA),stage)
        if masks.shape != (3,360,640):
            raise RuntimeError("SAM 3.1 produced invalid RGB-mask dimensions")
        semantic.project(reference.depth(reference.ids[0]),masks,0.)
    print(f"SAM 3.1 and S1 rays OK ({loaded} tensors, {sum(durations):.2f} s for three prompts)",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-only",action="store_true")
    parser.add_argument("--models-only",action="store_true")
    parser.add_argument("--visual-only",action="store_true")
    parser.add_argument("--reference-map",type=Path,required=True)
    parser.add_argument("--fixture-dir",type=Path,help="optional RGB-D test fixture for this exact map")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--binary",type=Path,default=ROOT/"build/active_reloc_geometry")
    parser.add_argument("--eigen-weights",type=Path,default=ROOT/"weights/eigenplaces.pth")
    parser.add_argument("--sam-checkpoint",type=Path,default=ROOT/"weights/sam3.1_multiplex.safetensors")
    args=parser.parse_args()
    if args.geometry_only and args.models_only:
        parser.error("select at most one of --geometry-only and --models-only")
    cv2.setNumThreads(1)
    args.reference_map = args.reference_map.expanduser().resolve(strict=True)
    reference=MapFolder(str(args.reference_map))
    ReferenceSearch(reference)
    if not args.models_only:
        if args.fixture_dir is None:
            single_pair_test(args,reference)
        else:
            geometry_test(args,reference)
    if not args.geometry_only:
        models_test(args,reference)


if __name__=="__main__":
    main()

