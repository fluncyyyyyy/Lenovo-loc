"""Local SAM 3.1 checkpoint loading and structural masks."""
import inspect
import io
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from sam3.model_builder import build_sam3_multiplex_video_predictor

LABELS = ("wall", "door", "window")


def load_predictor(checkpoint):
    weights = load_file(str(checkpoint), device="cpu")
    original_load = torch.load

    def load_checkpoint(source, *args, **kwargs):
        path = source if isinstance(source, (str, Path)) else getattr(source, "name", None)
        if path and Path(path).resolve() == checkpoint:
            return weights
        return original_load(source, *args, **kwargs)

    with patch.object(torch, "load", side_effect=load_checkpoint), redirect_stdout(io.StringIO()):
        predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(checkpoint),
            max_num_objects=8,
            use_fa3=False,
            use_rope_real=False,
            async_loading_frames=False,
        )

    parameters = dict(predictor.model.named_parameters())
    missing = sorted(set(parameters) - weights.keys())
    mismatched = sorted(
        name for name, parameter in parameters.items()
        if name in weights and parameter.shape != weights[name].shape
    )
    if missing or mismatched:
        raise ValueError(f"Checkpoint parameter mismatch: {missing=}, {mismatched=}")

    init_state = predictor.model.init_state
    if "offload_state_to_cpu" not in inspect.signature(init_state).parameters:
        # The shared predictor sends this flag even when multiplex leaves it disabled.
        def init_multiplex_state(*, offload_state_to_cpu=False, **kwargs):
            if offload_state_to_cpu:
                raise ValueError("This SAM 3.1 revision cannot offload tracking state")
            return init_state(**kwargs)

        predictor.model.init_state = init_multiplex_state

    predictor.model.batched_grounding_batch_size = 1
    predictor.model.postprocess_batch_size = 1
    return predictor, len(parameters)


def segment_image(predictor, image, temp):
    path = Path(temp) / "000000.jpg"
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    channels = []
    times = []
    for label in LABELS:
        start = perf_counter()
        sid = predictor.handle_request(dict(type="start_session", resource_path=temp,
                                            offload_video_to_cpu=True))["session_id"]
        try:
            prompt = predictor.handle_request(dict(type="add_prompt", session_id=sid,
                                                    frame_index=0, text=label))
            output = prompt["outputs"]
            masks = np.asarray(output["out_binary_masks"], dtype=bool)
            union = masks.any(axis=0) if len(masks) else np.zeros(image.shape[:2], bool)
            channels.append(union)
        finally:
            predictor.handle_request(dict(type="close_session", session_id=sid))
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    return np.stack(channels), times
