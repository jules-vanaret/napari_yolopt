from __future__ import annotations

from typing import List

import numpy as np
from shapely.geometry import Polygon


def _mask_to_polygon(mask: np.ndarray) -> np.ndarray:
    from skimage.measure import find_contours

    contours = find_contours(mask, 0.5)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    largest_contour = max(contours, key=len)
    return largest_contour.astype(np.float32)


def _refine_polygons_with_microsam(
    image: np.ndarray,
    fused_polys: List[Polygon],
    predictor=None,
    batch_size: int = 128,
) -> tuple[List[Polygon], object]:
    """Refine shapely polygons using Micro-SAM.

    Returns (refined_polys, predictor) where predictor may be reused.
    """
    import torch
    from skimage.draw import polygon2mask

    from micro_sam.inference import batched_inference
    from micro_sam.prompt_based_segmentation import (
        _compute_box_from_mask,
        _compute_logits_from_mask,
    )
    from micro_sam.util import (
        get_sam_model,
        precompute_image_embeddings,
        set_precomputed,
    )

    if predictor is None:
        predictor = get_sam_model(model_type="vit_h")

    if not fused_polys:
        return fused_polys, predictor

    image_shape = image.shape[:2]
    prompt_masks = []
    prompt_boxes = []
    valid_indices = []
    for idx, poly in enumerate(fused_polys):
        if poly.geom_type != "Polygon":
            continue
        coords_xy = np.array(poly.exterior.coords, dtype=np.float32)
        coords = coords_xy[:, [1, 0]]
        if coords.shape[0] < 3:
            continue
        mask = polygon2mask(image_shape, coords)
        if not mask.any():
            continue
        prompt_masks.append(mask)
        prompt_boxes.append(_compute_box_from_mask(mask))
        valid_indices.append(idx)

    if not prompt_masks:
        return fused_polys, predictor

    embeddings = precompute_image_embeddings(
        predictor=predictor,
        input_=image,
        ndim=2,
        verbose=False,
    )

    logits_masks = np.stack(
        [_compute_logits_from_mask(mask) for mask in prompt_masks], axis=0
    )
    logits_masks = torch.from_numpy(logits_masks).float().to(predictor.device)
    prompt_boxes_np = np.stack(prompt_boxes, axis=0)

    set_precomputed(predictor, embeddings)

    # Attempt batched inference, retrying with smaller batch sizes on OOM.
    bs = int(batch_size)
    last_exc = None
    for attempt in range(4):
        try:
            batched_results = batched_inference(
                predictor=predictor,
                image=None,
                batch_size=bs,
                return_instance_segmentation=False,
                logits_masks=logits_masks,
                boxes=prompt_boxes_np,
            )
            last_exc = None
            break
        except RuntimeError as exc:
            last_exc = exc
            msg = str(exc).lower()
            if "out of memory" in msg or "cuda out of memory" in msg:
                try:
                    import gc

                    torch.cuda.empty_cache()
                    gc.collect()
                except Exception:
                    pass
                # reduce batch and retry
                new_bs = max(1, bs // 2)
                if new_bs == bs:
                    # cannot reduce further
                    break
                bs = new_bs
                continue
            # not an OOM error -> re-raise
            raise
    if last_exc is not None:
        # give a clearer error for callers
        raise last_exc

    refined_polys = list(fused_polys)
    for idx, result in zip(valid_indices, batched_results):
        mask = result["segmentation"]
        if hasattr(mask, "cpu"):
            mask = mask.cpu().numpy()
        refined = _mask_to_polygon(mask)
        if refined.shape[0] >= 3:
            refined_xy = refined[:, [1, 0]]
            refined_poly = Polygon(refined_xy)
            if not refined_poly.is_valid:
                refined_poly = refined_poly.buffer(0)
            if not refined_poly.is_empty and refined_poly.area > 0:
                refined_polys[idx] = refined_poly

    # cleanup sizable tensors to free GPU memory sooner
    try:
        del logits_masks
        del prompt_boxes_np
        del embeddings
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    return refined_polys, predictor
