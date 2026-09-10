from __future__ import annotations

from typing import List
from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
from tqdm import tqdm
from numba import njit
from shapely.geometry import Polygon, LineString
from shapely.prepared import prep

# ----------------------------------------------------------------------
# MAICP (Maximum Area Inscribed Convex Polygon) Algorithm
# ----------------------------------------------------------------------
EPS = 1e-9
NEG = -1e18


def _signed_area2(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def _orient_ccw(pts):
    pts = np.asarray(pts, dtype=np.float64)
    if _signed_area2(pts) < 0:
        pts = pts[::-1].copy()
    return pts


def _cross_vec(o, a, b):
    """2-D cross product (a-o) x (b-o), broadcastable."""
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (
        a[..., 1] - o[..., 1]
    ) * (b[..., 0] - o[..., 0])


def _build_visibility(poly):
    """
    Visibility graph of the polygon vertices.
    Uses exact visibility computation (Shapely covers).
    """
    n = poly.shape[0]
    A = poly
    B = np.roll(poly, -1, axis=0)
    edge_idx = np.arange(n)

    vis = np.zeros((n, n), dtype=bool)
    for i in range(n):
        j = (i + 1) % n
        vis[i, j] = vis[j, i] = True

    # Use exact visibility computation (Shapely covers)
    prep_poly = prep(Polygon(poly))

    for i in range(n):
        for j in range(i + 2, n):
            if (i - j) % n == 1:  # i=0, j=n-1 are adjacent
                continue

            p1 = poly[i]
            p2 = poly[j]

            # --- vectorized proper-crossing test against all edges ---
            d1 = _cross_vec(A, B, p1)
            d2 = _cross_vec(A, B, p2)
            d3 = _cross_vec(p1, p2, A)
            d4 = _cross_vec(p1, p2, B)

            crosses = (
                ((d1 > EPS) & (d2 < -EPS)) | ((d1 < -EPS) & (d2 > EPS))
            ) & (((d3 > EPS) & (d4 < -EPS)) | ((d3 < -EPS) & (d4 > EPS)))
            share = (
                (edge_idx == i)
                | (edge_idx == j)
                | (((edge_idx + 1) % n) == i)
                | (((edge_idx + 1) % n) == j)
            )
            crosses &= ~share

            if crosses.any():
                continue

            # --- inside-or-on-boundary test ---
            # Use exact visibility computation (Shapely covers)
            if prep_poly.covers(LineString([p1, p2])):
                vis[i, j] = vis[j, i] = True

    return vis


@njit(cache=False)
def _solve(poly, vis, keys):
    """
    Numba-compiled DP over all anchors.
    Returns (best_2area, best_chain_indices).
    """
    n = poly.shape[0]
    NEG_LOCAL = NEG

    best_total = NEG_LOCAL
    best_len = 0
    best_chain = np.empty(n, np.int64)

    dp = np.empty((n, n), np.float64)
    parent = np.empty((n, n), np.int64)
    L = np.empty(n, np.int64)
    dp0 = np.empty(n, np.float64)
    tmp = np.empty(n, np.int64)

    for f in range(n):
        fy = keys[f, 0]
        fx = keys[f, 1]

        # vertices strictly after f in (y, x) order
        m = 0
        for t in range(1, n):
            idx = (f + t) % n
            iy = keys[idx, 0]
            ix = keys[idx, 1]
            if iy > fy or (iy == fy and ix > fx):
                L[m] = idx
                m += 1

        if m < 2:
            continue

        # reset subarrays
        for i in range(m):
            dp0[i] = NEG_LOCAL
            for j in range(m):
                dp[i, j] = NEG_LOCAL
                parent[i, j] = -2

        pf0 = poly[f, 0]
        pf1 = poly[f, 1]

        for a in range(m):
            la = L[a]
            if vis[f, la]:
                dp0[a] = pf0 * poly[la, 1] - pf1 * poly[la, 0]

        # DP: state (a,b) = last two vertices of the open chain f->...->a->b
        for b in range(1, m):
            lb = L[b]
            pb0 = poly[lb, 0]
            pb1 = poly[lb, 1]

            for a in range(b):
                la = L[a]
                if not vis[la, lb]:
                    continue

                pa0 = poly[la, 0]
                pa1 = poly[la, 1]
                sh = pa0 * pb1 - pa1 * pb0

                best_val = NEG_LOCAL
                best_par = -2

                # virtual predecessor: f -> a -> b
                if dp0[a] > NEG_LOCAL:
                    cr = (pa0 - pf0) * (pb1 - pf1) - (pa1 - pf1) * (pb0 - pf0)
                    if cr > EPS:
                        best_val = dp0[a] + sh
                        best_par = -1

                # real predecessor c < a
                for c in range(a):
                    vca = dp[c, a]
                    if vca <= NEG_LOCAL:
                        continue
                    lc = L[c]
                    pc0 = poly[lc, 0]
                    pc1 = poly[lc, 1]
                    cr = (pa0 - pc0) * (pb1 - pc1) - (pa1 - pc1) * (pb0 - pc0)
                    if cr > EPS:
                        v = vca + sh
                        if v > best_val:
                            best_val = v
                            best_par = c

                if best_par != -2:
                    dp[a, b] = best_val
                    parent[a, b] = best_par

        # close the polygon: b -> f
        for b in range(1, m):
            lb = L[b]
            if not vis[lb, f]:
                continue

            pb0 = poly[lb, 0]
            pb1 = poly[lb, 1]
            sh_close = pb0 * pf1 - pb1 * pf0

            for a in range(b):
                if dp[a, b] <= NEG_LOCAL:
                    continue

                la = L[a]
                pa0 = poly[la, 0]
                pa1 = poly[la, 1]

                cr = (pb0 - pa0) * (pf1 - pa1) - (pb1 - pa1) * (pf0 - pa0)
                if cr > EPS:
                    total = dp[a, b] + sh_close
                    if total > best_total:
                        best_total = total

                        # reconstruct into tmp, then reverse into best_chain
                        cl = 0
                        tmp[cl] = lb
                        cl += 1
                        tmp[cl] = la
                        cl += 1

                        ca, cb = a, b
                        while True:
                            p = parent[ca, cb]
                            if p == -1:
                                break
                            tmp[cl] = L[p]
                            cl += 1
                            cb, ca = ca, p

                        tmp[cl] = f
                        cl += 1

                        for idx in range(cl):
                            best_chain[idx] = tmp[cl - 1 - idx]
                        best_len = cl

    if best_len == 0:
        return 0.0, np.empty(0, np.int64)

    out = np.empty(best_len, np.int64)
    for i in range(best_len):
        out[i] = best_chain[i]

    return best_total, out


def _max_area_inscribed_convex_polygon(points):
    poly = _orient_ccw(np.asarray(points, dtype=np.float64))
    n = poly.shape[0]
    if n < 3:
        return 0.0, np.empty(0, dtype=np.int64), poly

    vis = _build_visibility(poly)

    keys = np.empty((n, 2), dtype=np.float64)
    keys[:, 0] = poly[:, 1]  # y
    keys[:, 1] = poly[:, 0]  # x

    best_total, chain = _solve(poly, vis, keys)
    area = best_total * 0.5
    return area, chain, poly


def _refine_polygons_with_maicp(polys: List[Polygon]) -> List[Polygon]:
    """Apply MAICP (Maximum Area Inscribed Convex Polygon) refinement to polygons.

    This function replaces each polygon with its maximum area inscribed convex polygon,
    which helps to regularize the shape and remove concavities.
    """

    refined_polys = []
    for poly in tqdm(polys):
        if poly.geom_type != "Polygon" or poly.is_empty:
            refined_polys.append(poly)
            continue

        # Early rejection: skip if already convex
        if (
            poly.convex_hull.area <= poly.area * 1.0001
        ):  # 1% tolerance for floating point
            refined_polys.append(poly)
            continue

        equiv_circle_radius = np.sqrt(poly.area / np.pi)
        poly = poly.simplify(
            equiv_circle_radius * 0.02, preserve_topology=True
        )

        # Get polygon coordinates
        coords = np.array(poly.exterior.coords, dtype=np.float64)

        # Skip small polygons
        if len(coords) <= 3:
            refined_polys.append(poly)
            continue

        # Apply MAICP
        area, chain, _ = _max_area_inscribed_convex_polygon(coords)

        if len(chain) >= 3 and area > 0:
            # Create new polygon from the convex hull vertices
            convex_coords = coords[chain]
            refined_poly = Polygon(convex_coords)

            # Ensure the polygon is valid
            if not refined_poly.is_valid:
                refined_poly = refined_poly.buffer(0)
                if refined_poly.is_empty:
                    refined_poly = poly  # Fallback to original

            refined_polys.append(refined_poly)
        else:
            refined_polys.append(poly)

    return refined_polys


def _refine_single_polygon_with_maicp(poly: Polygon) -> Polygon:
    """Apply MAICP refinement to a single polygon."""
    if poly.geom_type != "Polygon" or poly.is_empty:
        return poly

    # Early rejection: skip if already convex
    if (
        poly.convex_hull.area <= poly.area * 1.01
    ):  # 1% tolerance for floating point
        return poly

    # Get polygon coordinates
    coords = np.array(poly.exterior.coords, dtype=np.float64)

    # Skip small polygons
    if len(coords) <= 3:
        return poly

    try:
        # Apply MAICP
        area, chain, _ = _max_area_inscribed_convex_polygon(coords)

        if len(chain) >= 3 and area > 0:
            # Create new polygon from the convex hull vertices
            convex_coords = coords[chain]
            refined_poly = Polygon(convex_coords)

            # Ensure the polygon is valid
            if not refined_poly.is_valid:
                refined_poly = refined_poly.buffer(0)
                if refined_poly.is_empty:
                    return poly  # Fallback to original

            return refined_poly
    except Exception:
        pass  # Fallback to original polygon on any error

    return poly


def _refine_polygons_with_maicp_parallel(
    polys: List[Polygon], n_jobs: int = 1
) -> List[Polygon]:
    """Apply MAICP refinement using parallel processing.

    Args:
        polys: List of polygons to refine
        n_jobs: Number of parallel jobs to use (1 = no parallelism)
    """
    # Filter out non-polygons and empty polygons first
    polys_to_process = []
    direct_results = []

    for i, poly in enumerate(polys):
        if poly.geom_type != "Polygon" or poly.is_empty:
            direct_results.append((i, poly))
        else:
            polys_to_process.append((i, poly))

    # Process remaining polygons in parallel
    refined_results = []

    if polys_to_process:
        # Use threading for parallel processing only if n_jobs > 1
        # Numba functions release GIL, so this is safe and effective
        max_workers = min(n_jobs, len(polys_to_process)) if n_jobs > 1 else 1

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Process in batches to avoid memory issues
            batch_size = max(1, len(polys_to_process) // 4)

            for batch_start in range(0, len(polys_to_process), batch_size):
                batch = polys_to_process[
                    batch_start : batch_start + batch_size
                ]
                batch_results = executor.map(
                    lambda x: (x[0], _refine_single_polygon_with_maicp(x[1])),
                    batch,
                )
                refined_results.extend(batch_results)

    # Combine results in original order
    final_polys = [None] * len(polys)

    for idx, poly in direct_results:
        final_polys[idx] = poly

    for idx, poly in refined_results:
        final_polys[idx] = poly

    return final_polys


def _mask_to_polygon(mask: np.ndarray) -> np.ndarray:
    from skimage.measure import find_contours

    contours = find_contours(mask, 0.5)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    largest_contour = max(contours, key=len)
    return largest_contour.astype(np.float32)


def _refine_polygons_with_convex_process(
    fused_polys: List[Polygon], refined_polys: List[Polygon]
) -> List[Polygon]:

    new_refined_polys = []

    for fused_poly, refined_poly in zip(fused_polys, refined_polys):
        if fused_poly.geom_type != "Polygon" or fused_poly.is_empty:
            continue
        if refined_poly.geom_type != "Polygon" or refined_poly.is_empty:
            continue

        # contract fused_poly by a factor of 0.9, and take intersection with convex hull of refined_poly
        fused_poly_coords = np.array(
            fused_poly.exterior.coords, dtype=np.float32
        )
        fused_poly_coords_mean = np.mean(fused_poly_coords, axis=0)
        fused_poly_coords = fused_poly_coords_mean + 0.9 * (
            fused_poly_coords - fused_poly_coords_mean
        )
        contracted_fused_poly = Polygon(fused_poly_coords)

        final_poly = refined_poly.convex_hull.intersection(
            contracted_fused_poly
        )

        if final_poly.is_empty:
            continue

        if final_poly.geom_type == "MultiPolygon":
            # take the largest polygon
            final_poly = max(final_poly.geoms, key=lambda p: p.area)

        if final_poly.geom_type != "Polygon":
            continue

        new_refined_polys.append(final_poly)

    return new_refined_polys


def _refine_polygons_with_microsam(
    image: np.ndarray,
    fused_polys: List[Polygon],
    predictor=None,
    batch_size: int = 128,
    apply_maicp: bool = True,
    n_jobs: int = 1,
) -> tuple[List[Polygon], object]:
    """Refine shapely polygons using Micro-SAM and optionally MAICP.

    Returns (refined_polys, predictor) where predictor may be reused.
    """
    try:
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
    except ImportError:
        warnings.warn(
            "micro-sam refinement requested, but required dependencies "
            "(micro_sam, torch, scikit-image) are not available. "
            "Continuing without refinement.",
            stacklevel=2,
        )
        return fused_polys, predictor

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
        except torch.OutOfMemoryError as exc:
            print(
                f"Out of memory error during batched inference with batch size {bs}. Retrying with smaller batch size."
            )
            last_exc = exc
            msg = str(exc).lower()
            # if "out of memory" in msg or "cuda out of memory" in msg:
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

    # if apply_convex_refinement:
    refined_polys = _refine_polygons_with_convex_process(
        fused_polys, refined_polys
    )

    # Apply MAICP refinement if requested
    # if apply_maicp:
    # refined_polys = _refine_polygons_with_maicp_parallel(
    #     refined_polys, n_jobs=n_jobs
    # )
    # pass
    # refined_polys = _refine_polygons_with_maicp(
    #     refined_polys
    # )

    return refined_polys, predictor
