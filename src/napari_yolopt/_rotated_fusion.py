from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree


@dataclass(frozen=True)
class FlatIndex:
    """Flat global index for a box that originates from a specific angle list.

    Parameters
    ----------
    angle : int
        Index of the rotation angle / prediction group in the input list ``L``.
    local : int
        Index of the box inside ``L[angle]``.
    """

    angle: int
    local: int


def _validate_L(L: List[np.ndarray]) -> None:
    """Validate the input list of rotated bounding-box arrays.

    ``L`` must be a non-empty list where every element is a NumPy array of
    shape ``(Ni, 4, 2)`` representing ``Ni`` four-corner polygons in row-major
    order.

    Parameters
    ----------
    L : List[np.ndarray]
        List of rotated-box arrays to validate.

    Raises
    ------
    ValueError
        If ``L`` is empty, not a list, or contains an array with the wrong
        shape / type.
    """
    if not isinstance(L, list) or len(L) == 0:
        raise ValueError(
            "L must be a non-empty list of arrays with shape (Ni,4,2)."
        )
    for k, arr in enumerate(L):
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"L[{k}] is not a numpy array.")
        if arr.ndim != 3 or arr.shape[1:] != (4, 2):
            raise ValueError(
                f"L[{k}] must have shape (Ni,4,2); got {arr.shape}."
            )


def flatten_boxes(
    L: List[np.ndarray],
) -> Tuple[List[Polygon], np.ndarray, np.ndarray, List[FlatIndex]]:
    """Flatten a list of per-angle box arrays into shapely Polygons.

    Each input array contains ``(x, y)`` corner points. The coordinates are
    swapped when building the shapely ``Polygon`` because downstream geometry
    expects ``(y, x)`` ordering. Invalid geometries are repaired with a zero
    buffer and empty / zero-area polygons are dropped.

    Parameters
    ----------
    L : List[np.ndarray]
        List of arrays of shape ``(Ni, 4, 2)``; one array per rotation angle.

    Returns
    -------
    polys : List[Polygon]
        Flat list of valid non-empty shapely polygons.
    centroids : np.ndarray
        Array of shape ``(N, 2)`` with the centroid ``(x, y)`` of each polygon.
    areas : np.ndarray
        Array of shape ``(N,)`` with the area of each polygon.
    idx_map : List[FlatIndex]
        Mapping from each flat global index to its ``(angle, local)`` origin.
    """
    _validate_L(L)

    polys: List[Polygon] = []
    centroids: List[Tuple[float, float]] = []
    areas: List[float] = []
    idx_map: List[FlatIndex] = []

    # Iterate over each rotation-angle group and each box inside it.
    for a, arr in enumerate(L):
        for j in range(arr.shape[0]):
            pts = arr[j]
            # Swap x/y to match shapely's (y, x) convention for this module.
            poly = Polygon(pts[:, [1, 0]])
            if not poly.is_valid:
                # Repair self-intersecting or otherwise invalid polygons.
                poly = poly.buffer(0)
            if poly.is_empty or poly.area <= 0:
                continue
            c = poly.centroid
            polys.append(poly)
            centroids.append((c.x, c.y))
            areas.append(poly.area)
            idx_map.append(FlatIndex(angle=a, local=j))

    if len(polys) == 0:
        return (
            [],
            np.zeros((0, 2), dtype=float),
            np.zeros((0,), dtype=float),
            [],
        )

    return (
        polys,
        np.array(centroids, dtype=float),
        np.array(areas, dtype=float),
        idx_map,
    )


def build_sparse_pair_data(
    polys: List[Polygon],
    centroids: np.ndarray,
    idx_map: List[FlatIndex],
) -> Tuple[Dict[Tuple[int, int], float], Dict[int, List[Tuple[int, float]]]]:
    """Build sparse pairwise intersection and neighborhood data across angles.

    For every pair of polygons that belong to *different* rotation angles, an
    STRtree is used to quickly find candidate overlaps. For each overlapping
    candidate the intersection area and centroid distance are stored. The
    function never compares polygons that originate from the same angle,
    because the goal is to fuse detections across rotation angles.

    Parameters
    ----------
    polys : List[Polygon]
        Flat list of polygons (output of :func:`flatten_boxes`).
    centroids : np.ndarray
        Array of shape ``(N, 2)`` with polygon centroids.
    idx_map : List[FlatIndex]
        ``(angle, local)`` origin of each polygon in ``polys``.

    Returns
    -------
    inter_area : Dict[Tuple[int, int], float]
        Symmetric mapping ``(min(i,j), max(i,j)) -> intersection area`` for
        every overlapping cross-angle pair.
    neigh : Dict[int, List[Tuple[int, float]]]
        For each global index ``i``, a list of ``(j, distance)`` neighbors
        sorted by increasing Euclidean distance. Neighbors always belong to a
        different angle than ``i``.
    """
    N = len(polys)
    if N == 0:
        return {}, {}

    angles = sorted({m.angle for m in idx_map})

    # Group polygons and their global indices by originating angle.
    polys_by_angle: Dict[int, List[Polygon]] = {a: [] for a in angles}
    glob_by_angle: Dict[int, List[int]] = {a: [] for a in angles}

    for gi, meta in enumerate(idx_map):
        polys_by_angle[meta.angle].append(polys[gi])
        glob_by_angle[meta.angle].append(gi)

    # Build one spatial index per angle for fast envelope queries.
    trees: Dict[int, STRtree] = {}
    for a in angles:
        if len(polys_by_angle[a]) > 0:
            trees[a] = STRtree(polys_by_angle[a])

    inter_area: Dict[Tuple[int, int], float] = {}
    neigh: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(N)}

    for i in range(N):
        ai = idx_map[i].angle
        pi = polys[i]
        ci = centroids[i]

        # Query every angle except the one this polygon already belongs to.
        for a in angles:
            if a == ai:
                continue
            tree = trees.get(a, None)
            if tree is None:
                continue
            cand_local_idxs = tree.query(pi)
            if len(cand_local_idxs) == 0:
                continue

            glob_list = glob_by_angle[a]

            for k in cand_local_idxs:
                j = glob_list[int(k)]
                ia = pi.intersection(polys[j]).area
                if ia <= 0.0:
                    continue
                # Store intersection area with a canonical (sorted) key.
                u, v = (i, j) if i < j else (j, i)
                if (u, v) not in inter_area:
                    inter_area[(u, v)] = float(ia)
                # Record centroid distance as a neighbor entry for i.
                d = float(np.hypot(*(ci - centroids[j])))
                neigh[i].append((j, d))

    # Sort neighbors by distance so downstream steps can stop early.
    for i in range(N):
        neigh[i].sort(key=lambda t: t[1])

    return inter_area, neigh


def apply_hypotenuse_gate(
    neigh: Dict[int, List[Tuple[int, float]]],
    idx_map: List[FlatIndex],
    L: List[np.ndarray],
    tau: float = 1.10,
) -> Dict[int, List[Tuple[int, float]]]:
    """Filter neighbor pairs by a size-compatibility gate.

    For each box we approximate its long side and diagonal from consecutive
    corners. A neighbor ``j`` of ``i`` is kept only if neither polygon's long
    side exceeds ``tau`` times the other's diagonal. This removes implausible
    matches between objects of very different scales.

    Parameters
    ----------
    neigh : Dict[int, List[Tuple[int, float]]]
        Neighbor lists produced by :func:`build_sparse_pair_data`.
    idx_map : List[FlatIndex]
        ``(angle, local)`` origin of each global polygon index.
    L : List[np.ndarray]
        Original list of per-angle box arrays; used to recover corner points.
    tau : float, optional
        Tolerance factor for the size gate. Default is ``1.10``.

    Returns
    -------
    Dict[int, List[Tuple[int, float]]]
        Gated neighbor lists with the same structure as ``neigh``.
    """
    N = len(idx_map)
    long_side = np.zeros((N,), dtype=float)
    diag = np.zeros((N,), dtype=float)

    # Compute the long side and diagonal length for each box.
    for gi, meta in enumerate(idx_map):
        pts = L[meta.angle][meta.local]
        s0 = np.hypot(*(pts[1] - pts[0]))
        s1 = np.hypot(*(pts[2] - pts[1]))
        w, h = (s0, s1)
        long_side[gi] = max(w, h)
        diag[gi] = float(np.hypot(w, h))

    gated: Dict[int, List[Tuple[int, float]]] = {}
    for i, nbrs in neigh.items():
        out = []
        for j, d in nbrs:
            # Keep the pair only if sizes are mutually compatible.
            if long_side[j] <= tau * diag[i] and long_side[i] <= tau * diag[j]:
                out.append((j, d))
        gated[i] = out
    return gated


def build_Z_nearest_per_angle(
    neigh: Dict[int, List[Tuple[int, float]]],
    idx_map: List[FlatIndex],
    N_angles: int,
    max_dist: float,
) -> np.ndarray:
    """Build the assignment matrix ``Z`` of nearest cross-angle correspondences.

    ``Z`` has shape ``(N, N_angles)``. Row ``i`` stores, for each angle ``a``,
    the global index of the closest polygon (within ``max_dist``) that belongs
    to angle ``a``. The polygon's own angle stores its own global index ``i``;
    missing correspondences are encoded as ``-1``.

    Parameters
    ----------
    neigh : Dict[int, List[Tuple[int, float]]]
        Gated neighbor lists, sorted by distance.
    idx_map : List[FlatIndex]
        ``(angle, local)`` origin of each global polygon index.
    N_angles : int
        Total number of rotation-angle groups.
    max_dist : float
        Maximum centroid distance allowed for a correspondence.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(N, N_angles)`` containing nearest-neighbor
        global indices or ``-1``.
    """
    N = len(idx_map)
    Z = np.full((N, N_angles), -1, dtype=int)

    # Each polygon matches itself on its own angle.
    for i, meta in enumerate(idx_map):
        Z[i, meta.angle] = i

    for i in range(N):
        best_dist = np.full((N_angles,), np.inf, dtype=float)
        best_idx = np.full((N_angles,), -1, dtype=int)

        # Neighbors are sorted by distance, so we can stop once max_dist is
        # exceeded.
        for j, d in neigh.get(i, []):
            if d > max_dist:
                break
            a = idx_map[j].angle
            if a == idx_map[i].angle:
                continue
            if d < best_dist[a]:
                best_dist[a] = d
                best_idx[a] = j

        # Fill in the closest neighbor found for each other angle.
        for a in range(N_angles):
            if a == idx_map[i].angle:
                continue
            Z[i, a] = best_idx[a]

    return Z


def _tuple_pattern_key(row: np.ndarray) -> Tuple[int, Tuple[int, ...]]:
    """Encode a row of ``Z`` as a pattern key that ignores order.

    The key captures which angles are present (via a bitmask) and the ordered
    list of global indices assigned to those angles.

    Parameters
    ----------
    row : np.ndarray
        One-dimensional integer array (a single row of ``Z``).

    Returns
    -------
    Tuple[int, Tuple[int, ...]]
        ``(bitmask_of_present_angles, tuple_of_assigned_indices)``.
    """
    mask = 0
    vals = []
    for k, v in enumerate(row.tolist()):
        if v != -1:
            mask |= 1 << k
            vals.append(v)
    return mask, tuple(vals)


def _tuple_support(row: np.ndarray) -> int:
    """Return the number of non-missing assignments in a ``Z`` row.

    Parameters
    ----------
    row : np.ndarray
        One-dimensional integer array.

    Returns
    -------
    int
        Count of entries not equal to ``-1``.
    """
    return int(np.sum(row != -1))


def score_tuple_sum_intersections(
    row: np.ndarray, inter_area: Dict[Tuple[int, int], float]
) -> float:
    """Score a ``Z`` row by the sum of pairwise intersection areas.

    This score measures how geometrically consistent the set of matched
    polygons is: larger summed pairwise overlaps indicate a stronger multi-
    angle consensus.

    Parameters
    ----------
    row : np.ndarray
        One-dimensional integer array (a single row of ``Z``).
    inter_area : Dict[Tuple[int, int], float]
        Mapping ``(min(i,j), max(i,j)) -> intersection area`` produced by
        :func:`build_sparse_pair_data`.

    Returns
    -------
    float
        Sum of intersection areas over all distinct polygon pairs in the row.
    """
    idxs = row[row != -1].tolist()
    s = 0.0
    for k in range(len(idxs)):
        for l in range(k + 1, len(idxs)):
            i, j = idxs[k], idxs[l]
            u, v = (i, j) if i < j else (j, i)
            s += inter_area.get((u, v), 0.0)
    return s


def canonicalize_Z_by_supersets(
    Z: np.ndarray,
    inter_area: Dict[Tuple[int, int], float],
) -> np.ndarray:
    """Canonicalize ``Z`` rows by promoting them to their best superset.

    For every unique row, all non-empty subsets of its present angles are
    enumerated. Each subset pattern remembers the best row that contains it,
    preferring larger support (more angles) and, as a tie-breaker, larger
    summed pairwise intersection area. Each original row is then replaced by
    the best row that shares its exact pattern of present angles and assigned
    indices. This reconciles rows that should describe the same physical
    object.

    Parameters
    ----------
    Z : np.ndarray
        Integer array of shape ``(N, N_angles)`` produced by
        :func:`build_Z_nearest_per_angle`.
    inter_area : Dict[Tuple[int, int], float]
        Pairwise intersection-area dictionary from
        :func:`build_sparse_pair_data`.

    Returns
    -------
    np.ndarray
        Canonicalized copy of ``Z`` with the same shape.
    """
    Z_rows = [tuple(row.tolist()) for row in Z]
    unique = list(dict.fromkeys(Z_rows))
    A = Z.shape[1]

    # Precompute support and intersection-aggregate score per unique row.
    sup = {}
    agr = {}
    for t in unique:
        row = np.array(t, dtype=int)
        sup[t] = _tuple_support(row)
        agr[t] = score_tuple_sum_intersections(row, inter_area)

    best_for_pattern: Dict[Tuple[int, Tuple[int, ...]], Tuple[int, ...]] = {}

    def better(
        t1: Tuple[int, ...], t2: Tuple[int, ...] | None
    ) -> Tuple[int, ...]:
        """Return the better of two rows according to support and score."""
        if t2 is None:
            return t1
        if sup[t1] != sup[t2]:
            return t1 if sup[t1] > sup[t2] else t2
        return t1 if agr[t1] >= agr[t2] else t2

    # Map every non-empty subset pattern to the best row that contains it.
    for t in unique:
        row = np.array(t, dtype=int)
        present_positions = np.where(row != -1)[0].tolist()
        m = len(present_positions)
        if m == 0:
            continue

        for subset_mask in range(1, 1 << m):
            mask = 0
            vals = []
            for bit, pos in enumerate(present_positions):
                if (subset_mask >> bit) & 1:
                    mask |= 1 << pos
                    vals.append(int(row[pos]))
            key = (mask, tuple(vals))
            prev = best_for_pattern.get(key, None)
            best_for_pattern[key] = better(t, prev)

    # Replace each row with the best row sharing its pattern.
    Z_can = Z.copy()
    for i in range(Z.shape[0]):
        row = Z[i]
        key = _tuple_pattern_key(row)
        best = best_for_pattern.get(key, None)
        if best is not None:
            Z_can[i] = np.array(best, dtype=int)

    return Z_can


def filter_Z_min_support(Z: np.ndarray, min_support: int = 3) -> np.ndarray:
    """Discard ``Z`` rows that do not have enough cross-angle support.

    Parameters
    ----------
    Z : np.ndarray
        Integer array of shape ``(N, N_angles)``.
    min_support : int, optional
        Minimum number of non-``-1`` entries a row must have to be kept.
        Default is ``3``.

    Returns
    -------
    np.ndarray
        Filtered view of ``Z`` containing only rows with at least
        ``min_support`` assignments.
    """
    keep = np.sum(Z != -1, axis=1) >= min_support
    return Z[keep]


def fused_polygons_from_Z(
    Z: np.ndarray,
    polys: List[Polygon],
) -> List[Tuple[Tuple[int, ...], Polygon]]:
    """Compute fused polygons as the intersection of matched polygon groups.

    Each unique row of ``Z`` describes a group of polygons (one per present
    angle) that should correspond to the same physical object. The fused
    polygon is the geometric intersection of all polygons in that group. Rows
    whose intersection becomes empty are skipped.

    Parameters
    ----------
    Z : np.ndarray
        Integer array of shape ``(M, N_angles)`` where ``-1`` denotes absence.
    polys : List[Polygon]
        Flat list of polygons indexed by values in ``Z``.

    Returns
    -------
    List[Tuple[Tuple[int, ...], Polygon]]
        List of ``(row_tuple, fused_polygon)`` pairs. The row tuple preserves
        the original ``Z`` row, including ``-1`` placeholders.
    """
    unique = list(dict.fromkeys(tuple(row.tolist()) for row in Z))
    out: List[Tuple[Tuple[int, ...], Polygon]] = []

    for t in unique:
        idxs = [i for i in t if i != -1]
        if len(idxs) == 0:
            continue
        # Iteratively intersect all polygons in the matched group.
        inter = polys[idxs[0]]
        for k in idxs[1:]:
            inter = inter.intersection(polys[k])
            if inter.is_empty:
                break
        if not inter.is_empty:
            out.append((t, inter))

    return out


def nms_polygons(
    fused: List[Tuple[Tuple[int, ...], Polygon]],
    iou_thresh: float,
) -> List[Tuple[Tuple[int, ...], Polygon]]:
    """Apply greedy non-maximum suppression to fused polygons.

    Polygons are processed from largest area to smallest. A polygon is kept
    unless it overlaps an already-kept polygon with IoU above ``iou_thresh``.

    Parameters
    ----------
    fused : List[Tuple[Tuple[int, ...], Polygon]]
        Fused polygon candidates from :func:`fused_polygons_from_Z`.
    iou_thresh : float
        IoU threshold above which a candidate is suppressed.

    Returns
    -------
    List[Tuple[Tuple[int, ...], Polygon]]
        Subset of ``fused`` retained after NMS.
    """
    if not fused:
        return []

    areas = np.array([poly.area for _, poly in fused], dtype=float)
    # Process from largest to smallest area.
    order = areas.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        pi = fused[i][1]
        ious = []
        for j in rest:
            pj = fused[int(j)][1]
            inter = pi.intersection(pj).area
            if inter <= 0.0:
                ious.append(0.0)
                continue
            union = pi.area + pj.area - inter
            ious.append(inter / union if union > 0 else 0.0)

        ious = np.array(ious, dtype=float)
        order = rest[ious <= iou_thresh]

    return [fused[i] for i in keep]


def fuse_rotated_polygons(
    polygons_by_angle: List[np.ndarray],
    max_dist: float,
    hyp_tau: float,
    min_support: int,
    nms_iou: float,
) -> List[Polygon]:
    """Fuse rotated bounding-box detections across multiple angles.

    This is the main pipeline. It takes independent sets of rotated boxes
    (typically predictions from a model run at several image rotations),
    finds consistent cross-angle correspondences, intersects each matched
    group, and finally applies non-maximum suppression.

    Parameters
    ----------
    polygons_by_angle : List[np.ndarray]
        List of rotated-box arrays, each with shape ``(Ni, 4, 2)``.
    max_dist : float
        Maximum centroid distance allowed when matching polygons across angles.
    hyp_tau : float
        Tolerance for the hypotenuse/size-compatibility gate.
    min_support : int
        Minimum number of angles that must agree for a fused polygon to be
        retained.
    nms_iou : float
        IoU threshold for the final non-maximum suppression step.

    Returns
    -------
    List[Polygon]
        Fused shapely polygons representing the multi-angle consensus
        detections.
    """
    polys, centroids, areas, idx_map = flatten_boxes(polygons_by_angle)
    if len(polys) == 0:
        return []

    inter_area, neigh = build_sparse_pair_data(polys, centroids, idx_map)
    neigh = apply_hypotenuse_gate(
        neigh, idx_map, polygons_by_angle, tau=hyp_tau
    )
    Z_raw = build_Z_nearest_per_angle(
        neigh,
        idx_map,
        N_angles=len(polygons_by_angle),
        max_dist=max_dist,
    )
    Z_can = canonicalize_Z_by_supersets(Z_raw, inter_area)
    Z_filt = filter_Z_min_support(Z_can, min_support=min_support)
    fused = fused_polygons_from_Z(Z_filt, polys)
    fused = nms_polygons(fused, iou_thresh=nms_iou)

    out_polys: List[Polygon] = []
    for _, poly in fused:
        if poly.geom_type != "Polygon":
            continue
        out_polys.append(poly)

    return out_polys


def polygons_to_layer_data(
    fused_polygons: List[Polygon],
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Convert fused shapely polygons back to napari-style layer data.

    The exterior ring coordinates are swapped from shapely ``(y, x)`` back to
    ``(x, y)`` to match the original input convention.

    Parameters
    ----------
    fused_polygons : List[Polygon]
        Fused polygons returned by :func:`fuse_rotated_polygons`.

    Returns
    -------
    out_polys : List[np.ndarray]
        List of arrays of shape ``(Mi, 2)`` with ``(x, y)`` exterior
        coordinates for each polygon.
    out_areas : np.ndarray
        Array of shape ``(K,)`` with the area of each output polygon.
    """
    out_polys: List[np.ndarray] = []
    out_areas: List[float] = []

    for poly in fused_polygons:
        if poly.geom_type != "Polygon":
            continue
        coords = np.array(poly.exterior.coords, dtype=float)
        # Swap back from (y, x) to the original (x, y) convention.
        out_polys.append(coords[:, [1, 0]])
        out_areas.append(float(poly.area))

    return out_polys, np.array(out_areas, dtype=float)
