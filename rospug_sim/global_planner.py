#!/usr/bin/env python3
"""2D OccupancyGrid + Dynamic LiDAR Costmap and A* Global Path Planner."""

from __future__ import annotations

from collections import deque
import heapq
import math
from typing import Optional

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt as _scipy_edt
except ImportError:  # pragma: no cover - optional fallback when scipy is absent
    _scipy_edt = None


_SQRT2 = math.sqrt(2.0)
_NEIGHBORS_8 = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


def _compute_distance_transform_m(occ: np.ndarray, resolution: float) -> np.ndarray:
    """Compute Euclidean distance (m) from each free cell to nearest occupied cell."""
    if not np.any(occ):
        return np.full(occ.shape, 10.0, dtype=np.float32)
    if _scipy_edt is not None:
        return (_scipy_edt(~occ) * float(resolution)).astype(np.float32)

    # Pure-NumPy multi-source BFS fallback (8-connected octile approximation)
    h, w = occ.shape
    dist = np.full((h, w), np.inf, dtype=np.float32)
    q: deque[tuple[int, int]] = deque()
    occ_ys, occ_xs = np.nonzero(occ)
    for gy, gx in zip(occ_ys.tolist(), occ_xs.tolist()):
        dist[gy, gx] = 0.0
        q.append((gx, gy))
    res = float(resolution)
    while q:
        x, y = q.popleft()
        base = float(dist[y, x])
        for dx, dy, step in _NEIGHBORS_8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h:
                nd = base + step * res
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    q.append((nx, ny))
    return dist


class GridAStarPlanner:
    """2D A* global planner over static /map plus live dynamic LiDAR obstacles."""

    def __init__(
        self,
        robot_radius_m: float = 0.24,
        cost_radius_m: float = 0.60,
        dynamic_obstacle_ttl_s: float = 20.0,
        dynamic_max_range_m: float = 3.5,
        clear_max_range_m: float = 4.0,
    ):
        self.robot_radius_m = max(0.05, float(robot_radius_m))
        self.cost_radius_m = max(self.robot_radius_m + 0.05, float(cost_radius_m))
        self.dynamic_obstacle_ttl_s = max(0.5, float(dynamic_obstacle_ttl_s))
        self.dynamic_max_range_m = max(0.5, float(dynamic_max_range_m))
        self.clear_max_range_m = max(self.dynamic_max_range_m, float(clear_max_range_m))

        self.frame_id: str = "map"
        self.width: int = 0
        self.height: int = 0
        self.resolution: float = 0.05
        self.origin_x: float = 0.0
        self.origin_y: float = 0.0

        self.static_occ: Optional[np.ndarray] = None
        self.static_unknown: Optional[np.ndarray] = None
        self.dynamic_expiry: Optional[np.ndarray] = None

        self._dist_dirty: bool = True
        self._cached_dist_m: Optional[np.ndarray] = None
        self._cached_combined_occ: Optional[np.ndarray] = None
        self._cached_active_dyn: Optional[np.ndarray] = None

    def has_map(self) -> bool:
        return self.static_occ is not None and self.width > 0 and self.height > 0

    def update_static_map(
        self,
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
        data: np.ndarray,
        frame_id: str = "map",
    ) -> None:
        if width <= 0 or height <= 0 or resolution <= 0.0:
            return
        arr = np.asarray(data, dtype=np.int16)
        if arr.size != int(width) * int(height):
            return
        grid = arr.reshape((int(height), int(width)))

        same_meta = (
            self.dynamic_expiry is not None
            and self.width == int(width)
            and self.height == int(height)
            and abs(self.resolution - float(resolution)) < 1e-6
            and abs(self.origin_x - float(origin_x)) < 1e-4
            and abs(self.origin_y - float(origin_y)) < 1e-4
        )
        self.frame_id = frame_id.strip() or "map"
        self.width = int(width)
        self.height = int(height)
        self.resolution = float(resolution)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.static_occ = grid >= 50
        self.static_unknown = grid < 0
        if not same_meta:
            self.dynamic_expiry = np.zeros((self.height, self.width), dtype=np.float64)
        self._dist_dirty = True

    def world_to_grid(self, wx: float, wy: float) -> Optional[tuple[int, int]]:
        if not self.has_map():
            return None
        gx = int(math.floor((float(wx) - self.origin_x) / self.resolution))
        gy = int(math.floor((float(wy) - self.origin_y) / self.resolution))
        if 0 <= gx < self.width and 0 <= gy < self.height:
            return gx, gy
        return None

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        wx = self.origin_x + (float(gx) + 0.5) * self.resolution
        wy = self.origin_y + (float(gy) + 0.5) * self.resolution
        return wx, wy

    def update_dynamic_scan(
        self,
        sensor_x: float,
        sensor_y: float,
        sensor_yaw: float,
        angles: np.ndarray,
        ranges: np.ndarray,
        now_sec: float,
        min_range_m: float = 0.42,
    ) -> None:
        if not self.has_map() or self.dynamic_expiry is None or self.static_occ is None:
            return
        if len(angles) == 0 or len(ranges) == 0:
            return

        stride = max(1, len(angles) // 180)
        ang = np.asarray(angles[::stride], dtype=np.float64) + float(sensor_yaw)
        rng = np.asarray(ranges[::stride], dtype=np.float64)

        inv_res = 1.0 / self.resolution
        cos_a = np.cos(ang)
        sin_a = np.sin(ang)

        # Free-space ray clearing on dynamic layer only (never modifies static_occ).
        # Positive +inf indicates clear ray out to sensor max range; negative values (<0)
        # denote blind-zone dropouts and are skipped.
        clear_valid = (np.isfinite(rng) & (rng >= min_range_m)) | (np.isinf(rng) & (rng > 0.0))
        if np.any(clear_valid):
            r_clear = np.where(np.isfinite(rng[clear_valid]), rng[clear_valid], self.clear_max_range_m)
            r_clear = np.minimum(r_clear, self.clear_max_range_m) - 0.18
            max_clear = float(np.max(r_clear)) if r_clear.size > 0 else 0.0
            if max_clear > 0.30:
                step = max(self.resolution, 0.06)
                dists = np.arange(0.30, max_clear + 1e-6, step, dtype=np.float64)
                active_mask = dists[None, :] <= r_clear[:, None]
                ca = cos_a[clear_valid][:, None]
                sa = sin_a[clear_valid][:, None]
                px = sensor_x + dists[None, :] * ca
                py = sensor_y + dists[None, :] * sa
                gx = np.floor((px - self.origin_x) * inv_res).astype(np.int32)
                gy = np.floor((py - self.origin_y) * inv_res).astype(np.int32)
                in_b = active_mask & (gx >= 0) & (gx < self.width) & (gy >= 0) & (gy < self.height)
                if np.any(in_b):
                    c_gx = gx[in_b]
                    c_gy = gy[in_b]
                    self.dynamic_expiry[c_gy, c_gx] = 0.0

        # Stamp hits that fall on non-static-occupied map cells.
        hit_valid = np.isfinite(rng) & (rng >= min_range_m) & (rng <= self.dynamic_max_range_m)
        if np.any(hit_valid):
            hx = sensor_x + rng[hit_valid] * cos_a[hit_valid]
            hy = sensor_y + rng[hit_valid] * sin_a[hit_valid]
            hgx = np.floor((hx - self.origin_x) * inv_res).astype(np.int32)
            hgy = np.floor((hy - self.origin_y) * inv_res).astype(np.int32)
            in_b = (hgx >= 0) & (hgx < self.width) & (hgy >= 0) & (hgy < self.height)
            if np.any(in_b):
                hgx = hgx[in_b]
                hgy = hgy[in_b]
                non_static = ~self.static_occ[hgy, hgx]
                if np.any(non_static):
                    self.dynamic_expiry[hgy[non_static], hgx[non_static]] = (
                        float(now_sec) + self.dynamic_obstacle_ttl_s
                    )

        self._dist_dirty = True

    def stamp_virtual_obstacle(
        self,
        wx: float,
        wy: float,
        now_sec: float,
        radius_m: float = 0.12,
    ) -> None:
        if not self.has_map() or self.dynamic_expiry is None or self.static_occ is None:
            return
        center = self.world_to_grid(wx, wy)
        if center is None:
            return
        cx, cy = center
        r_cells = max(1, int(math.ceil(float(radius_m) / self.resolution)))
        r2 = float(radius_m) ** 2
        expiry = float(now_sec) + self.dynamic_obstacle_ttl_s
        for dy in range(-r_cells, r_cells + 1):
            ny = cy + dy
            if not (0 <= ny < self.height):
                continue
            for dx in range(-r_cells, r_cells + 1):
                nx = cx + dx
                if not (0 <= nx < self.width):
                    continue
                if ((dx * self.resolution) ** 2 + (dy * self.resolution) ** 2) <= r2:
                    if not self.static_occ[ny, nx]:
                        self.dynamic_expiry[ny, nx] = max(self.dynamic_expiry[ny, nx], expiry)
        self._dist_dirty = True

    def active_dynamic_points(self, now_sec: float) -> list[tuple[float, float]]:
        if not self.has_map() or self.dynamic_expiry is None:
            return []
        ys, xs = np.nonzero(self.dynamic_expiry > float(now_sec))
        return [self.grid_to_world(int(gx), int(gy)) for gy, gx in zip(ys.tolist(), xs.tolist())]

    def _get_distance_field(self, now_sec: float) -> tuple[np.ndarray, np.ndarray]:
        assert self.static_occ is not None and self.dynamic_expiry is not None
        active_dyn = self.dynamic_expiry > float(now_sec)
        if (
            not self._dist_dirty
            and self._cached_dist_m is not None
            and self._cached_combined_occ is not None
            and self._cached_active_dyn is not None
            and np.array_equal(active_dyn, self._cached_active_dyn)
        ):
            return self._cached_dist_m, self._cached_combined_occ

        combined_occ = self.static_occ | active_dyn
        dist_m = _compute_distance_transform_m(combined_occ, self.resolution)
        self._cached_active_dyn = active_dyn
        self._cached_combined_occ = combined_occ
        self._cached_dist_m = dist_m
        self._dist_dirty = False
        return dist_m, combined_occ

    def is_path_blocked(
        self,
        path_xy: list[tuple[float, float]],
        now_sec: float,
        start_idx: int = 0,
    ) -> bool:
        if not self.has_map() or not path_xy:
            return False
        dist_m, _ = self._get_distance_field(now_sec)
        idx0 = max(0, min(int(start_idx), len(path_xy) - 1))
        sx, sy = path_xy[idx0]
        start_cell = self.world_to_grid(sx, sy)
        start_escaping = start_cell is not None and dist_m[start_cell[1], start_cell[0]] < self.robot_radius_m

        for wx, wy in path_xy[idx0:]:
            if start_escaping and math.hypot(wx - sx, wy - sy) <= 0.32:
                continue
            cell = self.world_to_grid(wx, wy)
            if cell is None:
                continue
            if dist_m[cell[1], cell[0]] < self.robot_radius_m:
                return True
        return False

    @staticmethod
    def _bfs_snap(
        cx: int,
        cy: int,
        valid_mask: np.ndarray,
        max_radius_m: float,
        resolution: float,
    ) -> Optional[tuple[int, int]]:
        h, w = valid_mask.shape
        if valid_mask[cy, cx]:
            return cx, cy
        r_cells = max(1, int(math.ceil(max_radius_m / resolution)))
        best: Optional[tuple[int, int]] = None
        best_d2 = float("inf")
        for dy in range(-r_cells, r_cells + 1):
            ny = cy + dy
            if not (0 <= ny < h):
                continue
            for dx in range(-r_cells, r_cells + 1):
                nx = cx + dx
                if not (0 <= nx < w) or not valid_mask[ny, nx]:
                    continue
                d2 = float(dx * dx + dy * dy)
                if d2 <= (r_cells * r_cells) and d2 < best_d2:
                    best_d2 = d2
                    best = (nx, ny)
        return best

    def _resample_path(self, pts: list[tuple[float, float]], spacing_m: float = 0.15) -> list[tuple[float, float]]:
        if len(pts) <= 2:
            return pts
        out: list[tuple[float, float]] = [pts[0]]
        acc = 0.0
        for i in range(1, len(pts) - 1):
            px, py = out[-1]
            cx, cy = pts[i]
            seg = math.hypot(cx - px, cy - py)
            if seg >= spacing_m or acc + seg >= spacing_m:
                out.append((cx, cy))
                acc = 0.0
            else:
                acc += seg
        if math.hypot(pts[-1][0] - out[-1][0], pts[-1][1] - out[-1][1]) > 1e-3:
            out.append(pts[-1])
        return out

    def plan(
        self,
        start_xy: tuple[float, float],
        goal_xy: tuple[float, float],
        now_sec: float,
    ) -> Optional[list[tuple[float, float]]]:
        if not self.has_map() or self.static_unknown is None:
            return None

        start_cell = self.world_to_grid(start_xy[0], start_xy[1])
        goal_cell = self.world_to_grid(goal_xy[0], goal_xy[1])
        if start_cell is None or goal_cell is None:
            return None

        dist_m, combined_occ = self._get_distance_field(now_sec)
        h, w = dist_m.shape
        lethal = dist_m < self.robot_radius_m

        # Snap start out of hard collision cells if slightly overlapping an obstacle cell.
        sx, sy = start_cell
        if combined_occ[sy, sx]:
            snapped_start = self._bfs_snap(sx, sy, ~combined_occ, 0.55, self.resolution)
            if snapped_start is None:
                return None
            sx, sy = snapped_start

        # Snap goal onto nearest non-lethal cell within tolerance.
        gx, gy = goal_cell
        goal_snapped = False
        if lethal[gy, gx]:
            snapped_goal = self._bfs_snap(gx, gy, ~lethal, 0.60, self.resolution)
            if snapped_goal is None:
                return None
            gx, gy = snapped_goal
            goal_snapped = True

        if sx == gx and sy == gy:
            end_pt = self.grid_to_world(gx, gy) if goal_snapped else (float(goal_xy[0]), float(goal_xy[1]))
            return [(float(start_xy[0]), float(start_xy[1])), end_pt]

        # Build traversal cost grid.
        cost = np.ones((h, w), dtype=np.float32)
        denom = max(self.cost_radius_m - self.robot_radius_m, 1e-3)
        soft = (~lethal) & (dist_m < self.cost_radius_m)
        if np.any(soft):
            ratio = (self.cost_radius_m - dist_m[soft]) / denom
            cost[soft] = 1.0 + 4.5 * (ratio * ratio)
        cost[self.static_unknown] += 1.5

        walkable = ~lethal
        if lethal[sy, sx]:
            # Allow escaping the local inflation margin (< 0.40 m around start) with a steep penalty
            # so start can reach free space without allowing shortcuts through tight gaps elsewhere.
            yy, xx = np.ogrid[:h, :w]
            r2_cells = (0.40 / self.resolution) ** 2
            escape_zone = ((xx - sx) ** 2 + (yy - sy) ** 2 <= r2_cells) & (~combined_occ)
            walkable = walkable | escape_zone
            cost[escape_zone & lethal] += 30.0
        walkable[sy, sx] = True
        walkable[gy, gx] = True

        n_cells = w * h
        start_idx = sy * w + sx
        goal_idx = gy * w + gx

        walk_flat = walkable.ravel().tolist()
        cost_flat = cost.ravel().tolist()
        inf = float("inf")
        g_score = [inf] * n_cells
        came_from = [-1] * n_cells
        closed = bytearray(n_cells)
        g_score[start_idx] = 0.0

        def _octile(cx: int, cy: int) -> float:
            dx = abs(cx - gx)
            dy = abs(cy - gy)
            if dx > dy:
                return dy * _SQRT2 + (dx - dy)
            return dx * _SQRT2 + (dy - dx)

        pq: list[tuple[float, int]] = [(_octile(sx, sy), start_idx)]

        found = False
        while pq:
            _, cur = heapq.heappop(pq)
            if cur == goal_idx:
                found = True
                break
            if closed[cur]:
                continue
            closed[cur] = 1

            cx = cur % w
            cy = cur // w
            g_cur = g_score[cur]

            for dx, dy, step_len in _NEIGHBORS_8:
                nx = cx + dx
                ny = cy + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                n_idx = ny * w + nx
                if closed[n_idx] or not walk_flat[n_idx]:
                    continue
                # Prevent corner-cutting across diagonal lethal neighbors.
                if dx != 0 and dy != 0:
                    if not (walk_flat[cy * w + nx] and walk_flat[ny * w + cx]):
                        continue
                step_cost = 0.5 * (cost_flat[cur] + cost_flat[n_idx]) * step_len
                tentative_g = g_cur + step_cost
                if tentative_g < g_score[n_idx]:
                    g_score[n_idx] = tentative_g
                    came_from[n_idx] = cur
                    heapq.heappush(pq, (tentative_g + _octile(nx, ny), n_idx))

        if not found:
            return None

        raw_pts: list[tuple[float, float]] = []
        cur = goal_idx
        while cur != -1:
            raw_pts.append(self.grid_to_world(cur % w, cur // w))
            if cur == start_idx:
                break
            cur = came_from[cur]
        raw_pts.reverse()

        raw_pts[0] = (float(start_xy[0]), float(start_xy[1]))
        if not goal_snapped:
            raw_pts[-1] = (float(goal_xy[0]), float(goal_xy[1]))
        return self._resample_path(raw_pts, spacing_m=0.15)

    @staticmethod
    def select_lookahead(
        path_xy: list[tuple[float, float]],
        robot_xy: tuple[float, float],
        lookahead_m: float = 0.75,
        hint_idx: int = 0,
    ) -> tuple[tuple[float, float], int, float, float]:
        if not path_xy:
            return robot_xy, 0, 0.0, 0.0

        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        n = len(path_xy)
        hint = max(0, min(int(hint_idx), n - 1))

        # Search locally ahead of hint first; fall back to full path if robot drifted away.
        end_local = min(n, hint + 25)
        best_idx = hint
        best_dist = float("inf")
        for i in range(hint, end_local):
            d = math.hypot(path_xy[i][0] - rx, path_xy[i][1] - ry)
            if d < best_dist:
                best_dist = d
                best_idx = i

        if best_dist > 0.65:
            for i in range(n):
                d = math.hypot(path_xy[i][0] - rx, path_xy[i][1] - ry)
                if d < best_dist:
                    best_dist = d
                    best_idx = i

        # Compute remaining arc length and advance lookahead target along path.
        remaining_arc = 0.0
        lookahead_pt = path_xy[-1]
        found_la = False
        for i in range(best_idx, n - 1):
            x0, y0 = path_xy[i]
            x1, y1 = path_xy[i + 1]
            remaining_arc += math.hypot(x1 - x0, y1 - y0)
            if not found_la and remaining_arc >= lookahead_m:
                lookahead_pt = (x1, y1)
                found_la = True

        return lookahead_pt, best_idx, best_dist, remaining_arc

