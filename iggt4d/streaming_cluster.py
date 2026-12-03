# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Online clustering from per-frame instance embeddings to stable IDs.

Each frame is clustered locally before its centers are greedily matched to the
global codebook. Similar global centers are then merged transitively. The
public stable ID is kept separate from the compact codebook index so that a
merge can preserve the ID of the largest accumulated instance.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

CLUSTERING_CONFIG = {
    # High-confidence pixel/center matching and global-center merging.
    "match_threshold": float(os.environ.get("MATCH_THRESHOLD", "0.9")),
    # Lower threshold used to grow a matched region within the current frame.
    "grow_threshold": float(os.environ.get("GROW_THRESHOLD", "0.85")),
    # Minimum pixels required to keep a candidate instance in the current frame.
    "min_pixels": int(os.environ.get("MIN_PIXELS", "200")),
}


def _expand_mask_spatially(
    core_mask: torch.Tensor,
    growth_mask: torch.Tensor,
    max_iter: int = 150,
) -> torch.Tensor:
    """Grow a core through 5x5-connected pixels allowed by ``growth_mask``."""
    x = core_mask.float().unsqueeze(0).unsqueeze(0)
    m = growth_mask.float().unsqueeze(0).unsqueeze(0)
    for _ in range(max_iter):
        x_next = F.max_pool2d(x, kernel_size=5, stride=1, padding=2)
        x_next = torch.minimum(x_next, m)
        if torch.equal(x, x_next):
            break
        x = x_next
    return x.squeeze(0).squeeze(0).bool()


def _expand_from_local_mean(
    flat_feat: torch.Tensor,
    h: int,
    w: int,
    core_mask: torch.Tensor,
    grow_threshold: float,
) -> torch.Tensor:
    """Recompute a local center from the core and spatially grow its region."""
    local_center = F.normalize(flat_feat[core_mask.view(-1)].mean(dim=0), p=2, dim=0)
    local_similarity = torch.matmul(flat_feat, local_center).view(h, w)
    growth_mask = (local_similarity >= grow_threshold) | core_mask
    return _expand_mask_spatially(core_mask, growth_mask)


def _stream_assign_labels(
    feat: torch.Tensor,
    centers: torch.Tensor | None,
    areas: torch.Tensor | None,
    match_threshold: float,
    grow_threshold: float,
    min_pixels: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign pixels to existing centers, then create centers from leftovers."""
    h, w, c = feat.shape
    flat_feat = feat.view(-1, c)
    labels = torch.full((h * w,), -1, dtype=torch.long, device=feat.device)

    if centers is None:
        centers = torch.empty((0, c), device=feat.device)
    if areas is None:
        areas = torch.empty((0,), dtype=torch.float32, device=feat.device)

    if int(centers.shape[0]) > 0:
        sim = torch.matmul(flat_feat, centers.T).view(h, w, -1)
        best_sim = torch.full((h, w), -1.0, device=feat.device)
        best_label = torch.full((h, w), -1, dtype=torch.long, device=feat.device)

        for idx in range(int(centers.shape[0])):
            sim_k = sim[..., idx]
            core_mask = sim_k >= match_threshold
            if not core_mask.any():
                continue
            expanded_mask = _expand_from_local_mean(
                flat_feat,
                h,
                w,
                core_mask,
                grow_threshold,
            )
            update_mask = expanded_mask & (sim_k > best_sim)
            best_sim = torch.where(update_mask, sim_k, best_sim)
            best_label = torch.where(update_mask, torch.full_like(best_label, idx), best_label)

        matched = best_label.view(-1) != -1
        labels[matched] = best_label.view(-1)[matched]

        for idx in range(int(centers.shape[0])):
            cluster_mask = labels == idx
            current_area = float(cluster_mask.sum().item())
            if current_area <= 0.0:
                continue
            current_center = flat_feat[cluster_mask].mean(dim=0)
            prev_area = float(areas[idx].item())
            merged = (prev_area * centers[idx] + current_area * current_center) / (prev_area + current_area)
            centers[idx] = F.normalize(merged, p=2, dim=0)
            areas[idx] = areas[idx] + current_area

    while (labels == -1).any():
        seed_index = int((labels == -1).nonzero(as_tuple=True)[0][0].item())
        seed_feat = flat_feat[seed_index]
        sim_to_seed = torch.matmul(flat_feat, seed_feat).view(h, w)
        labels_2d = labels.view(h, w)
        unassigned = labels_2d == -1

        core_mask = (sim_to_seed >= match_threshold) & unassigned
        growth_mask = (sim_to_seed >= grow_threshold) & unassigned
        if int(growth_mask.sum().item()) < min_pixels:
            labels_2d[core_mask] = -2
            labels = labels_2d.view(-1)
            continue

        expanded_mask = _expand_mask_spatially(core_mask, growth_mask)
        current_area = int(expanded_mask.sum().item())
        if current_area >= min_pixels:
            new_id = int(centers.shape[0])
            labels_2d[expanded_mask] = new_id
            labels = labels_2d.view(-1)
            new_center = F.normalize(flat_feat[expanded_mask.view(-1)].mean(dim=0), p=2, dim=0)
            centers = torch.cat([centers, new_center.unsqueeze(0)], dim=0)
            areas = torch.cat(
                [
                    areas,
                    torch.tensor([float(current_area)], dtype=torch.float32, device=feat.device),
                ]
            )
        else:
            labels_2d[expanded_mask] = -2
            labels = labels_2d.view(-1)

    labels[labels == -2] = -1
    return labels.view(h, w), centers, areas


def _intra_frame_cluster(
    feat: torch.Tensor,
    match_threshold: float,
    grow_threshold: float,
    min_pixels: int,
    refine_iters: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build and refine a compact set of instance centers for one frame."""
    h, w, c = feat.shape
    device = feat.device
    centers: torch.Tensor | None = None
    areas: torch.Tensor | None = None
    labels = torch.full((h, w), -1, dtype=torch.long, device=device)

    iteration_count = max(1, int(refine_iters) + 1)
    for iteration in range(iteration_count):
        labels, centers, areas = _stream_assign_labels(
            feat,
            centers,
            areas,
            match_threshold,
            grow_threshold,
            min_pixels,
        )
        if areas is not None and iteration + 1 < iteration_count:
            areas = torch.zeros_like(areas)

    if centers is None:
        centers = torch.empty((0, c), device=device)
    if areas is None:
        areas = torch.empty((0,), dtype=torch.float32, device=device)

    n_centers = int(centers.shape[0])
    if n_centers > 0:
        used = torch.unique(labels[labels >= 0])
        if int(used.numel()) < n_centers:
            keep = used.to(dtype=torch.long, device=device)
            centers = centers[keep]
            areas = areas[keep]
            remap = torch.full((n_centers,), -1, dtype=torch.long, device=device)
            remap[keep] = torch.arange(keep.numel(), dtype=torch.long, device=device)
            valid = labels >= 0
            labels = torch.where(valid, remap[labels.clamp(min=0)], labels)

    return labels, centers, areas


def _local_adjacency(labels: torch.Tensor, local_count: int) -> torch.Tensor:
    """Return 8-neighbor adjacency between local instance regions."""
    adjacency = torch.zeros(
        (local_count, local_count),
        dtype=torch.bool,
        device=labels.device,
    )
    for row_offset, column_offset in ((0, 1), (1, -1), (1, 0), (1, 1)):
        if column_offset < 0:
            first = labels[:-row_offset, -column_offset:]
            second = labels[row_offset:, :column_offset]
        elif row_offset == 0:
            first = labels[:, :-column_offset]
            second = labels[:, column_offset:]
        elif column_offset == 0:
            first = labels[:-row_offset, :]
            second = labels[row_offset:, :]
        else:
            first = labels[:-row_offset, :-column_offset]
            second = labels[row_offset:, column_offset:]
        valid = (first >= 0) & (second >= 0) & (first != second)
        first_ids = first[valid].long()
        second_ids = second[valid].long()
        adjacency[first_ids, second_ids] = True
        adjacency[second_ids, first_ids] = True
    return adjacency


def _group_initial_frame_locals(
    labels: torch.Tensor,
    centers: torch.Tensor,
    areas: torch.Tensor,
    match_threshold: float,
) -> list[list[int]]:
    """Group first-frame fragments around the largest adjacent local anchor."""
    local_count = int(centers.shape[0])
    if local_count == 0:
        return []

    similarities = centers @ centers.T
    adjacency = _local_adjacency(labels, local_count)
    ordered_indices = sorted(
        range(local_count),
        key=lambda index: (-float(areas[index].item()), index),
    )
    assigned = torch.zeros(local_count, dtype=torch.bool, device=labels.device)
    groups: list[list[int]] = []
    for anchor_index in ordered_indices:
        if bool(assigned[anchor_index].item()):
            continue
        candidates = (
            ~assigned
            & adjacency[anchor_index]
            & (similarities[anchor_index] >= match_threshold)
        )
        candidates[anchor_index] = True
        members = candidates.nonzero(as_tuple=True)[0].tolist()
        assigned[members] = True
        groups.append(members)
    return groups


def _inherit_adjacent_matched_ids(
    labels: torch.Tensor,
    centers: torch.Tensor,
    mapping: list[int],
    match_threshold: float,
) -> list[int]:
    """Let unmatched adjacent locals inherit IDs from direct history matches.

    Only the locals matched before this function are anchors. Newly inherited
    assignments cannot become anchors in the same frame, which prevents
    transitive chains from merging distinct neighboring objects.
    """
    anchor_indices = [index for index, global_index in enumerate(mapping) if global_index >= 0]
    unmatched_indices = [index for index, global_index in enumerate(mapping) if global_index < 0]
    if not anchor_indices or not unmatched_indices:
        return mapping

    similarities = centers @ centers.T
    adjacency = _local_adjacency(labels, int(centers.shape[0]))

    anchor_tensor = torch.tensor(anchor_indices, dtype=torch.long, device=labels.device)
    unmatched_tensor = torch.tensor(
        unmatched_indices,
        dtype=torch.long,
        device=labels.device,
    )
    candidate_scores = similarities[unmatched_tensor][:, anchor_tensor]
    valid_candidates = adjacency[unmatched_tensor][:, anchor_tensor] & (
        candidate_scores >= match_threshold
    )
    best_scores, best_offsets = candidate_scores.masked_fill(
        ~valid_candidates,
        -torch.inf,
    ).max(dim=1)

    inherited_mapping = mapping.copy()
    for unmatched_offset in (best_scores >= match_threshold).nonzero(as_tuple=True)[0].tolist():
        local_index = unmatched_indices[unmatched_offset]
        anchor_index = anchor_indices[int(best_offsets[unmatched_offset].item())]
        inherited_mapping[local_index] = mapping[anchor_index]
    return inherited_mapping


def _greedy_match_scores(
    scores: torch.Tensor,
    threshold: float,
    local_indices: list[int],
    global_indices: list[int],
) -> dict[int, int]:
    """Greedily match selected local/global entries from a score matrix."""
    if not local_indices or not global_indices:
        return {}

    selected = scores[local_indices][:, global_indices].clone()
    selected = torch.nan_to_num(
        selected,
        nan=-torch.inf,
        posinf=-torch.inf,
        neginf=-torch.inf,
    )
    matches: dict[int, int] = {}
    while True:
        max_value = float(selected.max().item())
        if max_value < threshold:
            break
        flat_index = int(selected.argmax().item())
        local_offset = flat_index // len(global_indices)
        global_offset = flat_index % len(global_indices)
        matches[local_indices[local_offset]] = global_indices[global_offset]
        selected[local_offset, :] = -torch.inf
        selected[:, global_offset] = -torch.inf
    return matches


def _recent_match_scores(
    local_centers: torch.Tensor,
    recent_observations: list[list[tuple[int, torch.Tensor, float]]],
) -> torch.Tensor:
    """Score locals against five recent centers and their area-weighted mean."""
    scores = torch.full(
        (len(local_centers), len(recent_observations)),
        -1.0,
        dtype=local_centers.dtype,
        device=local_centers.device,
    )
    for global_index, observations in enumerate(recent_observations):
        if not observations:
            continue
        centers = torch.stack([observation[1] for observation in observations])
        areas = torch.tensor(
            [observation[2] for observation in observations],
            dtype=centers.dtype,
            device=centers.device,
        )
        total_area = areas.sum()
        if float(total_area.item()) > 0.0:
            mean_center = (centers * areas[:, None]).sum(dim=0) / total_area
        else:
            mean_center = centers.mean(dim=0)
        weighted_mean = F.normalize(mean_center, p=2, dim=0)
        candidates = torch.cat([centers, weighted_mean[None]], dim=0)
        scores[:, global_index] = (local_centers @ candidates.T).max(dim=1).values
    return scores


def _merge_close_global_codebook(
    labels: torch.Tensor,
    centers: torch.Tensor,
    areas: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Transitively merge globally similar centers and compact the codebook.

    Connected components are formed from all center pairs whose cosine
    similarity reaches ``threshold``. Each component center is an
    area-weighted average. ``old_to_new`` maps pre-merge codebook indices to
    compact post-merge indices; it is ``None`` when no merge occurs.
    """
    k_global = int(centers.shape[0])
    if k_global <= 1:
        return labels, centers, areas, None

    sim = centers @ centers.T
    parent = list(range(k_global))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    sim_cpu = sim.detach().cpu()
    for i in range(k_global):
        for j in range(i + 1, k_global):
            if float(sim_cpu[i, j].item()) >= threshold:
                union(i, j)

    roots = [find(i) for i in range(k_global)]
    unique_roots = sorted(set(roots))
    if len(unique_roots) == k_global:
        return labels, centers, areas, None

    groups: dict[int, list[int]] = {}
    for idx, root in enumerate(roots):
        groups.setdefault(root, []).append(idx)
    sorted_groups = sorted(groups.values(), key=lambda members: min(members))

    new_centers = torch.empty((len(sorted_groups), centers.shape[1]), device=centers.device, dtype=centers.dtype)
    new_areas = torch.empty((len(sorted_groups),), device=areas.device, dtype=areas.dtype)
    old_to_new = torch.full((k_global,), -1, dtype=torch.long, device=labels.device)

    for new_id, members in enumerate(sorted_groups):
        weights = areas[members].float()
        total_w = float(weights.sum().item())
        if total_w > 0.0:
            merged = (centers[members] * weights.unsqueeze(1)).sum(dim=0) / total_w
            new_centers[new_id] = F.normalize(merged, p=2, dim=0)
            new_areas[new_id] = weights.sum()
        else:
            rep = min(members)
            new_centers[new_id] = centers[rep]
            new_areas[new_id] = areas[rep]
        for old_id in members:
            old_to_new[old_id] = new_id

    valid = labels >= 0
    new_labels = torch.where(valid, old_to_new[labels.clamp(min=0)], labels)
    return new_labels, new_centers, new_areas, old_to_new


def _extend_stable_ids(
    stable_ids: torch.Tensor | None,
    next_stable_id: int,
    center_count: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Allocate monotonically increasing stable IDs for new codebook entries."""
    if stable_ids is None:
        stable_ids = torch.empty((0,), dtype=torch.long, device=device)
    new_count = center_count - int(stable_ids.shape[0])
    if new_count > 0:
        new_ids = torch.arange(
            next_stable_id,
            next_stable_id + new_count,
            dtype=torch.long,
            device=device,
        )
        stable_ids = torch.cat([stable_ids, new_ids])
        next_stable_id += new_count
    return stable_ids, next_stable_id


def _select_area_winner_ids(
    stable_ids: torch.Tensor,
    areas: torch.Tensor,
    old_to_new: torch.Tensor,
    next_stable_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the largest member's stable ID for every merged component.

    Cumulative area decides the winner. Equal-area ties keep the smaller ID.
    Retired IDs are never reused, so output IDs may be sparse.
    """
    new_count = int(old_to_new.max().item()) + 1
    new_stable_ids = torch.empty(
        (new_count,), dtype=torch.long, device=stable_ids.device
    )
    stable_id_remap = torch.arange(
        next_stable_id, dtype=torch.long, device=stable_ids.device
    )

    for new_index in range(new_count):
        members = (old_to_new == new_index).nonzero(as_tuple=True)[0]
        member_areas = areas[members]
        largest = member_areas.max()
        candidates = members[member_areas == largest]
        winner_id = stable_ids[candidates].min()
        new_stable_ids[new_index] = winner_id
        stable_id_remap[stable_ids[members]] = winner_id

    return new_stable_ids, stable_id_remap


def _rewrite_saved_masks(
    saved_masks: list[torch.Tensor], stable_id_remap: torch.Tensor
) -> None:
    """Apply a stable-ID merge to all retained historical masks in place."""
    for mask in saved_masks:
        valid = mask >= 0
        remap = stable_id_remap.to(mask.device)
        mask.copy_(
            torch.where(valid, remap[mask.clamp(min=0).long()], mask).to(mask.dtype)
        )


class StreamingInstanceClusterer:
    """Prefer recent observations, fall back to long-term centers, then merge."""

    def __init__(
        self,
        match_threshold: float = CLUSTERING_CONFIG["match_threshold"],
        grow_threshold: float = CLUSTERING_CONFIG["grow_threshold"],
        min_pixels: int = CLUSTERING_CONFIG["min_pixels"],
        recent_center_count: int = 5,
        intra_frame_merge: bool = True,
        rewrite_history_on_merge: bool = True,
    ) -> None:
        self.match_threshold = match_threshold
        self.grow_threshold = grow_threshold
        self.min_pixels = min_pixels
        self.recent_center_count = recent_center_count
        self.intra_frame_merge = intra_frame_merge
        self.rewrite_history_on_merge = rewrite_history_on_merge
        self.global_centers: torch.Tensor | None = None
        self.global_areas: torch.Tensor | None = None
        self.global_stable_ids: torch.Tensor | None = None
        self.recent_observations: list[list[tuple[int, torch.Tensor, float]]] = []
        self.last_seen_frames: list[int] = []
        self.next_stable_id = 0
        self.last_id_remap: torch.Tensor | None = None
        self.frame_index = 0
        self.saved_masks: list[torch.Tensor] = []

    def _append_observation(
        self,
        global_index: int,
        center: torch.Tensor,
        area: float,
    ) -> None:
        observations = self.recent_observations[global_index]
        observations.append((self.frame_index, center.detach().clone(), area))
        del observations[:-self.recent_center_count]
        self.last_seen_frames[global_index] = self.frame_index

    def _merge_recent_state(self, old_to_new: torch.Tensor) -> None:
        merged_observations: list[list[tuple[int, torch.Tensor, float]]] = []
        merged_last_seen: list[int] = []
        new_count = int(old_to_new.max().item()) + 1
        for new_index in range(new_count):
            members = (old_to_new == new_index).nonzero(as_tuple=True)[0].tolist()
            observations = [
                observation
                for member in members
                for observation in self.recent_observations[member]
            ]
            observations.sort(key=lambda observation: observation[0])
            merged_observations.append(observations[-self.recent_center_count :])
            merged_last_seen.append(max(self.last_seen_frames[member] for member in members))
        self.recent_observations = merged_observations
        self.last_seen_frames = merged_last_seen

    @torch.no_grad()
    def __call__(self, frame_feature: torch.Tensor) -> torch.Tensor:
        """Return the final stable-ID mask for one instance-feature frame."""
        self.last_id_remap = None
        if frame_feature.ndim != 3:
            raise ValueError(
                "Expected one INS feature frame with shape (H, W, C), "
                f"got {tuple(frame_feature.shape)}"
            )

        device = frame_feature.device
        frame_feature = F.normalize(
            frame_feature.to(device=device, dtype=torch.float32), p=2, dim=-1
        )
        local_labels, local_centers, local_areas = _intra_frame_cluster(
            frame_feature,
            self.match_threshold,
            self.grow_threshold,
            self.min_pixels,
            refine_iters=1,
        )
        feature_dim = int(frame_feature.shape[-1])
        if self.global_centers is None:
            self.global_centers = torch.empty((0, feature_dim), device=device)
        if self.global_areas is None:
            self.global_areas = torch.empty((0,), dtype=torch.float32, device=device)

        local_count = int(local_centers.shape[0])
        global_count = int(self.global_centers.shape[0])
        mapping = [-1] * local_count
        if local_count > 0 and global_count > 0:
            recent_globals = [
                global_index
                for global_index, observations in enumerate(self.recent_observations)
                if observations
            ]
            recent_scores = _recent_match_scores(
                local_centers, self.recent_observations
            )
            recent_matches = _greedy_match_scores(
                recent_scores,
                self.match_threshold,
                list(range(local_count)),
                recent_globals,
            )
            for local_index, global_index in recent_matches.items():
                mapping[local_index] = global_index

            unmatched_locals = [
                local_index
                for local_index, global_index in enumerate(mapping)
                if global_index == -1
            ]
            used_globals = set(recent_matches.values())
            unmatched_globals = [
                global_index
                for global_index in range(global_count)
                if global_index not in used_globals
            ]
            long_term_scores = local_centers @ self.global_centers.T
            fallback_matches = _greedy_match_scores(
                long_term_scores,
                self.match_threshold,
                unmatched_locals,
                unmatched_globals,
            )
            for local_index, global_index in fallback_matches.items():
                mapping[local_index] = global_index

        if self.intra_frame_merge:
            mapping = _inherit_adjacent_matched_ids(
                local_labels,
                local_centers,
                mapping,
                self.match_threshold,
            )

        if self.intra_frame_merge and global_count == 0:
            initial_groups = _group_initial_frame_locals(
                local_labels,
                local_centers,
                local_areas,
                self.match_threshold,
            )
            for local_indices in initial_groups:
                index_tensor = torch.tensor(
                    local_indices,
                    dtype=torch.long,
                    device=device,
                )
                group_areas = local_areas[index_tensor]
                group_area = group_areas.sum()
                group_center = F.normalize(
                    (local_centers[index_tensor] * group_areas[:, None]).sum(dim=0),
                    p=2,
                    dim=0,
                )
                global_index = int(self.global_centers.shape[0])
                self.global_centers = torch.cat(
                    [self.global_centers, group_center[None]], dim=0
                )
                self.global_areas = torch.cat(
                    [self.global_areas, group_area[None]]
                )
                self.recent_observations.append([])
                self.last_seen_frames.append(self.frame_index)
                for local_index in local_indices:
                    mapping[local_index] = global_index

        codebook_labels = torch.full_like(local_labels, -1)
        for local_index, global_index in enumerate(mapping):
            if global_index == -1:
                global_index = int(self.global_centers.shape[0])
                self.global_centers = torch.cat(
                    [self.global_centers, local_centers[local_index][None]], dim=0
                )
                self.global_areas = torch.cat(
                    [self.global_areas, local_areas[local_index][None]]
                )
                self.recent_observations.append([])
                self.last_seen_frames.append(self.frame_index)
                mapping[local_index] = global_index

        for global_index in sorted(set(mapping)):
            local_indices = [
                local_index
                for local_index, mapped_index in enumerate(mapping)
                if mapped_index == global_index
            ]
            index_tensor = torch.tensor(local_indices, dtype=torch.long, device=device)
            current_areas = local_areas[index_tensor]
            current_area = float(current_areas.sum().item())
            current_center = F.normalize(
                (local_centers[index_tensor] * current_areas[:, None]).sum(dim=0),
                p=2,
                dim=0,
            )
            is_new_global = global_index >= global_count
            if not is_new_global:
                previous_area = float(self.global_areas[global_index].item())
                merged_center = (
                    previous_area * self.global_centers[global_index]
                    + current_area * current_center
                ) / (previous_area + current_area)
                self.global_centers[global_index] = F.normalize(
                    merged_center, p=2, dim=0
                )
                self.global_areas[global_index] += current_area
            for local_index in local_indices:
                codebook_labels[local_labels == local_index] = global_index
            self._append_observation(global_index, current_center, current_area)

        self.global_stable_ids, self.next_stable_id = _extend_stable_ids(
            self.global_stable_ids,
            self.next_stable_id,
            int(self.global_centers.shape[0]),
            device,
        )
        premerge_areas = self.global_areas
        codebook_labels, self.global_centers, self.global_areas, remap = (
            _merge_close_global_codebook(
                codebook_labels,
                self.global_centers,
                self.global_areas,
                self.match_threshold,
            )
        )
        if remap is not None:
            self.global_stable_ids, stable_id_remap = _select_area_winner_ids(
                self.global_stable_ids,
                premerge_areas,
                remap,
                self.next_stable_id,
            )
            self.last_id_remap = stable_id_remap
            self._merge_recent_state(remap)
            if self.rewrite_history_on_merge:
                _rewrite_saved_masks(self.saved_masks, stable_id_remap)

        valid = codebook_labels >= 0
        if valid.any():
            codebook_labels = codebook_labels.clone()
            codebook_labels[valid] = self.global_stable_ids[codebook_labels[valid]]
        mask = codebook_labels.to(dtype=torch.int32, device="cpu")
        if self.rewrite_history_on_merge:
            self.saved_masks.append(mask)
        self.frame_index += 1
        return mask


@torch.no_grad()
def stream_cluster_features(
    ins_features: torch.Tensor,
    match_threshold: float = CLUSTERING_CONFIG["match_threshold"],
    grow_threshold: float = CLUSTERING_CONFIG["grow_threshold"],
    min_pixels: int = CLUSTERING_CONFIG["min_pixels"],
    recent_center_count: int = 5,
    intra_frame_merge: bool = True,
    rewrite_history_on_merge: bool = True,
) -> torch.Tensor:
    """Cluster a sequence with recent-first matching and global fallback.

    Args:
        ins_features: Tensor with shape ``(N, H, W, C)``.
        match_threshold: Cosine threshold for local/global matching and global
            center merging.
        grow_threshold: Lower cosine threshold used for spatial region growth.
        min_pixels: Minimum pixels required to retain a local instance.
        recent_center_count: Number of recent observations retained per instance.
        intra_frame_merge: On the first frame, group feature-similar adjacent
            local regions around the largest local anchor. On later frames,
            let unmatched adjacent regions inherit the ID of a directly
            history-matched, feature-similar local region.
        rewrite_history_on_merge: Update all earlier masks when stable IDs
            merge. If false, earlier masks retain the IDs originally returned.

    Returns:
        CPU tensor with shape ``(N, H, W)`` and dtype ``int32``. Background is
        ``-1`` and instance IDs may be sparse after center merges.
    """
    if ins_features.ndim != 4:
        raise ValueError(f"Expected ins_features with shape (N, H, W, C), got {tuple(ins_features.shape)}")

    clusterer = StreamingInstanceClusterer(
        match_threshold=match_threshold,
        grow_threshold=grow_threshold,
        min_pixels=min_pixels,
        recent_center_count=recent_center_count,
        intra_frame_merge=intra_frame_merge,
        rewrite_history_on_merge=rewrite_history_on_merge,
    )
    masks = [clusterer(frame_feat) for frame_feat in ins_features]
    return torch.stack(masks, dim=0)
