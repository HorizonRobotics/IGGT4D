# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import numpy as np

_SHORT_SEQUENCE_COVERAGE = 0.75
_SHORT_SEQUENCE_PARTIAL_PROBABILITY = 0.5


def short_temporal_unique_count(
    sequence_length: int,
    count: int,
    rng: np.random.Generator | None = None,
) -> int:
    """Choose full or partial short-scene coverage before ordered repetition."""
    sequence_length = int(sequence_length)
    count = int(count)
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if count <= 0:
        raise ValueError("count must be positive")
    if sequence_length >= count:
        return count
    if rng is not None and float(rng.random()) >= _SHORT_SEQUENCE_PARTIAL_PROBABILITY:
        return sequence_length
    coverage_count = max(1, int(np.ceil(sequence_length * _SHORT_SEQUENCE_COVERAGE)))
    repeat_limited_count = max(1, int(np.ceil(count / 2)))
    return min(sequence_length, coverage_count, repeat_limited_count)


def repeat_in_temporal_order(values: list[Any], count: int) -> list[Any]:
    """Evenly repeat ordered values while keeping equal values contiguous."""
    values = list(values)
    count = int(count)
    if count < 0:
        raise ValueError("count must be non-negative")
    if count == 0:
        return []
    if not values:
        raise ValueError("Cannot repeat an empty sequence")
    if len(values) >= count:
        return values[:count]

    base_repeats, remainder = divmod(count, len(values))
    repeated = []
    for index, value in enumerate(values):
        repeated.extend([value] * (base_repeats + (index < remainder)))
    return repeated


def complete_unique_temporal_indices(
    selected: list[int] | np.ndarray,
    sequence_length: int,
    count: int,
    rng: np.random.Generator,
    *,
    sort_output: bool = True,
) -> np.ndarray:
    """Keep constrained selections, then use unseen frames before any repetition."""
    sequence_length = int(sequence_length)
    count = int(count)
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if count <= 0:
        raise ValueError("count must be positive")

    unique = list(
        dict.fromkeys(
            int(index)
            for index in np.asarray(selected, dtype=np.int64).reshape(-1).tolist()
            if 0 <= int(index) < sequence_length
        )
    )
    if len(unique) >= count:
        result = unique[:count]
        return np.asarray(sorted(result) if sort_output else result, dtype=np.int64)

    if sequence_length >= count:
        remaining = [
            index for index in range(sequence_length) if index not in set(unique)
        ]
        while len(unique) < count:
            chosen_value = int(rng.choice(np.asarray(remaining, dtype=np.int64)))
            choice_position = remaining.index(chosen_value)
            unique.append(remaining.pop(choice_position))
        return np.asarray(sorted(unique) if sort_output else unique, dtype=np.int64)

    if not unique:
        unique = [int(rng.integers(sequence_length))]
    repeated = repeat_in_temporal_order(
        sorted(unique) if sort_output else unique,
        count,
    )
    return np.asarray(repeated, dtype=np.int64)


def temporal_successors(timesteps, frame_gap):
    """Find eligible next frames and the longest feasible chain from each frame."""
    min_gap, max_gap = frame_gap
    all_ids = np.arange(len(timesteps), dtype=np.int64)
    successors: list[np.ndarray] = []
    for frame_id in all_ids:
        delta = timesteps - timesteps[frame_id]
        successors.append(
            all_ids[(all_ids > frame_id) & (delta >= min_gap) & (delta <= max_gap)]
        )

    longest = np.ones(len(timesteps), dtype=np.int32)
    for frame_id in range(len(timesteps) - 1, -1, -1):
        candidates = successors[frame_id]
        if candidates.size:
            longest[frame_id] = 1 + int(longest[candidates].max())
    return all_ids, successors, longest


def sample_temporal_indices(
    sequence_length: int,
    count: int,
    frame_gap: tuple[int, int],
    rng: np.random.Generator,
    *,
    timesteps: np.ndarray | None = None,
) -> np.ndarray:
    """Sample an ordered forward chain with bounded adjacent index gaps."""
    sequence_length = int(sequence_length)
    count = int(count)
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if count <= 0:
        raise ValueError("count must be positive")
    if count == 1:
        return np.asarray([int(rng.integers(sequence_length))], dtype=np.int64)

    if timesteps is None:
        timesteps = np.arange(sequence_length, dtype=np.int64)
    else:
        timesteps = np.asarray(timesteps)
        if timesteps.ndim != 1 or len(timesteps) != sequence_length:
            raise ValueError(
                f"Expected {sequence_length} timesteps, got {timesteps.shape}"
            )

    all_ids, successors, longest = temporal_successors(timesteps, frame_gap)

    requested_unique = short_temporal_unique_count(
        sequence_length,
        count,
        rng,
    )
    target_unique = min(requested_unique, int(longest.max()))
    starts = all_ids[longest >= target_unique]
    selected = [int(rng.choice(starts))]
    while len(selected) < target_unique:
        remaining = target_unique - len(selected)
        candidates = successors[selected[-1]]
        candidates = candidates[longest[candidates] >= remaining]
        selected.append(int(rng.choice(candidates)))

    return complete_unique_temporal_indices(
        selected,
        sequence_length,
        count,
        rng,
    )
