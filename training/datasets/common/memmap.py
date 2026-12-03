# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Utilities for closing mmap/npz/hdf5/lmdb file handles and LRU caching."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np


def close_handle(handle: Any) -> None:
    """Release underlying file descriptors for mmap/npz/hdf5/lmdb handles."""
    if handle is None:
        return

    if hasattr(handle, "close") and callable(handle.close):
        try:
            handle.close()
        except Exception:
            pass

    mmap_obj = getattr(handle, "_mmap", None)
    if mmap_obj is not None:
        try:
            mmap_obj.close()
        except Exception:
            pass


def close_memmap(array: np.ndarray | np.lib.npyio.NpzFile | None) -> None:
    """Release the underlying file descriptor of a mmap-backed numpy array or npz archive."""
    close_handle(array)


def _close_cached_value(value: Any) -> None:
    if isinstance(value, dict):
        for item in value.values():
            close_memmap(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            close_memmap(item)
    else:
        close_memmap(value)


class MmapArrayCache:
    """LRU cache for mmap-backed numpy arrays with automatic fd eviction."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        value = self._cache.get(key)
        if value is not None:
            self._cache.move_to_end(key)
        return value

    def remember(self, key: Any, value: Any) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            _, old_value = self._cache.popitem(last=False)
            _close_cached_value(old_value)

    def get_or_load(self, key: Any, loader: Callable[[], Any]) -> Any:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = loader()
        self.remember(key, value)
        return value

    def close_all(self) -> None:
        for value in list(self._cache.values()):
            _close_cached_value(value)
        self._cache.clear()
