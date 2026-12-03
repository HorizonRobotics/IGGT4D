# Upstream: https://github.com/ByteDance-Seed/Depth-Anything-3/tree/41736238f5bced4debf3f2a12375d2466874866d
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Adapted for the IGGT4D benchmark.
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

"""Shared path and scene cache for DA3 dataset readers."""

import os
import time


def _wait_for_file_ready(path: str, timeout: float = 3.0, interval: float = 0.2) -> None:
    """Wait until file size stabilizes for 2 consecutive checks."""
    last_size = -1
    stable_count = 0
    start = time.time()
    while time.time() - start < timeout:
        time.sleep(interval)
        size = os.path.getsize(path)
        if size == last_size and size > 0:
            stable_count += 1
            if stable_count >= 2:  # Need 2 consecutive stable checks
                return
        else:
            stable_count = 0
        last_size = size


class Dataset:
    def __init__(self, root):
        self.data_root = root
        self._scene_cache = {}
