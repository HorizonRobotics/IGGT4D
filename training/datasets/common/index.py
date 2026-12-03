# Copyright (c) 2026 Beijing Horizon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Load the published per-dataset training index."""

import joblib


def load_index(path):
    if path.suffix != ".joblib":
        raise ValueError(f"Expected a .joblib training index, got {path}")
    return joblib.load(path)
