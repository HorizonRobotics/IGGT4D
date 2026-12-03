"""Depth and pairwise camera metrics adapted from Ropedia/SpatialBench (CC BY 4.0).
Source: https://github.com/Ropedia/SpatialBench/blob/7f06a37e70585b9893f7ec0c62b4f8474325f79a/benchmark/evaluation/metrics.py
By the SpatialBench authors, licensed under https://creativecommons.org/licenses/by/4.0/.
Adapted to report AbsRel, delta at 1.25 and camera AUC at 3 and 30 degrees.
"""
import numpy as np


def depth_scores(pred, gt):
    valid = (pred > 1e-6) & (gt > 1e-6)
    pred, gt = pred[valid], gt[valid]
    ratio = np.maximum(pred / gt, gt / pred)
    return {
        "abs_rel": float(np.mean(np.abs(pred - gt) / gt)),
        "delta_1.25": float(np.mean(ratio < 1.25)),
    }


def _invert_se3_batch(se3_44):
    """Invert (N, 4, 4) SE3 numpy batch."""
    out = se3_44.copy()
    R = se3_44[:, :3, :3]
    t = se3_44[:, :3, 3:]
    R_inv = R.transpose(0, 2, 1)             # (N, 3, 3)
    t_inv = -np.matmul(R_inv, t)              # (N, 3, 1)
    out[:, :3, :3] = R_inv
    out[:, :3, 3:] = t_inv
    return out


def _translation_angle(t_gt, t_pred, eps=1e-15):
    """Translation angle error (degrees) with ambiguity handling. Matches DA3."""
    t_pred_n = t_pred / (np.linalg.norm(t_pred, axis=1, keepdims=True) + eps)
    t_gt_n = t_gt / (np.linalg.norm(t_gt, axis=1, keepdims=True) + eps)
    dot2 = np.sum(t_pred_n * t_gt_n, axis=1) ** 2
    loss_t = np.clip(1.0 - dot2, eps, None)
    err_t = np.degrees(np.arccos(np.clip(np.sqrt(1.0 - loss_t), -1.0, 1.0)))
    err_t[~np.isfinite(err_t)] = 1e6
    # ambiguity: min(angle, 180 - angle)
    err_t = np.minimum(err_t, np.abs(180.0 - err_t))
    return err_t


def _calculate_auc_np(r_error, t_error, max_threshold=30):
    """AUC via histogram bins. Matches DA3 calculate_auc_np."""
    error_matrix = np.stack([r_error, t_error], axis=1)
    max_errors = np.max(error_matrix, axis=1)
    bins = np.arange(max_threshold + 1)
    histogram, _ = np.histogram(max_errors, bins=bins)
    num_pairs = float(len(max_errors))
    normalized_histogram = histogram.astype(float) / num_pairs
    return float(np.mean(np.cumsum(normalized_histogram)))


def _rotation_angle_trace(R_gt, R_pred):
    """Trace-based rotation angle (degrees): acos((trace(R1 @ R2^T) - 1) / 2).
    Matches Fast3R so3_relative_angle.
    """
    R12 = np.matmul(R_gt, R_pred.transpose(0, 2, 1))  # (N, 3, 3)
    trace = np.trace(R12, axis1=1, axis2=2)  # (N,)
    cos_angle = np.clip((trace - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def pose_scores(pred, gt):
    """Measure relative rotation and translation direction over all frame pairs."""
    if len(pred) != len(gt) or len(gt) < 2:
        raise ValueError("Pose scoring requires at least two matched camera poses")

    def relative_poses(poses):
        cameras = np.zeros((len(poses), 4, 4), dtype=np.float64)
        cameras[:, :3, :] = poses
        cameras[:, 3, 3] = 1.0
        return _invert_se3_batch(cameras[first]) @ cameras[second]

    first, second = np.triu_indices(len(gt), k=1)
    pred_rel = relative_poses(pred)
    gt_rel = relative_poses(gt)
    rotation = _rotation_angle_trace(gt_rel[:, :3, :3], pred_rel[:, :3, :3]).astype(np.float32)
    translation = _translation_angle(gt_rel[:, :3, 3], pred_rel[:, :3, 3]).astype(np.float32)
    return {f"auc_{limit}": _calculate_auc_np(rotation, translation, limit) for limit in (3, 30)}
