"""3D geometric and semantic lifting, ground-plane scale calibration, visibility, and SAT collision utilities."""

from geoverify4d.geometry.lifting import (
    calibrate_depth_from_ground_plane,
    check_obb_collision_sat,
    compute_multiview_visibility_mask,
    ego_footprint_sample_points,
    lift_multiview_depth_to_ego_points,
    splat_points_to_height_stratified_bev,
    splat_semantic_multiview_to_bev,
)

__all__ = [
    "calibrate_depth_from_ground_plane",
    "lift_multiview_depth_to_ego_points",
    "splat_points_to_height_stratified_bev",
    "splat_semantic_multiview_to_bev",
    "compute_multiview_visibility_mask",
    "ego_footprint_sample_points",
    "check_obb_collision_sat",
]
