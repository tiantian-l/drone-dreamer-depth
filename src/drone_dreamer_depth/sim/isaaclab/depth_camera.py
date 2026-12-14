"""Forward-looking depth camera: Warp ray casting against selected meshes (Isaac Lab 3.0).

Import only after Kit has been launched.

Image layout (verified in V3): output[...] has shape (N, H, W, 1); row 0 = top, column 0 = left.
Camera frame offset uses the "world" convention (x forward, y left, z up) and (x, y, z, w) quaternions,
so the identity rotation is (0, 0, 0, 1).
NOTE: Isaac Lab's ARL navigation task sets rot=(1, 0, 0, 0) here, which in (x, y, z, w) is a 180 deg roll
about the forward axis (an upside-down image); it looks like a leftover from the old (w, x, y, z) order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from isaaclab.sensors.ray_caster import MultiMeshRayCasterCameraCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg


@dataclass
class DepthCameraSpec:
    width: int = 96
    height: int = 64
    focal_length_cm: float = 0.193  # Isaac pinhole units: tenths of a world unit
    horizontal_aperture_cm: float = 0.36  # -> horizontal FOV ~ 86 deg (RealSense D435 depth ~ 87 deg)
    vertical_aperture_cm: float | None = None  # None -> square pixels
    max_distance_m: float = 10.0
    offset_pos: tuple[float, float, float] = (0.15, 0.0, 0.04)  # from base_link, same as the ARL task
    offset_rot_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    update_period_s: float = 0.0  # 0 = every sensor.update() call

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.horizontal_aperture_cm / (2 * self.focal_length_cm)))

    @property
    def vfov_deg(self) -> float:
        va = self.vertical_aperture_cm or self.horizontal_aperture_cm * self.height / self.width
        return math.degrees(2 * math.atan(va / (2 * self.focal_length_cm)))


def make_depth_camera_cfg(
    prim_path: str,
    targets: list[tuple[str, bool]],
    spec: DepthCameraSpec = DepthCameraSpec(),
    data_types=("distance_to_image_plane",),
) -> MultiMeshRayCasterCameraCfg:
    """targets: list of (prim regex, track_mesh_transforms). Moving targets need a RigidBodyAPI ancestor."""
    return MultiMeshRayCasterCameraCfg(
        prim_path=prim_path,
        mesh_prim_paths=[
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr=expr, is_shared=False, track_mesh_transforms=track)
            for expr, track in targets
        ],
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
            pos=spec.offset_pos, rot=spec.offset_rot_xyzw, convention="world"
        ),
        update_period=spec.update_period_s,
        pattern_cfg=PinholeCameraPatternCfg(
            width=spec.width,
            height=spec.height,
            focal_length=spec.focal_length_cm,
            horizontal_aperture=spec.horizontal_aperture_cm,
            vertical_aperture=spec.vertical_aperture_cm,
        ),
        data_types=list(data_types),
        max_distance=spec.max_distance_m,
        depth_clipping_behavior="max",
    )
