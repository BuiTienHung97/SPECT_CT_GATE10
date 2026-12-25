"""
Tạo biểu đồ 3D tương tác (Plotly) mô tả trực quan hình học hệ thống SPECT ngay trên giao diện:
  - Phantom (Hình trụ nước / Jaszczak / Voxelized)
  - Nguồn phóng xạ (Point / Sphere)
  - Quỹ đạo quay (ROR, góc bắt đầu -> góc kết thúc, các vị trí góc chiếu)
  - Đầu dò Gamma tại góc chiếu đầu tiên (Collimator, Crystal, Back compartment, Lead Shielding)
"""

from typing import List, Tuple
import numpy as np
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation


def _box_mesh(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    rot_matrix: np.ndarray,
    name: str,
    color: str,
    opacity: float = 0.7,
) -> go.Mesh3d:
    """Tạo Mesh3d cho một khối hộp đã xoay và tịnh tiến trong không gian 3D."""
    hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
    local_verts = np.array([
        [-hx, -hy, -hz],
        [ hx, -hy, -hz],
        [ hx,  hy, -hz],
        [-hx,  hy, -hz],
        [-hx, -hy,  hz],
        [ hx, -hy,  hz],
        [ hx,  hy,  hz],
        [-hx,  hy,  hz],
    ])
    world_verts = (local_verts @ rot_matrix.T) + np.array(center)

    # 12 tam giác tạo 6 mặt hộp
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]

    return go.Mesh3d(
        x=world_verts[:, 0],
        y=world_verts[:, 1],
        z=world_verts[:, 2],
        i=i,
        j=j,
        k=k,
        name=name,
        color=color,
        opacity=opacity,
        showlegend=True,
        flatshading=True,
    )


def _cylinder_surface(
    radius: float,
    length: float,
    name: str,
    color: str,
    opacity: float = 0.35,
) -> go.Surface:
    """Tạo mặt trụ dọc theo trục Z cho Phantom."""
    theta = np.linspace(0, 2 * np.pi, 36)
    z = np.linspace(-length / 2.0, length / 2.0, 2)
    theta_grid, z_grid = np.meshgrid(theta, z)
    x_grid = radius * np.cos(theta_grid)
    y_grid = radius * np.sin(theta_grid)
    return go.Surface(
        x=x_grid,
        y=y_grid,
        z=z_grid,
        name=name,
        colorscale=[[0, color], [1, color]],
        showscale=False,
        opacity=opacity,
        showlegend=True,
    )


def build_geometry_preview_figure(
    cryst_x: float,
    cryst_y: float,
    cryst_z: float,
    coll_len: float,
    back_z: float,
    shield_t: float,
    ror_mm: float,
    n_proj: int,
    angle_start_deg: float,
    angle_end_deg: float,
    phantom_type: str,
    cyl_r: float,
    cyl_l: float,
    source_pos: Tuple[float, float, float],
    source_dist: str,
    sphere_r: float,
    dual_head: bool = False,
    dual_head_angle_deg: float = 180.0,
    box_size_xyz: Tuple[float, float, float] = (200.0, 200.0, 200.0),
    torso_rx: float = 150.0,
    torso_ry: float = 110.0,
    torso_l: float = 220.0,
    source_box_xyz: Tuple[float, float, float] = (40.0, 40.0, 40.0),
    source_cyl_rl: Tuple[float, float] = (20.0, 80.0),
) -> go.Figure:
    """Dựng hình ảnh 3D trực quan cho toàn bộ cấu hình SPECT hiện tại."""
    fig = go.Figure()

    # 1. Phantom tại gốc tọa độ
    if phantom_type in ("water_cylinder", "jaszczak"):
        fig.add_trace(
            _cylinder_surface(
                radius=cyl_r,
                length=cyl_l,
                name="Phantom (Nước)" if phantom_type == "water_cylinder" else "Jaszczak Phantom",
                color="#3b82f6",
                opacity=0.28,
            )
        )
        if phantom_type == "jaszczak":
            radii = [6.0, 8.0, 10.0, 13.0, 16.0]
            ring_r = cyl_r * 0.55
            sx = [ring_r * np.cos(2 * np.pi * idx / len(radii)) for idx in range(len(radii))]
            sy = [ring_r * np.sin(2 * np.pi * idx / len(radii)) for idx in range(len(radii))]
            sz = [0.0] * len(radii)
            fig.add_trace(
                go.Scatter3d(
                    x=sx,
                    y=sy,
                    z=sz,
                    mode="markers",
                    name="Jaszczak Spheres",
                    marker=dict(size=radii, color=["#1d4ed8", "#ef4444", "#1d4ed8", "#ef4444", "#1d4ed8"], opacity=0.85),
                )
            )
    elif phantom_type == "box_water":
        fig.add_trace(
            _box_mesh(
                center=(0.0, 0.0, 0.0),
                size=box_size_xyz,
                rot_matrix=np.eye(3),
                name="Box Phantom (Nước/PMMA)",
                color="#3b82f6",
                opacity=0.25,
            )
        )
    elif phantom_type in ("elliptical_torso", "nema_iec"):
        fig.add_trace(
            _box_mesh(
                center=(0.0, 0.0, 0.0),
                size=(2.0 * torso_rx, 2.0 * torso_ry, torso_l),
                rot_matrix=np.eye(3),
                name="Torso Phantom" if phantom_type == "elliptical_torso" else "NEMA IEC Body Phantom",
                color="#3b82f6",
                opacity=0.22,
            )
        )
        if phantom_type == "nema_iec":
            diams = [10.0, 13.0, 17.0, 22.0, 28.0, 37.0]
            ring_r = min(torso_rx, torso_ry) * 0.52
            sx = [ring_r * np.cos(2 * np.pi * idx / len(diams)) for idx in range(len(diams))]
            sy = [ring_r * np.sin(2 * np.pi * idx / len(diams)) for idx in range(len(diams))]
            sz = [0.0] * len(diams)
            fig.add_trace(
                go.Scatter3d(
                    x=sx,
                    y=sy,
                    z=sz,
                    mode="markers",
                    name="NEMA IEC 6 Spheres",
                    marker=dict(size=[d * 0.7 for d in diams], color="#ef4444", opacity=0.85),
                )
            )
    else:
        fig.add_trace(
            _box_mesh(
                center=(0.0, 0.0, 0.0),
                size=(cyl_r * 2.0, cyl_r * 2.0, cyl_l),
                rot_matrix=np.eye(3),
                name="Voxelized Phantom (CT/SPECT-CT)",
                color="#60a5fa",
                opacity=0.22,
            )
        )

    # 2. Nguồn phóng xạ
    if source_dist == "box":
        fig.add_trace(
            _box_mesh(
                center=source_pos,
                size=source_box_xyz,
                rot_matrix=np.eye(3),
                name="Nguồn hình hộp (Box)",
                color="#ef4444",
                opacity=0.65,
            )
        )
    elif source_dist == "cylinder":
        fig.add_trace(
            _cylinder_surface(
                radius=source_cyl_rl[0],
                length=source_cyl_rl[1],
                name="Nguồn hình trụ (Cylinder)",
                color="#ef4444",
                opacity=0.65,
            )
        )
    elif source_dist == "multi_sphere":
        fig.add_trace(
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="markers",
                name="Nguồn Đa cầu nóng (Multi-Sphere)",
                marker=dict(size=10, color="#ef4444", symbol="circle"),
            )
        )
    else:
        fig.add_trace(
            go.Scatter3d(
                x=[source_pos[0]],
                y=[source_pos[1]],
                z=[source_pos[2]],
                mode="markers",
                name=f"Nguồn ({source_dist})",
                marker=dict(
                    size=10 if source_dist == "point" else max(10, min(28, sphere_r)),
                    color="#ef4444",
                    symbol="diamond" if source_dist == "point" else "circle",
                    line=dict(color="#ffffff", width=1),
                ),
            )
        )

    # 3. Quỹ đạo quay ROR (vòng tròn trong mặt phẳng XY)
    theta_orbit = np.linspace(0, 2 * np.pi, 100)
    fig.add_trace(
        go.Scatter3d(
            x=ror_mm * np.sin(theta_orbit),
            y=ror_mm * np.cos(theta_orbit),
            z=np.zeros_like(theta_orbit),
            mode="lines",
            name=f"Quỹ đạo ROR ({ror_mm:.0f} mm)",
            line=dict(color="#f59e0b", width=3, dash="dash"),
        )
    )

    # Đánh dấu các góc chiếu (projections)
    if n_proj <= 1:
        angles = [angle_start_deg]
    else:
        step = (angle_end_deg - angle_start_deg) / n_proj
        angles = [angle_start_deg + i * step for i in range(n_proj)]

    rads = np.deg2rad(angles)
    fig.add_trace(
        go.Scatter3d(
            x=ror_mm * np.sin(rads),
            y=ror_mm * np.cos(rads),
            z=np.zeros_like(rads),
            mode="markers",
            name=f"Các góc chiếu ({len(angles)})",
            marker=dict(size=5, color="#fbbf24"),
        )
    )

    # 4. Đầu dò Gamma tại góc chiếu đầu tiên (từng lớp chi tiết)
    head_z = coll_len + cryst_z + back_z + shield_t
    center_radius = ror_mm + head_z / 2.0

    z_cursor = -head_z / 2.0
    z_coll = z_cursor + coll_len / 2.0
    z_cursor += coll_len
    z_cryst = z_cursor + cryst_z / 2.0
    z_cursor += cryst_z
    z_back = z_cursor + back_z / 2.0
    z_cursor += back_z
    z_shield = z_cursor + shield_t / 2.0

    base_rot = Rotation.from_euler("x", -90.0, degrees=True)

    def _add_head_traces(angle_deg: float, head_label: str, crystal_color: str) -> None:
        ang_rad = np.deg2rad(angle_deg)
        head_center = np.array([center_radius * np.sin(ang_rad), center_radius * np.cos(ang_rad), 0.0])
        orbit_rot = Rotation.from_euler("z", -angle_deg, degrees=True)
        rot_mat = (orbit_rot * base_rot).as_matrix()

        def _to_world(local_z: float) -> Tuple[float, float, float]:
            pt = head_center + rot_mat @ np.array([0.0, 0.0, local_z])
            return (float(pt[0]), float(pt[1]), float(pt[2]))

        fig.add_trace(
            _box_mesh(
                center=_to_world(z_coll),
                size=(cryst_x, cryst_y, coll_len),
                rot_matrix=rot_mat,
                name=f"Collimator{head_label}",
                color="#64748b",
                opacity=0.85,
            )
        )
        fig.add_trace(
            _box_mesh(
                center=_to_world(z_cryst),
                size=(cryst_x, cryst_y, cryst_z),
                rot_matrix=rot_mat,
                name=f"Tinh thể{head_label}",
                color=crystal_color,
                opacity=0.9,
            )
        )
        fig.add_trace(
            _box_mesh(
                center=_to_world(z_back),
                size=(cryst_x, cryst_y, back_z),
                rot_matrix=rot_mat,
                name=f"Kính dẫn quang{head_label}",
                color="#93c5fd",
                opacity=0.55,
            )
        )
        fig.add_trace(
            _box_mesh(
                center=_to_world(z_shield),
                size=(cryst_x + 2 * shield_t, cryst_y + 2 * shield_t, shield_t),
                rot_matrix=rot_mat,
                name=f"Vỏ bọc chì{head_label}",
                color="#334155",
                opacity=0.9,
            )
        )

    if dual_head:
        _add_head_traces(angles[0], " (Đầu dò 1)", "#06b6d4")
        _add_head_traces(angles[0] + dual_head_angle_deg, f" (Đầu dò 2: +{dual_head_angle_deg:.0f}°)", "#10b981")
    else:
        _add_head_traces(angles[0], "", "#06b6d4")

    max_extent = max(ror_mm + head_z + 100.0, cryst_x, cyl_l)
    fig.update_layout(
        scene=dict(
            xaxis=dict(title="X (mm)", range=[-max_extent, max_extent]),
            yaxis=dict(title="Y (mm)", range=[-max_extent, max_extent]),
            zaxis=dict(title="Z (mm)", range=[-max_extent, max_extent]),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        height=520,
        legend=dict(orientation="v", yanchor="top", y=0.98, xanchor="left", x=0.01),
    )
    return fig
