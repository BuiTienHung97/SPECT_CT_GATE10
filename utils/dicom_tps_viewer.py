"""
Trình hiển thị ảnh DICOM / SPECT-CT chuyên nghiệp theo phong cách phần mềm lập kế hoạch xạ trị (TPS / PACS):
  - Hỗ trợ hiển thị đồng thời 3 mặt phẳng MPR (Axial, Coronal, Sagittal) hoặc phóng to 1 mặt phẳng
  - Chỉnh Window/Level (WW/WL) chuẩn y tế & chồng ảnh SPECT Fusion (Alpha + Threshold)
  - Quản lý cấu trúc cơ quan (Structure Set): bật/tắt từng cơ quan, chọn màu sắc, kiểu viền/tô mờ (Outline / Color Wash)
"""

from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import plotly.graph_objects as go


DEFAULT_TPS_ORGAN_COLORS: Dict[int, str] = {
    1: "#00e5ff",  # Gan - Cyan
    2: "#4dabf7",  # Thận trái - Blue
    3: "#ffd43b",  # Thận phải - Yellow
    4: "#51cf66",  # Lách - Green
    5: "#ff2e63",  # Khối u (GTV/PTV) - Red/Magenta
    6: "#cc5de8",  # Purple
    7: "#ff922b",  # Orange
    8: "#20c997",  # Teal
}


def synthesize_source_volume_on_ct_grid(
    shape_zyx: Tuple[int, int, int],
    spacing_xyz: Tuple[float, float, float],
    dist_type: str,
    pos_xyz_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    sphere_r_mm: float = 15.0,
    cyl_rl_mm: Tuple[float, float] = (20.0, 80.0),
    box_xyz_mm: Tuple[float, float, float] = (40.0, 40.0, 40.0),
) -> np.ndarray:
    """
    Tạo bản đồ hoạt độ 3D trên đúng hệ lưới của ảnh CT DICOM cho các phân bố nguồn hình học
    (`point`, `sphere`, `cylinder`, `box`, `multi_sphere`) để hiển thị đồng bộ trên trình xem 4 cửa sổ.
    """
    nz, ny, nx = shape_zyx
    sx, sy, sz = spacing_xyz
    px, py, pz = pos_xyz_mm

    xs = (np.arange(nx, dtype=np.float32) - (nx - 1) / 2.0) * sx
    ys = (np.arange(ny, dtype=np.float32) - (ny - 1) / 2.0) * sy
    zs = (np.arange(nz, dtype=np.float32) - (nz - 1) / 2.0) * sz
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")

    dx = xx - float(px)
    dy = yy - float(py)
    dz = zz - float(pz)

    if dist_type == "point":
        sigma = max(4.5, 1.6 * max(sx, sy, sz))
        vol = np.exp(-0.5 * (dx * dx + dy * dy + dz * dz) / (sigma * sigma))
        vol[vol < 0.05] = 0.0
        return (vol * 1000.0).astype(np.float32)

    if dist_type in ("sphere", "multi_sphere"):
        r = max(1.0, float(sphere_r_mm))
        mask = (dx * dx + dy * dy + dz * dz) <= (r * r)
        return (mask.astype(np.float32) * 1000.0)

    if dist_type == "cylinder":
        r = max(1.0, float(cyl_rl_mm[0]))
        half_l = max(1.0, float(cyl_rl_mm[1]) / 2.0)
        mask = ((dx * dx + dy * dy) <= (r * r)) & (np.abs(dz) <= half_l)
        return (mask.astype(np.float32) * 1000.0)

    if dist_type == "box":
        hx = max(1.0, float(box_xyz_mm[0]) / 2.0)
        hy = max(1.0, float(box_xyz_mm[1]) / 2.0)
        hz = max(1.0, float(box_xyz_mm[2]) / 2.0)
        mask = (np.abs(dx) <= hx) & (np.abs(dy) <= hy) & (np.abs(dz) <= hz)
        return (mask.astype(np.float32) * 1000.0)

    return np.zeros(shape_zyx, dtype=np.float32)


def get_default_organ_color(organ_id: int) -> str:
    palette = list(DEFAULT_TPS_ORGAN_COLORS.values())
    return DEFAULT_TPS_ORGAN_COLORS.get(organ_id, palette[(organ_id - 1) % len(palette)])


def compute_organ_structure_stats(
    mask_vol: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    organ_labels_map: Dict[int, str],
    spect_vol: Optional[np.ndarray] = None,
) -> List[Dict]:
    """Tính danh sách các cơ quan có trong Mask kèm thể tích (cm³) và cường độ SPECT (nếu có)."""
    voxel_vol_cm3 = (spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]) / 1000.0
    labels = sorted(int(v) for v in np.unique(mask_vol) if int(v) > 0)
    stats = []
    for lbl in labels:
        roi = mask_vol == lbl
        n_vox = int(np.count_nonzero(roi))
        vol_cm3 = n_vox * voxel_vol_cm3
        row = {
            "id": lbl,
            "name": organ_labels_map.get(lbl, f"Cơ quan #{lbl}"),
            "volume_cm3": round(vol_cm3, 2),
            "default_color": get_default_organ_color(lbl),
        }
        if spect_vol is not None and spect_vol.shape == mask_vol.shape:
            vals = spect_vol[roi]
            row["spect_mean"] = round(float(np.mean(vals)), 1)
            row["spect_max"] = round(float(np.max(vals)), 1)
        stats.append(row)
    return stats


def _extract_plane_slice(
    vol: np.ndarray,
    plane: str,
    idx: int,
) -> np.ndarray:
    if plane == "Axial":
        return vol[min(idx, vol.shape[0] - 1), :, :]
    if plane == "Coronal":
        return vol[:, min(idx, vol.shape[1] - 1), :]
    return vol[:, :, min(idx, vol.shape[2] - 1)]


def _plane_aspect(plane: str, spacing_xyz: Tuple[float, float, float]) -> float:
    sx, sy, sz = spacing_xyz
    if plane == "Axial":
        return sy / max(1e-6, sx)
    if plane == "Coronal":
        return sz / max(1e-6, sx)
    return sz / max(1e-6, sy)


def render_tps_slice_figure(
    plane: str,
    slice_idx: int,
    ct_vol: Optional[np.ndarray],
    spect_vol: Optional[np.ndarray],
    mask_vol: Optional[np.ndarray],
    spacing_xyz: Tuple[float, float, float],
    wl_center: float,
    wl_width: float,
    show_spect: bool = True,
    spect_cmap: str = "hot",
    spect_alpha: float = 0.55,
    spect_threshold_pct: float = 8.0,
    active_contours: Optional[Dict[int, Dict]] = None,
    contour_style: str = "outline",
    contour_lw: float = 1.6,
    contour_fill_alpha: float = 0.28,
    crosshair_zyx: Optional[Tuple[int, int, int]] = None,
    figsize: Tuple[float, float] = (4.8, 4.8),
) -> plt.Figure:
    """
    Vẽ 1 mặt phẳng MPR (Axial / Coronal / Sagittal) theo chuẩn giao diện TPS tối màu,
    có crosshair, HUD thông số DICOM, SPECT Fusion và các Contour cơ quan tùy chỉnh màu.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor="#0b0f17")
    ax.set_facecolor("#0b0f17")

    ref_vol = ct_vol if ct_vol is not None else spect_vol
    if ref_vol is None:
        return fig

    nz, ny, nx = ref_vol.shape
    aspect = _plane_aspect(plane, spacing_xyz)
    vmin = wl_center - wl_width / 2.0
    vmax = wl_center + wl_width / 2.0

    # 1. Lớp nền CT (hoặc SPECT nếu không có CT)
    if ct_vol is not None:
        ct_sl = _extract_plane_slice(ct_vol, plane, slice_idx)
        ax.imshow(ct_sl, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect=aspect, interpolation="bilinear")
    elif spect_vol is not None:
        sp_sl = _extract_plane_slice(spect_vol, plane, slice_idx)
        ax.imshow(sp_sl, cmap=spect_cmap, origin="lower", aspect=aspect, interpolation="bilinear")

    # 2. Lớp chồng SPECT Fusion
    if ct_vol is not None and spect_vol is not None and show_spect:
        sp_sl = _extract_plane_slice(spect_vol, plane, slice_idx)
        sp_global_max = float(np.max(spect_vol))
        if sp_global_max > 0:
            thresh = sp_global_max * (spect_threshold_pct / 100.0)
            sp_masked = np.ma.masked_where(sp_sl <= thresh, sp_sl)
            ax.imshow(
                sp_masked,
                cmap=spect_cmap,
                vmin=thresh,
                vmax=sp_global_max,
                alpha=spect_alpha,
                origin="lower",
                aspect=aspect,
                interpolation="bilinear",
            )

    # 3. Lớp Contour Cơ quan (kiểu TPS: Outline / Color Wash / Both)
    if mask_vol is not None and active_contours:
        mask_sl = _extract_plane_slice(mask_vol, plane, slice_idx)
        for org_id, cfg in active_contours.items():
            if not cfg.get("visible", True):
                continue
            roi_sl = (np.rint(mask_sl) == org_id).astype(np.float32)
            if np.max(roi_sl) < 0.5:
                continue
            color_hex = cfg.get("color", get_default_organ_color(org_id))

            if contour_style in ("fill", "both"):
                rgba = mcolors.to_rgba(color_hex, alpha=contour_fill_alpha)
                fill_img = np.zeros((*roi_sl.shape, 4), dtype=np.float32)
                fill_img[roi_sl > 0.5] = rgba
                ax.imshow(fill_img, origin="lower", aspect=aspect, interpolation="nearest")

            if contour_style in ("outline", "both"):
                ax.contour(
                    roi_sl,
                    levels=[0.5],
                    colors=[color_hex],
                    linewidths=[contour_lw],
                    origin="lower",
                )

    # 4. Crosshair giao điểm giữa 3 mặt phẳng MPR
    if crosshair_zyx is not None:
        cz, cy, cx = crosshair_zyx
        if plane == "Axial":
            ax.axhline(cy, color="#38bdf8", lw=0.7, ls="--", alpha=0.6)
            ax.axvline(cx, color="#38bdf8", lw=0.7, ls="--", alpha=0.6)
        elif plane == "Coronal":
            ax.axhline(cz, color="#38bdf8", lw=0.7, ls="--", alpha=0.6)
            ax.axvline(cx, color="#38bdf8", lw=0.7, ls="--", alpha=0.6)
        else:  # Sagittal
            ax.axhline(cz, color="#38bdf8", lw=0.7, ls="--", alpha=0.6)
            ax.axvline(cy, color="#38bdf8", lw=0.7, ls="--", alpha=0.6)

    # 5. HUD thông số PACS ở các góc ảnh
    total_sl = {"Axial": nz, "Coronal": ny, "Sagittal": nx}[plane]
    sp_axis = {"Axial": spacing_xyz[2], "Coronal": spacing_xyz[1], "Sagittal": spacing_xyz[0]}[plane]
    pos_mm = (slice_idx - total_sl / 2.0) * sp_axis

    ax.text(
        0.02, 0.97, f"{plane.upper()}",
        transform=ax.transAxes, color="#38bdf8", fontsize=10, fontweight="bold", va="top",
    )
    ax.text(
        0.98, 0.97, f"Slice {slice_idx + 1}/{total_sl}\n{pos_mm:+.1f} mm",
        transform=ax.transAxes, color="#e2e8f0", fontsize=8.5, va="top", ha="right",
        family="monospace",
    )
    if ct_vol is not None:
        ax.text(
            0.02, 0.03, f"WW:{wl_width:.0f}  WL:{wl_center:.0f}",
            transform=ax.transAxes, color="#94a3b8", fontsize=8, va="bottom", family="monospace",
        )

    # Ký hiệu hướng giải phẫu chuẩn DICOM/TPS (R/L, A/P, S/I)
    orient_labels = {
        "Axial": ("R", "L", "A", "P"),
        "Coronal": ("R", "L", "S", "I"),
        "Sagittal": ("A", "P", "S", "I"),
    }.get(plane, ("", "", "", ""))
    ax.text(0.015, 0.50, orient_labels[0], transform=ax.transAxes, color="#64748b", fontsize=8, fontweight="bold", va="center", ha="left")
    ax.text(0.985, 0.50, orient_labels[1], transform=ax.transAxes, color="#64748b", fontsize=8, fontweight="bold", va="center", ha="right")
    ax.text(0.50, 0.98, orient_labels[2], transform=ax.transAxes, color="#64748b", fontsize=8, fontweight="bold", va="top", ha="center")
    ax.text(0.50, 0.02, orient_labels[3], transform=ax.transAxes, color="#64748b", fontsize=8, fontweight="bold", va="bottom", ha="center")

    ax.set_xticks([])
    ax.set_yticks([])

    # Căn khung FOV vuông 1:1 theo kích thước vật lý lớn nhất để 3 mặt phẳng cân đối tuyệt đối
    sx, sy, sz = spacing_xyz
    if plane == "Axial":
        rows, cols, dx, dy = ny, nx, sx, sy
    elif plane == "Coronal":
        rows, cols, dx, dy = nz, nx, sx, sz
    else:
        rows, cols, dx, dy = nz, ny, sy, sz
    half_fov_mm = 0.52 * max(nx * sx, ny * sy, nz * sz)
    half_x_vox = half_fov_mm / max(1e-6, dx)
    half_y_vox = half_fov_mm / max(1e-6, dy)
    ax.set_xlim((cols - 1) / 2.0 - half_x_vox, (cols - 1) / 2.0 + half_x_vox)
    ax.set_ylim((rows - 1) / 2.0 - half_y_vox, (rows - 1) / 2.0 + half_y_vox)
    ax.set_aspect(aspect)

    for spine in ax.spines.values():
        spine.set_edgecolor("#1e293b")
        spine.set_linewidth(1.0)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


def render_tps_3d_viewport(
    ct_vol: Optional[np.ndarray],
    spect_vol: Optional[np.ndarray],
    mask_vol: Optional[np.ndarray],
    spacing_xyz: Tuple[float, float, float],
    slice_zyx: Tuple[int, int, int],
    wl_center: float,
    wl_width: float,
    show_spect: bool = True,
    spect_cmap: str = "hot",
    spect_threshold_pct: float = 8.0,
    active_contours: Optional[Dict[int, Dict]] = None,
    show_crosshair: bool = True,
) -> go.Figure:
    """
    Vẽ cửa sổ 3D tương tác (góc thứ 4 của Quad-Viewport TPS):
      - 3 mặt phẳng cắt MPR trực giao tại vị trí (Z, Y, X) hiện tại
      - Đường giao điểm Crosshair 3D
      - Bề mặt 3D các cơ quan đang bật trong Structure Set
      - Đám mây điểm hoạt độ SPECT 3D (nếu bật Fusion)
    """
    fig = go.Figure()
    ref_vol = ct_vol if ct_vol is not None else spect_vol
    if ref_vol is None:
        return fig

    nz, ny, nx = ref_vol.shape
    sx, sy, sz = spacing_xyz
    cz, cy, cx = slice_zyx
    cz = max(0, min(cz, nz - 1))
    cy = max(0, min(cy, ny - 1))
    cx = max(0, min(cx, nx - 1))

    xs = (np.arange(nx) - (nx - 1) / 2.0) * sx
    ys = (np.arange(ny) - (ny - 1) / 2.0) * sy
    zs = (np.arange(nz) - (nz - 1) / 2.0) * sz

    # Giảm mẫu để render WebGL mượt trên trình duyệt
    step = max(1, max(nx, ny, nz) // 64)
    cmin = wl_center - wl_width / 2.0
    cmax = wl_center + wl_width / 2.0
    base_vol = ct_vol if ct_vol is not None else spect_vol
    cscale = "Gray" if ct_vol is not None else "Hot"
    if ct_vol is None:
        cmin = float(np.min(base_vol))
        cmax = max(cmin + 1e-6, float(np.max(base_vol)))

    # 1. Mặt phẳng Axial (Z = zs[cz])
    ax_x = xs[::step]
    ax_y = ys[::step]
    ax_grid_x, ax_grid_y = np.meshgrid(ax_x, ax_y)
    ax_z = np.full_like(ax_grid_x, zs[cz], dtype=float)
    ax_val = base_vol[cz, ::step, ::step]
    fig.add_trace(
        go.Surface(
            x=ax_grid_x, y=ax_grid_y, z=ax_z,
            surfacecolor=ax_val, colorscale=cscale, cmin=cmin, cmax=cmax,
            showscale=False, opacity=0.78, name="Axial", hoverinfo="skip",
        )
    )

    # 2. Mặt phẳng Coronal (Y = ys[cy])
    co_x = xs[::step]
    co_z = zs[::step]
    co_grid_x, co_grid_z = np.meshgrid(co_x, co_z)
    co_y = np.full_like(co_grid_x, ys[cy], dtype=float)
    co_val = base_vol[::step, cy, ::step]
    fig.add_trace(
        go.Surface(
            x=co_grid_x, y=co_y, z=co_grid_z,
            surfacecolor=co_val, colorscale=cscale, cmin=cmin, cmax=cmax,
            showscale=False, opacity=0.72, name="Coronal", hoverinfo="skip",
        )
    )

    # 3. Mặt phẳng Sagittal (X = xs[cx])
    sa_y = ys[::step]
    sa_z = zs[::step]
    sa_grid_y, sa_grid_z = np.meshgrid(sa_y, sa_z)
    sa_x = np.full_like(sa_grid_y, xs[cx], dtype=float)
    sa_val = base_vol[::step, ::step, cx]
    fig.add_trace(
        go.Surface(
            x=sa_x, y=sa_grid_y, z=sa_grid_z,
            surfacecolor=sa_val, colorscale=cscale, cmin=cmin, cmax=cmax,
            showscale=False, opacity=0.72, name="Sagittal", hoverinfo="skip",
        )
    )

    # 4. Crosshair 3D giao điểm 3 mặt phẳng
    if show_crosshair:
        px, py, pz = float(xs[cx]), float(ys[cy]), float(zs[cz])
        fig.add_trace(
            go.Scatter3d(
                x=[xs[0], xs[-1], None, px, px, None, px, px],
                y=[py, py, None, ys[0], ys[-1], None, py, py],
                z=[pz, pz, None, pz, pz, None, zs[0], zs[-1]],
                mode="lines",
                line=dict(color="#38bdf8", width=3, dash="dash"),
                name="Crosshair",
                hoverinfo="skip",
            )
        )

    # 5. Contour Cơ quan 3D (trích xuất voxel biên để nhẹ và sắc nét)
    if mask_vol is not None and active_contours:
        m_step = max(1, max(nx, ny, nz) // 48)
        m_sub = mask_vol[::m_step, ::m_step, ::m_step]
        xs_m, ys_m, zs_m = xs[::m_step], ys[::m_step], zs[::m_step]
        for org_id, cfg in active_contours.items():
            if not cfg.get("visible", True):
                continue
            roi = np.rint(m_sub) == org_id
            if not np.any(roi):
                continue
            # Tìm các voxel bề mặt (khác với ít nhất 1 láng giềng 6-connected)
            eroded = np.pad(roi, 1, mode="constant", constant_values=False)
            interior = (
                eroded[1:-1, 1:-1, 1:-1]
                & eroded[:-2, 1:-1, 1:-1]
                & eroded[2:, 1:-1, 1:-1]
                & eroded[1:-1, :-2, 1:-1]
                & eroded[1:-1, 2:, 1:-1]
                & eroded[1:-1, 1:-1, :-2]
                & eroded[1:-1, 1:-1, 2:]
            )
            surface_pts = roi & (~interior)
            zz, yy, xx = np.where(surface_pts)
            if len(zz) > 1500:
                idx_s = np.linspace(0, len(zz) - 1, 1500, dtype=int)
                zz, yy, xx = zz[idx_s], yy[idx_s], xx[idx_s]
            color_hex = cfg.get("color", get_default_organ_color(org_id))
            fig.add_trace(
                go.Scatter3d(
                    x=xs_m[xx], y=ys_m[yy], z=zs_m[zz],
                    mode="markers",
                    marker=dict(size=2.6, color=color_hex, opacity=0.55),
                    name=cfg.get("name", f"Organ #{org_id}"),
                )
            )

    # 6. Đám mây điểm SPECT 3D (khi bật Fusion)
    if spect_vol is not None and show_spect:
        sp_max = float(np.max(spect_vol))
        if sp_max > 0:
            sp_step = max(1, max(nx, ny, nz) // 40)
            sp_sub = spect_vol[::sp_step, ::sp_step, ::sp_step]
            xs_s, ys_s, zs_s = xs[::sp_step], ys[::sp_step], zs[::sp_step]
            thresh = sp_max * (spect_threshold_pct / 100.0)
            sz_idx, sy_idx, sx_idx = np.where(sp_sub > thresh)
            if len(sz_idx) > 0:
                vals = sp_sub[sz_idx, sy_idx, sx_idx]
                if len(vals) > 1000:
                    top_idx = np.argsort(vals)[-1000:]
                    sz_idx, sy_idx, sx_idx, vals = sz_idx[top_idx], sy_idx[top_idx], sx_idx[top_idx], vals[top_idx]
                plotly_cmap = {"hot": "Hot", "inferno": "Inferno", "plasma": "Plasma", "jet": "Jet"}.get(spect_cmap, "Hot")
                fig.add_trace(
                    go.Scatter3d(
                        x=xs_s[sx_idx], y=ys_s[sy_idx], z=zs_s[sz_idx],
                        mode="markers",
                        marker=dict(size=3.2, color=vals, colorscale=plotly_cmap, opacity=0.45),
                        name="SPECT Activity",
                    )
                )

    fig.update_layout(
        paper_bgcolor="#080c14",
        plot_bgcolor="#080c14",
        height=370,
        margin=dict(l=0, r=0, t=6, b=0),
        showlegend=False,
        scene=dict(
            bgcolor="#080c14",
            aspectmode="data",
            xaxis=dict(title="X (mm)", color="#64748b", gridcolor="#1e293b", showbackground=False),
            yaxis=dict(title="Y (mm)", color="#64748b", gridcolor="#1e293b", showbackground=False),
            zaxis=dict(title="Z (mm)", color="#64748b", gridcolor="#1e293b", showbackground=False),
            camera=dict(eye=dict(x=1.45, y=-1.45, z=1.1)),
        ),
    )
    return fig
