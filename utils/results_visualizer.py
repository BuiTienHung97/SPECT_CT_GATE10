"""
Trình hiển thị Kết quả Mô phỏng SPECT/CT theo phong cách Workstation Y khoa thương mại (syngo.via / MIM / Xeleris):
  - Ảnh chiếu 2D, Sinogram & Montage đa góc trên nền PACS tối (#080c14) với HUD & Colorbar chuyên nghiệp
  - Biểu đồ Plotly Dark Theme đồng bộ (Line Profile + FWHM, Phổ năng lượng + cửa sổ, Counts/Angle, DVH)
  - Bản đồ Liều 3D kèm đường đồng liều (Isodose Contours)
"""

from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go


def render_pacs_projection_figure(
    img_2d: np.ndarray,
    title_left: str,
    title_right: str = "",
    cmap: str = "hot",
    vmin: float = 0.0,
    vmax: Optional[float] = None,
    interp: str = "bilinear",
    aspect: str = "equal",
    colorbar_label: str = "Counts",
    isodose_pcts: Optional[List[float]] = None,
    origin: str = "upper",
    figsize: Tuple[float, float] = (4.8, 4.5),
) -> plt.Figure:
    """Vẽ ảnh y khoa 2D (Projection / Sinogram / Dose Map) trên nền PACS tối màu với HUD & Colorbar."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="#080c14")
    ax.set_facecolor("#080c14")

    data = np.asarray(img_2d, dtype=np.float32)
    eff_vmax = float(vmax) if vmax is not None else max(1e-6, float(np.max(data)))
    im = ax.imshow(
        data,
        cmap=cmap,
        vmin=vmin,
        vmax=eff_vmax,
        interpolation=interp,
        aspect=aspect,
        origin=origin,
    )

    if isodose_pcts and eff_vmax > 0:
        levels = [eff_vmax * (p / 100.0) for p in sorted(isodose_pcts) if 0 < p < 100]
        if levels:
            cs = ax.contour(
                data,
                levels=levels,
                colors=["#38bdf8", "#34d399", "#fbbf24", "#f43f5e"][: len(levels)],
                linewidths=1.0,
                origin=origin,
            )
            ax.clabel(
                cs,
                fmt=lambda v: f"{(v / eff_vmax) * 100:.0f}%",
                fontsize=7,
                colors="#f8fafc",
            )

    cbar = plt.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=7.5)
    cbar.outline.set_edgecolor("#1e293b")
    if colorbar_label:
        cbar.set_label(colorbar_label, color="#94a3b8", fontsize=8)

    ax.text(
        0.02, 0.97, title_left,
        transform=ax.transAxes, color="#38bdf8", fontsize=9, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#080c14", edgecolor="none", alpha=0.65),
    )
    if title_right:
        ax.text(
            0.98, 0.97, title_right,
            transform=ax.transAxes, color="#e2e8f0", fontsize=8, va="top", ha="right", family="monospace",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#080c14", edgecolor="none", alpha=0.65),
        )

    ax.text(
        0.02, 0.03,
        f"Max: {float(np.max(data)):.1f}  |  Mean: {float(np.mean(data)):.2f}  |  Sum: {float(np.sum(data)):,.0f}",
        transform=ax.transAxes, color="#94a3b8", fontsize=7.5, va="bottom", family="monospace",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#080c14", edgecolor="none", alpha=0.65),
    )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#1e293b")
        spine.set_linewidth(1.0)
    plt.subplots_adjust(left=0.02, right=0.92, top=0.98, bottom=0.02)
    return fig


def render_projection_montage_figure(
    proj_3d: np.ndarray,
    cmap: str = "hot",
    vmax: Optional[float] = None,
    interp: str = "bilinear",
    start_angle_deg: float = 0.0,
    end_angle_deg: float = 360.0,
    max_tiles: int = 16,
) -> plt.Figure:
    """Vẽ lưới Montage tổng quan nhiều góc chiếu (kiểu Review trên máy SPECT lâm sàng)."""
    n_proj = proj_3d.shape[0]
    indices = np.linspace(0, n_proj - 1, min(n_proj, max_tiles), dtype=int)
    n_show = len(indices)
    ncols = min(4, n_show)
    nrows = int(np.ceil(n_show / ncols))
    eff_vmax = float(vmax) if vmax is not None else max(1.0, float(np.max(proj_3d)))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 2.5, nrows * 2.4),
        facecolor="#080c14",
        squeeze=False,
    )
    angles = np.linspace(start_angle_deg, end_angle_deg, n_proj, endpoint=False)

    for k, ax in enumerate(axes.flat):
        ax.set_facecolor("#080c14")
        if k < n_show:
            p_i = int(indices[k])
            ax.imshow(proj_3d[p_i], cmap=cmap, vmin=0, vmax=eff_vmax, interpolation=interp)
            ax.text(
                0.04, 0.94, f"#{p_i} · {angles[p_i]:.0f}°",
                transform=ax.transAxes, color="#38bdf8", fontsize=8, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#080c14", edgecolor="none", alpha=0.7),
            )
            for spine in ax.spines.values():
                spine.set_edgecolor("#1e293b")
                spine.set_linewidth(0.8)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.04, hspace=0.04)
    return fig


def style_dark_plotly_chart(
    fig: go.Figure,
    xaxis_title: str,
    yaxis_title: str,
    height: int = 390,
    yaxis_type: str = "linear",
) -> go.Figure:
    """Áp dụng theme tối chuẩn workstation y khoa cho các biểu đồ Plotly."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080c14",
        plot_bgcolor="#0b111d",
        height=height,
        margin=dict(l=48, r=18, t=24, b=42),
        hovermode="x unified",
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.75)",
            bordercolor="#1e293b",
            borderwidth=1,
            font=dict(size=11, color="#e2e8f0"),
        ),
        xaxis=dict(
            title=xaxis_title,
            gridcolor="#1e293b",
            zerolinecolor="#334155",
            color="#94a3b8",
        ),
        yaxis=dict(
            title=yaxis_title,
            type=yaxis_type,
            gridcolor="#1e293b",
            zerolinecolor="#334155",
            color="#94a3b8",
        ),
    )
    return fig
