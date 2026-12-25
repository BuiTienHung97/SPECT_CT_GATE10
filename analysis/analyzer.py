"""
Module phân tích hậu xử lý (Post-processing & Quantitative Analysis) cho dữ liệu SPECT GATE 10:
  - Đọc ảnh chiếu .mhd/.raw bằng SimpleITK
  - Đọc phổ năng lượng từ file .root bằng uproot
  - Tính toán các chỉ số định lượng: Total Counts, Sensitivity (cps/MBq), Scatter-to-Primary Ratio (SPR)
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter
import SimpleITK as sitk


def load_projections_mhd(
    mhd_path: str,
    n_channels: int = 2,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Đọc file ảnh chiếu `.mhd` xuất ra bởi `DigitizerProjectionActor`.
    Trong GATE 10, `DigitizerProjectionActor` xếp chồng các lát cắt 3D theo thứ tự xen kẽ:
    (run0_ch0, run0_ch1, ..., run1_ch0, run1_ch1, ...).

    Trả về:
      - array 4D chuẩn hóa có shape `(n_channels, n_projections, height, width)`
      - metadata dictionary (spacing, origin, original_shape)
    """
    path = Path(mhd_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file ảnh chiếu: {mhd_path}")

    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)

    # Chuẩn hóa về shape 4D: (n_channels, n_projections, H, W)
    if arr.ndim == 2:
        arr_4d = arr[np.newaxis, np.newaxis, :, :]
    elif arr.ndim == 3:
        if n_channels > 1 and arr.shape[0] >= n_channels and arr.shape[0] % n_channels == 0:
            # Tách các kênh xen kẽ từ stack 3D (n_projections * n_channels, H, W)
            arr_4d = np.stack([arr[ch::n_channels] for ch in range(n_channels)], axis=0)
        else:
            arr_4d = arr[np.newaxis, :, :, :]
    elif arr.ndim == 4:
        arr_4d = arr
    else:
        raise ValueError(f"Số chiều mảng ảnh chiếu không hợp lệ: {arr.ndim}D (shape={arr.shape})")

    metadata = {
        "spacing": img.GetSpacing(),
        "origin": img.GetOrigin(),
        "original_shape": arr.shape,
        "n_channels": arr_4d.shape[0],
        "n_projections": arr_4d.shape[1],
        "height": arr_4d.shape[2],
        "width": arr_4d.shape[3],
    }
    return arr_4d, metadata


def load_energy_spectrum_root(
    root_path: str,
    bins_keV: int = 200,
    energy_range_keV: Tuple[float, float] = (0.0, 450.0),
) -> Optional[Dict[str, np.ndarray]]:
    """
    Đọc file `.root` (từ `DigitizerHitsCollectionActor` hoặc `DigitizerBlurringActor`)
    để trích xuất phổ phân bố năng lượng (keV).
    Lưu ý: Trong Geant4/GATE 10, `TotalEnergyDeposit` lưu theo đơn vị MeV -> nhân 1000 để ra keV.
    """
    path = Path(root_path)
    if not path.exists():
        return None

    try:
        import uproot
    except ImportError:
        return None

    with uproot.open(str(path)) as f:
        # Tìm TTree đầu tiên chứa nhánh TotalEnergyDeposit
        tree_name = None
        for key in f.keys():
            obj = f[key]
            if hasattr(obj, "keys") and "TotalEnergyDeposit" in obj.keys():
                tree_name = key
                break

        if tree_name is None:
            return None

        energies_mev = f[tree_name]["TotalEnergyDeposit"].array(library="np")

    energies_keV = np.asarray(energies_mev, dtype=np.float64) * 1000.0
    counts, bin_edges = np.histogram(
        energies_keV,
        bins=bins_keV,
        range=energy_range_keV,
    )
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    return {
        "bin_centers_keV": bin_centers,
        "counts": counts,
        "raw_energies_keV": energies_keV,
    }


def compute_quantitative_metrics(
    proj_4d: np.ndarray,
    activity_mbq: float,
    total_time_s: float,
    scatter_channel_idx: int = 0,
    photopeak_channel_idx: int = 1,
) -> Dict[str, float]:
    """
    Tính toán các chỉ số định lượng SPECT:
      - Total Photopeak Counts
      - Total Scatter Counts
      - System Sensitivity (cps / MBq)
      - Scatter-to-Primary Ratio (SPR)
    """
    n_channels = proj_4d.shape[0]
    if n_channels == 1:
        photopeak_counts = float(np.sum(proj_4d[0]))
        scatter_counts = 0.0
    else:
        scatter_counts = float(np.sum(proj_4d[scatter_channel_idx]))
        photopeak_counts = float(np.sum(proj_4d[photopeak_channel_idx]))

    total_counts = photopeak_counts + scatter_counts
    denom = max(1e-9, activity_mbq * total_time_s)
    sensitivity_cps_mbq = photopeak_counts / denom
    spr = (scatter_counts / photopeak_counts) if photopeak_counts > 0 else 0.0

    return {
        "photopeak_counts": photopeak_counts,
        "scatter_counts": scatter_counts,
        "total_counts": total_counts,
        "sensitivity_cps_mbq": sensitivity_cps_mbq,
        "scatter_to_primary_ratio": spr,
    }


def get_result_timestamp_info(file_path: str) -> Optional[Dict[str, Any]]:
    """
    Lấy thời gian xuất/cập nhật mới nhất và dung lượng của file kết quả.
    Giúp người dùng xác nhận đây có phải dữ liệu mô phỏng mới nhất không.
    """
    path = Path(file_path)
    if not path.exists():
        return None

    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime)
    age_s = max(0.0, (datetime.now() - mtime).total_seconds())

    if age_s < 60:
        age_str = f"{int(age_s)} giây trước"
    elif age_s < 3600:
        age_str = f"{int(age_s // 60)} phút {int(age_s % 60)} giây trước"
    elif age_s < 86400:
        age_str = f"{int(age_s // 3600)} giờ {int((age_s % 3600) // 60)} phút trước"
    else:
        age_str = f"{int(age_s // 86400)} ngày trước"

    size_kb = stat.st_size / 1024.0
    size_str = f"{size_kb / 1024.0:.2f} MB" if size_kb >= 1024.0 else f"{size_kb:.1f} KB"

    return {
        "modified_str": mtime.strftime("%Y-%m-%d %H:%M:%S"),
        "age_str": age_str,
        "size_str": size_str,
    }


def parse_simulation_stats(stats_path: str) -> Dict[str, str]:
    """Đọc các thông số thống kê (JSON hoặc text) từ file `simulation_stats.txt` của GATE 10."""
    path = Path(stats_path)
    if not path.exists():
        return {}
    info: Dict[str, str] = {}
    raw_text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw_text:
        return {}

    # GATE 10 xuất simulation_stats.txt dưới dạng JSON
    try:
        data = json.loads(raw_text)
        if isinstance(data, dict):
            if "events" in data and isinstance(data["events"], dict):
                info["NumberOfEvents"] = f"{int(data['events']['value']):,}"
            if "tracks" in data and isinstance(data["tracks"], dict):
                info["NumberOfTracks"] = f"{int(data['tracks']['value']):,}"
            if "steps" in data and isinstance(data["steps"], dict):
                info["NumberOfSteps"] = f"{int(data['steps']['value']):,}"
            if "duration" in data and isinstance(data["duration"], dict):
                unit = data["duration"].get("unit") or "s"
                info["Duration"] = f"{float(data['duration']['value']):.2f} {unit}"
            if "pps" in data and isinstance(data["pps"], dict):
                info["PPS"] = f"{int(data['pps']['value']):,}"
            return info
    except Exception:
        pass

    # Fallback nếu file ở dạng text cũ
    for line in raw_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for key in ("NumberOfEvents", "NumberOfTracks", "NumberOfSteps", "Duration", "PPS"):
            if line.startswith(key):
                parts = line.split(None, 1)
                if len(parts) == 2:
                    info[key] = parts[1].strip()
    return info


def compute_sinogram(
    proj_4d: np.ndarray,
    channel_idx: int,
    slice_y: int,
) -> np.ndarray:
    """
    Trích xuất ảnh Sinogram 2D có kích thước `(n_projections, width)`
    tại lát cắt hàng `slice_y` cho cửa sổ năng lượng `channel_idx`.
    """
    return proj_4d[channel_idx, :, slice_y, :]


def compute_line_profile_fwhm(
    slice_2d: np.ndarray,
    axis: str,
    index: int,
    pixel_spacing_mm: float,
) -> Dict[str, Any]:
    """
    Trích xuất đường cắt cường độ (Line Profile) theo trục 'X' (hàng ngang) hoặc 'Y' (cột dọc)
    và ước lượng FWHM (mm) bằng nội suy tuyến tính tại nửa cực đại.
    """
    if axis.upper() == "X":
        profile = slice_2d[index, :].astype(np.float64)
    else:
        profile = slice_2d[:, index].astype(np.float64)

    coords_px = np.arange(len(profile), dtype=np.float64)
    coords_mm = (coords_px - (len(profile) - 1) / 2.0) * pixel_spacing_mm

    peak_val = float(np.max(profile)) if profile.size > 0 else 0.0
    peak_idx = int(np.argmax(profile)) if profile.size > 0 else 0

    fwhm_mm = 0.0
    if peak_val > 0.0:
        half_max = peak_val / 2.0
        above = np.where(profile >= half_max)[0]
        if len(above) >= 1:
            left_idx = above[0]
            right_idx = above[-1]

            # Nội suy biên trái
            if left_idx > 0:
                y0, y1 = profile[left_idx - 1], profile[left_idx]
                frac = (half_max - y0) / max(1e-9, y1 - y0)
                left_px = (left_idx - 1) + frac
            else:
                left_px = float(left_idx)

            # Nội suy biên phải
            if right_idx < len(profile) - 1:
                y0, y1 = profile[right_idx], profile[right_idx + 1]
                frac = (half_max - y0) / max(1e-9, y1 - y0)
                right_px = right_idx + frac
            else:
                right_px = float(right_idx)

            fwhm_mm = max(0.0, (right_px - left_px) * pixel_spacing_mm)

    return {
        "coords_px": coords_px,
        "coords_mm": coords_mm,
        "profile": profile,
        "peak_val": peak_val,
        "peak_idx": peak_idx,
        "fwhm_mm": fwhm_mm,
    }


def compute_counts_per_projection(proj_4d: np.ndarray) -> List[np.ndarray]:
    """Tính tổng số đếm theo từng góc chiếu cho mỗi kênh năng lượng."""
    return [np.sum(proj_4d[ch], axis=(1, 2)) for ch in range(proj_4d.shape[0])]


def apply_gaussian_smoothing(
    proj_4d: np.ndarray,
    fwhm_mm: float,
    pixel_spacing_mm: float,
) -> np.ndarray:
    """
    Áp dụng bộ lọc Gaussian 2D lên từng lát cắt ảnh chiếu (H, W)
    để giảm nhiễu thống kê Poisson mà không tốn thêm thời gian chạy Monte Carlo.
    """
    if fwhm_mm <= 0.0 or pixel_spacing_mm <= 0.0:
        return proj_4d
    sigma_px = (fwhm_mm / 2.35482) / pixel_spacing_mm
    smoothed = np.empty_like(proj_4d, dtype=np.float64)
    for ch in range(proj_4d.shape[0]):
        for p in range(proj_4d.shape[1]):
            smoothed[ch, p] = gaussian_filter(proj_4d[ch, p], sigma=sigma_px)
    return smoothed


def compute_clinical_projection_scale(
    photopeak_counts: float,
    scatter_counts: float,
    sim_activity_mbq: float,
    clinical_activity_mbq: float,
) -> Dict[str, float]:
    """
    Quy đổi số đếm từ mô phỏng hoạt độ thấp sang hoạt độ lâm sàng thực tế
    (hợp lệ khi tắt Dead Time, quan hệ tuyến tính).
    """
    ratio = clinical_activity_mbq / max(1e-9, sim_activity_mbq)
    return {
        "scale_factor": ratio,
        "projected_photopeak": photopeak_counts * ratio,
        "projected_scatter": scatter_counts * ratio,
    }
