"""
Tiện ích đọc, kiểm tra, chuyển đổi DICOM/NIfTI/MHD cho ảnh SPECT/CT bệnh nhân thực tế
và tính toán liều hấp thụ (Dose) theo từng cơ quan từ kết quả DoseActor của GATE 10.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import zipfile
import shutil
import numpy as np
import SimpleITK as sitk


def inspect_medical_image(image_path: str) -> Optional[Dict]:
    """Đọc metadata và thống kê cơ bản của file ảnh y tế (.mhd, .nii, .nii.gz)."""
    p = Path(image_path)
    if not p.exists():
        return None
    img = sitk.ReadImage(str(p))
    arr = sitk.GetArrayFromImage(img)
    return {
        "path": str(p),
        "size_xyz": tuple(int(x) for x in img.GetSize()),
        "spacing_mm": tuple(float(round(x, 3)) for x in img.GetSpacing()),
        "origin_mm": tuple(float(round(x, 2)) for x in img.GetOrigin()),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "sum": float(np.sum(arr)),
        "nonzero_voxels": int(np.count_nonzero(arr > 0)),
    }


def load_volume_zyx(image_path: str) -> Optional[Tuple[np.ndarray, Tuple[float, float, float]]]:
    """Đọc ảnh 3D (.mhd/.nii/.nii.gz) thành mảng numpy `(Z, Y, X)` và `spacing_mm`."""
    p = Path(image_path)
    if not p.exists():
        return None
    img = sitk.ReadImage(str(p))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    spacing = tuple(float(x) for x in img.GetSpacing())
    return arr, spacing


def convert_dicom_archive_or_files_to_mhd(
    uploaded_files: List,
    dest_dir: Path,
    output_stem: str = "patient_ct",
    clamp_nonnegative: bool = False,
) -> Tuple[str, Dict]:
    """
    Chuyển đổi danh sách file `.dcm` hoặc một file `.zip` chứa chuỗi DICOM
    thành file `.mhd` + `.raw` chuẩn SimpleITK để đưa trực tiếp vào GATE 10.
    """
    dest_dir = Path(dest_dir)
    tmp_dcm_dir = dest_dir / f"_tmp_{output_stem}_dcm"
    if tmp_dcm_dir.exists():
        shutil.rmtree(tmp_dcm_dir)
    tmp_dcm_dir.mkdir(parents=True, exist_ok=True)

    for uf in uploaded_files:
        name = Path(uf.name).name
        if name.lower().endswith(".zip"):
            zip_path = tmp_dcm_dir / name
            zip_path.write_bytes(uf.getbuffer())
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp_dcm_dir)
            zip_path.unlink(missing_ok=True)
        else:
            (tmp_dcm_dir / name).write_bytes(uf.getbuffer())

    # Tìm thư mục con chứa nhiều file DICOM nhất
    reader = sitk.ImageSeriesReader()
    best_series: List[str] = []
    for root_dir in [tmp_dcm_dir] + [d for d in tmp_dcm_dir.rglob("*") if d.is_dir()]:
        series_ids = reader.GetGDCMSeriesIDs(str(root_dir))
        for sid in series_ids:
            files = reader.GetGDCMSeriesFileNames(str(root_dir), sid)
            if len(files) > len(best_series):
                best_series = list(files)

    if not best_series:
        shutil.rmtree(tmp_dcm_dir, ignore_errors=True)
        raise ValueError("Không tìm thấy chuỗi ảnh DICOM hợp lệ trong các file đã tải lên.")

    reader.SetFileNames(best_series)
    img = reader.Execute()
    if clamp_nonnegative:
        arr = sitk.GetArrayFromImage(img).astype(np.float32)
        arr = np.maximum(arr, 0.0)
        out_img = sitk.GetImageFromArray(arr)
        out_img.CopyInformation(img)
        img = out_img

    out_mhd = dest_dir / f"{output_stem}.mhd"
    sitk.WriteImage(img, str(out_mhd), useCompression=False)
    shutil.rmtree(tmp_dcm_dir, ignore_errors=True)

    info = inspect_medical_image(str(out_mhd)) or {}
    info["n_dicom_slices"] = len(best_series)
    return str(out_mhd), info


def resample_image_to_reference(
    moving_path: str,
    reference_path: str,
    output_path: str,
    is_label: bool = False,
) -> str:
    """
    Nội suy ảnh (SPECT hoặc Organ Mask) về đúng hệ lưới (size, spacing, origin, direction)
    của ảnh CT tham chiếu để tính toán liều cơ quan chính xác từng voxel.
    """
    moving = sitk.ReadImage(str(moving_path))
    ref = sitk.ReadImage(str(reference_path))

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampled = resampler.Execute(moving)
    sitk.WriteImage(resampled, str(output_path), useCompression=False)
    return str(output_path)


def compute_dvh(
    dose_values: np.ndarray,
    n_bins: int = 100,
    max_dose: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tính đường cong Dose-Volume Histogram (DVH) tích lũy:
      - Trả về `(dose_bins, volume_pct)` với `volume_pct` từ 100% -> 0%.
    """
    if dose_values.size == 0:
        return np.array([0.0]), np.array([0.0])
    d_max = float(max_dose) if max_dose is not None else float(np.max(dose_values))
    if d_max <= 0:
        return np.array([0.0, 1.0]), np.array([100.0, 0.0])
    bins = np.linspace(0.0, d_max, n_bins)
    vol_pct = np.array([100.0 * np.mean(dose_values >= b) for b in bins], dtype=np.float64)
    return bins, vol_pct


def compute_phantom_and_organ_dosimetry(
    dose_mhd_path: str,
    activity_mbq: float,
    sim_time_s: float,
    clinical_residence_hours: float = 1.0,
    organ_mask_path: Optional[str] = None,
    organ_labels_map: Optional[Dict[int, str]] = None,
    uncertainty_mhd_path: Optional[str] = None,
) -> Dict:
    """
    Phân tích bản đồ liều 3D (.mhd xuất ra từ GATE 10 DoseActor, đơn vị Gy)
    và tính toán bảng liều cho toàn phantom + từng cơ quan (nếu có Organ Mask).
    """
    dose_img = sitk.ReadImage(str(dose_mhd_path))
    dose_gy = sitk.GetArrayFromImage(dose_img).astype(np.float64)  # shape (Z, Y, X)
    spacing = dose_img.GetSpacing()  # (sx, sy, sz) in mm
    voxel_vol_cm3 = (spacing[0] * spacing[1] * spacing[2]) / 1000.0

    unc_arr = None
    if uncertainty_mhd_path and Path(uncertainty_mhd_path).exists():
        unc_img = sitk.ReadImage(str(uncertainty_mhd_path))
        unc_arr = sitk.GetArrayFromImage(unc_img).astype(np.float64)

    # Hệ số quy đổi sang liều tích lũy lâm sàng (theo thời gian lưu trú hiệu dụng T_eff)
    clinical_time_s = max(1e-6, float(clinical_residence_hours) * 3600.0)
    scale_to_clinical = clinical_time_s / max(1e-6, float(sim_time_s))

    # Đổi Gy -> mGy cho trực quan lâm sàng
    dose_mgy_sim = dose_gy * 1000.0
    dose_mgy_clin = dose_mgy_sim * scale_to_clinical

    # Thống kê toàn phantom (chỉ tính các voxel nhận liều > 0 để tránh vùng khí rỗng ngoài phantom)
    nonzero_mask = dose_mgy_sim > 0
    vals_sim = dose_mgy_sim[nonzero_mask] if np.any(nonzero_mask) else dose_mgy_sim.ravel()
    vals_clin = dose_mgy_clin[nonzero_mask] if np.any(nonzero_mask) else dose_mgy_clin.ravel()

    mean_unc_pct = 0.0
    if unc_arr is not None and np.any(nonzero_mask):
        mean_unc_pct = float(np.mean(unc_arr[nonzero_mask]) * 100.0)

    phantom_stats = {
        "volume_cm3": float(np.count_nonzero(nonzero_mask) * voxel_vol_cm3),
        "mean_dose_mgy_sim": float(np.mean(vals_sim)),
        "max_dose_mgy_sim": float(np.max(vals_sim)),
        "mean_dose_mgy_clin": float(np.mean(vals_clin)),
        "max_dose_mgy_clin": float(np.max(vals_clin)),
        "mean_uncertainty_pct": mean_unc_pct,
        "scale_to_clinical": scale_to_clinical,
    }

    organ_rows: List[Dict] = []
    organ_dvhs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    mask_img = None
    if organ_mask_path and Path(organ_mask_path).exists():
        try:
            mask_img = sitk.ReadImage(str(organ_mask_path))
        except Exception:
            mask_img = None

    if mask_img is not None:
        if mask_img.GetSize() != dose_img.GetSize() or any(
            abs(a - b) > 1e-2 for a, b in zip(mask_img.GetSpacing(), dose_img.GetSpacing())
        ):
            resampler = sitk.ResampleImageFilter()
            resampler.SetReferenceImage(dose_img)
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
            resampler.SetDefaultPixelValue(0)
            mask_img = resampler.Execute(mask_img)

        mask_arr = np.rint(sitk.GetArrayFromImage(mask_img)).astype(np.int32)
        labels = sorted(int(v) for v in np.unique(mask_arr) if int(v) > 0)
        max_clin_global = float(np.max(dose_mgy_clin)) if np.max(dose_mgy_clin) > 0 else 1.0

        for lbl in labels:
            roi = mask_arr == lbl
            n_vox = int(np.count_nonzero(roi))
            if n_vox == 0:
                continue
            org_name = (organ_labels_map or {}).get(lbl, f"Cơ quan #{lbl}")
            org_sim = dose_mgy_sim[roi]
            org_clin = dose_mgy_clin[roi]
            mean_clin = float(np.mean(org_clin))
            organ_rows.append(
                {
                    "ID": lbl,
                    "Cơ quan": org_name,
                    "Thể tích (cm³)": round(n_vox * voxel_vol_cm3, 2),
                    "Liều TB mô phỏng (mGy)": round(float(np.mean(org_sim)), 6),
                    "Liều TB lâm sàng (mGy)": round(mean_clin, 4),
                    "Liều Max lâm sàng (mGy)": round(float(np.max(org_clin)), 4),
                    "Liều Min lâm sàng (mGy)": round(float(np.min(org_clin)), 4),
                    "Độ lệch chuẩn (mGy)": round(float(np.std(org_clin)), 4),
                    "S-value / Liều trên MBq (mGy/MBq)": round(mean_clin / max(1e-6, activity_mbq), 4),
                }
            )
            bins, vol_pct = compute_dvh(org_clin, n_bins=80, max_dose=max_clin_global)
            organ_dvhs[org_name] = (bins, vol_pct)

    # DVH toàn phantom
    p_bins, p_vol = compute_dvh(vals_clin, n_bins=80)

    return {
        "dose_3d_mgy_sim": dose_mgy_sim,
        "dose_3d_mgy_clin": dose_mgy_clin,
        "uncertainty_3d": unc_arr,
        "spacing_mm": spacing,
        "phantom_stats": phantom_stats,
        "phantom_dvh": (p_bins, p_vol),
        "organ_rows": organ_rows,
        "organ_dvhs": organ_dvhs,
    }
