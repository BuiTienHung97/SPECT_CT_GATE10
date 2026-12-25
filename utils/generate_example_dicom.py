"""
Tạo bộ dữ liệu DICOM mẫu hoàn chỉnh (CT Phantom + SPECT Source + Organ Mask)
trong thư mục `example/spect_ct_patient/` để kiểm thử quy trình SPECT/CT và tính Liều cơ quan.
"""

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import SimpleITK as sitk


EXAMPLE_BASE_DIR = Path("example/spect_ct_patient")


def _write_dicom_series(
    volume_zyx: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    origin_mm: Tuple[float, float, float],
    out_dir: Path,
    modality: str,
    series_desc: str,
    study_uid: str,
    series_uid: str,
) -> None:
    """Ghi mảng 3D (Z, Y, X) thành chuỗi file DICOM (.dcm) chuẩn từng lát cắt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(volume_zyx)
    img.SetSpacing(spacing_mm)
    img.SetOrigin(origin_mm)

    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()

    nz = volume_zyx.shape[0]
    for k in range(nz):
        slice_img = img[:, :, k]
        slice_img.SetMetaData("0008|0060", modality)
        slice_img.SetMetaData("0008|103e", series_desc)
        slice_img.SetMetaData("0010|0010", "PHANTOM^SPECT_CT_EXAMPLE")
        slice_img.SetMetaData("0010|0020", "EX_SPECTCT_001")
        slice_img.SetMetaData("0020|000d", study_uid)
        slice_img.SetMetaData("0020|000e", series_uid)
        slice_img.SetMetaData("0020|0013", str(k + 1))
        z_pos = origin_mm[2] + k * spacing_mm[2]
        slice_img.SetMetaData("0020|0032", f"{origin_mm[0]}\\{origin_mm[1]}\\{z_pos}")
        slice_img.SetMetaData("0020|1041", f"{z_pos:.3f}")
        writer.SetFileName(str(out_dir / f"slice_{k:03d}.dcm"))
        writer.Execute(slice_img)


def ensure_example_spect_ct_dataset(base_dir: Path = EXAMPLE_BASE_DIR) -> Dict[str, str]:
    """
    Tạo bộ dữ liệu mẫu `example/spect_ct_patient/` nếu chưa tồn tại:
      - `CT_DICOM/` (40 lát cắt .dcm, giá trị HU từ -1000 đến +750)
      - `SPECT_DICOM/` (40 lát cắt .dcm, phân bố hoạt độ tập trung ở Gan, Thận, Lách, Khối u)
      - `organ_mask.mhd` (nhãn 1: Gan, 2: Thận trái, 3: Thận phải, 4: Lách, 5: Khối u)
    """
    ct_dir = base_dir / "CT_DICOM"
    spect_dir = base_dir / "SPECT_DICOM"
    mask_path = base_dir / "organ_mask.mhd"

    if ct_dir.exists() and any(ct_dir.glob("*.dcm")) and spect_dir.exists() and mask_path.exists():
        return {
            "ct_dicom_dir": str(ct_dir),
            "spect_dicom_dir": str(spect_dir),
            "organ_mask_mhd": str(mask_path),
        }

    base_dir.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = 64, 64, 40
    spacing = (4.0, 4.0, 4.0)  # mm -> 256 x 256 x 160 mm FOV
    origin = (-nx * spacing[0] / 2.0, -ny * spacing[1] / 2.0, -nz * spacing[2] / 2.0)

    z_idx, y_idx, x_idx = np.ogrid[:nz, :ny, :nx]
    x_mm = (x_idx - nx / 2.0 + 0.5) * spacing[0]
    y_mm = (y_idx - ny / 2.0 + 0.5) * spacing[1]
    z_mm = (z_idx - nz / 2.0 + 0.5) * spacing[2]

    # Khởi tạo nền không khí (-1000 HU)
    ct_hu = np.full((nz, ny, nx), -1000, dtype=np.int16)
    spect_act = np.zeros((nz, ny, nx), dtype=np.uint16)
    organ_mask = np.zeros((nz, ny, nx), dtype=np.uint8)

    # Thân người dạng elip (Rx=110mm, Ry=80mm, dài Z=140mm) -> Mô mềm (+15 HU)
    torso = ((x_mm / 110.0) ** 2 + (y_mm / 80.0) ** 2 <= 1.0) & (np.abs(z_mm) <= 70.0)
    ct_hu[torso] = 15
    spect_act[torso] = 20  # Hoạt độ nền thấp

    # Hai phổi phía trên (z > 30 mm) -> -700 HU
    lung_l = (((x_mm + 45.0) / 28.0) ** 2 + ((y_mm - 5.0) / 35.0) ** 2 <= 1.0) & (z_mm > 25.0) & (z_mm <= 68.0)
    lung_r = (((x_mm - 45.0) / 28.0) ** 2 + ((y_mm - 5.0) / 35.0) ** 2 <= 1.0) & (z_mm > 25.0) & (z_mm <= 68.0)
    ct_hu[lung_l | lung_r] = -700
    spect_act[lung_l | lung_r] = 10

    # Cột sống phía sau (y = -48 mm) -> Xương (+750 HU)
    spine = ((x_mm / 14.0) ** 2 + ((y_mm + 48.0) / 14.0) ** 2 <= 1.0) & (np.abs(z_mm) <= 68.0)
    ct_hu[spine] = 750
    spect_act[spine] = 15

    # 1. Gan (Liver - bên phải bệnh nhân, x < 0 trong tọa độ ảnh)
    liver = (((x_mm + 42.0) / 38.0) ** 2 + ((y_mm - 10.0) / 30.0) ** 2 + ((z_mm - 5.0) / 32.0) ** 2) <= 1.0
    ct_hu[liver] = 55
    spect_act[liver] = 350
    organ_mask[liver] = 1

    # 2. Thận trái (Left Kidney, x > 0)
    l_kidney = (((x_mm - 45.0) / 18.0) ** 2 + ((y_mm + 20.0) / 15.0) ** 2 + ((z_mm + 12.0) / 24.0) ** 2) <= 1.0
    ct_hu[l_kidney] = 35
    spect_act[l_kidney] = 600
    organ_mask[l_kidney] = 2

    # 3. Thận phải (Right Kidney, x < 0, thấp hơn gan)
    r_kidney = (((x_mm + 45.0) / 18.0) ** 2 + ((y_mm + 22.0) / 15.0) ** 2 + ((z_mm + 22.0) / 22.0) ** 2) <= 1.0
    ct_hu[r_kidney] = 35
    spect_act[r_kidney] = 600
    organ_mask[r_kidney] = 3

    # 4. Lách (Spleen, x > 0, phía trên thận trái)
    spleen = (((x_mm - 55.0) / 20.0) ** 2 + ((y_mm + 5.0) / 18.0) ** 2 + ((z_mm - 12.0) / 20.0) ** 2) <= 1.0
    ct_hu[spleen] = 45
    spect_act[spleen] = 420
    organ_mask[spleen] = 4

    # 5. Khối u nóng (Hot Tumor nằm trong Gan)
    tumor = (((x_mm + 32.0) / 14.0) ** 2 + ((y_mm - 15.0) / 14.0) ** 2 + ((z_mm - 8.0) / 14.0) ** 2) <= 1.0
    ct_hu[tumor] = 40
    spect_act[tumor] = 1500
    organ_mask[tumor] = 5

    _write_dicom_series(
        ct_hu,
        spacing,
        origin,
        ct_dir,
        modality="CT",
        series_desc="Example Abdominal-Thoracic CT Phantom",
        study_uid="1.2.826.0.1.3680043.8.498.10001",
        series_uid="1.2.826.0.1.3680043.8.498.10002",
    )
    _write_dicom_series(
        spect_act,
        spacing,
        origin,
        spect_dir,
        modality="NM",
        series_desc="Example SPECT Activity Map (Liver/Kidneys/Spleen/Tumor)",
        study_uid="1.2.826.0.1.3680043.8.498.10001",
        series_uid="1.2.826.0.1.3680043.8.498.10003",
    )

    mask_img = sitk.GetImageFromArray(organ_mask)
    mask_img.SetSpacing(spacing)
    mask_img.SetOrigin(origin)
    sitk.WriteImage(mask_img, str(mask_path), useCompression=False)

    (base_dir / "README.txt").write_text(
        "Bo du lieu mau SPECT/CT Benh nhan (64x64x40 voxels, 4x4x4 mm):\n"
        "- CT_DICOM/: 40 lat cat DICOM CT (Air=-1000, Lung=-700, Soft=15, Liver=55, Kidneys=35, Spine=750 HU)\n"
        "- SPECT_DICOM/: 40 lat cat DICOM NM/SPECT (phan bo hoat do tap trung o Gan, Than, Lach, Khoi u)\n"
        "- organ_mask.mhd: Nhan co quan (1=Gan, 2=Than trai, 3=Than phai, 4=Lach, 5=Khoi u)\n",
        encoding="utf-8",
    )

    return {
        "ct_dicom_dir": str(ct_dir),
        "spect_dicom_dir": str(spect_dir),
        "organ_mask_mhd": str(mask_path),
    }


def load_example_spect_ct_as_mhd(
    base_dir: Path = EXAMPLE_BASE_DIR,
    dest_dir: Path = Path("uploads/example_spect_ct"),
) -> Tuple[str, str, str]:
    """
    Đảm bảo bộ dữ liệu DICOM mẫu tồn tại, đọc chuỗi DICOM CT & SPECT thành `.mhd`
    để đưa trực tiếp vào mô phỏng GATE 10. Trả về `(ct_mhd, spect_mhd, organ_mask_mhd)`.
    """
    paths = ensure_example_spect_ct_dataset(base_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    reader = sitk.ImageSeriesReader()

    ct_files = reader.GetGDCMSeriesFileNames(paths["ct_dicom_dir"])
    reader.SetFileNames(ct_files)
    ct_img = reader.Execute()
    ct_mhd = str(dest_dir / "example_ct.mhd")
    sitk.WriteImage(ct_img, ct_mhd, useCompression=False)

    spect_files = reader.GetGDCMSeriesFileNames(paths["spect_dicom_dir"])
    reader.SetFileNames(spect_files)
    spect_img = reader.Execute()
    spect_mhd = str(dest_dir / "example_spect.mhd")
    sitk.WriteImage(spect_img, spect_mhd, useCompression=False)

    return ct_mhd, spect_mhd, paths["organ_mask_mhd"]
