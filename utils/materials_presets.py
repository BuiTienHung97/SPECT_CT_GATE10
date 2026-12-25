"""
Thư viện hằng số vật lý y khoa và cấu hình mẫu cho hệ thống SPECT GATE 10.
Bao gồm: Đồng vị phóng xạ (Tc-99m, I-131, Lu-177), Collimator (LEHR, MEGP),
và bảng ánh xạ HU-to-Material cho Voxelized Phantom.
"""

from typing import Dict, List, Tuple, Any

# ==============================================================================
# 1. ĐỒNG VỊ PHÓNG XẠ (RADIONUCLIDE PRESETS)
# ==============================================================================
ISOTOPE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Tc-99m": {
        "name": "Technetium-99m (Tc-99m)",
        "energy_keV": 140.5,
        "half_life_hours": 6.01,
        "photopeak_window_keV": (126.0, 154.0),   # ±10% quanh đỉnh 140.5 keV
        "scatter_window_keV": (104.0, 126.0),     # Cửa sổ tán xạ Compton liền kề dưới
        "description": "Đỉnh đơn sắc 140.5 keV - Chuẩn vàng trong chẩn đoán SPECT.",
    },
    "I-131": {
        "name": "Iodine-131 (I-131)",
        "energy_keV": 364.5,
        "half_life_hours": 192.5,
        "photopeak_window_keV": (328.0, 401.0),   # ±10% quanh đỉnh 364.5 keV
        "scatter_window_keV": (290.0, 328.0),
        "description": "Photon năng lượng cao 364.5 keV (thường dùng với collimator HEGP/MEGP).",
    },
    "Lu-177": {
        "name": "Lutetium-177 (Lu-177)",
        "energy_keV": 208.4,
        "half_life_hours": 159.5,
        "photopeak_window_keV": (187.5, 229.2),   # ±10% quanh đỉnh 208.4 keV
        "scatter_window_keV": (165.0, 187.5),
        "description": "Photon 208.4 keV dùng trong theo dõi điều trị Theranostics.",
    },
}

# ==============================================================================
# 2. ỐNG CHUẨN TRỰC (COLLIMATOR PRESETS) - Thông số hình học chuẩn lâm sàng
# ==============================================================================
COLLIMATOR_PRESETS: Dict[str, Dict[str, float]] = {
    "LEHR": {
        "hole_diameter_mm": 1.11,
        "septal_thickness_mm": 0.16,
        "hole_length_mm": 24.05,
        "description": "Low Energy High Resolution (tối ưu cho Tc-99m, 140 keV).",
    },
    "MEGP": {
        "hole_diameter_mm": 2.94,
        "septal_thickness_mm": 1.14,
        "hole_length_mm": 40.64,
        "description": "Medium Energy General Purpose (tối ưu cho Lu-177, I-131).",
    },
}

# ==============================================================================
# 3. ÁNH XẠ HU-TO-MATERIAL MẶC ĐỊNH CHO CT VOXELIZED PHANTOM
# Định dạng: [hu_min, hu_max, material_name]
# Sử dụng vật liệu chuẩn Geant4 NIST có sẵn trong GATE 10.
# ==============================================================================
DEFAULT_HU_TO_MATERIAL: List[List[Any]] = [
    [-2000, -950, "G4_AIR"],
    [-950, -150, "G4_LUNG_ICRP"],
    [-150, -20, "G4_ADIPOSE_TISSUE_ICRP"],
    [-20, 120, "G4_TISSUE_SOFT_ICRP"],
    [120, 500, "G4_B-100_BONE"],
    [500, 6000, "G4_BONE_COMPACT_ICRU"],
]


def parse_hu_material_file(file_path: str) -> List[List[Any]]:
    """
    Đọc file ánh xạ HU-to-Material dạng text/CSV do người dùng cung cấp.
    Mỗi dòng hợp lệ có định dạng: hu_min, hu_max, material_name
    (hỗ trợ phân cách bằng dấu phẩy hoặc khoảng trắng, bỏ qua dòng '#' hoặc trống).
    """
    mapping: List[List[Any]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.replace(",", " ").split() if p.strip()]
            if len(parts) < 3:
                raise ValueError(
                    f"Dòng {line_num} trong file HU-to-Material không hợp lệ: '{raw_line.strip()}'"
                )
            hu_min = float(parts[0])
            hu_max = float(parts[1])
            material = parts[2]
            mapping.append([hu_min, hu_max, material])
    if not mapping:
        raise ValueError("File HU-to-Material không chứa bất kỳ ánh xạ hợp lệ nào.")
    return mapping
