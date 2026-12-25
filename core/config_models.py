"""
Định nghĩa các mô hình dữ liệu cấu hình (Dataclasses) cho toàn bộ hệ thống SPECT GATE 10.
Tách biệt hoàn toàn tham số cấu hình khỏi logic dựng hình học và chạy mô phỏng.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class WorldConfig:
    size_xyz_mm: Tuple[float, float, float] = (1500.0, 1500.0, 1500.0)
    material: str = "G4_AIR"


@dataclass
class CollimatorConfig:
    preset: str = "LEHR"  # "LEHR", "MEGP", hoặc "Custom"
    hole_diameter_mm: float = 1.11
    septal_thickness_mm: float = 0.16
    hole_length_mm: float = 24.05
    material: str = "G4_Pb"
    # Tùy chọn mô hình hóa hình học lỗ chuẩn trực chi tiết (hexagonal/square grid)
    # Nếu False: sử dụng khối chì có độ dày tương đương (nhanh hơn cho test nhanh)
    detailed_holes: bool = True


@dataclass
class CrystalConfig:
    material: str = "NaI(Tl)"  # "NaI(Tl)" hoặc "CZT"
    size_x_mm: float = 540.0   # Chiều rộng mặt thu (X)
    size_y_mm: float = 400.0   # Chiều cao mặt thu (Y)
    thickness_z_mm: float = 9.525  # Độ dày tinh thể (3/8 inch chuẩn NaI(Tl))


@dataclass
class ShieldingConfig:
    lead_thickness_mm: float = 12.0       # Độ dày vỏ bọc chì xung quanh đầu dò
    back_compartment_mm: float = 25.0     # Độ dày lớp kính dẫn quang / PMT backing
    back_material: str = "G4_Pyrex_Glass" # Vật liệu kính dẫn quang


@dataclass
class MotionConfig:
    n_projections: int = 12              # Số góc chiếu (projections) mỗi đầu dò
    start_angle_deg: float = 0.0         # Góc bắt đầu (độ)
    end_angle_deg: float = 360.0         # Góc kết thúc (độ)
    radius_of_rotation_mm: float = 250.0 # Bán kính quay ROR (mm)
    time_per_projection_s: float = 1.0   # Thời gian thu nhận mỗi góc chiếu (giây)
    dual_head: bool = False              # Bật chế độ 2 tấm đầu dò (Dual-Head SPECT)
    dual_head_angle_deg: float = 180.0   # Góc hợp bởi 2 đầu dò: 180° (đối diện), 90°, hoặc 45°


@dataclass
class PhantomConfig:
    phantom_type: str = "water_cylinder"  # "water_cylinder", "box_water", "elliptical_torso", "nema_iec", "jaszczak", "voxelized"
    # Tham số cho Water Cylinder / Jaszczak
    cylinder_radius_mm: float = 100.0
    cylinder_length_mm: float = 200.0
    # Tham số cho Box Water / PMMA Phantom
    box_size_xyz_mm: Tuple[float, float, float] = (200.0, 200.0, 200.0)
    box_material: str = "G4_WATER"
    # Tham số cho Torso / NEMA IEC Phantom
    torso_rx_mm: float = 150.0
    torso_ry_mm: float = 110.0
    torso_length_mm: float = 220.0
    torso_include_lungs_spine: bool = True
    # Tham số cho Jaszczak / NEMA IEC Phantom (các cầu nóng-lạnh)
    jaszczak_sphere_radii_mm: List[float] = field(
        default_factory=lambda: [6.0, 8.0, 10.0, 13.0, 16.0]
    )
    nema_sphere_diameters_mm: List[float] = field(
        default_factory=lambda: [10.0, 13.0, 17.0, 22.0, 28.0, 37.0]
    )
    # Tham số cho Voxelized Phantom (.mhd/.nii hoặc DICOM SPECT/CT)
    voxel_image_path: Optional[str] = None
    hu_conversion_mode: str = "schneider_density"  # "schneider_density", "simple_preset", hoặc "custom_file"
    hu_material_file_path: Optional[str] = None
    hu_density_file_path: Optional[str] = None
    density_tolerance_gcm3: float = 0.05
    default_material: str = "G4_AIR"
    organ_mask_path: Optional[str] = None
    organ_labels_map: Dict[int, str] = field(
        default_factory=lambda: {
            1: "Gan (Liver)",
            2: "Thận trái (L Kidney)",
            3: "Thận phải (R Kidney)",
            4: "Lách (Spleen)",
            5: "Khối u (Tumor)",
        }
    )


@dataclass
class SourceConfig:
    isotope: str = "Tc-99m"               # "Tc-99m", "I-131", "Lu-177"
    activity_mbq: float = 1.0             # Hoạt độ phóng xạ (MBq)
    distribution: str = "point"           # "point", "sphere", "cylinder", "box", "multi_sphere", hoặc "voxelized"
    position_xyz_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    sphere_radius_mm: float = 15.0        # Dùng khi distribution == "sphere"
    source_cyl_radius_mm: float = 20.0    # Dùng khi distribution == "cylinder"
    source_cyl_length_mm: float = 80.0    # Dùng khi distribution == "cylinder"
    source_box_xyz_mm: Tuple[float, float, float] = (40.0, 40.0, 40.0)  # Dùng khi distribution == "box"
    background_activity_mbq: float = 0.0  # Hoạt độ nền đồng nhất (dùng kèm multi_sphere)
    voxel_source_path: Optional[str] = None  # Dùng khi distribution == "voxelized"
    attached_to: str = "world"            # Gắn vào "world" hoặc tên volume phantom


@dataclass
class PhysicsConfig:
    physics_list: str = "QGSP_BERT_EMZ"   # Hoặc "G4EmStandardPhysics_option4"
    gamma_cut_mm: float = 1.0             # Production cut cho Gamma trong World (mm)
    electron_cut_mm: float = 1.0          # Production cut cho Electron trong World (mm)
    positron_cut_mm: float = 1.0          # Production cut cho Positron trong World (mm)
    crystal_cut_mm: float = 0.1           # Production cut mịn riêng cho vùng Tinh thể (mm)
    enable_decay: bool = False            # Bật quá trình phân rã phóng xạ (Radioactive Decay)


@dataclass
class DigitizerConfig:
    adder_policy: str = "EnergyWeightedCentroidPosition"  # Hoặc "EnergyWinnerPosition"
    detection_efficiency: float = 1.0     # Hiệu suất lượng tử/thu nhận (0.01 - 1.0)
    energy_resolution_pct: float = 9.5    # Độ phân giải năng lượng (%) tại E_ref
    energy_ref_keV: float = 140.5         # Năng lượng tham chiếu (keV)
    energy_blur_method: str = "InverseSquare"  # "InverseSquare", "Linear", "Constant"
    spatial_blur_fwhm_mm: float = 3.6     # Độ phân giải không gian nội tại (mm)
    use_truncated_gaussian: bool = True   # Giới hạn làm mờ không gian trong biên tinh thể
    dead_time_us: float = 0.0             # Thời gian chết đầu dò (microsecond, 0 = tắt)
    dead_time_policy: str = "NonParalyzable"  # "NonParalyzable" hoặc "Paralyzable"
    photopeak_min_keV: float = 126.0      # Cửa sổ Photopeak min (keV)
    photopeak_max_keV: float = 154.0      # Cửa sổ Photopeak max (keV)
    scatter_min_keV: float = 104.0        # Cửa sổ Lower Scatter min (keV)
    scatter_max_keV: float = 126.0        # Cửa sổ Lower Scatter max (keV)
    enable_upper_scatter: bool = False    # Bật cửa sổ Upper Scatter (Triple Energy Window - TEW)
    upper_scatter_min_keV: float = 154.0  # Cửa sổ Upper Scatter min (keV)
    upper_scatter_max_keV: float = 170.0  # Cửa sổ Upper Scatter max (keV)
    matrix_size_xy: Tuple[int, int] = (128, 128)      # Kích thước ma trận ảnh chiếu
    pixel_spacing_mm: Tuple[float, float] = (4.2, 4.2) # Kích thước pixel (mm)
    save_root_hits: bool = True           # Xuất file .root để vẽ phổ năng lượng


@dataclass
class ExecutionConfig:
    output_dir: str = "data/outputs"
    output_prefix: str = "spect"          # Tiền tố tên file kết quả
    number_of_threads: int = 4
    visu: bool = False
    visu_type: str = "qt"                 # "qt" hoặc "vrml"
    geometry_only: bool = False           # Chỉ kiểm tra hình học 3D, không chạy sự kiện
    check_volumes_overlap: bool = True    # Kiểm tra chồng lấn hình học Geant4 khi khởi tạo
    progress_bar: bool = True             # Bật thanh tiến trình nội bộ của GATE 10
    enable_angular_acceptance: bool = False  # Variance Reduction: chỉ track photon hướng về spect_head
    enable_free_flight: bool = False         # Variance Reduction: GammaFreeFlightActor trên world
    enable_scatter_splitting: bool = False   # Variance Reduction: ScatterSplittingFreeFlightActor trên phantom
    compton_splitting_factor: int = 10       # Hệ số nhân bản photon tán xạ Compton
    random_seed_mode: str = "auto"        # "auto", "fixed", hoặc "time"
    random_seed: Optional[int] = 42       # Giá trị seed khi random_seed_mode == "fixed"
    random_engine: str = "MixMaxRng"      # "MixMaxRng" hoặc "MersenneTwister"


@dataclass
class DosimetryConfig:
    enable_dose_actor: bool = False          # Bật DoseActor để tính liều hấp thụ 3D (Gy) trong phantom
    grid_size_xyz: Tuple[int, int, int] = (50, 50, 50)  # Kích thước lưới voxel tính liều cho phantom giải tích
    match_ct_grid: bool = True               # Với Voxelized CT: khớp lưới với ảnh CT
    ct_downsample_factor: int = 2            # Hệ số giảm độ phân giải lưới CT khi tính liều (1 = giữ nguyên)
    score_in: str = "material"               # "material" (liều theo vật liệu tại chỗ) hoặc "G4_WATER"
    compute_uncertainty: bool = True         # Xuất kèm bản đồ sai số thống kê liều
    residence_time_hours: float = 1.0        # Thời gian lưu trú hiệu dụng (giờ) để quy đổi liều lâm sàng


@dataclass
class SpectSimulationConfig:
    world: WorldConfig = field(default_factory=WorldConfig)
    collimator: CollimatorConfig = field(default_factory=CollimatorConfig)
    crystal: CrystalConfig = field(default_factory=CrystalConfig)
    shielding: ShieldingConfig = field(default_factory=ShieldingConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    phantom: PhantomConfig = field(default_factory=PhantomConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    digitizer: DigitizerConfig = field(default_factory=DigitizerConfig)
    dosimetry: DosimetryConfig = field(default_factory=DosimetryConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
