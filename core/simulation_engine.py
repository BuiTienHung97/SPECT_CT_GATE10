"""
Module lõi mô phỏng SPECT sử dụng API Python thuần túy của GATE 10 (opengate).
Xây dựng đầy đủ:
  1. Hệ thống & Hình học (World, SPECT Head: Collimator, Crystal, Shielding, Back compartment)
  2. Chuyển động quay (Dynamic Parametrisation theo quỹ đạo tròn quanh tâm)
  3. Phantom (Water Cylinder, Jaszczak Phantom, Voxelized CT/MRI Phantom)
  4. Nguồn phóng xạ (Tc-99m, I-131, Lu-177; Point, Sphere, VoxelSource)
  5. Vật lý & Chuỗi số hóa tín hiệu (Digitizer Chain: Hits -> Adder -> Energy/Spatial Blur -> Energy Windows -> Projection)
"""

from pathlib import Path
import time
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from scipy.spatial.transform import Rotation
import opengate as gate
from opengate.geometry.volumes import RepeatParametrisedVolume

from core.config_models import SpectSimulationConfig
from utils.materials_presets import (
    ISOTOPE_PRESETS,
    DEFAULT_HU_TO_MATERIAL,
    parse_hu_material_file,
)


def _ensure_custom_materials(sim: gate.Simulation, config: SpectSimulationConfig) -> str:
    """
    Đăng ký vật liệu tùy chỉnh (ví dụ: bán dẫn CZT) nếu chưa có trong Geant4 NIST.
    Trả về tên vật liệu tinh thể hợp lệ để gán cho volume crystal.
    """
    g_cm3 = gate.g4_units.g / gate.g4_units.cm3

    if config.crystal.material == "CZT":
        # Cadmium Zinc Telluride (Cd0.9Zn0.1Te) ~ 5.78 g/cm3
        sim.volume_manager.material_database.add_material_weights(
            "CZT",
            ["Cd", "Zn", "Te"],
            [0.45, 0.05, 0.50],
            5.78 * g_cm3,
        )
        return "CZT"

    # Mặc định NaI(Tl): dùng vật liệu chuẩn Geant4 NIST
    return "G4_SODIUM_IODIDE"


def _build_spect_head(
    sim: gate.Simulation,
    config: SpectSimulationConfig,
    crystal_material: str,
    suffix: str = "",
    crystal_color: Optional[List[float]] = None,
) -> Any:
    """
    Xây dựng cụm đầu dò Gamma (SPECT Head) bao gồm:
      - Vỏ hộp chứa đầu dò (spect_head{suffix})
      - Ống chuẩn trực bằng chì (Collimator) với lưới lỗ song song (RepeatParametrised)
      - Tinh thể nhấp nháy / bán dẫn (Crystal)
      - Lớp kính dẫn quang phía sau (Back compartment)
      - Lớp che chắn chì (Lead shielding) bao quanh các mặt bên và mặt sau

    Quy ước tọa độ cục bộ của `spect_head`:
      - Mặt trước Collimator hướng về phía -Z (hướng về tâm bệnh nhân/phantom).
      - Chiều dày các lớp xếp dọc theo trục +Z: Collimator -> Crystal -> Back compartment -> Back Shield.
    """
    mm = gate.g4_units.mm

    coll_len = config.collimator.hole_length_mm * mm
    cryst_x = config.crystal.size_x_mm * mm
    cryst_y = config.crystal.size_y_mm * mm
    cryst_z = config.crystal.thickness_z_mm * mm
    back_z = config.shielding.back_compartment_mm * mm
    shield_t = config.shielding.lead_thickness_mm * mm

    head_x = cryst_x + 2.0 * shield_t
    head_y = cryst_y + 2.0 * shield_t
    head_z = coll_len + cryst_z + back_z + shield_t

    head_name = f"spect_head{suffix}"
    coll_core_name = f"collimator_core{suffix}"
    crystal_name = f"crystal{suffix}"

    # 1. Volume mẹ bao bọc toàn bộ đầu dò
    head = sim.add_volume("Box", head_name)
    head.mother = "world"
    head.size = [head_x, head_y, head_z]
    head.material = "G4_AIR"
    head.color = [0.2, 0.2, 0.2, 0.1]

    # Tính tọa độ Z cục bộ cho từng lớp (tính từ mặt trước -head_z/2)
    z_cursor = -head_z / 2.0
    z_coll = z_cursor + coll_len / 2.0
    z_cursor += coll_len
    z_cryst = z_cursor + cryst_z / 2.0
    z_cursor += cryst_z
    z_back = z_cursor + back_z / 2.0
    z_cursor += back_z
    z_back_shield = z_cursor + shield_t / 2.0

    # 2. Collimator (Chì + Lỗ không khí lặp lại bằng RepeatParametrised)
    coll_core = sim.add_volume("Box", coll_core_name)
    coll_core.mother = head_name
    coll_core.size = [cryst_x, cryst_y, coll_len]
    coll_core.translation = [0.0, 0.0, z_coll]
    coll_core.material = config.collimator.material
    coll_core.color = [0.4, 0.4, 0.45, 0.8]

    if config.collimator.detailed_holes:
        hole_d = config.collimator.hole_diameter_mm * mm
        septal = config.collimator.septal_thickness_mm * mm
        pitch = hole_d + septal

        # Tính số lỗ vừa khít trong kích thước mặt tinh thể (chừa lề nhỏ)
        nx = max(1, int(np.floor((cryst_x - 2.0 * mm) / pitch)))
        ny = max(1, int(np.floor((cryst_y - 2.0 * mm) / pitch)))

        # Khi test hình học 3D (geometry_only), giới hạn lưới lỗ mẫu 12x12
        # để tránh OpenGL phải vẽ >100.000 lỗ gây giật lag khi xoay chuột
        if config.execution.geometry_only:
            nx = min(nx, 12)
            ny = min(ny, 12)

        # Lỗ hình trụ không khí (Tubs) xuyên suốt chiều dài collimator
        hole = sim.add_volume("Tubs", f"collimator_hole{suffix}")
        hole.mother = coll_core_name
        hole.rmin = 0.0
        hole.rmax = hole_d / 2.0
        hole.dz = coll_len / 2.0
        hole.material = "G4_AIR"

        # Tham số hóa lưới 2D để Geant4 tối ưu hóa bộ nhớ & tốc độ tracking
        hole_param = RepeatParametrisedVolume(
            repeated_volume=hole,
            name=f"collimator_hole_param{suffix}",
        )
        hole_param.linear_repeat = [nx, ny, 1]
        hole_param.translation = [pitch, pitch, 0.0]
        hole_param.start = "auto"
        sim.volume_manager.add_volume(hole_param)

    # 3. Tinh thể nhấp nháy / bán dẫn (Crystal - Sensitive Detector)
    crystal = sim.add_volume("Box", crystal_name)
    crystal.mother = head_name
    crystal.size = [cryst_x, cryst_y, cryst_z]
    crystal.translation = [0.0, 0.0, z_cryst]
    crystal.material = crystal_material
    crystal.color = crystal_color if crystal_color is not None else [0.0, 0.75, 0.9, 0.85]

    # 4. Lớp kính dẫn quang phía sau (Back compartment)
    back_comp = sim.add_volume("Box", f"back_compartment{suffix}")
    back_comp.mother = head_name
    back_comp.size = [cryst_x, cryst_y, back_z]
    back_comp.translation = [0.0, 0.0, z_back]
    back_comp.material = config.shielding.back_material
    back_comp.color = [0.7, 0.85, 0.95, 0.5]

    # 5. Lớp che chắn chì (Lead Shielding): 4 thành bên + 1 mặt sau
    side_z = head_z - shield_t
    side_center_z = -shield_t / 2.0

    # Thành trái & phải (theo trục X)
    for side_name, sign_x in [(f"shield_left{suffix}", -1.0), (f"shield_right{suffix}", 1.0)]:
        wall = sim.add_volume("Box", side_name)
        wall.mother = head_name
        wall.size = [shield_t, cryst_y + 2.0 * shield_t, side_z]
        wall.translation = [sign_x * (cryst_x + shield_t) / 2.0, 0.0, side_center_z]
        wall.material = "G4_Pb"
        wall.color = [0.3, 0.3, 0.35, 0.9]

    # Thành trên & dưới (theo trục Y)
    for side_name, sign_y in [(f"shield_top{suffix}", 1.0), (f"shield_bottom{suffix}", -1.0)]:
        wall = sim.add_volume("Box", side_name)
        wall.mother = head_name
        wall.size = [cryst_x, shield_t, side_z]
        wall.translation = [0.0, sign_y * (cryst_y + shield_t) / 2.0, side_center_z]
        wall.material = "G4_Pb"
        wall.color = [0.3, 0.3, 0.35, 0.9]

    # Thành sau (Back shield)
    back_shield = sim.add_volume("Box", f"shield_back{suffix}")
    back_shield.mother = head_name
    back_shield.size = [head_x, head_y, shield_t]
    back_shield.translation = [0.0, 0.0, z_back_shield]
    back_shield.material = "G4_Pb"
    back_shield.color = [0.3, 0.3, 0.35, 0.9]

    return head


def _compute_orbit_transforms(
    angles_deg: List[float],
    center_radius: float,
) -> Tuple[List[List[float]], List[np.ndarray]]:
    """Tính danh sách translation & rotation cho một đầu dò quay quanh trục Z."""
    translations: List[List[float]] = []
    rotations: List[np.ndarray] = []
    # Phép quay cơ sở: đưa mặt -Z của `spect_head` hướng về tâm khi góc = 0 độ (đầu dò nằm tại +Y)
    base_rot = Rotation.from_euler("x", -90.0, degrees=True)

    for angle_deg in angles_deg:
        rad = np.deg2rad(angle_deg)
        x = center_radius * np.sin(rad)
        y = center_radius * np.cos(rad)
        translations.append([float(x), float(y), 0.0])

        orbit_rot = Rotation.from_euler("z", -angle_deg, degrees=True)
        rot_matrix = (orbit_rot * base_rot).as_matrix()
        rotations.append(rot_matrix)

    return translations, rotations


def _configure_motion(
    sim: gate.Simulation,
    head: Any,
    config: SpectSimulationConfig,
    head2: Optional[Any] = None,
) -> None:
    """
    Cấu hình chuyển động quay của 1 hoặc 2 đầu dò SPECT quanh trục Z (quỹ đạo tròn trong mặt phẳng XY)
    bằng `sim.run_timing_intervals` và `head.add_dynamic_parametrisation`.
    Bán kính quay ROR được tính từ tâm (0,0,0) đến mặt trước của Collimator.
    """
    mm = gate.g4_units.mm
    sec = gate.g4_units.s

    n_proj = max(1, int(config.motion.n_projections))
    t_per_proj = config.motion.time_per_projection_s * sec

    # Chia khoảng thời gian mô phỏng thành N Geant4 runs tương ứng N góc chiếu
    sim.run_timing_intervals = [
        (i * t_per_proj, (i + 1) * t_per_proj) for i in range(n_proj)
    ]

    # Khoảng cách từ tâm (0,0,0) đến tâm hình học của `spect_head`
    ror = config.motion.radius_of_rotation_mm * mm
    head_half_z = head.size[2] / 2.0
    center_radius = ror + head_half_z

    # Tạo danh sách góc chiếu cho đầu dò 1
    if n_proj == 1:
        angles_deg = [config.motion.start_angle_deg]
    else:
        step = (config.motion.end_angle_deg - config.motion.start_angle_deg) / n_proj
        angles_deg = [config.motion.start_angle_deg + i * step for i in range(n_proj)]

    translations, rotations = _compute_orbit_transforms(angles_deg, center_radius)
    head.translation = translations[0]
    head.rotation = rotations[0]
    if n_proj > 1:
        head.add_dynamic_parametrisation(
            translation=translations,
            rotation=rotations,
        )

    # Nếu bật 2 đầu dò: đầu dò 2 lệch một góc `dual_head_angle_deg` (180°, 90°, 45°, ...)
    if head2 is not None:
        offset_deg = float(config.motion.dual_head_angle_deg)
        angles_deg_2 = [a + offset_deg for a in angles_deg]
        t2, r2 = _compute_orbit_transforms(angles_deg_2, center_radius)
        head2.translation = t2[0]
        head2.rotation = r2[0]
        if n_proj > 1:
            head2.add_dynamic_parametrisation(
                translation=t2,
                rotation=r2,
            )


def _get_phantom_sphere_layout(config: SpectSimulationConfig) -> List[Tuple[float, float, float, float]]:
    """Trả về danh sách `(x_mm, y_mm, z_mm, radius_mm)` cho các quả cầu trong Jaszczak hoặc NEMA IEC."""
    ptype = config.phantom.phantom_type
    if ptype == "nema_iec":
        radii = [d / 2.0 for d in config.phantom.nema_sphere_diameters_mm]
        ring_r = min(config.phantom.torso_rx_mm, config.phantom.torso_ry_mm) * 0.52
    else:
        radii = list(config.phantom.jaszczak_sphere_radii_mm)
        ring_r = config.phantom.cylinder_radius_mm * 0.55

    n_spheres = len(radii)
    layout = []
    for idx, r_mm in enumerate(radii):
        angle = 2.0 * np.pi * idx / max(1, n_spheres)
        sx = float(ring_r * np.cos(angle))
        sy = float(ring_r * np.sin(angle))
        layout.append((sx, sy, 0.0, float(r_mm)))
    return layout


def _build_phantom(sim: gate.Simulation, config: SpectSimulationConfig) -> str:
    """
    Xây dựng Phantom theo lựa chọn của người dùng:
      - 'water_cylinder': Hình trụ nước chuẩn
      - 'box_water': Khối hộp nước / PMMA (Slab Phantom)
      - 'elliptical_torso': Phantom thân người (nước + phổi trái/phải + cột sống)
      - 'nema_iec': Phantom NEMA IEC Body (lõi phổi trung tâm + 6 quả cầu chuẩn)
      - 'jaszczak': Hình trụ nước chứa các quả cầu nóng/lạnh kích thước khác nhau
      - 'voxelized': Ảnh CT/MRI (.mhd/.nii hoặc DICOM) kèm bảng ánh xạ HU-to-Material
    Trả về tên volume phantom chính.
    """
    mm = gate.g4_units.mm
    ptype = config.phantom.phantom_type

    if ptype == "voxelized":
        if not config.phantom.voxel_image_path:
            raise ValueError("Chế độ Voxelized Phantom yêu cầu đường dẫn file ảnh (.mhd/.nii).")

        patient = sim.add_volume("Image", "phantom_voxel")
        patient.mother = "world"
        patient.image = config.phantom.voxel_image_path
        patient.material = config.phantom.default_material

        if config.phantom.hu_conversion_mode == "schneider_density":
            default_mat_tbl = Path("example/schneider_calibration/Schneider2000MaterialsTable.txt")
            default_dens_tbl = Path("example/schneider_calibration/Schneider2000DensitiesTable.txt")
            mat_tbl = config.phantom.hu_material_file_path or (
                str(default_mat_tbl) if default_mat_tbl.exists() else ""
            )
            dens_tbl = config.phantom.hu_density_file_path or (
                str(default_dens_tbl) if default_dens_tbl.exists() else ""
            )
            if mat_tbl and dens_tbl and Path(mat_tbl).exists() and Path(dens_tbl).exists():
                gcm3 = gate.g4_units.g_cm3
                tol = max(0.005, float(config.phantom.density_tolerance_gcm3)) * gcm3
                voxel_materials, _ = gate.geometry.materials.HounsfieldUnit_to_material(
                    sim, tol, mat_tbl, dens_tbl
                )
                patient.voxel_materials = voxel_materials
            else:
                patient.voxel_materials = DEFAULT_HU_TO_MATERIAL
        elif config.phantom.hu_conversion_mode == "custom_file" and config.phantom.hu_material_file_path:
            patient.voxel_materials = parse_hu_material_file(
                config.phantom.hu_material_file_path
            )
        else:
            patient.voxel_materials = DEFAULT_HU_TO_MATERIAL
        return "phantom_voxel"

    if ptype == "box_water":
        sx, sy, sz = config.phantom.box_size_xyz_mm
        phantom = sim.add_volume("Box", "phantom_box")
        phantom.mother = "world"
        phantom.size = [sx * mm, sy * mm, sz * mm]
        phantom.material = config.phantom.box_material
        phantom.color = [0.1, 0.55, 0.9, 0.3]
        return "phantom_box"

    if ptype == "elliptical_torso":
        rx = config.phantom.torso_rx_mm * mm
        ry = config.phantom.torso_ry_mm * mm
        lz = config.phantom.torso_length_mm * mm
        phantom = sim.add_volume("Box", "phantom_torso")
        phantom.mother = "world"
        phantom.size = [2.0 * rx, 2.0 * ry, lz]
        phantom.material = "G4_WATER"
        phantom.color = [0.2, 0.6, 0.9, 0.25]

        if config.phantom.torso_include_lungs_spine:
            lung_r = min(rx, ry) * 0.32
            for side_name, sign_x in [("torso_lung_left", -1.0), ("torso_lung_right", 1.0)]:
                lung = sim.add_volume("Tubs", side_name)
                lung.mother = "phantom_torso"
                lung.rmin = 0.0
                lung.rmax = lung_r
                lung.dz = lz * 0.42
                lung.translation = [sign_x * rx * 0.45, ry * 0.08, 0.0]
                lung.material = "G4_LUNG_ICRP"
                lung.color = [0.85, 0.7, 0.7, 0.5]

            spine = sim.add_volume("Tubs", "torso_spine")
            spine.mother = "phantom_torso"
            spine.rmin = 0.0
            spine.rmax = min(rx, ry) * 0.14
            spine.dz = lz * 0.45
            spine.translation = [0.0, -ry * 0.58, 0.0]
            spine.material = "G4_BONE_COMPACT_ICRU"
            spine.color = [0.95, 0.95, 0.85, 0.85]

        return "phantom_torso"

    if ptype == "nema_iec":
        rx = config.phantom.torso_rx_mm * mm
        ry = config.phantom.torso_ry_mm * mm
        lz = config.phantom.torso_length_mm * mm
        phantom = sim.add_volume("Box", "phantom_nema")
        phantom.mother = "world"
        phantom.size = [2.0 * rx, 2.0 * ry, lz]
        phantom.material = "G4_WATER"
        phantom.color = [0.15, 0.55, 0.9, 0.25]

        # Lõi phổi trung tâm chuẩn NEMA IEC
        lung_ins = sim.add_volume("Tubs", "nema_lung_insert")
        lung_ins.mother = "phantom_nema"
        lung_ins.rmin = 0.0
        lung_ins.rmax = min(rx, ry) * 0.20
        lung_ins.dz = lz * 0.45
        lung_ins.translation = [0.0, 0.0, 0.0]
        lung_ins.material = "G4_LUNG_ICRP"
        lung_ins.color = [0.85, 0.75, 0.75, 0.55]

        for idx, (sx, sy, sz, r_mm) in enumerate(_get_phantom_sphere_layout(config)):
            sph = sim.add_volume("Sphere", f"nema_sphere_{idx + 1}")
            sph.mother = "phantom_nema"
            sph.rmax = r_mm * mm
            sph.translation = [sx * mm, sy * mm, sz * mm]
            sph.material = "G4_WATER"
            sph.color = [1.0, 0.3, 0.2, 0.85]
        return "phantom_nema"

    # Với water_cylinder và jaszczak: đều dùng hình trụ nước làm nền
    phantom = sim.add_volume("Tubs", "phantom_cylinder")
    phantom.mother = "world"
    phantom.rmin = 0.0
    phantom.rmax = config.phantom.cylinder_radius_mm * mm
    phantom.dz = (config.phantom.cylinder_length_mm / 2.0) * mm
    phantom.material = "G4_WATER"
    phantom.color = [0.1, 0.5, 0.9, 0.3]

    if ptype == "jaszczak":
        for idx, (sx, sy, sz, r_mm) in enumerate(_get_phantom_sphere_layout(config)):
            sph = sim.add_volume("Sphere", f"jaszczak_sphere_{idx + 1}")
            sph.mother = "phantom_cylinder"
            sph.rmax = r_mm * mm
            sph.translation = [sx * mm, sy * mm, sz * mm]
            # Xen kẽ cầu lạnh (Acrylic/PMMA) và cầu nước (nóng nếu gắn nguồn)
            sph.material = "G4_PLEXIGLASS" if idx % 2 == 0 else "G4_WATER"
            sph.color = [1.0, 0.3, 0.2, 0.8] if idx % 2 != 0 else [0.2, 0.2, 0.8, 0.8]

    return "phantom_cylinder"


def _attach_angular_acceptance(src: Any, config: SpectSimulationConfig) -> None:
    if config.execution.enable_angular_acceptance:
        target_vols = ["spect_head", "spect_head_2"] if config.motion.dual_head else ["spect_head"]
        src.direction.angular_acceptance.policy = "Rejection"
        src.direction.angular_acceptance.skip_policy = "ZeroEnergy"
        src.direction.angular_acceptance.target_volumes = target_vols
        src.direction.angular_acceptance.enable_intersection_check = True


def _build_source(
    sim: gate.Simulation,
    config: SpectSimulationConfig,
    phantom_name: str,
) -> None:
    """
    Cấu hình nguồn phóng xạ (Tc-99m, I-131, Lu-177) với phân bố:
      - 'point', 'sphere', 'cylinder', 'box', 'multi_sphere', hoặc 'voxelized'
    """
    mm = gate.g4_units.mm
    keV = gate.g4_units.keV
    Bq = gate.g4_units.Bq
    MBq = 1e6 * Bq

    iso_info = ISOTOPE_PRESETS.get(config.source.isotope)
    if not iso_info:
        raise ValueError(f"Đồng vị không được hỗ trợ: {config.source.isotope}")

    energy_keV = iso_info["energy_keV"]
    dist = config.source.distribution

    if dist == "voxelized":
        if not config.source.voxel_source_path:
            raise ValueError("Chế độ Voxelized Source yêu cầu đường dẫn file ảnh hoạt độ.")
        src = sim.add_source("VoxelSource", "spect_source")
        src.attached_to = phantom_name
        src.image = config.source.voxel_source_path
        src.particle = "gamma"
        src.activity = config.source.activity_mbq * MBq
        src.energy.type = "mono"
        src.energy.mono = energy_keV * keV
        src.direction.type = "iso"

        # Căn chỉnh tâm giữa ảnh CT phantom và ảnh hoạt độ nguồn nếu cùng hệ lưới
        if config.phantom.phantom_type == "voxelized" and config.phantom.voxel_image_path:
            src.position.translation = gate.image.get_translation_between_images_center(
                config.phantom.voxel_image_path, config.source.voxel_source_path
            )
        return

    if dist == "multi_sphere":
        layout = _get_phantom_sphere_layout(config)
        if not layout:
            layout = [(0.0, 0.0, 0.0, config.source.sphere_radius_mm)]
        act_each = (config.source.activity_mbq / len(layout)) * MBq
        for idx, (sx, sy, sz, r_mm) in enumerate(layout):
            src = sim.add_source("GenericSource", f"spect_source_sph_{idx + 1}")
            src.attached_to = phantom_name
            src.particle = "gamma"
            src.activity = act_each
            src.energy.type = "mono"
            src.energy.mono = energy_keV * keV
            src.direction.type = "iso"
            src.position.type = "sphere"
            src.position.radius = r_mm * mm
            src.position.translation = [sx * mm, sy * mm, sz * mm]
            _attach_angular_acceptance(src, config)

        if config.source.background_activity_mbq > 0.0:
            bg = sim.add_source("GenericSource", "spect_source_bg")
            bg.attached_to = phantom_name
            bg.particle = "gamma"
            bg.activity = config.source.background_activity_mbq * MBq
            bg.energy.type = "mono"
            bg.energy.mono = energy_keV * keV
            bg.direction.type = "iso"
            if config.phantom.phantom_type in ("nema_iec", "elliptical_torso"):
                bg.position.type = "box"
                bg.position.size = [
                    2.0 * config.phantom.torso_rx_mm * mm,
                    2.0 * config.phantom.torso_ry_mm * mm,
                    config.phantom.torso_length_mm * mm,
                ]
            elif config.phantom.phantom_type == "box_water":
                bx, by, bz = config.phantom.box_size_xyz_mm
                bg.position.type = "box"
                bg.position.size = [bx * mm, by * mm, bz * mm]
            else:
                bg.position.type = "cylinder"
                bg.position.radius = config.phantom.cylinder_radius_mm * mm
                bg.position.dz = (config.phantom.cylinder_length_mm / 2.0) * mm
            _attach_angular_acceptance(bg, config)
        return

    # GenericSource cho point, sphere, cylinder, box
    src = sim.add_source("GenericSource", "spect_source")
    src.attached_to = config.source.attached_to
    src.particle = "gamma"
    src.activity = config.source.activity_mbq * MBq
    src.energy.type = "mono"
    src.energy.mono = energy_keV * keV
    src.direction.type = "iso"

    pos = [p * mm for p in config.source.position_xyz_mm]
    src.position.translation = pos

    if dist == "point":
        src.position.type = "point"
    elif dist == "sphere":
        src.position.type = "sphere"
        src.position.radius = config.source.sphere_radius_mm * mm
    elif dist == "cylinder":
        src.position.type = "cylinder"
        src.position.radius = config.phantom.cylinder_radius_mm * mm if config.source.source_cyl_radius_mm <= 0 else config.source.source_cyl_radius_mm * mm
        src.position.dz = (config.source.source_cyl_length_mm / 2.0) * mm
    elif dist == "box":
        sx, sy, sz = config.source.source_box_xyz_mm
        src.position.type = "box"
        src.position.size = [sx * mm, sy * mm, sz * mm]
    else:
        raise ValueError(f"Loại phân bố nguồn không hợp lệ: {dist}")

    _attach_angular_acceptance(src, config)


def _configure_physics(sim: gate.Simulation, config: SpectSimulationConfig) -> None:
    """
    Thiết lập danh sách vật lý (Physics List) và ngưỡng cắt (Production cuts)
    cho Gamma và Electron nhằm cân bằng độ chính xác và tốc độ mô phỏng.
    """
    mm = gate.g4_units.mm
    sim.physics_manager.physics_list_name = config.physics.physics_list
    sim.physics_manager.set_production_cut(
        "world", "gamma", config.physics.gamma_cut_mm * mm
    )
    sim.physics_manager.set_production_cut(
        "world", "electron", config.physics.electron_cut_mm * mm
    )
    sim.physics_manager.set_production_cut(
        "world", "positron", config.physics.positron_cut_mm * mm
    )
    sim.physics_manager.set_production_cut(
        "crystal", "all", config.physics.crystal_cut_mm * mm
    )
    if config.motion.dual_head:
        sim.physics_manager.set_production_cut(
            "crystal_2", "all", config.physics.crystal_cut_mm * mm
        )
    sim.physics_manager.enable_decay = config.physics.enable_decay


def _attach_digitizer_chain(
    sim: gate.Simulation,
    config: SpectSimulationConfig,
    output_dir: Path,
    crystal_name: str,
    actor_suffix: str,
    file_suffix: str,
) -> Dict[str, str]:
    """
    Gắn một chuỗi số hóa tín hiệu (Digitizer Chain) lên một tinh thể (`crystal` hoặc `crystal_2`).
    """
    mm = gate.g4_units.mm
    keV = gate.g4_units.keV
    us = 1e-6 * gate.g4_units.s

    prefix = (config.execution.output_prefix or "spect").strip() or "spect"
    base_prefix = f"{prefix}{file_suffix}"
    hits_root_name = f"{base_prefix}_hits.root"
    singles_root_name = f"{base_prefix}_singles_blurred.root"
    proj_mhd_name = f"{base_prefix}_projections.mhd"

    hits_root_path = str(output_dir / hits_root_name)
    proj_mhd_path = str(output_dir / f"{base_prefix}_projections_counts.mhd")

    hits_actor_name = f"Hits{actor_suffix}"
    singles_actor_name = f"Singles{actor_suffix}"
    eff_actor_name = f"Efficiency{actor_suffix}"
    dt_actor_name = f"DeadTime{actor_suffix}"
    eb_actor_name = f"EnergyBlur{actor_suffix}"
    sb_actor_name = f"SpatialBlur{actor_suffix}"
    ew_actor_name = f"EnergyWindows{actor_suffix}"
    proj_actor_name = f"Projection{actor_suffix}"

    # 1. Thu thập Hits
    hc = sim.add_actor("DigitizerHitsCollectionActor", hits_actor_name)
    hc.attached_to = crystal_name
    hc.attributes = [
        "PostPosition",
        "TotalEnergyDeposit",
        "GlobalTime",
        "PreStepUniqueVolumeID",
    ]
    if config.digitizer.save_root_hits:
        hc.output_filename = hits_root_name

    # 2. Cộng dồn Hits -> Singles
    adder = sim.add_actor("DigitizerAdderActor", singles_actor_name)
    adder.attached_to = crystal_name
    adder.input_digi_collection = hits_actor_name
    adder.policy = config.digitizer.adder_policy
    last_collection = singles_actor_name

    # 2b. Hiệu suất thu nhận (Detection Efficiency) nếu < 1.0
    if config.digitizer.detection_efficiency < 1.0:
        eff = sim.add_actor("DigitizerEfficiencyActor", eff_actor_name)
        eff.attached_to = crystal_name
        eff.input_digi_collection = last_collection
        eff.efficiency = config.digitizer.detection_efficiency
        last_collection = eff_actor_name

    # 2c. Thời gian chết (Dead Time) nếu > 0 us
    if config.digitizer.dead_time_us > 0.0:
        dt = sim.add_actor("DigitizerDeadTimeActor", dt_actor_name)
        dt.attached_to = crystal_name
        dt.input_digi_collection = last_collection
        dt.dead_time = config.digitizer.dead_time_us * us
        dt.policy = config.digitizer.dead_time_policy
        last_collection = dt_actor_name

    # 3. Làm mờ năng lượng (Energy Resolution)
    eb = sim.add_actor("DigitizerBlurringActor", eb_actor_name)
    eb.attached_to = crystal_name
    eb.input_digi_collection = last_collection
    eb.blur_attribute = "TotalEnergyDeposit"
    eb.blur_method = config.digitizer.energy_blur_method
    eb.blur_resolution = config.digitizer.energy_resolution_pct / 100.0
    eb.blur_reference_value = config.digitizer.energy_ref_keV * keV
    if config.digitizer.save_root_hits:
        eb.output_filename = singles_root_name
    last_collection = eb_actor_name

    # 4. Làm mờ không gian (Spatial Resolution FWHM)
    sb = sim.add_actor("DigitizerSpatialBlurringActor", sb_actor_name)
    sb.attached_to = crystal_name
    sb.input_digi_collection = last_collection
    sb.blur_attribute = "PostPosition"
    sb.blur_fwhm = config.digitizer.spatial_blur_fwhm_mm * mm
    sb.keep_in_solid_limits = True
    sb.use_truncated_Gaussian = config.digitizer.use_truncated_gaussian

    # 5. Phân chia cửa sổ năng lượng (tên channel phải duy nhất giữa các đầu dò)
    channels = [
        {
            "name": f"scatter{actor_suffix}",
            "min": config.digitizer.scatter_min_keV * keV,
            "max": config.digitizer.scatter_max_keV * keV,
        },
        {
            "name": f"photopeak{actor_suffix}",
            "min": config.digitizer.photopeak_min_keV * keV,
            "max": config.digitizer.photopeak_max_keV * keV,
        },
    ]
    if config.digitizer.enable_upper_scatter:
        channels.append(
            {
                "name": f"upper_scatter{actor_suffix}",
                "min": config.digitizer.upper_scatter_min_keV * keV,
                "max": config.digitizer.upper_scatter_max_keV * keV,
            }
        )

    ew = sim.add_actor("DigitizerEnergyWindowsActor", ew_actor_name)
    ew.attached_to = crystal_name
    ew.input_digi_collection = sb_actor_name
    ew.channels = channels

    # 6. Tạo ảnh chiếu 2D / Sinogram (.mhd)
    proj = sim.add_actor("DigitizerProjectionActor", proj_actor_name)
    proj.attached_to = crystal_name
    proj.input_digi_collections = [c["name"] for c in channels]
    proj.size = list(config.digitizer.matrix_size_xy)
    proj.spacing = [
        config.digitizer.pixel_spacing_mm[0] * mm,
        config.digitizer.pixel_spacing_mm[1] * mm,
    ]
    proj.write_to_disk = True
    proj.output_filename = proj_mhd_name

    return {
        "projection_mhd": proj_mhd_path,
        "hits_root": hits_root_path if config.digitizer.save_root_hits else "",
        "singles_blurred_root": (
            str(output_dir / singles_root_name)
            if config.digitizer.save_root_hits
            else ""
        ),
    }


def _configure_digitizer(
    sim: gate.Simulation,
    config: SpectSimulationConfig,
    output_dir: Path,
) -> Dict[str, str]:
    """
    Xây dựng chuỗi số hóa tín hiệu (Digitizer Chain) chuẩn GATE 10 trên tinh thể `crystal`
    (và `crystal_2` nếu bật chế độ Dual-Head SPECT).
    """
    paths = _attach_digitizer_chain(
        sim=sim,
        config=config,
        output_dir=output_dir,
        crystal_name="crystal",
        actor_suffix="",
        file_suffix="",
    )
    if config.motion.dual_head:
        paths_h2 = _attach_digitizer_chain(
            sim=sim,
            config=config,
            output_dir=output_dir,
            crystal_name="crystal_2",
            actor_suffix="_2",
            file_suffix="_head2",
        )
        paths["projection_mhd_head2"] = paths_h2["projection_mhd"]
        paths["hits_root_head2"] = paths_h2["hits_root"]
        paths["singles_blurred_root_head2"] = paths_h2["singles_blurred_root"]
    return paths


def _configure_dosimetry(
    sim: gate.Simulation,
    config: SpectSimulationConfig,
    phantom_name: str,
    output_dir: Path,
) -> Dict[str, str]:
    """
    Gắn `DoseActor` lên phantom để tính phân bố liều hấp thụ 3D (Gy) và sai số thống kê.
    """
    mm = gate.g4_units.mm
    prefix = (config.execution.output_prefix or "spect").strip() or "spect"

    dose = sim.add_actor("DoseActor", "Dose")
    dose.attached_to = phantom_name
    dose.hit_type = "random"
    dose.score_in = config.dosimetry.score_in
    dose.dose.active = True
    dose.edep.active = True
    dose.dose_uncertainty.active = bool(config.dosimetry.compute_uncertainty)
    dose.output_filename = f"{prefix}_dosimetry.mhd"

    ptype = config.phantom.phantom_type
    if ptype == "voxelized" and config.phantom.voxel_image_path and config.dosimetry.match_ct_grid:
        import SimpleITK as sitk

        ct_reader = sitk.ImageFileReader()
        ct_reader.SetFileName(str(config.phantom.voxel_image_path))
        ct_reader.ReadImageInformation()
        ct_size = ct_reader.GetSize()
        ct_spacing = ct_reader.GetSpacing()
        ds = max(1, int(config.dosimetry.ct_downsample_factor))
        dose.size = [max(1, int(s // ds)) for s in ct_size]
        dose.spacing = [float(sp * ds) * mm for sp in ct_spacing]
        dose.output_coordinate_system = "attached_to_image"
    else:
        nx, ny, nz = [max(4, int(v)) for v in config.dosimetry.grid_size_xyz]
        if ptype == "box_water":
            bx, by, bz = config.phantom.box_size_xyz_mm
        elif ptype in ("elliptical_torso", "nema_iec"):
            bx = 2.0 * config.phantom.torso_rx_mm
            by = 2.0 * config.phantom.torso_ry_mm
            bz = config.phantom.torso_length_mm
        else:
            bx = 2.0 * config.phantom.cylinder_radius_mm
            by = 2.0 * config.phantom.cylinder_radius_mm
            bz = config.phantom.cylinder_length_mm
        dose.size = [nx, ny, nz]
        dose.spacing = [(bx / nx) * mm, (by / ny) * mm, (bz / nz) * mm]
        dose.output_coordinate_system = "local"

    return {
        "dose_mhd": str(output_dir / f"{prefix}_dosimetry_dose.mhd"),
        "edep_mhd": str(output_dir / f"{prefix}_dosimetry_edep.mhd"),
        "dose_uncertainty_mhd": (
            str(output_dir / f"{prefix}_dosimetry_dose_uncertainty.mhd")
            if config.dosimetry.compute_uncertainty
            else ""
        ),
    }


def build_simulation(config: SpectSimulationConfig) -> Tuple[gate.Simulation, Dict[str, str]]:
    """
    Khởi tạo và lắp ráp hoàn chỉnh đối tượng `gate.Simulation` từ `SpectSimulationConfig`.
    Trả về `(sim, output_paths)`.
    """
    mm = gate.g4_units.mm
    output_dir = Path(config.execution.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sim = gate.Simulation()
    sim.output_dir = str(output_dir.resolve())

    # Tùy chọn thực thi & hiển thị 3D
    sim.number_of_threads = max(1, int(config.execution.number_of_threads))
    sim.visu = config.execution.visu
    sim.visu_type = config.execution.visu_type
    sim.check_volumes_overlap = config.execution.check_volumes_overlap
    sim.progress_bar = config.execution.progress_bar
    sim.random_engine = config.execution.random_engine

    seed_mode = config.execution.random_seed_mode
    if seed_mode == "auto":
        sim.random_seed = "auto"
    elif seed_mode == "time":
        sim.random_seed = int(time.time())
    else:
        sim.random_seed = int(config.execution.random_seed if config.execution.random_seed is not None else 42)

    # Khi bật Visualisation, giới hạn số lượng hạt/hoạt độ nhỏ để kiểm tra hình học nhanh
    if sim.visu:
        sim.number_of_threads = 1

    # 1. Thiết lập World
    sim.world.size = [s * mm for s in config.world.size_xyz_mm]
    sim.world.material = config.world.material

    # 2. Vật liệu tùy chỉnh & Đầu dò SPECT (1 hoặc 2 đầu dò)
    crystal_mat = _ensure_custom_materials(sim, config)
    head = _build_spect_head(sim, config, crystal_mat)
    head2 = (
        _build_spect_head(sim, config, crystal_mat, suffix="_2", crystal_color=[0.1, 0.85, 0.65, 0.85])
        if config.motion.dual_head
        else None
    )

    # 3. Quỹ đạo chuyển động quay
    _configure_motion(sim, head, config, head2=head2)

    # 4. Phantom & Nguồn phóng xạ
    phantom_name = _build_phantom(sim, config)
    if not config.execution.geometry_only:
        _build_source(sim, config, phantom_name)

    # 5. Vật lý & Chuỗi số hóa tín hiệu
    _configure_physics(sim, config)
    if config.execution.geometry_only:
        output_paths: Dict[str, str] = {}
    else:
        # Variance Reduction: Free Flight & Scatter Splitting yêu cầu tắt GenericProcess của Geant4
        if config.execution.enable_free_flight or config.execution.enable_scatter_splitting:
            sim.g4_commands_before_init.append("/process/em/UseGeneralProcess false")

        if config.execution.enable_free_flight:
            ff = sim.add_actor("GammaFreeFlightActor", "GammaFreeFlight")
            ff.attached_to = "world"

        if config.execution.enable_scatter_splitting:
            ss = sim.add_actor("ScatterSplittingFreeFlightActor", "ScatterSplitting")
            ss.attached_to = phantom_name
            ss.compton_splitting_factor = int(config.execution.compton_splitting_factor)
            ss.angular_acceptance.policy = "Rejection"
            ss.angular_acceptance.skip_policy = "SkipEvents"
            ss.angular_acceptance.target_volumes = (
                ["spect_head", "spect_head_2"] if config.motion.dual_head else ["spect_head"]
            )
            ss.angular_acceptance.enable_intersection_check = True

        output_paths = _configure_digitizer(sim, config, output_dir)

        if config.dosimetry.enable_dose_actor:
            dose_paths = _configure_dosimetry(sim, config, phantom_name, output_dir)
            output_paths.update(dose_paths)

        # Thêm StatsActor để thống kê tổng số sự kiện và tốc độ mô phỏng
        stats = sim.add_actor("SimulationStatisticsActor", "Stats")
        stats.track_types_flag = True
        stats.output_filename = "simulation_stats.txt"
        output_paths["stats_txt"] = str(output_dir / "simulation_stats.txt")

    return sim, output_paths


def run_simulation(config: SpectSimulationConfig) -> Dict[str, Any]:
    """
    Xây dựng và chạy mô phỏng GATE 10, trả về đường dẫn các file kết quả đầu ra.
    """
    sim, output_paths = build_simulation(config)
    sim.run()
    return {
        "status": "completed",
        "output_paths": output_paths,
    }
