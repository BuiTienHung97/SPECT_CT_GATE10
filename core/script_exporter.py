"""
Xuất cấu hình `SpectSimulationConfig` thành một file Python GATE 10 độc lập (standalone .py)
để người dùng có thể tải về và chạy trực tiếp trên máy chủ HPC / Cluster.
"""

from dataclasses import asdict
import json
from core.config_models import SpectSimulationConfig


def export_standalone_script(config: SpectSimulationConfig) -> str:
    """
    Sinh mã nguồn Python độc lập sử dụng `opengate` (GATE 10) từ cấu hình hiện tại.
    """
    cfg_json = json.dumps(asdict(config), indent=4, ensure_ascii=False)

    script = f'''#!/usr/bin/env python3
"""
Standalone GATE 10 (opengate) SPECT Simulation Script
Được xuất tự động từ ứng dụng SPECT-CT GATE 10 Simulator.
Chạy trực tiếp trên Linux/macOS/HPC bằng lệnh:
    python spect_simulation_standalone.py
"""

import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
import opengate as gate
from opengate.geometry.volumes import RepeatParametrisedVolume

CONFIG_DATA = json.loads("""{cfg_json}""")


def main():
    mm = gate.g4_units.mm
    keV = gate.g4_units.keV
    Bq = gate.g4_units.Bq
    MBq = 1e6 * Bq
    sec = gate.g4_units.s
    g_cm3 = gate.g4_units.g / gate.g4_units.cm3

    output_dir = Path(CONFIG_DATA["execution"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    sim = gate.Simulation()
    sim.output_dir = str(output_dir.resolve())
    sim.number_of_threads = max(1, int(CONFIG_DATA["execution"]["number_of_threads"]))
    sim.visu = bool(CONFIG_DATA["execution"]["visu"])
    sim.visu_type = CONFIG_DATA["execution"]["visu_type"]
    sim.check_volumes_overlap = bool(CONFIG_DATA["execution"].get("check_volumes_overlap", True))
    sim.progress_bar = bool(CONFIG_DATA["execution"].get("progress_bar", True))
    sim.random_engine = CONFIG_DATA["execution"].get("random_engine", "MixMaxRng")
    seed_mode = CONFIG_DATA["execution"].get("random_seed_mode", "auto")
    if seed_mode == "auto":
        sim.random_seed = "auto"
    elif seed_mode == "time":
        sim.random_seed = int(time.time())
    else:
        sim.random_seed = int(CONFIG_DATA["execution"].get("random_seed") or 42)
    if sim.visu:
        sim.number_of_threads = 1

    # 1. World
    sim.world.size = [s * mm for s in CONFIG_DATA["world"]["size_xyz_mm"]]
    sim.world.material = CONFIG_DATA["world"]["material"]

    # 2. Vật liệu tinh thể
    cryst_cfg = CONFIG_DATA["crystal"]
    if cryst_cfg["material"] == "CZT":
        sim.volume_manager.material_database.add_material_weights(
            "CZT", ["Cd", "Zn", "Te"], [0.45, 0.05, 0.50], 5.78 * g_cm3
        )
        crystal_mat = "CZT"
    else:
        crystal_mat = "G4_SODIUM_IODIDE"

    # 3. Đầu dò SPECT (SPECT Head)
    coll_cfg = CONFIG_DATA["collimator"]
    sh_cfg = CONFIG_DATA["shielding"]

    coll_len = coll_cfg["hole_length_mm"] * mm
    cryst_x = cryst_cfg["size_x_mm"] * mm
    cryst_y = cryst_cfg["size_y_mm"] * mm
    cryst_z = cryst_cfg["thickness_z_mm"] * mm
    back_z = sh_cfg["back_compartment_mm"] * mm
    shield_t = sh_cfg["lead_thickness_mm"] * mm

    head_x = cryst_x + 2.0 * shield_t
    head_y = cryst_y + 2.0 * shield_t
    head_z = coll_len + cryst_z + back_z + shield_t

    z_cursor = -head_z / 2.0
    z_coll = z_cursor + coll_len / 2.0
    z_cursor += coll_len
    z_cryst = z_cursor + cryst_z / 2.0
    z_cursor += cryst_z
    z_back = z_cursor + back_z / 2.0
    z_cursor += back_z
    z_back_shield = z_cursor + shield_t / 2.0

    def _create_head(suffix=""):
        head_name = f"spect_head{{suffix}}"
        coll_name = f"collimator_core{{suffix}}"
        head_vol = sim.add_volume("Box", head_name)
        head_vol.mother = "world"
        head_vol.size = [head_x, head_y, head_z]
        head_vol.material = "G4_AIR"

        coll_core = sim.add_volume("Box", coll_name)
        coll_core.mother = head_name
        coll_core.size = [cryst_x, cryst_y, coll_len]
        coll_core.translation = [0.0, 0.0, z_coll]
        coll_core.material = coll_cfg["material"]

        if coll_cfg["detailed_holes"]:
            hole_d = coll_cfg["hole_diameter_mm"] * mm
            septal = coll_cfg["septal_thickness_mm"] * mm
            pitch = hole_d + septal
            nx = max(1, int(np.floor((cryst_x - 2.0 * mm) / pitch)))
            ny = max(1, int(np.floor((cryst_y - 2.0 * mm) / pitch)))

            hole = sim.add_volume("Tubs", f"collimator_hole{{suffix}}")
            hole.mother = coll_name
            hole.rmin = 0.0
            hole.rmax = hole_d / 2.0
            hole.dz = coll_len / 2.0
            hole.material = "G4_AIR"

            hole_param = RepeatParametrisedVolume(
                repeated_volume=hole,
                name=f"collimator_hole_param{{suffix}}",
            )
            hole_param.linear_repeat = [nx, ny, 1]
            hole_param.translation = [pitch, pitch, 0.0]
            hole_param.start = "auto"
            sim.volume_manager.add_volume(hole_param)

        crystal = sim.add_volume("Box", f"crystal{{suffix}}")
        crystal.mother = head_name
        crystal.size = [cryst_x, cryst_y, cryst_z]
        crystal.translation = [0.0, 0.0, z_cryst]
        crystal.material = crystal_mat

        back_comp = sim.add_volume("Box", f"back_compartment{{suffix}}")
        back_comp.mother = head_name
        back_comp.size = [cryst_x, cryst_y, back_z]
        back_comp.translation = [0.0, 0.0, z_back]
        back_comp.material = sh_cfg["back_material"]

        side_z = head_z - shield_t
        side_center_z = -shield_t / 2.0
        for sname, sx in [(f"shield_left{{suffix}}", -1.0), (f"shield_right{{suffix}}", 1.0)]:
            w = sim.add_volume("Box", sname)
            w.mother = head_name
            w.size = [shield_t, cryst_y + 2.0 * shield_t, side_z]
            w.translation = [sx * (cryst_x + shield_t) / 2.0, 0.0, side_center_z]
            w.material = "G4_Pb"

        for sname, sy in [(f"shield_top{{suffix}}", 1.0), (f"shield_bottom{{suffix}}", -1.0)]:
            w = sim.add_volume("Box", sname)
            w.mother = head_name
            w.size = [cryst_x, shield_t, side_z]
            w.translation = [0.0, sy * (cryst_y + shield_t) / 2.0, side_center_z]
            w.material = "G4_Pb"

        back_shield = sim.add_volume("Box", f"shield_back{{suffix}}")
        back_shield.mother = head_name
        back_shield.size = [head_x, head_y, shield_t]
        back_shield.translation = [0.0, 0.0, z_back_shield]
        back_shield.material = "G4_Pb"
        return head_vol

    mot = CONFIG_DATA["motion"]
    dual_head = bool(mot.get("dual_head", False))
    dual_head_angle = float(mot.get("dual_head_angle_deg", 180.0))

    head = _create_head("")
    head2 = _create_head("_2") if dual_head else None

    # 4. Chuyển động quay (Motion)
    n_proj = max(1, int(mot["n_projections"]))
    t_per_proj = mot["time_per_projection_s"] * sec
    sim.run_timing_intervals = [(i * t_per_proj, (i + 1) * t_per_proj) for i in range(n_proj)]

    ror = mot["radius_of_rotation_mm"] * mm
    center_radius = ror + head_z / 2.0
    if n_proj == 1:
        angles = [mot["start_angle_deg"]]
    else:
        step = (mot["end_angle_deg"] - mot["start_angle_deg"]) / n_proj
        angles = [mot["start_angle_deg"] + i * step for i in range(n_proj)]

    base_rot = Rotation.from_euler("x", -90.0, degrees=True)

    def _apply_motion(head_vol, ang_list):
        translations, rotations = [], []
        for ang in ang_list:
            rad = np.deg2rad(ang)
            translations.append([float(center_radius * np.sin(rad)), float(center_radius * np.cos(rad)), 0.0])
            rotations.append((Rotation.from_euler("z", -ang, degrees=True) * base_rot).as_matrix())
        head_vol.translation = translations[0]
        head_vol.rotation = rotations[0]
        if n_proj > 1:
            head_vol.add_dynamic_parametrisation(translation=translations, rotation=rotations)

    _apply_motion(head, angles)
    if head2 is not None:
        _apply_motion(head2, [a + dual_head_angle for a in angles])

    # 5. Phantom
    ph_cfg = CONFIG_DATA["phantom"]
    if ph_cfg["phantom_type"] == "voxelized":
        phantom = sim.add_volume("Image", "phantom_voxel")
        phantom.mother = "world"
        phantom.image = ph_cfg["voxel_image_path"]
        phantom.material = ph_cfg["default_material"]
        phantom.voxel_materials = [
            [-2000, -950, "G4_AIR"],
            [-950, -150, "G4_LUNG_ICRP"],
            [-150, -20, "G4_ADIPOSE_TISSUE_ICRP"],
            [-20, 120, "G4_TISSUE_SOFT_ICRP"],
            [120, 500, "G4_B-100_BONE"],
            [500, 6000, "G4_BONE_COMPACT_ICRU"],
        ]
        phantom_name = "phantom_voxel"
    else:
        phantom = sim.add_volume("Tubs", "phantom_cylinder")
        phantom.mother = "world"
        phantom.rmin = 0.0
        phantom.rmax = ph_cfg["cylinder_radius_mm"] * mm
        phantom.dz = (ph_cfg["cylinder_length_mm"] / 2.0) * mm
        phantom.material = "G4_WATER"
        phantom_name = "phantom_cylinder"

    # 6. Nguồn phóng xạ
    src_cfg = CONFIG_DATA["source"]
    iso_energies = {{"Tc-99m": 140.5, "I-131": 364.5, "Lu-177": 208.4}}
    energy_keV = iso_energies[src_cfg["isotope"]]

    if src_cfg["distribution"] == "voxelized":
        src = sim.add_source("VoxelSource", "spect_source")
        src.attached_to = phantom_name
        src.image = src_cfg["voxel_source_path"]
    else:
        src = sim.add_source("GenericSource", "spect_source")
        src.attached_to = src_cfg["attached_to"]
        src.position.translation = [p * mm for p in src_cfg["position_xyz_mm"]]
        src.position.type = src_cfg["distribution"]
        if src_cfg["distribution"] == "sphere":
            src.position.radius = src_cfg["sphere_radius_mm"] * mm

    src.particle = "gamma"
    src.activity = src_cfg["activity_mbq"] * MBq
    src.energy.type = "mono"
    src.energy.mono = energy_keV * keV
    src.direction.type = "iso"
    target_vols = ["spect_head", "spect_head_2"] if dual_head else ["spect_head"]
    if CONFIG_DATA["execution"].get("enable_angular_acceptance", False) and src_cfg["distribution"] != "voxelized":
        src.direction.angular_acceptance.policy = "Rejection"
        src.direction.angular_acceptance.skip_policy = "ZeroEnergy"
        src.direction.angular_acceptance.target_volumes = target_vols
        src.direction.angular_acceptance.enable_intersection_check = True

    # 7. Vật lý
    phys = CONFIG_DATA["physics"]
    sim.physics_manager.physics_list_name = phys["physics_list"]
    sim.physics_manager.set_production_cut("world", "gamma", phys["gamma_cut_mm"] * mm)
    sim.physics_manager.set_production_cut("world", "electron", phys["electron_cut_mm"] * mm)
    sim.physics_manager.set_production_cut("world", "positron", phys.get("positron_cut_mm", 1.0) * mm)
    sim.physics_manager.set_production_cut("crystal", "all", phys.get("crystal_cut_mm", 0.1) * mm)
    if dual_head:
        sim.physics_manager.set_production_cut("crystal_2", "all", phys.get("crystal_cut_mm", 0.1) * mm)
    sim.physics_manager.enable_decay = bool(phys.get("enable_decay", False))

    ex_cfg = CONFIG_DATA["execution"]
    if ex_cfg.get("enable_free_flight") or ex_cfg.get("enable_scatter_splitting"):
        sim.g4_commands_before_init.append("/process/em/UseGeneralProcess false")
    if ex_cfg.get("enable_free_flight"):
        ff = sim.add_actor("GammaFreeFlightActor", "GammaFreeFlight")
        ff.attached_to = "world"
    if ex_cfg.get("enable_scatter_splitting"):
        ss = sim.add_actor("ScatterSplittingFreeFlightActor", "ScatterSplitting")
        ss.attached_to = phantom_name
        ss.compton_splitting_factor = int(ex_cfg.get("compton_splitting_factor", 10))
        ss.angular_acceptance.policy = "Rejection"
        ss.angular_acceptance.skip_policy = "SkipEvents"
        ss.angular_acceptance.target_volumes = target_vols
        ss.angular_acceptance.enable_intersection_check = True

    # 8. Chuỗi số hóa (Digitizer)
    dig = CONFIG_DATA["digitizer"]
    us = 1e-6 * sec

    def _attach_digitizer(crystal_name, actor_suffix="", file_suffix=""):
        hc = sim.add_actor("DigitizerHitsCollectionActor", f"Hits{{actor_suffix}}")
        hc.attached_to = crystal_name
        hc.attributes = ["PostPosition", "TotalEnergyDeposit", "GlobalTime", "PreStepUniqueVolumeID"]
        if dig["save_root_hits"]:
            hc.output_filename = f"spect{{file_suffix}}_hits.root"

        adder = sim.add_actor("DigitizerAdderActor", f"Singles{{actor_suffix}}")
        adder.attached_to = crystal_name
        adder.input_digi_collection = f"Hits{{actor_suffix}}"
        adder.policy = dig.get("adder_policy", "EnergyWeightedCentroidPosition")
        last_col = f"Singles{{actor_suffix}}"

        if dig.get("detection_efficiency", 1.0) < 1.0:
            eff = sim.add_actor("DigitizerEfficiencyActor", f"Efficiency{{actor_suffix}}")
            eff.attached_to = crystal_name
            eff.input_digi_collection = last_col
            eff.efficiency = dig["detection_efficiency"]
            last_col = f"Efficiency{{actor_suffix}}"

        if dig.get("dead_time_us", 0.0) > 0.0:
            dt = sim.add_actor("DigitizerDeadTimeActor", f"DeadTime{{actor_suffix}}")
            dt.attached_to = crystal_name
            dt.input_digi_collection = last_col
            dt.dead_time = dig["dead_time_us"] * us
            dt.policy = dig.get("dead_time_policy", "NonParalyzable")
            last_col = f"DeadTime{{actor_suffix}}"

        eb = sim.add_actor("DigitizerBlurringActor", f"EnergyBlur{{actor_suffix}}")
        eb.attached_to = crystal_name
        eb.input_digi_collection = last_col
        eb.blur_attribute = "TotalEnergyDeposit"
        eb.blur_method = dig.get("energy_blur_method", "InverseSquare")
        eb.blur_resolution = dig["energy_resolution_pct"] / 100.0
        eb.blur_reference_value = dig["energy_ref_keV"] * keV
        if dig["save_root_hits"]:
            eb.output_filename = f"spect{{file_suffix}}_singles_blurred.root"

        sb = sim.add_actor("DigitizerSpatialBlurringActor", f"SpatialBlur{{actor_suffix}}")
        sb.attached_to = crystal_name
        sb.input_digi_collection = f"EnergyBlur{{actor_suffix}}"
        sb.blur_attribute = "PostPosition"
        sb.blur_fwhm = dig["spatial_blur_fwhm_mm"] * mm
        sb.keep_in_solid_limits = True
        sb.use_truncated_Gaussian = bool(dig.get("use_truncated_gaussian", True))

        channels = [
            {{"name": f"scatter{{actor_suffix}}", "min": dig["scatter_min_keV"] * keV, "max": dig["scatter_max_keV"] * keV}},
            {{"name": f"photopeak{{actor_suffix}}", "min": dig["photopeak_min_keV"] * keV, "max": dig["photopeak_max_keV"] * keV}},
        ]
        if dig.get("enable_upper_scatter", False):
            channels.append({{"name": f"upper_scatter{{actor_suffix}}", "min": dig["upper_scatter_min_keV"] * keV, "max": dig["upper_scatter_max_keV"] * keV}})

        ew = sim.add_actor("DigitizerEnergyWindowsActor", f"EnergyWindows{{actor_suffix}}")
        ew.attached_to = crystal_name
        ew.input_digi_collection = f"SpatialBlur{{actor_suffix}}"
        ew.channels = channels

        proj = sim.add_actor("DigitizerProjectionActor", f"Projection{{actor_suffix}}")
        proj.attached_to = crystal_name
        proj.input_digi_collections = [c["name"] for c in channels]
        proj.size = list(dig["matrix_size_xy"])
        proj.spacing = [dig["pixel_spacing_mm"][0] * mm, dig["pixel_spacing_mm"][1] * mm]
        proj.write_to_disk = True
        proj.output_filename = f"spect{{file_suffix}}_projections.mhd"

    _attach_digitizer("crystal", "", "")
    if dual_head:
        _attach_digitizer("crystal_2", "_2", "_head2")

    dos_cfg = CONFIG_DATA.get("dosimetry", {{}})
    if dos_cfg.get("enable_dose_actor", False):
        dose = sim.add_actor("DoseActor", "Dose")
        dose.attached_to = phantom_name
        dose.hit_type = "random"
        dose.score_in = dos_cfg.get("score_in", "material")
        dose.dose.active = True
        dose.edep.active = True
        dose.dose_uncertainty.active = bool(dos_cfg.get("compute_uncertainty", True))
        dose.output_filename = "spect_dosimetry.mhd"
        if ph_cfg["phantom_type"] == "voxelized" and ph_cfg.get("voxel_image_path") and dos_cfg.get("match_ct_grid", True):
            import SimpleITK as sitk
            ct_r = sitk.ImageFileReader()
            ct_r.SetFileName(str(ph_cfg["voxel_image_path"]))
            ct_r.ReadImageInformation()
            ds = max(1, int(dos_cfg.get("ct_downsample_factor", 2)))
            dose.size = [max(1, int(s // ds)) for s in ct_r.GetSize()]
            dose.spacing = [float(sp * ds) * mm for sp in ct_r.GetSpacing()]
            dose.output_coordinate_system = "attached_to_image"
        else:
            nx, ny, nz = [max(4, int(v)) for v in dos_cfg.get("grid_size_xyz", [50, 50, 50])]
            dose.size = [nx, ny, nz]
            dose.spacing = [(2.0 * ph_cfg.get("cylinder_radius_mm", 100.0) / nx) * mm, (2.0 * ph_cfg.get("cylinder_radius_mm", 100.0) / ny) * mm, (ph_cfg.get("cylinder_length_mm", 200.0) / nz) * mm]
            dose.output_coordinate_system = "local"

    stats = sim.add_actor("SimulationStatisticsActor", "Stats")
    stats.output_filename = "simulation_stats.txt"

    sim.run()
    print(f"Mô phỏng hoàn tất! Kết quả lưu tại: {{output_dir}}")


if __name__ == "__main__":
    main()
'''
    return script
