"""
Ứng dụng Web Mô phỏng SPECT/CT trên nền tảng GATE 10 (OpenGATE).
Giao diện điều hướng Sidebar cố định (không cần cuộn lên để chuyển mục), hỗ trợ:
  1. Đầu dò & Quỹ đạo (Dual-Head, Collimator, Crystal, Gantry)
  2. Phantom & SPECT/CT (6 loại Phantom, DICOM import, HU->Density Schneider, TPS MPR & Organ Contours)
  3. Nguồn phóng xạ (6 phân bố nguồn, Đồng vị, Hoạt độ, Nguồn 3D SPECT)
  4. Vật lý, Chuỗi Số hóa (Digitizer) & Tính Liều (DoseActor)
  5. Thực thi Mô phỏng (Variance Reduction, Dự toán khối lượng, Log thời gian thực)
  6. Phân tích Kết quả (Ảnh chiếu, Sinogram, FWHM, Phổ năng lượng, Liều & DVH Cơ quan)
  7. Cài đặt Phần mềm (Ngôn ngữ VI/EN) & Quản lý Dự án (Tạo mới / Mở / Lưu)
"""

import copy
from dataclasses import asdict
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, Optional

# Tự động nạp lại các module nội bộ khi Streamlit hot-reload (F5)
for _submod in (
    "utils.materials_presets",
    "utils.geometry_preview",
    "utils.system_monitor",
    "utils.medical_image_io",
    "utils.dicom_tps_viewer",
    "utils.generate_example_dicom",
    "utils.i18n",
    "utils.project_manager",
    "utils.results_visualizer",
    "core.config_models",
    "core.script_exporter",
    "analysis.analyzer",
):
    if _submod in sys.modules:
        importlib.reload(sys.modules[_submod])

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from analysis.analyzer import (
    apply_gaussian_smoothing,
    compute_clinical_projection_scale,
    compute_counts_per_projection,
    compute_line_profile_fwhm,
    compute_quantitative_metrics,
    compute_sinogram,
    get_result_timestamp_info,
    load_energy_spectrum_root,
    load_projections_mhd,
    parse_simulation_stats,
)
from core.config_models import (
    CollimatorConfig,
    CrystalConfig,
    DigitizerConfig,
    DosimetryConfig,
    ExecutionConfig,
    MotionConfig,
    PhantomConfig,
    PhysicsConfig,
    ShieldingConfig,
    SourceConfig,
    SpectSimulationConfig,
    WorldConfig,
)
from core.script_exporter import export_standalone_script
from utils.dicom_tps_viewer import (
    compute_organ_structure_stats,
    get_default_organ_color,
    render_tps_3d_viewport,
    render_tps_slice_figure,
    synthesize_source_volume_on_ct_grid,
)
from utils.generate_example_dicom import (
    ensure_example_spect_ct_dataset,
    load_example_spect_ct_as_mhd,
)
from utils.geometry_preview import build_geometry_preview_figure
from utils.results_visualizer import (
    render_pacs_projection_figure,
    render_projection_montage_figure,
    style_dark_plotly_chart,
)
from utils.i18n import t
from utils.materials_presets import COLLIMATOR_PRESETS, ISOTOPE_PRESETS
from utils.medical_image_io import (
    compute_phantom_and_organ_dosimetry,
    convert_dicom_archive_or_files_to_mhd,
    inspect_medical_image,
    load_volume_zyx,
    resample_image_to_reference,
)
from utils.project_manager import (
    PROJECT_STATE_DEFAULTS,
    list_projects,
    load_project,
    load_project_from_dict,
    reset_project_state,
    save_project,
)
from utils.system_monitor import get_system_resources

try:
    ensure_example_spect_ct_dataset()
except Exception:
    pass


st.set_page_config(
    page_title="SPECT/CT GATE 10 Simulator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _w(cfg_key: str) -> str:
    """Trả về widget key tách biệt (`_w_<cfg_key>`) để Streamlit không bao giờ xóa `cfg_key` khi chuyển tab."""
    w_key = f"_w_{cfg_key}"
    if w_key not in st.session_state and cfg_key in st.session_state:
        st.session_state[w_key] = st.session_state[cfg_key]
    return w_key


def _set_cfg(cfg_key: str, val) -> None:
    """Cập nhật đồng thời giá trị bền vững `cfg_key` và widget key `_w_<cfg_key>`."""
    st.session_state[cfg_key] = val
    w_key = f"_w_{cfg_key}"
    if w_key in st.session_state:
        st.session_state[w_key] = val


def _init_session_defaults() -> None:
    """Khởi tạo và đồng bộ trạng thái cấu hình từ các widget `_w_...` về `cfg_...` bền vững."""
    persisted = st.session_state.setdefault("_persisted_cfg", {})
    for key, val in PROJECT_STATE_DEFAULTS.items():
        w_key = f"_w_{key}"
        if w_key in st.session_state:
            st.session_state[key] = st.session_state[w_key]
            persisted[key] = st.session_state[w_key]
        elif key in st.session_state:
            persisted[key] = st.session_state[key]
        elif key in persisted:
            st.session_state[key] = persisted[key]
        else:
            st.session_state[key] = val
            persisted[key] = val


def _on_collimator_preset_change() -> None:
    preset = st.session_state.get("_w_cfg_coll_preset", st.session_state.get("cfg_coll_preset", "LEHR"))
    _set_cfg("cfg_coll_preset", preset)
    if preset in COLLIMATOR_PRESETS:
        vals = COLLIMATOR_PRESETS[preset]
        _set_cfg("cfg_hole_d", float(vals["hole_diameter_mm"]))
        _set_cfg("cfg_septal_t", float(vals["septal_thickness_mm"]))
        _set_cfg("cfg_hole_l", float(vals["hole_length_mm"]))


def _on_isotope_change() -> None:
    iso = st.session_state.get("_w_cfg_isotope", st.session_state.get("cfg_isotope", "Tc-99m"))
    _set_cfg("cfg_isotope", iso)
    if iso in ISOTOPE_PRESETS:
        d = ISOTOPE_PRESETS[iso]
        e = d["energy_keV"]
        w = d["photopeak_window_pct"]
        pp_min = round(e * (1.0 - w / 2.0), 1)
        pp_max = round(e * (1.0 + w / 2.0), 1)
        sc_min = round(pp_min * 0.82, 1)
        _set_cfg("cfg_photopeak_min", pp_min)
        _set_cfg("cfg_photopeak_max", pp_max)
        _set_cfg("cfg_scatter_min", sc_min)
        _set_cfg("cfg_scatter_max", pp_min)
        _set_cfg("cfg_upper_sc_min", pp_max)
        _set_cfg("cfg_upper_sc_max", round(pp_max + 20.0, 1))


def _parse_organ_labels_map(raw_str: str) -> Dict[int, str]:
    parsed: Dict[int, str] = {}
    for item in (raw_str or "").split(","):
        if ":" in item:
            k_str, v_str = item.split(":", 1)
            try:
                parsed[int(k_str.strip())] = v_str.strip()
            except ValueError:
                pass
    return parsed or {1: "Gan (Liver)", 2: "Thận trái (L Kidney)", 3: "Thận phải (R Kidney)", 4: "Lách (Spleen)", 5: "Khối u (Tumor)"}


def _build_config_from_state() -> SpectSimulationConfig:
    """Tổng hợp `SpectSimulationConfig` từ `st.session_state` ở bất kỳ trang nào."""
    ss = st.session_state
    iso = ss.get("cfg_isotope", "Tc-99m")
    iso_data = ISOTOPE_PRESETS.get(iso, ISOTOPE_PRESETS["Tc-99m"])
    world_xyz = float(ss.get("cfg_world_xyz", 1500.0))
    mat_size = int(ss.get("cfg_mat_size", 128))
    pix_size = float(ss.get("cfg_pix_size", 4.2))
    dose_n = int(ss.get("cfg_dose_grid_n", 50))
    p_type = ss.get("cfg_phantom_type", "water_cylinder")

    return SpectSimulationConfig(
        world=WorldConfig(size_xyz_mm=(world_xyz, world_xyz, world_xyz)),
        collimator=CollimatorConfig(
            preset=ss.get("cfg_coll_preset", "LEHR"),
            hole_diameter_mm=float(ss.get("cfg_hole_d", 1.11)),
            septal_thickness_mm=float(ss.get("cfg_septal_t", 0.16)),
            hole_length_mm=float(ss.get("cfg_hole_l", 24.05)),
            detailed_holes=bool(ss.get("cfg_detailed_holes", True)),
        ),
        crystal=CrystalConfig(
            material=ss.get("cfg_crystal_mat", "NaI(Tl)"),
            size_x_mm=float(ss.get("cfg_cryst_x", 540.0)),
            size_y_mm=float(ss.get("cfg_cryst_y", 400.0)),
            thickness_z_mm=float(ss.get("cfg_cryst_z", 9.525)),
        ),
        shielding=ShieldingConfig(
            lead_thickness_mm=float(ss.get("cfg_lead_shield", 12.0)),
            back_compartment_mm=float(ss.get("cfg_back_comp", 25.0)),
        ),
        motion=MotionConfig(
            n_projections=int(ss.get("cfg_n_proj", 12)),
            start_angle_deg=float(ss.get("cfg_angle_start", 0.0)),
            end_angle_deg=float(ss.get("cfg_angle_end", 360.0)),
            radius_of_rotation_mm=float(ss.get("cfg_ror_mm", 250.0)),
            time_per_projection_s=float(ss.get("cfg_time_per_proj", 1.0)),
            dual_head=bool(ss.get("cfg_dual_head", False)),
            dual_head_angle_deg=float(ss.get("cfg_dual_head_angle", 180.0)),
        ),
        phantom=PhantomConfig(
            phantom_type=p_type,
            cylinder_radius_mm=float(ss.get("cfg_cyl_r", 100.0)),
            cylinder_length_mm=float(ss.get("cfg_cyl_l", 200.0)),
            box_size_xyz_mm=(
                float(ss.get("cfg_box_sx", 200.0)),
                float(ss.get("cfg_box_sy", 200.0)),
                float(ss.get("cfg_box_sz", 200.0)),
            ),
            box_material=ss.get("cfg_box_mat", "G4_WATER"),
            torso_rx_mm=float(ss.get("cfg_torso_rx", 150.0)),
            torso_ry_mm=float(ss.get("cfg_torso_ry", 110.0)),
            torso_length_mm=float(ss.get("cfg_torso_l", 220.0)),
            torso_include_lungs_spine=bool(ss.get("cfg_torso_organs", True)),
            voxel_image_path=ss.get("imported_ct_path"),
            hu_conversion_mode=ss.get("cfg_hu_conv_mode", "schneider_density"),
            hu_material_file_path=ss.get("cfg_hu_mat_path"),
            hu_density_file_path=ss.get("cfg_hu_dens_path"),
            density_tolerance_gcm3=float(ss.get("cfg_dens_tol", 0.05)),
            organ_mask_path=ss.get("imported_organ_mask_path"),
            organ_labels_map=_parse_organ_labels_map(ss.get("cfg_organ_map_str", "")),
        ),
        source=SourceConfig(
            isotope=iso,
            activity_mbq=float(ss.get("cfg_activity_mbq", 1.0)),
            distribution=ss.get("cfg_dist_type", "point"),
            position_xyz_mm=(
                float(ss.get("cfg_pos_x", 0.0)),
                float(ss.get("cfg_pos_y", 0.0)),
                float(ss.get("cfg_pos_z", 0.0)),
            ),
            sphere_radius_mm=float(ss.get("cfg_sphere_r", 15.0)),
            source_cyl_radius_mm=float(ss.get("cfg_src_cyl_r", 20.0)),
            source_cyl_length_mm=float(ss.get("cfg_src_cyl_l", 80.0)),
            source_box_xyz_mm=(
                float(ss.get("cfg_src_box_x", 40.0)),
                float(ss.get("cfg_src_box_y", 40.0)),
                float(ss.get("cfg_src_box_z", 40.0)),
            ),
            background_activity_mbq=float(ss.get("cfg_bg_act_mbq", 0.0)),
            voxel_source_path=ss.get("imported_spect_path"),
        ),
        physics=PhysicsConfig(
            physics_list=ss.get("cfg_physics_list", "QGSP_BERT_EMZ"),
            gamma_cut_mm=float(ss.get("cfg_gamma_cut", 1.0)),
            electron_cut_mm=float(ss.get("cfg_electron_cut", 1.0)),
            positron_cut_mm=float(ss.get("cfg_positron_cut", 1.0)),
            crystal_cut_mm=float(ss.get("cfg_crystal_cut", 0.1)),
            enable_decay=bool(ss.get("cfg_enable_decay", False)),
        ),
        digitizer=DigitizerConfig(
            adder_policy=ss.get("cfg_adder_policy", "EnergyWeightedCentroidPosition"),
            detection_efficiency=float(ss.get("cfg_det_eff", 1.0)),
            energy_resolution_pct=float(ss.get("cfg_e_res", 9.5)),
            energy_ref_keV=float(iso_data["energy_keV"]),
            energy_blur_method=ss.get("cfg_e_blur_method", "InverseSquare"),
            spatial_blur_fwhm_mm=float(ss.get("cfg_s_fwhm", 3.6)),
            use_truncated_gaussian=bool(ss.get("cfg_use_trunc_gauss", True)),
            dead_time_us=float(ss.get("cfg_dead_time_us", 0.0)),
            dead_time_policy=ss.get("cfg_dead_time_policy", "NonParalyzable"),
            photopeak_min_keV=float(ss.get("cfg_photopeak_min", 126.0)),
            photopeak_max_keV=float(ss.get("cfg_photopeak_max", 154.0)),
            scatter_min_keV=float(ss.get("cfg_scatter_min", 104.0)),
            scatter_max_keV=float(ss.get("cfg_scatter_max", 126.0)),
            enable_upper_scatter=bool(ss.get("cfg_enable_tew", False)),
            upper_scatter_min_keV=float(ss.get("cfg_upper_sc_min", 154.0)),
            upper_scatter_max_keV=float(ss.get("cfg_upper_sc_max", 174.0)),
            matrix_size_xy=(mat_size, mat_size),
            pixel_spacing_mm=(pix_size, pix_size),
            save_root_hits=bool(ss.get("cfg_save_root", True)),
        ),
        dosimetry=DosimetryConfig(
            enable_dose_actor=bool(ss.get("cfg_enable_dose", False)),
            grid_size_xyz=(dose_n, dose_n, dose_n),
            match_ct_grid=(p_type == "voxelized"),
            ct_downsample_factor=int(ss.get("cfg_dose_ct_ds", 2)),
            score_in=ss.get("cfg_dose_score_in", "material"),
            compute_uncertainty=bool(ss.get("cfg_dose_unc", True)),
            residence_time_hours=float(ss.get("cfg_dose_res_hours", 1.0)),
        ),
        execution=ExecutionConfig(
            output_dir=ss.get("cfg_output_dir", "data/outputs"),
            output_prefix=ss.get("cfg_output_prefix", "spect"),
            number_of_threads=int(ss.get("cfg_n_threads", 4)),
            visu=False,
            visu_type=ss.get("cfg_visu_type", "qt"),
            check_volumes_overlap=bool(ss.get("cfg_check_overlap", True)),
            progress_bar=bool(ss.get("cfg_progress_bar", True)),
            enable_angular_acceptance=bool(ss.get("cfg_enable_aa", False)),
            enable_free_flight=bool(ss.get("cfg_enable_ff", False)),
            enable_scatter_splitting=bool(ss.get("cfg_enable_ss", False)),
            compton_splitting_factor=int(ss.get("cfg_ss_factor", 10)),
            random_seed_mode=ss.get("cfg_seed_mode", "auto"),
            random_seed=int(ss.get("cfg_random_seed", 42)),
            random_engine=ss.get("cfg_random_engine", "MixMaxRng"),
        ),
    )


def _save_uploaded_file(uploaded_file, subdir: str = "uploads") -> str:
    dest_dir = Path(subdir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / uploaded_file.name
    with open(dest_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(dest_path)


def _clear_simulation_outputs(output_dir: str) -> int:
    targets = [Path(output_dir)]
    legacy_dir = Path("output") / output_dir
    if legacy_dir.exists() and legacy_dir != Path(output_dir):
        targets.append(legacy_dir)

    removed = 0
    for target in targets:
        if not target.exists():
            continue
        for item in target.iterdir():
            try:
                if item.is_file() or item.is_symlink():
                    item.unlink()
                    removed += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    removed += 1
            except OSError:
                pass
    return removed


def _render_sidebar_resources(slot, n_threads: int, lang: str) -> None:
    res = get_system_resources()
    cpu_pct = float(res.get("cpu_percent", 0.0))
    ram_pct = float(res.get("ram_percent", 0.0))
    with slot.container():
        st.subheader(t("sys_res_header", lang))
        st.progress(min(100, int(cpu_pct)), text=f"CPU: {cpu_pct:.1f}% ({n_threads}/{res['cpu_cores']} threads)")
        st.progress(min(100, int(ram_pct)), text=f"RAM: {ram_pct:.1f}% ({res['ram_used_gb']:.2f} / {res['ram_total_gb']:.2f} GB)")


def _run_gate_process(
    run_cfg: SpectSimulationConfig,
    is_visu: bool = False,
    sidebar_sys_slot=None,
    sidebar_prog_slot=None,
    lang: str = "vi",
) -> None:
    out_path = Path(run_cfg.execution.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg_file = out_path / ("visu_config.json" if is_visu else "run_config.json")
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(asdict(run_cfg), f, indent=2, ensure_ascii=False)

    if is_visu:
        st.info("🖥️ Đang mở cửa sổ hiển thị hình học 3D (chỉ hình học, 0 sự kiện)... Hãy đóng cửa sổ 3D sau khi kiểm tra xong.")

    init_text = "Đang mở cửa sổ 3D Geant4/Qt..." if is_visu else "Đang khởi tạo GATE 10 / Geant4..."
    progress_bar = st.progress(0, text=init_text)
    if sidebar_prog_slot is not None:
        sidebar_prog_slot.progress(0, text=f"⏳ {init_text}")
    log_box = st.empty()
    logs = []

    project_root = str(Path(__file__).resolve().parent)
    proc_env = os.environ.copy()
    proc_env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen(
        [sys.executable, "-m", "core.run_cli", str(cfg_file)],
        cwd=project_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=proc_env,
    )
    last_sys_update = 0.0
    t_start = time.monotonic()
    for idx, line in enumerate(proc.stdout):
        logs.append(line.rstrip())
        log_box.code("\n".join(logs[-80:]), language="text")
        pct = min(95, (idx * 3) % 95 + 5)
        status_txt = "Cửa sổ 3D đang mở..." if is_visu else f"Đang mô phỏng Monte Carlo... ({pct}%)"
        progress_bar.progress(pct, text=status_txt)
        if sidebar_prog_slot is not None:
            sidebar_prog_slot.progress(pct, text=f"⏳ {status_txt}")

        now = time.monotonic()
        if sidebar_sys_slot is not None and (now - last_sys_update) >= 0.5:
            _render_sidebar_resources(sidebar_sys_slot, run_cfg.execution.number_of_threads, lang)
            last_sys_update = now

    ret = proc.wait()
    elapsed_s = time.monotonic() - t_start
    st.session_state["sim_logs"] = logs[-80:]
    if sidebar_sys_slot is not None:
        _render_sidebar_resources(sidebar_sys_slot, run_cfg.execution.number_of_threads, lang)

    if ret == 0:
        progress_bar.progress(100, text=f"✅ Hoàn tất sau {elapsed_s:.1f}s!")
        if sidebar_prog_slot is not None:
            sidebar_prog_slot.progress(100, text="✅ Hoàn tất (100%)")
        st.session_state["sim_status"] = "success"
        st.session_state["sim_status_msg"] = (
            f"Đã hoàn thành mô phỏng sau {elapsed_s:.1f}s! Chuyển sang mục **6. Kết quả & Liều lượng** để xem dữ liệu."
            if not is_visu
            else "Đã đóng cửa sổ kiểm tra hình học 3D."
        )
        st.success(st.session_state["sim_status_msg"])
    else:
        progress_bar.empty()
        if sidebar_prog_slot is not None:
            sidebar_prog_slot.error(f"❌ Lỗi thực thi (mã {ret})")
        st.session_state["sim_status"] = "error"
        st.session_state["sim_status_msg"] = f"Tiến trình dừng với mã lỗi {ret}. Vui lòng kiểm tra log ở trên."
        st.error(st.session_state["sim_status_msg"])


# ==============================================================================
# CÁC TRANG CHỨC NĂNG (RENDER FUNCTIONS)
# ==============================================================================
def _render_page_header(title: str, subtitle: str = "") -> None:
    """Hiển thị tiêu đề trang theo phong cách workstation y khoa chuyên nghiệp."""
    sub_html = (
        f"<div style='font-size:0.82rem; color:#94a3b8; margin-top:3px; font-weight:400;'>{subtitle}</div>"
        if subtitle
        else ""
    )
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(90deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.30) 100%);
            border-left: 3px solid #38bdf8;
            border-radius: 6px;
            padding: 10px 16px;
            margin-bottom: 16px;
        ">
            <div style="font-size:1.25rem; font-weight:600; color:#f1f5f9; letter-spacing:-0.01em; line-height:1.25;">
                {title}
            </div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_section_header(badge: str, title: str, caption: str = "") -> None:
    """Hiển thị tiêu đề phân mục nhỏ gọn với badge số thứ tự và đường kẻ mảnh."""
    cap_html = (
        f"<span style='font-size:0.76rem; color:#64748b; font-weight:400; margin-left:auto;'>{caption}</span>"
        if caption
        else ""
    )
    st.markdown(
        f"""
        <div style="
            display:flex;
            align-items:center;
            gap:8px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.20);
            padding-bottom: 6px;
            margin: 4px 0 12px 0;
        ">
            <span style="
                background: rgba(56, 189, 248, 0.14);
                color: #38bdf8;
                border: 1px solid rgba(56, 189, 248, 0.35);
                border-radius: 4px;
                padding: 1px 7px;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.02em;
            ">{badge}</span>
            <span style="font-size:0.95rem; font-weight:600; color:#e2e8f0; letter-spacing:0.01em;">
                {title}
            </span>
            {cap_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_page_detector(lang: str) -> None:
    _render_page_header(t("page1_title", lang), t("page1_subtitle", lang))
    col_ctrl, col_vis = st.columns([1.05, 1.35], gap="large")

    with col_ctrl:
        _render_section_header("1.1", "Đầu dò Gamma", "Collimator · Crystal · Shielding")
        coll_preset = st.selectbox(
            "Ống chuẩn trực (Collimator)",
            ["LEHR", "MEGP", "Custom"],
            key=_w("cfg_coll_preset"),
            on_change=_on_collimator_preset_change,
        )
        if coll_preset in COLLIMATOR_PRESETS:
            st.caption(COLLIMATOR_PRESETS[coll_preset]["description"])

        c1, c2, c3 = st.columns(3)
        c1.number_input("Đường kính lỗ (mm)", format="%.2f", key=_w("cfg_hole_d"))
        c2.number_input("Độ dày vách (mm)", format="%.2f", key=_w("cfg_septal_t"))
        c3.number_input("Chiều dài lỗ (mm)", format="%.2f", key=_w("cfg_hole_l"))
        st.checkbox("Mô hình hóa chi tiết mảng lỗ Collimator (RepeatParametrised)", key=_w("cfg_detailed_holes"))

        st.selectbox("Vật liệu tinh thể (Crystal)", ["NaI(Tl)", "CZT"], key=_w("cfg_crystal_mat"))
        cx, cy, cz = st.columns(3)
        cx.number_input("Tinh thể X (mm)", key=_w("cfg_cryst_x"))
        cy.number_input("Tinh thể Y (mm)", key=_w("cfg_cryst_y"))
        cz.number_input("Độ dày Z (mm)", format="%.3f", key=_w("cfg_cryst_z"))

        sx, sy = st.columns(2)
        sx.number_input("Vỏ bọc chì Shielding (mm)", key=_w("cfg_lead_shield"))
        sy.number_input("Kính dẫn quang Back (mm)", key=_w("cfg_back_comp"))

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        _render_section_header("1.2", "Quỹ đạo quay & Dual-Head", "World · Gantry · ROR")
        st.number_input("Kích thước môi trường World Box (mm)", min_value=500.0, max_value=4000.0, step=100.0, key=_w("cfg_world_xyz"))
        m1, m2 = st.columns(2)
        m1.number_input("Số góc chiếu (Projections)", min_value=1, max_value=180, key=_w("cfg_n_proj"))
        ror_mm = m2.number_input("Bán kính quay ROR (mm)", min_value=50.0, max_value=1200.0, step=10.0, key=_w("cfg_ror_mm"))

        a1, a2, a3 = st.columns(3)
        a1.number_input("Góc bắt đầu (°)", step=15.0, key=_w("cfg_angle_start"))
        a2.number_input("Góc kết thúc (°)", step=15.0, key=_w("cfg_angle_end"))
        a3.number_input("Thời gian/góc (s)", min_value=0.01, max_value=300.0, step=0.5, key=_w("cfg_time_per_proj"))

        dh1, dh2 = st.columns(2)
        dual_head = dh1.checkbox(
            "Sử dụng 2 tấm đầu dò (Dual-Head SPECT)",
            key=_w("cfg_dual_head"),
            help="Bật chế độ 2 đầu dò Gamma quay đồng thời quanh phantom, mỗi đầu dò xuất file ảnh chiếu riêng.",
        )
        if dual_head:
            dh2.selectbox(
                "Góc hợp bởi 2 đầu dò",
                [180.0, 90.0, 45.0],
                format_func=lambda v: {
                    180.0: "180° — Đối diện nhau",
                    90.0: "90° — Vuông góc (L-mode)",
                    45.0: "45° — Góc hẹp 45°",
                }[v],
                key=_w("cfg_dual_head_angle"),
            )
            dh_ang = float(st.session_state.get("cfg_dual_head_angle", 180.0))
            if dh_ang < 180.0:
                half_w = (float(st.session_state["cfg_cryst_x"]) + 2.0 * float(st.session_state["cfg_lead_shield"])) / 2.0
                min_ror = half_w / np.tan(np.deg2rad(dh_ang / 2.0))
                if ror_mm < min_ror:
                    st.warning(
                        f"⚠️ Với góc hợp {dh_ang:.0f}° và chiều rộng đầu dò {2*half_w:.0f} mm, "
                        f"2 đầu dò có thể chạm nhau nếu ROR < {min_ror:.0f} mm."
                    )

    with col_vis:
        _render_section_header("1.3", "Mô hình Hình học 3D", "Interactive Preview")
        cfg = _build_config_from_state()
        geo_fig = build_geometry_preview_figure(
            cryst_x=cfg.crystal.size_x_mm,
            cryst_y=cfg.crystal.size_y_mm,
            cryst_z=cfg.crystal.thickness_z_mm,
            coll_len=cfg.collimator.hole_length_mm,
            back_z=cfg.shielding.back_compartment_mm,
            shield_t=cfg.shielding.lead_thickness_mm,
            ror_mm=cfg.motion.radius_of_rotation_mm,
            n_proj=cfg.motion.n_projections,
            angle_start_deg=cfg.motion.start_angle_deg,
            angle_end_deg=cfg.motion.end_angle_deg,
            phantom_type=cfg.phantom.phantom_type,
            cyl_r=cfg.phantom.cylinder_radius_mm,
            cyl_l=cfg.phantom.cylinder_length_mm,
            source_pos=cfg.source.position_xyz_mm,
            source_dist=cfg.source.distribution,
            sphere_r=cfg.source.sphere_radius_mm,
            dual_head=cfg.motion.dual_head,
            dual_head_angle_deg=cfg.motion.dual_head_angle_deg,
            box_size_xyz=cfg.phantom.box_size_xyz_mm,
            torso_rx=cfg.phantom.torso_rx_mm,
            torso_ry=cfg.phantom.torso_ry_mm,
            torso_l=cfg.phantom.torso_length_mm,
            source_box_xyz=cfg.source.source_box_xyz_mm,
            source_cyl_rl=(cfg.source.source_cyl_radius_mm, cfg.source.source_cyl_length_mm),
        )
        st.plotly_chart(geo_fig, use_container_width=True)


def _render_tps_dicom_viewer() -> None:
    """Hiển thị trình xem ảnh DICOM MPR & Structure Set Contours theo phong cách TPS."""
    ct_path = st.session_state.get("imported_ct_path")
    spect_path = st.session_state.get("imported_spect_path")
    mask_path = st.session_state.get("imported_organ_mask_path")

    if not ct_path and not spect_path:
        return

    with st.expander("🩻 Trình xem ảnh DICOM / SPECT-CT chuyên nghiệp (TPS MPR & Organ Contours)", expanded=True):
        ct_loaded = load_volume_zyx(ct_path) if ct_path else None
        spect_loaded = load_volume_zyx(spect_path) if spect_path else None
        mask_loaded = load_volume_zyx(mask_path) if mask_path else None
        if ct_loaded is None and spect_loaded is None:
            st.warning("Không tìm thấy file ảnh trên đĩa.")
            return

        ref_vol, ref_spacing = ct_loaded if ct_loaded is not None else spect_loaded
        ct_vol = ct_loaded[0] if ct_loaded is not None else None
        raw_spect_vol = spect_loaded[0] if spect_loaded is not None else None
        mask_vol = mask_loaded[0] if mask_loaded is not None else None
        nz, ny, nx = ref_vol.shape
        organ_labels_map = _parse_organ_labels_map(st.session_state.get("cfg_organ_map_str", ""))

        # Đồng bộ phân bố nguồn hiển thị trên ảnh CT theo mục 2.2 (Nguồn phóng xạ trong Phantom)
        src_cfg = _build_config_from_state().source
        if src_cfg.distribution == "voxelized":
            spect_vol = raw_spect_vol
            src_badge = "Ảnh hoạt độ 3D SPECT/PET (`voxelized`)" if spect_vol is not None else "Chưa nạp ảnh SPECT (`voxelized`)"
        else:
            spect_vol = synthesize_source_volume_on_ct_grid(
                shape_zyx=ref_vol.shape,
                spacing_xyz=ref_spacing,
                dist_type=src_cfg.distribution,
                pos_xyz_mm=src_cfg.position_xyz_mm,
                sphere_r_mm=src_cfg.sphere_radius_mm,
                cyl_rl_mm=(src_cfg.source_cyl_radius_mm, src_cfg.source_cyl_length_mm),
                box_xyz_mm=src_cfg.source_box_xyz_mm,
            )
            px, py, pz = src_cfg.position_xyz_mm
            src_badge = f"Nguồn `{src_cfg.distribution}` tại `({px:.1f}, {py:.1f}, {pz:.1f}) mm`"

        st.caption(f"☢️ Phân bố nguồn đang chồng trên CT DICOM: {src_badge}")

        t_c1, t_c2, t_c3, t_c4 = st.columns([1.4, 1.4, 1.2, 1.0])
        layout_mode = t_c1.radio("Chế độ hiển thị", ["4 Cửa sổ (3 MPR + 3D)", "Phóng to 1 Mặt phẳng"], horizontal=True, key="tps_layout_mode")
        wl_preset = t_c2.selectbox(
            "Window / Level (CT HU)",
            ["Abdomen / Soft Tissue (W:400, L:40)", "Lung (W:1500, L:-600)", "Bone (W:1800, L:400)", "Mediastinum (W:350, L:50)", "Full Range", "Tùy chỉnh (Custom WW/WL)"],
            key="tps_wl_preset",
        )
        preset_map = {"Abdomen": (400.0, 40.0), "Lung": (1500.0, -600.0), "Bone": (1800.0, 400.0), "Mediastinum": (350.0, 50.0)}
        if wl_preset.startswith("Full"):
            wl_width = max(1.0, float(np.max(ref_vol) - np.min(ref_vol)))
            wl_center = float((np.max(ref_vol) + np.min(ref_vol)) / 2.0)
        elif wl_preset.startswith("Tùy"):
            w_c1, w_c2 = st.columns(2)
            wl_width = w_c1.slider("Window Width (WW)", 50.0, 3500.0, 400.0, 10.0, key="tps_ww")
            wl_center = w_c2.slider("Window Level (WL)", -1000.0, 1500.0, 40.0, 10.0, key="tps_wl")
        else:
            wl_width, wl_center = preset_map.get(wl_preset.split()[0], (400.0, 40.0))

        show_spect_fusion = t_c3.checkbox("🔥 Chồng phân bố nguồn", value=(spect_vol is not None), disabled=(spect_vol is None or ct_vol is None), key="tps_show_spect")
        show_crosshair = t_c4.checkbox("✛ Crosshair MPR", value=(layout_mode == "4 Cửa sổ (3 MPR + 3D)"), key="tps_crosshair")

        spect_cmap, spect_alpha, spect_thresh = "hot", 0.55, 8.0
        if ct_vol is not None and spect_vol is not None and show_spect_fusion:
            f_c1, f_c2, f_c3 = st.columns(3)
            spect_cmap = f_c1.selectbox("Bảng màu SPECT", ["hot", "inferno", "plasma", "jet"], key="tps_sp_cmap")
            spect_alpha = f_c2.slider("Độ đậm SPECT (Alpha)", 0.1, 0.95, 0.55, 0.05, key="tps_sp_alpha")
            spect_thresh = f_c3.slider("Ngưỡng lọc nền SPECT (%)", 0.0, 40.0, 8.0, 1.0, key="tps_sp_thresh")

        if mask_vol is not None:
            col_struct, col_mpr = st.columns([1.05, 2.95])
        else:
            col_struct, col_mpr = None, st.container()

        active_contours: Dict[int, Dict] = {}
        contour_style, contour_lw, contour_fill_alpha = "outline", 1.8, 0.25

        if col_struct is not None and mask_vol is not None:
            with col_struct:
                st.markdown("##### 🖍️ Structure Set (Contours)")
                org_stats = compute_organ_structure_stats(mask_vol, ref_spacing, organ_labels_map, spect_vol)
                cs1, cs2 = st.columns(2)
                contour_style = cs1.selectbox(
                    "Kiểu hiển thị",
                    ["outline", "both", "fill"],
                    format_func=lambda s: {"outline": "Viền nét", "both": "Viền + Tô mờ", "fill": "Tô mờ"}[s],
                    key="tps_contour_style",
                )
                contour_lw = cs2.slider("Độ dày nét", 0.8, 3.5, 1.8, 0.2, key="tps_contour_lw")
                if contour_style in ("fill", "both"):
                    contour_fill_alpha = st.slider("Độ đậm tô mờ", 0.05, 0.65, 0.25, 0.05, key="tps_fill_alpha")

                b_on, b_off = st.columns(2)
                if b_on.button("Hiện tất cả", use_container_width=True, key="tps_all_on"):
                    for ost in org_stats:
                        st.session_state[f"tps_vis_{ost['id']}"] = True
                if b_off.button("Ẩn tất cả", use_container_width=True, key="tps_all_off"):
                    for ost in org_stats:
                        st.session_state[f"tps_vis_{ost['id']}"] = False

                for ost in org_stats:
                    oid = ost["id"]
                    r_chk, r_col, r_txt = st.columns([0.55, 0.65, 2.2])
                    is_vis = r_chk.checkbox("", value=True, key=f"tps_vis_{oid}", label_visibility="collapsed")
                    c_hex = r_col.color_picker("", value=get_default_organ_color(oid), key=f"tps_col_{oid}", label_visibility="collapsed")
                    sp_note = f" | Max:{ost['spect_max']:.0f}" if "spect_max" in ost else ""
                    r_txt.markdown(
                        f"**{ost['name']}**  \n<span style='font-size:11px; color:#94a3b8;'>Vol: {ost['volume_cm3']:.1f} cm³{sp_note}</span>",
                        unsafe_allow_html=True,
                    )
                    active_contours[oid] = {"visible": is_vis, "color": c_hex, "name": ost["name"]}

        with col_mpr:
            if layout_mode == "4 Cửa sổ (3 MPR + 3D)":
                sl_c1, sl_c2, sl_c3 = st.columns(3, gap="small")
                idx_z = sl_c1.slider("Axial (Z)", 0, max(0, nz - 1), nz // 2, key="tps_idx_z")
                idx_y = sl_c2.slider("Coronal (Y)", 0, max(0, ny - 1), ny // 2, key="tps_idx_y")
                idx_x = sl_c3.slider("Sagittal (X)", 0, max(0, nx - 1), nx // 2, key="tps_idx_x")

                def _vp_header(badge: str, color: str, detail: str) -> None:
                    st.markdown(
                        f"""
                        <div style="
                            display:flex; align-items:center; justify-content:space-between;
                            background: #0f172a; border-bottom: 1px solid #1e293b;
                            padding: 4px 10px; border-radius: 6px 6px 0 0; margin-bottom: 6px;
                        ">
                            <span style="color:{color}; font-size:0.78rem; font-weight:700; letter-spacing:0.04em;">
                                {badge}
                            </span>
                            <span style="color:#94a3b8; font-size:0.74rem; font-family:monospace;">
                                {detail}
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                vp_height = 435
                # Hàng 1: Axial (trên-trái) | Coronal (trên-phải)
                row1_l, row1_r = st.columns(2, gap="small")
                with row1_l:
                    with st.container(height=vp_height, border=True):
                        _vp_header("AXIAL · Z", "#38bdf8", f"Slice {idx_z + 1}/{nz}")
                        fig_ax = render_tps_slice_figure(
                            plane="Axial", slice_idx=idx_z, ct_vol=ct_vol, spect_vol=spect_vol, mask_vol=mask_vol,
                            spacing_xyz=ref_spacing, wl_center=wl_center, wl_width=wl_width,
                            show_spect=show_spect_fusion, spect_cmap=spect_cmap, spect_alpha=spect_alpha,
                            spect_threshold_pct=spect_thresh, active_contours=active_contours,
                            contour_style=contour_style, contour_lw=contour_lw, contour_fill_alpha=contour_fill_alpha,
                            crosshair_zyx=(idx_z, idx_y, idx_x) if show_crosshair else None, figsize=(4.2, 4.2),
                        )
                        st.pyplot(fig_ax, use_container_width=True)
                        plt.close(fig_ax)

                with row1_r:
                    with st.container(height=vp_height, border=True):
                        _vp_header("CORONAL · Y", "#34d399", f"Slice {idx_y + 1}/{ny}")
                        fig_co = render_tps_slice_figure(
                            plane="Coronal", slice_idx=idx_y, ct_vol=ct_vol, spect_vol=spect_vol, mask_vol=mask_vol,
                            spacing_xyz=ref_spacing, wl_center=wl_center, wl_width=wl_width,
                            show_spect=show_spect_fusion, spect_cmap=spect_cmap, spect_alpha=spect_alpha,
                            spect_threshold_pct=spect_thresh, active_contours=active_contours,
                            contour_style=contour_style, contour_lw=contour_lw, contour_fill_alpha=contour_fill_alpha,
                            crosshair_zyx=(idx_z, idx_y, idx_x) if show_crosshair else None, figsize=(4.2, 4.2),
                        )
                        st.pyplot(fig_co, use_container_width=True)
                        plt.close(fig_co)

                # Hàng 2: Sagittal (dưới-trái) | 3D Volume MPR + Contours (dưới-phải)
                row2_l, row2_r = st.columns(2, gap="small")
                with row2_l:
                    with st.container(height=vp_height, border=True):
                        _vp_header("SAGITTAL · X", "#fbbf24", f"Slice {idx_x + 1}/{nx}")
                        fig_sa = render_tps_slice_figure(
                            plane="Sagittal", slice_idx=idx_x, ct_vol=ct_vol, spect_vol=spect_vol, mask_vol=mask_vol,
                            spacing_xyz=ref_spacing, wl_center=wl_center, wl_width=wl_width,
                            show_spect=show_spect_fusion, spect_cmap=spect_cmap, spect_alpha=spect_alpha,
                            spect_threshold_pct=spect_thresh, active_contours=active_contours,
                            contour_style=contour_style, contour_lw=contour_lw, contour_fill_alpha=contour_fill_alpha,
                            crosshair_zyx=(idx_z, idx_y, idx_x) if show_crosshair else None, figsize=(4.2, 4.2),
                        )
                        st.pyplot(fig_sa, use_container_width=True)
                        plt.close(fig_sa)

                with row2_r:
                    with st.container(height=vp_height, border=True):
                        _vp_header("3D VOLUME · MPR + CONTOURS", "#a78bfa", f"{nx}×{ny}×{nz}")
                        fig_3d = render_tps_3d_viewport(
                            ct_vol=ct_vol, spect_vol=spect_vol, mask_vol=mask_vol,
                            spacing_xyz=ref_spacing, slice_zyx=(idx_z, idx_y, idx_x),
                            wl_center=wl_center, wl_width=wl_width,
                            show_spect=show_spect_fusion, spect_cmap=spect_cmap,
                            spect_threshold_pct=spect_thresh, active_contours=active_contours,
                            show_crosshair=show_crosshair,
                        )
                        st.plotly_chart(fig_3d, use_container_width=True)
            else:
                sg1, sg2 = st.columns([1.2, 2.8])
                single_plane = sg1.radio("Mặt phẳng", ["Axial", "Coronal", "Sagittal"], horizontal=True, key="tps_single_plane")
                max_s = {"Axial": nz - 1, "Coronal": ny - 1, "Sagittal": nx - 1}[single_plane]
                single_idx = sg2.slider(f"Lát cắt {single_plane}", 0, max(0, max_s), max(0, max_s) // 2, key="tps_single_idx")
                fig_single = render_tps_slice_figure(
                    plane=single_plane, slice_idx=single_idx, ct_vol=ct_vol, spect_vol=spect_vol, mask_vol=mask_vol,
                    spacing_xyz=ref_spacing, wl_center=wl_center, wl_width=wl_width,
                    show_spect=show_spect_fusion, spect_cmap=spect_cmap, spect_alpha=spect_alpha,
                    spect_threshold_pct=spect_thresh, active_contours=active_contours,
                    contour_style=contour_style, contour_lw=contour_lw, contour_fill_alpha=contour_fill_alpha,
                    crosshair_zyx=None, figsize=(6.2, 6.2),
                )
                st.pyplot(fig_single, use_container_width=False)
                plt.close(fig_single)


def _render_page_phantom(lang: str) -> None:
    _render_page_header(t("page2_title", lang), t("page2_subtitle", lang))
    _render_section_header("2.1", "Hình học Phantom & Dữ liệu CT/SPECT", "Geometry · DICOM · HU → Density")

    p_type = st.selectbox(
        "Loại Phantom",
        ["water_cylinder", "box_water", "elliptical_torso", "nema_iec", "jaszczak", "voxelized"],
        format_func=lambda x: {
            "water_cylinder": "Hình trụ nước chuẩn (Water Cylinder)",
            "box_water": "Khối hộp nước / PMMA (Box Slab Phantom)",
            "elliptical_torso": "Thân người (Torso: Nước + Phổi + Cột sống)",
            "nema_iec": "NEMA IEC Body Phantom (Lõi phổi + 6 cầu chuẩn)",
            "jaszczak": "Jaszczak Phantom (Cầu nóng/lạnh)",
            "voxelized": "Bệnh nhân SPECT/CT thực tế (DICOM / NIfTI / MHD)",
        }[x],
        key=_w("cfg_phantom_type"),
    )

    if p_type in ("water_cylinder", "jaszczak"):
        p1, p2 = st.columns(2)
        p1.number_input("Bán kính hình trụ (mm)", key=_w("cfg_cyl_r"))
        p2.number_input("Chiều dài hình trụ (mm)", key=_w("cfg_cyl_l"))
    elif p_type == "box_water":
        b1, b2, b3, b4 = st.columns(4)
        b1.number_input("Rộng X (mm)", key=_w("cfg_box_sx"))
        b2.number_input("Dày Y (mm)", key=_w("cfg_box_sy"))
        b3.number_input("Cao Z (mm)", key=_w("cfg_box_sz"))
        b4.selectbox("Vật liệu khối hộp", ["G4_WATER", "G4_PLEXIGLASS", "G4_TISSUE_SOFT_ICRP"], key=_w("cfg_box_mat"))
    elif p_type in ("elliptical_torso", "nema_iec"):
        t1, t2, t3 = st.columns(3)
        t1.number_input("Bán trục ngang Rx (mm)", key=_w("cfg_torso_rx"))
        t2.number_input("Bán trục trước-sau Ry (mm)", key=_w("cfg_torso_ry"))
        t3.number_input("Chiều dài thân Z (mm)", key=_w("cfg_torso_l"))
        if p_type == "elliptical_torso":
            st.checkbox("Bao gồm 2 phổi (G4_LUNG_ICRP) & cột sống (G4_BONE)", key=_w("cfg_torso_organs"))
    elif p_type == "voxelized":
        col_imp1, col_imp2 = st.columns(2)
        with col_imp1:
            if st.button("📂 Nạp bộ dữ liệu mẫu SPECT/CT Bệnh nhân (example/spect_ct_patient/)", use_container_width=True):
                try:
                    ex_ct, ex_spect, ex_mask = load_example_spect_ct_as_mhd()
                    st.session_state["imported_ct_path"] = ex_ct
                    st.session_state["imported_ct_info"] = inspect_medical_image(ex_ct) or {}
                    st.session_state["imported_spect_path"] = ex_spect
                    st.session_state["imported_spect_info"] = inspect_medical_image(ex_spect) or {}
                    st.session_state["imported_organ_mask_path"] = ex_mask
                    _set_cfg("cfg_dist_type", "voxelized")
                    st.toast("✅ Đã nạp bộ dữ liệu DICOM mẫu (CT + SPECT + Mask Cơ quan)!")
                except Exception as ex:
                    st.error(f"Lỗi nạp dữ liệu mẫu: {ex}")

            ct_fmt = st.radio(
                "Định dạng ảnh CT bệnh nhân",
                ["mhd_nii", "dicom"],
                format_func=lambda v: "File đơn (.mhd/.raw, .nii, .nii.gz)" if v == "mhd_nii" else "Chuỗi DICOM CT (.dcm nhiều file hoặc .zip)",
                horizontal=True,
            )
            if ct_fmt == "mhd_nii":
                up_ct = st.file_uploader("Tải lên ảnh CT (.mhd, .nii, .nii.gz)", type=["mhd", "nii", "gz"])
                if up_ct:
                    st.session_state["imported_ct_path"] = _save_uploaded_file(up_ct)
                up_raw = st.file_uploader("Tải lên file .raw (nếu dùng .mhd)", type=["raw"])
                if up_raw:
                    _save_uploaded_file(up_raw)
            else:
                up_dcm_ct = st.file_uploader("Tải lên chuỗi DICOM CT (.dcm hoặc .zip)", type=["dcm", "zip"], accept_multiple_files=True, key="dcm_ct_uploader")
                if up_dcm_ct:
                    try:
                        ct_mhd, ct_info = convert_dicom_archive_or_files_to_mhd(up_dcm_ct, Path("uploads/patient_ct"), output_stem="patient_ct")
                        st.session_state["imported_ct_path"] = ct_mhd
                        st.session_state["imported_ct_info"] = ct_info
                    except Exception as ex:
                        st.error(f"Lỗi chuyển đổi DICOM CT: {ex}")

            ct_p = st.session_state.get("imported_ct_path")
            if ct_p:
                ci = st.session_state.get("imported_ct_info") or inspect_medical_image(ct_p) or {}
                st.success(f"✅ CT: `{Path(ct_p).name}` | Size `{ci.get('size_xyz')}` | Spacing `{ci.get('spacing_mm')} mm` | HU `[{ci.get('min', 0):.0f}, {ci.get('max', 0):.0f}]`")

        with col_imp2:
            with st.expander("🧪 Chuyển đổi chỉ số HU → Mật độ (g/cm³) & Vật liệu", expanded=True):
                hu_mode = st.selectbox(
                    "Phương pháp quy đổi HU → Vật liệu/Mật độ",
                    ["schneider_density", "simple_preset", "custom_file"],
                    format_func=lambda m: {
                        "schneider_density": "Schneider (2000) HU → Mật độ g/cm³ liên tục (Khuyến nghị tính Liều)",
                        "simple_preset": "Phân vùng HU đơn giản (5 vùng: Air, Lung, Water, Soft, Bone)",
                        "custom_file": "File ánh xạ HU-to-Material tùy chỉnh (.txt/.csv)",
                    }[m],
                    key=_w("cfg_hu_conv_mode"),
                )
                if hu_mode == "schneider_density":
                    st.slider("Độ phân giải mật độ (Density Tolerance, g/cm³)", 0.01, 0.20, step=0.01, key=_w("cfg_dens_tol"))
                    up_sm = st.file_uploader("Bảng Schneider Materials (.txt, tùy chọn)", type=["txt"], key="sch_mat")
                    up_sd = st.file_uploader("Bảng Schneider Densities (.txt, tùy chọn)", type=["txt"], key="sch_den")
                    if up_sm:
                        st.session_state["cfg_hu_mat_path"] = _save_uploaded_file(up_sm)
                    if up_sd:
                        st.session_state["cfg_hu_dens_path"] = _save_uploaded_file(up_sd)
                elif hu_mode == "custom_file":
                    up_hu = st.file_uploader("File ánh xạ HU-to-Material (.txt/.csv)", type=["txt", "csv"])
                    if up_hu:
                        st.session_state["cfg_hu_mat_path"] = _save_uploaded_file(up_hu)

            with st.expander("🫀 Import Mask Cơ quan (Organ Segmentation)", expanded=True):
                up_mask = st.file_uploader("Tải lên ảnh nhãn cơ quan (.mhd/.nii/.nii.gz)", type=["mhd", "nii", "gz"], key="organ_mask_uploader")
                if up_mask:
                    st.session_state["imported_organ_mask_path"] = _save_uploaded_file(up_mask)
                up_mask_raw = st.file_uploader("File .raw của Mask (nếu dùng .mhd)", type=["raw"], key="mask_raw")
                if up_mask_raw:
                    _save_uploaded_file(up_mask_raw)
                st.text_input("Ánh xạ ID -> Tên cơ quan (ID:Tên, phân cách dấu phẩy)", key=_w("cfg_organ_map_str"))

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    _render_section_header("2.2", "Nguồn phóng xạ trong Phantom", "Isotope · Activity · Distribution")
    col_s1, col_s2 = st.columns(2)

    with col_s1:
        iso = st.selectbox("Đồng vị phóng xạ", list(ISOTOPE_PRESETS.keys()), key=_w("cfg_isotope"), on_change=_on_isotope_change)
        st.caption(ISOTOPE_PRESETS[iso]["description"])
        st.number_input("Hoạt độ phóng xạ (MBq)", min_value=0.001, max_value=5000.0, format="%.3f", key=_w("cfg_activity_mbq"))
        dist_type = st.selectbox(
            "Phân bố nguồn",
            ["point", "sphere", "cylinder", "box", "multi_sphere", "voxelized"],
            format_func=lambda x: {
                "point": "Nguồn điểm (Point)",
                "sphere": "Nguồn hình cầu (Sphere)",
                "cylinder": "Nguồn hình trụ (Cylinder)",
                "box": "Nguồn hình hộp (Box)",
                "multi_sphere": "Đa cầu nóng (Jaszczak / NEMA IEC)",
                "voxelized": "Ảnh hoạt độ 3D SPECT/PET (DICOM / NIfTI / MHD)",
            }[x],
            key=_w("cfg_dist_type"),
        )

    with col_s2:
        st.markdown("##### Tọa độ tâm nguồn trong Phantom (mm)")
        px, py, pz = st.columns(3)
        px.number_input("Tâm nguồn X (mm)", key=_w("cfg_pos_x"))
        py.number_input("Tâm nguồn Y (mm)", key=_w("cfg_pos_y"))
        pz.number_input("Tâm nguồn Z (mm)", key=_w("cfg_pos_z"))

        if dist_type == "sphere":
            st.number_input("Bán kính nguồn cầu (mm)", key=_w("cfg_sphere_r"))
        elif dist_type == "cylinder":
            sc1, sc2 = st.columns(2)
            sc1.number_input("Bán kính nguồn trụ (mm)", key=_w("cfg_src_cyl_r"))
            sc2.number_input("Chiều dài nguồn trụ (mm)", key=_w("cfg_src_cyl_l"))
        elif dist_type == "box":
            sb1, sb2, sb3 = st.columns(3)
            sb1.number_input("Nguồn hộp X (mm)", key=_w("cfg_src_box_x"))
            sb2.number_input("Nguồn hộp Y (mm)", key=_w("cfg_src_box_y"))
            sb3.number_input("Nguồn hộp Z (mm)", key=_w("cfg_src_box_z"))
        elif dist_type == "multi_sphere":
            st.number_input("Hoạt độ nền đồng nhất trong phantom (MBq, 0 = tắt)", min_value=0.0, max_value=5000.0, format="%.3f", key=_w("cfg_bg_act_mbq"))
        elif dist_type == "voxelized":
            src_fmt = st.radio(
                "Định dạng ảnh nguồn SPECT/PET",
                ["mhd_nii", "dicom"],
                format_func=lambda v: "File đơn (.mhd/.raw, .nii, .nii.gz)" if v == "mhd_nii" else "Chuỗi DICOM SPECT (.dcm hoặc .zip)",
                horizontal=True,
            )
            if src_fmt == "mhd_nii":
                up_src = st.file_uploader("Tải lên ảnh hoạt độ nguồn (.mhd/.nii)", type=["mhd", "nii", "gz"])
                if up_src:
                    st.session_state["imported_spect_path"] = _save_uploaded_file(up_src)
                up_src_raw = st.file_uploader("File .raw của nguồn (nếu dùng .mhd)", type=["raw"], key="src_raw")
                if up_src_raw:
                    _save_uploaded_file(up_src_raw)
            else:
                up_dcm_src = st.file_uploader("Tải lên chuỗi DICOM SPECT (.dcm hoặc .zip)", type=["dcm", "zip"], accept_multiple_files=True, key="dcm_src_uploader")
                if up_dcm_src:
                    try:
                        src_mhd, src_info = convert_dicom_archive_or_files_to_mhd(
                            up_dcm_src, Path("uploads/patient_spect"), output_stem="patient_spect", clamp_nonnegative=True
                        )
                        ct_p = st.session_state.get("imported_ct_path")
                        if ct_p and st.checkbox("Tự động resample ảnh SPECT về lưới CT", value=True):
                            aligned_path = str(Path("uploads/patient_spect/patient_spect_aligned.mhd"))
                            resample_image_to_reference(src_mhd, ct_p, aligned_path, is_label=False)
                            src_mhd = aligned_path
                            src_info = inspect_medical_image(src_mhd) or src_info
                        st.session_state["imported_spect_path"] = src_mhd
                        st.session_state["imported_spect_info"] = src_info
                    except Exception as ex:
                        st.error(f"Lỗi chuyển đổi DICOM SPECT: {ex}")
            sp_p = st.session_state.get("imported_spect_path")
            if sp_p:
                si = st.session_state.get("imported_spect_info") or inspect_medical_image(sp_p) or {}
                st.success(f"✅ SPECT: `{Path(sp_p).name}` | Size `{si.get('size_xyz')}` | Spacing `{si.get('spacing_mm')} mm`")

    _render_tps_dicom_viewer()


def _render_page_physics_digitizer(lang: str) -> None:
    _render_page_header(t("page4_title", lang), t("page4_subtitle", lang))
    _render_section_header("3.1", "Vật lý (Geant4 Physics Manager)", "Physics List · Cuts · Decay")
    col_pl, col_cut = st.columns(2)
    with col_pl:
        st.selectbox("Danh sách Vật lý (Physics List)", ["QGSP_BERT_EMZ", "G4EmStandardPhysics_option4", "G4EmStandardPhysics_option3"], key=_w("cfg_physics_list"))
        st.checkbox("Bật phân rã phóng xạ tự nhiên (Enable Radioactive Decay)", key=_w("cfg_enable_decay"))
    with col_cut:
        pc1, pc2 = st.columns(2)
        pc1.number_input("Gamma Cut trong World (mm)", min_value=0.01, max_value=50.0, step=0.1, key=_w("cfg_gamma_cut"))
        pc2.number_input("Electron Cut trong World (mm)", min_value=0.01, max_value=50.0, step=0.1, key=_w("cfg_electron_cut"))
        pc3, pc4 = st.columns(2)
        pc3.number_input("Positron Cut trong World (mm)", min_value=0.01, max_value=50.0, step=0.1, key=_w("cfg_positron_cut"))
        pc4.number_input("Cut trong Tinh thể Crystal (mm)", min_value=0.01, max_value=10.0, step=0.05, key=_w("cfg_crystal_cut"))

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    _render_section_header("3.2", "Chuỗi Số hóa Tín hiệu (Digitizer Chain)", "Adder · Blur · Energy Windows")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.selectbox("Chính sách cộng dồn (Adder Policy)", ["EnergyWeightedCentroidPosition", "EnergyWinnerPosition"], key=_w("cfg_adder_policy"))
        st.slider("Hiệu suất lượng tử / thu nhận (Detection Efficiency)", 0.10, 1.00, step=0.05, key=_w("cfg_det_eff"))
        eb1, eb2 = st.columns(2)
        eb1.slider("Độ phân giải năng lượng (% @ E_ref)", 1.0, 25.0, step=0.5, key=_w("cfg_e_res"))
        eb2.selectbox("Phương pháp làm mờ năng lượng", ["InverseSquare", "Linear", "Constant"], key=_w("cfg_e_blur_method"))
        sp1, sp2 = st.columns(2)
        sp1.slider("Độ phân giải không gian FWHM (mm)", 0.5, 12.0, step=0.2, key=_w("cfg_s_fwhm"))
        sp2.checkbox("Giới hạn trong biên tinh thể (Truncated Gaussian)", key=_w("cfg_use_trunc_gauss"))
        dt1, dt2 = st.columns(2)
        dt1.number_input("Thời gian chết Dead Time (µs, 0 = tắt)", min_value=0.0, max_value=100.0, step=0.5, key=_w("cfg_dead_time_us"))
        dt2.selectbox("Chế độ Dead Time", ["NonParalyzable", "Paralyzable"], key=_w("cfg_dead_time_policy"))

    with col_d2:
        m_c1, m_c2 = st.columns(2)
        m_c1.selectbox("Kích thước ma trận ảnh chiếu", [64, 128, 256], key=_w("cfg_mat_size"))
        m_c2.number_input("Kích thước Pixel (mm)", min_value=0.5, max_value=10.0, step=0.2, key=_w("cfg_pix_size"))
        w1, w2 = st.columns(2)
        w1.number_input("Photopeak Min (keV)", key=_w("cfg_photopeak_min"))
        w2.number_input("Photopeak Max (keV)", key=_w("cfg_photopeak_max"))
        w3, w4 = st.columns(2)
        w3.number_input("Lower Scatter Min (keV)", key=_w("cfg_scatter_min"))
        w4.number_input("Lower Scatter Max (keV)", key=_w("cfg_scatter_max"))
        enable_tew = st.checkbox("Bật Upper Scatter Window (TEW)", key=_w("cfg_enable_tew"))
        w5, w6 = st.columns(2)
        w5.number_input("Upper Scatter Min (keV)", disabled=not enable_tew, key=_w("cfg_upper_sc_min"))
        w6.number_input("Upper Scatter Max (keV)", disabled=not enable_tew, key=_w("cfg_upper_sc_max"))
        st.checkbox("Lưu dữ liệu sự kiện (.root) để vẽ phổ năng lượng", key=_w("cfg_save_root"))

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    _render_section_header("3.3", "Tính toán Liều hấp thụ (DoseActor)", "3D Dose Map · Organ Dosimetry")
    enable_dose = st.checkbox("☢️ Bật DoseActor tính bản đồ liều 3D (Gy) trong Phantom & Cơ quan", key=_w("cfg_enable_dose"))
    d1, d2, d3, d4 = st.columns(4)
    d1.selectbox("Vật liệu tính liều (score_in)", ["material", "G4_WATER"], disabled=not enable_dose, key=_w("cfg_dose_score_in"))
    d2.checkbox("Tính sai số thống kê liều", disabled=not enable_dose, key=_w("cfg_dose_unc"))
    d3.number_input("Thời gian lưu trú lâm sàng T_eff (giờ)", min_value=0.01, max_value=500.0, step=0.5, disabled=not enable_dose, key=_w("cfg_dose_res_hours"))
    if st.session_state.get("cfg_phantom_type") == "voxelized":
        d4.selectbox("Giảm lưới CT (Downsample)", [1, 2, 4], disabled=not enable_dose, key=_w("cfg_dose_ct_ds"))
    else:
        d4.slider("Số voxel mỗi chiều (Nx=Ny=Nz)", 20, 100, step=10, disabled=not enable_dose, key=_w("cfg_dose_grid_n"))


def _render_page_run(sidebar_sys_slot, sidebar_prog_slot, lang: str) -> None:
    _render_page_header(t("page5_title", lang), t("page5_subtitle", lang))
    _render_section_header("4.1", "Tham số Thực thi & Giảm phương sai", "Threads · Seed · Variance Reduction")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    p_col1.text_input("Thư mục lưu kết quả", key=_w("cfg_output_dir"))
    p_col2.text_input("Tiền tố tên file (Prefix)", key=_w("cfg_output_prefix"))
    p_col3.slider("Số luồng CPU (Threads)", min_value=1, max_value=16, key=_w("cfg_n_threads"))
    p_col4.selectbox("Trình hiển thị 3D", ["qt", "vrml"], key=_w("cfg_visu_type"))

    r_col1, r_col2, r_col3 = st.columns(3)
    seed_mode = r_col1.selectbox(
        "Chế độ Random Seed",
        ["auto", "fixed", "time"],
        format_func=lambda m: {"auto": "Auto (Ngẫu nhiên)", "fixed": "Fixed (Cố định)", "time": "Timestamp"}[m],
        key=_w("cfg_seed_mode"),
    )
    r_col2.number_input("Giá trị Random Seed", min_value=0, max_value=2147483647, disabled=(seed_mode != "fixed"), key=_w("cfg_random_seed"))
    r_col3.selectbox("Random Engine", ["MixMaxRng", "MersenneTwister"], key=_w("cfg_random_engine"))

    e_col1, e_col2, e_col3 = st.columns(3)
    e_col1.checkbox("Kiểm tra chồng lấn hình học (Check Overlap)", key=_w("cfg_check_overlap"))
    e_col2.checkbox("Thanh tiến trình GATE 10 trong log", key=_w("cfg_progress_bar"))
    e_col3.checkbox("⚡ Angular Acceptance Biasing (~5–10× nhanh hơn)", key=_w("cfg_enable_aa"))

    vr_col1, vr_col2, vr_col3 = st.columns(3)
    vr_col1.checkbox("🚀 Gamma Free Flight (Giảm phương sai)", key=_w("cfg_enable_ff"))
    enable_ss = vr_col2.checkbox("✨ Scatter Splitting (Nhân bản tán xạ)", key=_w("cfg_enable_ss"))
    vr_col3.number_input("Hệ số Splitting (Compton)", min_value=2, max_value=50, disabled=not enable_ss, key=_w("cfg_ss_factor"))

    config = _build_config_from_state()
    est_total_time_s = config.motion.n_projections * config.motion.time_per_projection_s
    est_events = int(round(config.source.activity_mbq * 1e6 * est_total_time_s))
    est_g4_runs = config.motion.n_projections * config.execution.number_of_threads

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    _render_section_header("4.2", "Dự toán Khối lượng & Điều khiển Chạy", "Events · Geant4 Runs · Logs")
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Số góc chiếu (Projections)", f"{config.motion.n_projections}")
    w2.metric("Tổng Geant4 Runs (Góc × Threads)", f"{est_g4_runs}")
    w3.metric("Tổng thời gian thu nhận", f"{est_total_time_s:.2f} s")
    w4.metric("Sự kiện dự kiến (Events)", f"{est_events:,}")

    c_run, c_visu, c_exp, c_clr = st.columns(4)
    with c_run:
        run_clicked = st.button(t("btn_run_sim", lang), type="primary", use_container_width=True)
    with c_visu:
        visu_clicked = st.button(t("btn_visu_3d", lang), use_container_width=True)
    with c_exp:
        st.download_button(
            label=t("btn_export_py", lang),
            data=export_standalone_script(config),
            file_name="spect_simulation_standalone.py",
            mime="text/x-python",
            use_container_width=True,
        )
    with c_clr:
        if st.button(t("btn_clear_log", lang), use_container_width=True):
            st.session_state.pop("sim_logs", None)
            st.session_state.pop("sim_status", None)
            st.session_state.pop("sim_status_msg", None)
            st.rerun()

    if run_clicked:
        _run_gate_process(config, is_visu=False, sidebar_sys_slot=sidebar_sys_slot, sidebar_prog_slot=sidebar_prog_slot, lang=lang)
    elif visu_clicked:
        visu_cfg = copy.deepcopy(config)
        visu_cfg.execution.visu = True
        visu_cfg.execution.geometry_only = True
        visu_cfg.execution.number_of_threads = 1
        visu_cfg.motion.n_projections = 1
        visu_cfg.motion.time_per_projection_s = 0.01
        _run_gate_process(visu_cfg, is_visu=True, sidebar_sys_slot=sidebar_sys_slot, sidebar_prog_slot=sidebar_prog_slot, lang=lang)
    else:
        if st.session_state.get("sim_status") == "success":
            st.success(st.session_state.get("sim_status_msg", "Mô phỏng đã hoàn tất."))
        elif st.session_state.get("sim_status") == "error":
            st.error(st.session_state.get("sim_status_msg", "Mô phỏng gặp lỗi."))
        if st.session_state.get("sim_logs"):
            with st.expander("📜 Log mô phỏng gần nhất", expanded=False):
                st.code("\n".join(st.session_state["sim_logs"]), language="text")


def _render_page_results(lang: str) -> None:
    _render_page_header(t("page6_title", lang), t("page6_subtitle", lang))
    _render_section_header("5.1", "Nguồn dữ liệu Kết quả Mô phỏng", "Projections (.mhd) · Singles (.root)")
    config = _build_config_from_state()
    output_dir = config.execution.output_dir
    pfx = (config.execution.output_prefix or "spect").strip() or "spect"
    enable_tew = config.digitizer.enable_upper_scatter
    pix_size = config.digitizer.pixel_spacing_mm[0]

    mhd_default = Path(output_dir) / f"{pfx}_projections_counts.mhd"
    root_default = Path(output_dir) / f"{pfx}_singles_blurred.root"
    mhd_h2_default = Path(output_dir) / f"{pfx}_head2_projections_counts.mhd"
    root_h2_default = Path(output_dir) / f"{pfx}_head2_singles_blurred.root"

    p_in1, p_in2, p_del = st.columns([2, 2, 1])
    mhd_input = p_in1.text_input("Đường dẫn file ảnh chiếu Đầu dò 1 (.mhd)", value=str(mhd_default))
    root_input = p_in2.text_input("Đường dẫn file phổ năng lượng Đầu dò 1 (.root)", value=str(root_default))
    with p_del:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Xoá kết quả mô phỏng", use_container_width=True):
            removed_cnt = _clear_simulation_outputs(output_dir)
            st.toast(f"Đã xoá {removed_cnt} file kết quả trong {output_dir}.")
            st.rerun()

    mhd_h2_input = str(mhd_h2_default)
    root_h2_input = str(root_h2_default)
    if config.motion.dual_head or mhd_h2_default.exists():
        p2_in1, p2_in2, _ = st.columns([2, 2, 1])
        mhd_h2_input = p2_in1.text_input("Đường dẫn file ảnh chiếu Đầu dò 2 (.mhd)", value=str(mhd_h2_default))
        root_h2_input = p2_in2.text_input("Đường dẫn file phổ năng lượng Đầu dò 2 (.root)", value=str(root_h2_default))

    has_h1 = Path(mhd_input).exists()
    has_h2 = Path(mhd_h2_input).exists()

    if not has_h1:
        st.info("Chưa có dữ liệu mô phỏng tại đường dẫn trên. Hãy chạy mô phỏng ở mục **4. Thực thi Mô phỏng** trước.")
        return

    ts_info = get_result_timestamp_info(mhd_input)
    stats_info = parse_simulation_stats(str(Path(mhd_input).parent / "simulation_stats.txt"))
    if ts_info:
        stats_str = ""
        if stats_info:
            stats_str = f" | **Events:** `{stats_info.get('NumberOfEvents', '-')}` | **Tốc độ:** `{stats_info.get('PPS', '-')} pps` | **Thời gian Geant4:** `{stats_info.get('Duration', '-')}`"
        st.info(f"🕒 **Thời gian xuất kết quả:** `{ts_info['modified_str']}` (*{ts_info['age_str']}*) | **Dung lượng:** `{ts_info['size_str']}`{stats_str}")

    n_ch_expected = 3 if enable_tew else 2
    proj_4d_h1, meta = load_projections_mhd(mhd_input, n_channels=n_ch_expected)
    total_time_s = config.motion.n_projections * config.motion.time_per_projection_s
    proj_4d_h2 = load_projections_mhd(mhd_h2_input, n_channels=n_ch_expected)[0] if has_h2 else None

    head_view = "Head 1"
    if has_h2:
        head_view = st.radio(
            "Chế độ xem đầu dò (Dual-Head Analysis)",
            ["Combined", "Head 1", "Head 2"],
            format_func=lambda v: {"Combined": "🔄 Tổng hợp 2 đầu dò (Head 1 + Head 2)", "Head 1": "📷 Đầu dò 1", "Head 2": "📷 Đầu dò 2"}[v],
            horizontal=True,
        )

    if head_view == "Head 2" and proj_4d_h2 is not None:
        proj_4d = proj_4d_h2
    elif head_view == "Combined" and proj_4d_h2 is not None:
        proj_4d = proj_4d_h1 + proj_4d_h2
    else:
        proj_4d = proj_4d_h1

    metrics = compute_quantitative_metrics(proj_4d, activity_mbq=config.source.activity_mbq, total_time_s=total_time_s)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Photopeak Counts", f"{int(metrics['photopeak_counts']):,}")
    m2.metric("Scatter Counts", f"{int(metrics['scatter_counts']):,}")
    m3.metric("Sensitivity (cps/MBq)", f"{metrics['sensitivity_cps_mbq']:.2f}")
    m4.metric("Scatter-to-Primary (SPR)", f"{metrics['scatter_to_primary_ratio']:.3f}")

    if proj_4d_h2 is not None:
        met_h1 = compute_quantitative_metrics(proj_4d_h1, activity_mbq=config.source.activity_mbq, total_time_s=total_time_s)
        met_h2 = compute_quantitative_metrics(proj_4d_h2, activity_mbq=config.source.activity_mbq, total_time_s=total_time_s)
        st.caption(
            f"📊 Head 1: Photopeak `{int(met_h1['photopeak_counts']):,}`, Sensitivity `{met_h1['sensitivity_cps_mbq']:.2f} cps/MBq` | "
            f"Head 2: Photopeak `{int(met_h2['photopeak_counts']):,}`, Sensitivity `{met_h2['sensitivity_cps_mbq']:.2f} cps/MBq`"
        )

    opt_c1, opt_c2, opt_c3, opt_c4 = st.columns([1.2, 1.5, 1.3, 2])
    use_smooth = opt_c1.checkbox("✨ Lọc nhiễu Gaussian 2D", value=False)
    smooth_fwhm = opt_c2.slider("FWHM bộ lọc (mm)", 1.0, 15.0, 5.0, 0.5, disabled=not use_smooth)
    clinical_mbq = opt_c3.number_input("Hoạt độ lâm sàng quy đổi (MBq)", min_value=0.1, max_value=10000.0, value=float(max(100.0, config.source.activity_mbq)), step=50.0)
    scaled = compute_clinical_projection_scale(metrics["photopeak_counts"], metrics["scatter_counts"], config.source.activity_mbq, clinical_mbq)
    opt_c4.info(f"⚖️ **Dự báo ở {clinical_mbq:.1f} MBq** (×{scaled['scale_factor']:.1f}): Photopeak ~**{int(scaled['projected_photopeak']):,}** | Scatter ~**{int(scaled['projected_scatter']):,}**")

    if use_smooth:
        proj_4d = apply_gaussian_smoothing(proj_4d, fwhm_mm=smooth_fwhm, pixel_spacing_mm=pix_size)
        proj_4d_h1 = apply_gaussian_smoothing(proj_4d_h1, fwhm_mm=smooth_fwhm, pixel_spacing_mm=pix_size)
        if proj_4d_h2 is not None:
            proj_4d_h2 = apply_gaussian_smoothing(proj_4d_h2, fwhm_mm=smooth_fwhm, pixel_spacing_mm=pix_size)

    ch_names = ["Lower Scatter Window", "Photopeak Window", "Upper Scatter (TEW)"] if proj_4d.shape[0] >= 3 else (["Lower Scatter Window", "Photopeak Window"] if proj_4d.shape[0] == 2 else ["Photopeak Window"])
    default_ch_idx = 1 if len(ch_names) >= 2 else 0

    res_t1, res_t2, res_t3, res_t4 = st.tabs([
        "🖼️ Ảnh chiếu 2D & Sinogram",
        "📏 Line Profile & FWHM",
        "📈 Phổ năng lượng & Góc chiếu",
        "☢️ Phân tích Liều & Cơ quan",
    ])

    with res_t1:
        ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4, ctrl_c5 = st.columns([1.2, 1.2, 0.9, 1.0, 1.1])
        ch_idx = ctrl_c1.selectbox("Cửa sổ năng lượng", list(range(len(ch_names))), format_func=lambda i: ch_names[i], index=default_ch_idx)
        proj_idx = ctrl_c2.slider("Góc chiếu (Projection Index)", 0, meta["n_projections"] - 1, 0) if meta["n_projections"] > 1 else 0
        cmap = ctrl_c3.selectbox("Colormap", ["hot", "inferno", "plasma", "magma", "viridis", "gray"])
        interp_mode = ctrl_c4.selectbox("Nội suy", ["bilinear", "nearest"], format_func=lambda m: "Bilinear (Mượt)" if m == "bilinear" else "Nearest (Pixel gốc)")
        view_style = ctrl_c5.selectbox("Chế độ xem", ["2D + Sinogram", "Montage đa góc"])

        angles_deg = np.linspace(config.motion.start_angle_deg, config.motion.end_angle_deg, max(1, meta["n_projections"]), endpoint=False)
        cur_angle = float(angles_deg[min(proj_idx, len(angles_deg) - 1)])

        if view_style == "Montage đa góc":
            vmax_m_def = max(1.0, float(np.max(proj_4d[ch_idx])))
            vmax_m = st.slider("Độ tương phản Montage (Max)", 1.0, max(2.0, vmax_m_def * 1.5), vmax_m_def, key="res_vmax_montage")
            with st.container(border=True):
                fig_mon = render_projection_montage_figure(
                    proj_4d[ch_idx],
                    cmap=cmap,
                    vmax=vmax_m,
                    interp=interp_mode,
                    start_angle_deg=config.motion.start_angle_deg,
                    end_angle_deg=config.motion.end_angle_deg,
                )
                st.pyplot(fig_mon, use_container_width=True)
                plt.close(fig_mon)
        elif head_view == "Combined" and proj_4d_h2 is not None:
            c_h1, c_h2 = st.columns(2, gap="small")
            s_h1, s_h2 = proj_4d_h1[ch_idx, proj_idx], proj_4d_h2[ch_idx, proj_idx]
            vmax_def = max(1.0, float(max(np.max(s_h1), np.max(s_h2))))
            vmax = st.slider("Độ tương phản ảnh chiếu (Max)", 1.0, max(2.0, vmax_def * 1.5), vmax_def)
            for col_x, sl_x, ttl_x in [(c_h1, s_h1, "HEAD 1"), (c_h2, s_h2, "HEAD 2")]:
                with col_x:
                    with st.container(border=True):
                        fig_x = render_pacs_projection_figure(
                            sl_x,
                            title_left=f"{ttl_x} · {ch_names[ch_idx]}",
                            title_right=f"Proj #{proj_idx} ({cur_angle:.1f}°)",
                            cmap=cmap, vmin=0, vmax=vmax, interp=interp_mode, figsize=(4.8, 4.4),
                        )
                        st.pyplot(fig_x, use_container_width=True)
                        plt.close(fig_x)
            slice_y = st.slider("Lát cắt dọc tạo Sinogram (Row Y)", 0, max(0, meta["height"] - 1), meta["height"] // 2)
            sc1, sc2 = st.columns(2, gap="small")
            for col_s, p_arr, ttl_s in [(sc1, proj_4d_h1, "SINOGRAM · HEAD 1"), (sc2, proj_4d_h2, "SINOGRAM · HEAD 2")]:
                with col_s:
                    with st.container(border=True):
                        fig_s = render_pacs_projection_figure(
                            compute_sinogram(p_arr, ch_idx, slice_y),
                            title_left=ttl_s,
                            title_right=f"Row Y={slice_y}",
                            cmap=cmap, interp=interp_mode, aspect="auto", figsize=(4.8, 3.9),
                        )
                        st.pyplot(fig_s, use_container_width=True)
                        plt.close(fig_s)
        else:
            col_p2d, col_sino = st.columns(2, gap="small")
            with col_p2d:
                slice_2d = proj_4d[ch_idx, proj_idx]
                vmax_def = max(1.0, float(np.max(slice_2d)))
                vmax = st.slider("Độ tương phản ảnh chiếu (Max)", 1.0, max(2.0, vmax_def * 1.5), vmax_def)
                with st.container(border=True):
                    fig_img = render_pacs_projection_figure(
                        slice_2d,
                        title_left=f"{head_view.upper()} · {ch_names[ch_idx]}",
                        title_right=f"Proj #{proj_idx} ({cur_angle:.1f}°)",
                        cmap=cmap, vmin=0, vmax=vmax, interp=interp_mode, figsize=(4.9, 4.6),
                    )
                    st.pyplot(fig_img, use_container_width=True)
                    buf = io.BytesIO()
                    fig_img.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="#080c14")
                    plt.close(fig_img)
                st.download_button("💾 Lưu ảnh chiếu (.png)", data=buf.getvalue(), file_name=f"{pfx}_projection_{proj_idx}.png", mime="image/png", use_container_width=True)
            with col_sino:
                slice_y = st.slider("Lát cắt dọc tạo Sinogram (Row Y)", 0, max(0, meta["height"] - 1), meta["height"] // 2)
                with st.container(border=True):
                    fig_sino = render_pacs_projection_figure(
                        compute_sinogram(proj_4d, ch_idx, slice_y),
                        title_left=f"SINOGRAM · {head_view.upper()}",
                        title_right=f"Row Y={slice_y} · {meta['n_projections']} angles",
                        cmap=cmap, interp=interp_mode, aspect="auto", figsize=(4.9, 4.6),
                    )
                    st.pyplot(fig_sino, use_container_width=True)
                    plt.close(fig_sino)

    with res_t2:
        lp_c1, lp_c2 = st.columns(2)
        lp_axis = lp_c1.radio("Hướng cắt Profile", ["X (Hàng ngang)", "Y (Cột dọc)"], horizontal=True)
        axis_key = "X" if lp_axis.startswith("X") else "Y"
        max_idx = (meta["height"] - 1) if axis_key == "X" else (meta["width"] - 1)
        lp_index = lp_c2.slider("Vị trí lát cắt", 0, max(0, max_idx), max_idx // 2)
        lp_data = compute_line_profile_fwhm(proj_4d[ch_idx, proj_idx], axis=axis_key, index=lp_index, pixel_spacing_mm=pix_size)
        lm1, lm2, lm3 = st.columns(3)
        lm1.metric("Peak Intensity", f"{lp_data['peak_val']:.1f}")
        lm2.metric("Peak Position (px)", f"{lp_data['peak_idx']}")
        lm3.metric("FWHM ước lượng (mm)", f"{lp_data['fwhm_mm']:.2f} mm")
        fig_lp = go.Figure()
        fig_lp.add_trace(
            go.Scatter(
                x=lp_data["coords_mm"],
                y=lp_data["profile"],
                mode="lines+markers",
                name="Line Profile",
                line=dict(color="#38bdf8", width=2.2),
                marker=dict(size=4, color="#7dd3fc"),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.14)",
            )
        )
        if lp_data["peak_val"] > 0:
            fig_lp.add_hline(
                y=lp_data["peak_val"] / 2.0,
                line_dash="dash",
                line_color="#fbbf24",
                annotation_text=f"Half-Max (FWHM = {lp_data['fwhm_mm']:.2f} mm)",
                annotation_font_color="#fbbf24",
            )
        style_dark_plotly_chart(fig_lp, xaxis_title="Vị trí (mm)", yaxis_title="Số đếm (Counts)", height=390)
        st.plotly_chart(fig_lp, use_container_width=True)

    with res_t3:
        col_spec, col_cpp = st.columns(2, gap="small")
        with col_spec:
            sp_h1, sp_h2 = st.columns([2.2, 1.0])
            sp_h1.markdown("#### 📈 Phổ năng lượng (Energy Spectrum)")
            log_spec = sp_h2.checkbox("Trục Y Logarit", value=False, key="res_log_spec")
            spec_h1 = load_energy_spectrum_root(root_input) if head_view in ("Head 1", "Combined") else None
            spec_h2 = load_energy_spectrum_root(root_h2_input) if (has_h2 and head_view in ("Head 2", "Combined")) else None
            if spec_h1 is not None or spec_h2 is not None:
                fig_spec = go.Figure()
                if spec_h1 is not None:
                    fig_spec.add_trace(
                        go.Scatter(
                            x=spec_h1["bin_centers_keV"], y=spec_h1["counts"],
                            mode="lines", name="Đầu dò 1",
                            line=dict(color="#38bdf8", width=2),
                            fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.14)",
                        )
                    )
                if spec_h2 is not None:
                    fig_spec.add_trace(
                        go.Scatter(
                            x=spec_h2["bin_centers_keV"], y=spec_h2["counts"],
                            mode="lines", name="Đầu dò 2",
                            line=dict(color="#34d399", width=2),
                        )
                    )
                fig_spec.add_vrect(x0=config.digitizer.scatter_min_keV, x1=config.digitizer.scatter_max_keV, fillcolor="#fb923c", opacity=0.16, line_width=0, annotation_text="Scatter")
                fig_spec.add_vrect(x0=config.digitizer.photopeak_min_keV, x1=config.digitizer.photopeak_max_keV, fillcolor="#34d399", opacity=0.18, line_width=0, annotation_text="Photopeak")
                if config.digitizer.enable_upper_scatter:
                    fig_spec.add_vrect(x0=config.digitizer.upper_scatter_min_keV, x1=config.digitizer.upper_scatter_max_keV, fillcolor="#a78bfa", opacity=0.15, line_width=0, annotation_text="TEW Upper")
                style_dark_plotly_chart(fig_spec, xaxis_title="Năng lượng (keV)", yaxis_title="Counts", height=420, yaxis_type="log" if log_spec else "linear")
                st.plotly_chart(fig_spec, use_container_width=True)
            else:
                st.info("Chưa tìm thấy file `.root` hoặc chưa cài đặt `uproot`.")
        with col_cpp:
            st.markdown("#### 📊 Số đếm theo từng góc chiếu")
            cpp_list = compute_counts_per_projection(proj_4d)
            fig_cpp = go.Figure()
            palette_cpp = ["#fb923c", "#38bdf8", "#a78bfa", "#34d399"]
            for c_i, c_name in enumerate(ch_names):
                fig_cpp.add_trace(
                    go.Scatter(
                        x=list(range(meta["n_projections"])),
                        y=cpp_list[c_i],
                        mode="lines+markers",
                        name=f"{c_name} ({head_view})",
                        line=dict(color=palette_cpp[c_i % len(palette_cpp)], width=2.2),
                    )
                )
            style_dark_plotly_chart(fig_cpp, xaxis_title="Góc chiếu (Projection Index)", yaxis_title="Counts", height=420)
            st.plotly_chart(fig_cpp, use_container_width=True)

    with res_t4:
        st.markdown("#### ☢️ Phân tích Liều hấp thụ 3D trong Phantom & Liều Cơ quan")
        dose_default = Path(output_dir) / f"{pfx}_dosimetry_dose.mhd"
        dose_unc_default = Path(output_dir) / f"{pfx}_dosimetry_dose_uncertainty.mhd"
        dc1, dc2 = st.columns([2, 1])
        dose_path_in = dc1.text_input("Đường dẫn file bản đồ liều (.mhd)", value=str(dose_default))
        res_hours_in = dc2.number_input("Thời gian lưu trú lâm sàng T_eff (giờ)", min_value=0.01, max_value=500.0, value=float(config.dosimetry.residence_time_hours), step=0.5)

        mask_for_dose = config.phantom.organ_mask_path
        up_mask_files = st.file_uploader(
            "Nạp thêm/thay thế Mask Cơ quan (chọn cả .mhd + .raw, hoặc .nii / .nii.gz)",
            type=["mhd", "raw", "nii", "gz"],
            accept_multiple_files=True,
            key="tab5_organ_mask",
        )
        if up_mask_files:
            saved_mask_headers = []
            for mf in up_mask_files:
                saved_p = _save_uploaded_file(mf)
                if mf.name.lower().endswith((".mhd", ".nii", ".nii.gz")):
                    saved_mask_headers.append(saved_p)
            if saved_mask_headers:
                mask_for_dose = saved_mask_headers[0]
            else:
                st.info("Đã lưu file `.raw`. Hãy chọn thêm file `.mhd` tương ứng.")

        # Kiểm tra file .raw đi kèm nếu dùng .mhd để tránh lỗi SimpleITK
        if mask_for_dose and str(mask_for_dose).lower().endswith(".mhd") and Path(mask_for_dose).exists():
            mhd_p = Path(mask_for_dose)
            raw_ref = None
            for line in mhd_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().lower().startswith("elementdatafile"):
                    raw_ref = line.split("=", 1)[1].strip()
                    break
            if raw_ref and raw_ref.upper() != "LOCAL" and not (mhd_p.parent / raw_ref).exists():
                st.warning(
                    f"⚠️ File `{mhd_p.name}` yêu cầu file dữ liệu `{raw_ref}` đi kèm nhưng chưa có trong `uploads/`. "
                    f"Hãy chọn **cả 2 file `{mhd_p.name}` và `{raw_ref}`** cùng lúc."
                )
                mask_for_dose = None

        if Path(dose_path_in).exists():
            dos_res = compute_phantom_and_organ_dosimetry(
                dose_mhd_path=dose_path_in,
                activity_mbq=config.source.activity_mbq,
                sim_time_s=total_time_s,
                clinical_residence_hours=res_hours_in,
                organ_mask_path=mask_for_dose,
                organ_labels_map=config.phantom.organ_labels_map,
                uncertainty_mhd_path=str(dose_unc_default) if dose_unc_default.exists() else None,
            )
            ps = dos_res["phantom_stats"]
            dm1, dm2, dm3, dm4 = st.columns(4)
            dm1.metric("Liều TB Phantom (Mô phỏng)", f"{ps['mean_dose_mgy_sim']:.4f} mGy")
            dm2.metric(f"Liều TB Lâm sàng ({res_hours_in:.1f}h)", f"{ps['mean_dose_mgy_clin']:.3f} mGy")
            dm3.metric(f"Liều Max Lâm sàng ({res_hours_in:.1f}h)", f"{ps['max_dose_mgy_clin']:.3f} mGy")
            dm4.metric("Sai số thống kê TB", f"{ps['mean_uncertainty_pct']:.2f}%")

            dose_3d = dos_res["dose_3d_mgy_clin"]
            nz, ny, nx = dose_3d.shape
            dose_vmax = max(1e-6, float(np.max(dose_3d)))

            d_ctrl1, d_ctrl2, d_ctrl3, d_ctrl4 = st.columns([1.0, 1.0, 1.0, 1.2], gap="small")
            dz_idx = d_ctrl1.slider("Axial (Z)", 0, max(0, nz - 1), nz // 2, key="dose_idx_z")
            dy_idx = d_ctrl2.slider("Coronal (Y)", 0, max(0, ny - 1), ny // 2, key="dose_idx_y")
            dx_idx = d_ctrl3.slider("Sagittal (X)", 0, max(0, nx - 1), nx // 2, key="dose_idx_x")
            with d_ctrl4:
                show_iso = st.checkbox("Đường đồng liều (20/50/80/90%)", value=True, key="res_show_isodose")
                dose_cmap = st.selectbox("Bảng màu Liều", ["turbo", "jet", "hot", "inferno"], key="res_dose_cmap")

            def _dose_vp_header(badge: str, color: str, detail: str) -> None:
                st.markdown(
                    f"""
                    <div style="
                        display:flex; align-items:center; justify-content:space-between;
                        background: #0f172a; border-bottom: 1px solid #1e293b;
                        padding: 4px 10px; border-radius: 6px 6px 0 0; margin-bottom: 6px;
                    ">
                        <span style="color:{color}; font-size:0.78rem; font-weight:700; letter-spacing:0.04em;">
                            {badge}
                        </span>
                        <span style="color:#94a3b8; font-size:0.74rem; font-family:monospace;">
                            {detail}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            dose_vp_h = 440
            iso_lvls = [20.0, 50.0, 80.0, 90.0] if show_iso else None

            # Hàng 1: Axial (trên-trái) | Coronal (trên-phải)
            dr1_l, dr1_r = st.columns(2, gap="small")
            with dr1_l:
                with st.container(height=dose_vp_h, border=True):
                    _dose_vp_header("DOSE · AXIAL (Z)", "#38bdf8", f"Slice {dz_idx + 1}/{nz}")
                    fig_dz = render_pacs_projection_figure(
                        dose_3d[dz_idx, :, :],
                        title_left="AXIAL",
                        title_right=f"Z={dz_idx + 1}/{nz}",
                        cmap=dose_cmap,
                        vmax=dose_vmax,
                        interp="bilinear",
                        colorbar_label="mGy",
                        isodose_pcts=iso_lvls,
                        origin="lower",
                        figsize=(4.4, 3.8),
                    )
                    st.pyplot(fig_dz, use_container_width=True)
                    plt.close(fig_dz)

            with dr1_r:
                with st.container(height=dose_vp_h, border=True):
                    _dose_vp_header("DOSE · CORONAL (Y)", "#34d399", f"Slice {dy_idx + 1}/{ny}")
                    fig_dy = render_pacs_projection_figure(
                        dose_3d[:, dy_idx, :],
                        title_left="CORONAL",
                        title_right=f"Y={dy_idx + 1}/{ny}",
                        cmap=dose_cmap,
                        vmax=dose_vmax,
                        interp="bilinear",
                        colorbar_label="mGy",
                        isodose_pcts=iso_lvls,
                        origin="lower",
                        figsize=(4.4, 3.8),
                    )
                    st.pyplot(fig_dy, use_container_width=True)
                    plt.close(fig_dy)

            # Hàng 2: Sagittal (dưới-trái) | DVH (dưới-phải)
            dr2_l, dr2_r = st.columns(2, gap="small")
            with dr2_l:
                with st.container(height=dose_vp_h, border=True):
                    _dose_vp_header("DOSE · SAGITTAL (X)", "#fbbf24", f"Slice {dx_idx + 1}/{nx}")
                    fig_dx = render_pacs_projection_figure(
                        dose_3d[:, :, dx_idx],
                        title_left="SAGITTAL",
                        title_right=f"X={dx_idx + 1}/{nx}",
                        cmap=dose_cmap,
                        vmax=dose_vmax,
                        interp="bilinear",
                        colorbar_label="mGy",
                        isodose_pcts=iso_lvls,
                        origin="lower",
                        figsize=(4.4, 3.8),
                    )
                    st.pyplot(fig_dx, use_container_width=True)
                    plt.close(fig_dx)

            with dr2_r:
                with st.container(height=dose_vp_h, border=True):
                    _dose_vp_header("DOSE-VOLUME HISTOGRAM (DVH)", "#a78bfa", f"T_eff = {res_hours_in:.1f}h")
                    fig_dvh = go.Figure()
                    if dos_res["organ_dvhs"]:
                        for org_name, (dbins, vpct) in dos_res["organ_dvhs"].items():
                            fig_dvh.add_trace(go.Scatter(x=dbins, y=vpct, mode="lines", name=org_name, line=dict(width=2.2)))
                    else:
                        pbins, pvpct = dos_res["phantom_dvh"]
                        fig_dvh.add_trace(go.Scatter(x=pbins, y=pvpct, mode="lines", name="Toàn Phantom", line=dict(color="#38bdf8", width=2.4)))
                    style_dark_plotly_chart(fig_dvh, xaxis_title="Liều hấp thụ lâm sàng (mGy)", yaxis_title="Thể tích (%)", height=365)
                    st.plotly_chart(fig_dvh, use_container_width=True)

            if dos_res["organ_rows"]:
                st.markdown("##### 📋 Bảng Liều hấp thụ theo từng Cơ quan")
                st.dataframe(dos_res["organ_rows"], use_container_width=True)
                csv_headers = list(dos_res["organ_rows"][0].keys())
                org_csv = [",".join(csv_headers)] + [",".join(str(r[h]) for h in csv_headers) for r in dos_res["organ_rows"]]
                st.download_button("📥 Xuất bảng Liều cơ quan (.csv)", data="\n".join(org_csv), file_name=f"{pfx}_organ_dosimetry.csv", mime="text/csv")
        else:
            st.info("Chưa có file bản đồ liều `.mhd`. Hãy bật **☢️ Bật DoseActor** ở mục **3. Vật lý & Ghi nhận** và chạy mô phỏng.")


def _render_about_software(lang: str) -> None:
    """Hiển thị thẻ giới thiệu phần mềm SPECT/CT GATE 10 Simulator (Phiên bản, Tác giả, Công nghệ)."""
    st.markdown(
        f"""
        <div style="
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-left: 3px solid #38bdf8;
            border-radius: 8px;
            padding: 14px 16px;
            margin-top: 6px;
        ">
            <div style="font-size:0.98rem; font-weight:600; color:#f1f5f9;">
                🔬 SPECT/CT GATE 10 Simulator
            </div>
            <div style="font-size:0.76rem; color:#38bdf8; margin: 2px 0 8px 0; font-weight:500;">
                {t('about_version', lang)}
            </div>
            <div style="font-size:0.82rem; color:#cbd5e1; line-height:1.5; margin-bottom:10px;">
                {t('about_desc', lang)}
            </div>
            <div style="
                border-top: 1px solid rgba(148, 163, 184, 0.18);
                padding-top: 8px;
                font-size: 0.78rem;
                color: #94a3b8;
                line-height: 1.55;
            ">
                <div><b style="color:#e2e8f0;">👤 {t('about_author_label', lang)}:</b> {t('about_author_val', lang)}</div>
                <div><b style="color:#e2e8f0;">⚙️ {t('about_stack_label', lang)}:</b> {t('about_stack_val', lang)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_gear_settings_menu(lang: str) -> None:
    """Nút bánh răng cài đặt ở góc trên bên phải: chọn ngôn ngữ & giới thiệu phần mềm."""
    def _render_menu_body() -> None:
        st.markdown(f"**🌐 {t('lang_label', lang)}**")
        selected_lang = st.radio(
            t("lang_label", lang),
            ["vi", "en"],
            index=0 if lang == "vi" else 1,
            format_func=lambda x: "🇻🇳 Tiếng Việt" if x == "vi" else "🇬🇧 English",
            key="gear_lang_radio",
            label_visibility="collapsed",
        )
        if selected_lang != st.session_state.get("app_lang"):
            st.session_state["app_lang"] = selected_lang
            st.rerun()

        st.divider()
        _render_about_software(lang)
        if st.session_state.get("project_opened", False):
            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
            if st.button(t("about_open_full", lang), key="gear_open_settings", use_container_width=True):
                st.session_state["active_nav_page"] = "nav_settings"
                st.rerun()

    if hasattr(st, "popover"):
        with st.popover("⚙️", help=t("gear_tooltip", lang), use_container_width=True):
            _render_menu_body()
    else:
        if st.button("⚙️", help=t("gear_tooltip", lang), key="gear_fallback_btn", use_container_width=True):
            st.session_state["show_gear_panel"] = not st.session_state.get("show_gear_panel", False)
        if st.session_state.get("show_gear_panel", False):
            with st.container(border=True):
                _render_menu_body()


def _render_page_settings(lang: str) -> None:
    _render_page_header(t("page7_title", lang), t("settings_general", lang))
    col_set, col_proj = st.columns([1.0, 1.4])

    with col_set:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        _render_section_header("6.1", t("settings_general", lang), "Language · Defaults")
        new_lang = st.selectbox(
            t("lang_label", lang),
            ["vi", "en"],
            index=0 if lang == "vi" else 1,
            format_func=lambda x: "Tiếng Việt (Vietnamese)" if x == "vi" else "English (Tiếng Anh)",
        )
        if new_lang != st.session_state.get("app_lang"):
            st.session_state["app_lang"] = new_lang
            st.rerun()

        st.text_input("Thư mục kết quả mặc định", key=_w("cfg_output_dir"))
        st.slider("Số luồng CPU mặc định", 1, 16, key=_w("cfg_n_threads"))
        st.selectbox("Random Engine mặc định", ["MixMaxRng", "MersenneTwister"], key=_w("cfg_random_engine"))

        st.divider()
        _render_about_software(lang)

    with col_proj:
        _render_section_header("6.2", t("settings_projects", lang), "New · Save · Open")
        proj_name = st.text_input("Tên dự án (Project Name)", key=_w("project_name"))
        b_new, b_save, b_dl = st.columns(3)
        if b_new.button("🆕 Tạo dự án mới", use_container_width=True):
            reset_project_state(st.session_state, keep_lang=True)
            st.toast(t("proj_new_ok", lang))
            st.rerun()

        if b_save.button("💾 Lưu dự án", type="primary", use_container_width=True):
            saved_p = save_project(proj_name, st.session_state)
            st.success(f"✅ {t('proj_saved_ok', lang)}: `{saved_p}`")

        # Cho phép tải về file dự án .spectproj.json
        cur_payload = {
            "project_name": proj_name,
            "state": {k: st.session_state.get(k, v) for k, v in PROJECT_STATE_DEFAULTS.items()},
        }
        b_dl.download_button(
            "📥 Tải file dự án (.json)",
            data=json.dumps(cur_payload, indent=2, ensure_ascii=False),
            file_name=f"{proj_name or 'SPECT_Project'}.spectproj.json",
            mime="application/json",
            use_container_width=True,
        )

        st.divider()
        st.markdown("##### 📂 Mở dự án đã lưu (`projects/`)")
        saved_list = list_projects()
        if saved_list:
            for item in saved_list:
                r1, r2, r3, r4 = st.columns([2.2, 1.4, 0.8, 0.8])
                r1.markdown(f"**{item['name']}**  \n<span style='font-size:11px; color:#94a3b8;'>{item['modified']} ({item['size_kb']})</span>", unsafe_allow_html=True)
                if r3.button("📂 Mở", key=f"open_{item['filename']}", use_container_width=True):
                    loaded_name = load_project(Path(item["path"]), st.session_state)
                    st.toast(f"✅ {t('proj_loaded_ok', lang)}: {loaded_name}")
                    st.rerun()
                if r4.button("🗑️", key=f"del_{item['filename']}", use_container_width=True):
                    Path(item["path"]).unlink(missing_ok=True)
                    st.rerun()
        else:
            st.info("Chưa có dự án nào được lưu trong thư mục `projects/`.")

        up_proj = st.file_uploader("Hoặc mở file dự án từ máy tính (.spectproj.json / .json)", type=["json"])
        if up_proj:
            try:
                payload = json.loads(up_proj.getvalue().decode("utf-8"))
                loaded_name = load_project_from_dict(payload, st.session_state)
                st.success(f"✅ {t('proj_loaded_ok', lang)}: {loaded_name}")
                st.rerun()
            except Exception as ex:
                st.error(f"Không thể đọc file dự án: {ex}")


def _browse_local_folder(prompt: str = "Chọn thư mục", initial_dir: str = "") -> Optional[str]:
    """Mở hộp thoại chọn thư mục gốc của hệ điều hành (macOS Finder / cross-platform)."""
    if sys.platform == "darwin":
        safe_prompt = prompt.replace('"', '\\"')
        init_path = Path(initial_dir).expanduser() if initial_dir else None
        if init_path and init_path.exists():
            safe_init = str(init_path.resolve()).replace('"', '\\"')
            script = f'POSIX path of (choose folder with prompt "{safe_prompt}" default location POSIX file "{safe_init}")'
        else:
            script = f'POSIX path of (choose folder with prompt "{safe_prompt}")'
        try:
            res = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=60)
            if res.returncode == 0 and res.stdout.strip():
                chosen = res.stdout.strip()
                return chosen.rstrip("/") if len(chosen) > 1 else chosen
        except Exception:
            return None
        return None

    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title=prompt, initialdir=initial_dir or None)
        root.destroy()
        return chosen or None
    except Exception:
        return None


def _on_browse_folder(target_key: str, prompt: str, reopen_flag: str = "reopen_new_proj_dialog") -> None:
    """Callback chạy trước khi widget khởi tạo để cập nhật đường dẫn thư mục hợp lệ trong Streamlit."""
    picked = _browse_local_folder(prompt, st.session_state.get(target_key, ""))
    if picked:
        st.session_state[target_key] = picked
    st.session_state[reopen_flag] = True


def _render_new_project_form(lang: str) -> None:
    """Nội dung hộp thoại Tạo dự án mới (Tên, Vị trí lưu, Thư mục kết quả, Mô tả)."""
    st.caption("Thiết lập thông tin cơ bản cho dự án mô phỏng SPECT/CT mới.")
    if "dlg_new_name" not in st.session_state:
        st.session_state["dlg_new_name"] = f"SPECT_Project_{time.strftime('%m%d_%H%M')}"
    if "dlg_new_dir" not in st.session_state:
        st.session_state["dlg_new_dir"] = st.session_state.get("project_dir", "projects")
    if "dlg_new_outdir" not in st.session_state:
        st.session_state["dlg_new_outdir"] = "data/outputs"

    new_name = st.text_input("Tên dự án (Project Name)", key="dlg_new_name")

    d_col1, d_col2 = st.columns([3.2, 1.1])
    with d_col1:
        new_dir = st.text_input("Vị trí lưu file dự án (Thư mục)", key="dlg_new_dir")
    with d_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button(
            "📂 Duyệt...",
            key="dlg_browse_proj_dir",
            use_container_width=True,
            on_click=_on_browse_folder,
            args=("dlg_new_dir", "Chọn thư mục lưu file dự án"),
        )

    o_col1, o_col2 = st.columns([3.2, 1.1])
    with o_col1:
        new_out_dir = st.text_input("Thư mục lưu kết quả mô phỏng", key="dlg_new_outdir")
    with o_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button(
            "📂 Duyệt...",
            key="dlg_browse_out_dir",
            use_container_width=True,
            on_click=_on_browse_folder,
            args=("dlg_new_outdir", "Chọn thư mục lưu kết quả mô phỏng"),
        )

    new_desc = st.text_area("Thông tin mô tả dự án", placeholder="Ví dụ: Mô phỏng Dual-Head Tc-99m với phantom NEMA IEC...", height=90, key="dlg_new_desc")

    b1, b2 = st.columns(2)
    if b1.button("✅ Tạo & Bắt đầu", type="primary", use_container_width=True, key="dlg_btn_create"):
        reset_project_state(st.session_state, keep_lang=True)
        st.session_state["project_name"] = (new_name or "SPECT_Project_01").strip()
        st.session_state["project_dir"] = (new_dir or "projects").strip()
        st.session_state["cfg_output_dir"] = (new_out_dir or "data/outputs").strip()
        st.session_state["project_description"] = new_desc.strip()
        saved_p = save_project(st.session_state["project_name"], st.session_state, save_dir=st.session_state["project_dir"])
        st.session_state["home_modal"] = None
        st.session_state["project_opened"] = True
        st.session_state["active_nav_page"] = "nav_detector"
        st.toast(f"✅ Đã tạo dự án: {saved_p}")
        st.rerun()
    if b2.button("Hủy", use_container_width=True, key="dlg_btn_cancel_new"):
        st.session_state["home_modal"] = None
        st.rerun()


def _render_open_project_form(lang: str) -> None:
    """Nội dung hộp thoại Mở dự án cũ từ máy tính."""
    st.caption("Chọn thư mục chứa dự án hoặc duyệt trực tiếp file `.spectproj.json` trên máy.")
    if "dlg_open_dir" not in st.session_state:
        st.session_state["dlg_open_dir"] = st.session_state.get("project_dir", "projects")

    od1, od2 = st.columns([3.0, 1.3])
    with od1:
        open_dir = st.text_input("Thư mục chứa dự án", key="dlg_open_dir")
    with od2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.button(
            "📂 Chọn thư mục...",
            key="dlg_browse_open_dir",
            use_container_width=True,
            on_click=_on_browse_folder,
            args=("dlg_open_dir", "Chọn thư mục chứa dự án cần mở", "reopen_open_proj_dialog"),
        )

    dir_path = Path((open_dir or "").strip())
    if dir_path.is_dir():
        found_files = sorted(
            list(dir_path.glob("*.spectproj.json")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not found_files:
            found_files = sorted(list(dir_path.glob("*.json")), key=lambda p: p.stat().st_mtime, reverse=True)
        if found_files:
            st.markdown(f"**Tìm thấy {len(found_files)} file dự án trong `{dir_path}`:**")
            for pf in found_files[:8]:
                r1, r2 = st.columns([3.2, 1.0])
                r1.markdown(f"📄 **{pf.name}**")
                if r2.button("📂 Mở", key=f"dlg_pick_{pf}", use_container_width=True):
                    try:
                        loaded_name = load_project(pf, st.session_state)
                        st.session_state["home_modal"] = None
                        st.session_state["project_opened"] = True
                        st.session_state["active_nav_page"] = "nav_detector"
                        st.toast(f"✅ {t('proj_loaded_ok', lang)}: {loaded_name}")
                        st.rerun()
                    except Exception as ex:
                        st.error(f"Lỗi đọc file: {ex}")
        else:
            st.info(f"Không tìm thấy file `.spectproj.json` nào trong `{dir_path}`.")

    st.divider()
    up_proj = st.file_uploader(
        "Hoặc duyệt trực tiếp file dự án trên máy (.spectproj.json / .json)",
        type=["json"],
        key="dlg_open_uploader",
    )
    if up_proj is not None:
        try:
            payload = json.loads(up_proj.getvalue().decode("utf-8"))
            loaded_name = load_project_from_dict(payload, st.session_state)
            st.session_state["home_modal"] = None
            st.session_state["project_opened"] = True
            st.session_state["active_nav_page"] = "nav_detector"
            st.toast(f"✅ {t('proj_loaded_ok', lang)}: {loaded_name}")
            st.rerun()
        except Exception as ex:
            st.error(f"Không thể đọc file dự án: {ex}")

    if st.button("Đóng", use_container_width=True, key="dlg_btn_cancel_open"):
        st.session_state["home_modal"] = None
        st.rerun()


if hasattr(st, "dialog"):
    @st.dialog("🆕 Tạo dự án mô phỏng mới")
    def _show_new_project_dialog(lang: str) -> None:
        _render_new_project_form(lang)

    @st.dialog("📂 Mở dự án cũ từ máy")
    def _show_open_project_dialog(lang: str) -> None:
        _render_open_project_form(lang)


def _render_page_home(lang: str) -> None:
    """Trang đầu tiên khi mở app: Tạo mới / Mở dự án cũ, Giới thiệu phần mềm & Dự án gần đây."""
    _render_page_header(t("page0_title", lang), t("page0_subtitle", lang))

    # Tự động mở lại hộp thoại Tạo/Mở dự án nếu vừa duyệt chọn thư mục xong
    if st.session_state.pop("reopen_new_proj_dialog", False):
        if hasattr(st, "dialog"):
            _show_new_project_dialog(lang)
        else:
            st.session_state["home_modal"] = "new"
    elif st.session_state.pop("reopen_open_proj_dialog", False):
        if hasattr(st, "dialog"):
            _show_open_project_dialog(lang)
        else:
            st.session_state["home_modal"] = "open"

    # Hàng nút thao tác chính: Tạo dự án mới & Mở dự án cũ
    is_proj_opened = bool(st.session_state.get("project_opened", False))
    if is_proj_opened:
        act_c1, act_c2, act_c3 = st.columns([1.2, 1.2, 1.6], gap="medium")
    else:
        act_c1, act_c2 = st.columns(2, gap="medium")
        act_c3 = None

    with act_c1:
        if st.button("🆕  Tạo dự án mới", type="primary", use_container_width=True, key="home_btn_new"):
            if hasattr(st, "dialog"):
                _show_new_project_dialog(lang)
            else:
                st.session_state["home_modal"] = "new"
    with act_c2:
        if st.button("📂  Mở dự án cũ từ máy", use_container_width=True, key="home_btn_open"):
            if hasattr(st, "dialog"):
                _show_open_project_dialog(lang)
            else:
                st.session_state["home_modal"] = "open"
    if act_c3 is not None:
        with act_c3:
            cur_p = st.session_state.get("project_name", "SPECT_Project_01")
            if st.button(f"▶️  Tiếp tục dự án hiện tại ({cur_p})", use_container_width=True, key="home_btn_continue"):
                st.session_state["active_nav_page"] = "nav_detector"
                st.rerun()

    # Fallback cho Streamlit phiên bản cũ không có st.dialog
    if not hasattr(st, "dialog"):
        if st.session_state.get("home_modal") == "new":
            with st.container(border=True):
                st.subheader("🆕 Tạo dự án mô phỏng mới")
                _render_new_project_form(lang)
        elif st.session_state.get("home_modal") == "open":
            with st.container(border=True):
                st.subheader("📂 Mở dự án cũ từ máy")
                _render_open_project_form(lang)

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Phía dưới: Mô tả phần mềm (trái) & Các dự án gần đây (phải)
    col_about, col_recent = st.columns([1.05, 1.35], gap="large")

    with col_about:
        _render_section_header("ℹ️", t("about_title", lang), "v2.0.0 · GATE 10")
        _render_about_software(lang)
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style="
                background: rgba(15, 23, 42, 0.45);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 8px;
                padding: 12px 14px;
                font-size: 0.81rem;
                color: #cbd5e1;
                line-height: 1.65;
            ">
                <div style="font-weight:600; color:#e2e8f0; margin-bottom:6px;">✨ Các chức năng chính</div>
                <div>• <b>Hình học SPECT & Dual-Head:</b> Đầu dò đơn/kép (180°/90°/45°), Collimator LEHR/MEGP/Custom, tinh thể NaI(Tl)/CZT & mô hình 3D trực quan.</div>
                <div>• <b>Phantom & Nguồn phóng xạ:</b> 6 Phantom chuẩn (Cylinder, Box, Torso, NEMA IEC, Jaszczak, Voxelized), 6 phân bố nguồn, quy đổi HU → Mật độ (Schneider).</div>
                <div>• <b>Trình xem DICOM TPS 4 Cửa sổ:</b> Hiển thị đồng thời Axial, Coronal, Sagittal & 3D Volume, chỉnh WW/WL, SPECT Fusion & bật/tắt/chọn màu Contour cơ quan.</div>
                <div>• <b>Vật lý, Digitizer & Tính Liều:</b> Geant4 Physics List, Energy/Spatial Blur, cửa sổ TEW, <code>DoseActor</code> 3D & bảng Liều cơ quan (DVH).</div>
                <div>• <b>Thực thi & Phân tích:</b> Đa luồng CPU, Variance Reduction (AA, GFF, Scatter Splitting), Sinogram, FWHM, Phổ năng lượng & xuất script Python độc lập.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_recent:
        _render_section_header("🕒", "Các dự án gần đây", "projects/")
        saved_list = list_projects()
        if saved_list:
            for item in saved_list[:8]:
                with st.container(border=True):
                    r_info, r_open, r_del = st.columns([3.0, 0.9, 0.5])
                    desc_line = f"<div style='font-size:11.5px; color:#cbd5e1; margin-top:2px;'>{item['description']}</div>" if item.get("description") else ""
                    r_info.markdown(
                        f"**{item['name']}**  \n"
                        f"<span style='font-size:11px; color:#94a3b8;'>{item['modified']} · {item['size_kb']} · `{item['path']}`</span>"
                        f"{desc_line}",
                        unsafe_allow_html=True,
                    )
                    if r_open.button("📂 Mở", key=f"home_open_{item['filename']}", use_container_width=True):
                        loaded_name = load_project(Path(item["path"]), st.session_state)
                        st.session_state["project_opened"] = True
                        st.session_state["active_nav_page"] = "nav_detector"
                        st.toast(f"✅ {t('proj_loaded_ok', lang)}: {loaded_name}")
                        st.rerun()
                    if r_del.button("🗑️", key=f"home_del_{item['filename']}", use_container_width=True):
                        Path(item["path"]).unlink(missing_ok=True)
                        st.rerun()
        else:
            st.info("Chưa có dự án nào được lưu gần đây. Hãy nhấn **🆕 Tạo dự án mới** hoặc **📂 Mở dự án cũ từ máy** để bắt đầu.")


# ==============================================================================
# MAIN APPLICATION & SIDEBAR NAVIGATION
# ==============================================================================
def main() -> None:
    _init_session_defaults()
    lang = st.session_state.get("app_lang", "vi")

    col_title, col_gear = st.columns([11.0, 1.0])
    with col_title:
        st.title(t("app_title", lang))
        st.caption(t("app_subtitle", lang))
    with col_gear:
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
        _render_gear_settings_menu(lang)

    # Sidebar cố định: Điều hướng Trang + Tài nguyên + Tóm tắt cấu hình
    project_opened = bool(st.session_state.get("project_opened", False))
    with st.sidebar:
        st.markdown(f"### {t('nav_header', lang)}")
        st.markdown(
            """
            <style>
            section[data-testid="stSidebar"] div[data-testid="stButton"] button {
                justify-content: flex-start !important;
                text-align: left !important;
                border-radius: 8px !important;
                padding: 0.45rem 0.75rem !important;
                font-weight: 500 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        if "active_nav_page" not in st.session_state:
            st.session_state["active_nav_page"] = "nav_home"

        if project_opened:
            nav_items = [
                ("nav_home", "🏠"),
                ("nav_detector", "📡"),
                ("nav_phantom", "🫀"),
                ("nav_physics", "⚛️"),
                ("nav_run", "🚀"),
                ("nav_results", "📊"),
                ("nav_settings", "⚙️"),
            ]
        else:
            nav_items = [("nav_home", "🏠")]
            st.session_state["active_nav_page"] = "nav_home"

        if st.session_state.get("active_nav_page") == "nav_source":
            st.session_state["active_nav_page"] = "nav_phantom"
        for nav_key, icon in nav_items:
            is_active = st.session_state.get("active_nav_page") == nav_key
            if st.button(
                f"{icon}  {t(nav_key, lang)}",
                key=f"btn_{nav_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state["active_nav_page"] = nav_key
                st.rerun()

        if not project_opened:
            st.info("🔒 Hãy **Tạo dự án mới** hoặc **Mở dự án cũ** ở màn hình chính để mở khóa các mục cài đặt mô phỏng.")

        selected_page = st.session_state.get("active_nav_page", "nav_home") if project_opened else "nav_home"

        st.divider()
        sidebar_sys_slot = st.empty()
        sidebar_prog_slot = st.empty()
        cfg = _build_config_from_state()
        _render_sidebar_resources(sidebar_sys_slot, cfg.execution.number_of_threads, lang)
        if project_opened:
            if st.session_state.get("sim_status") == "success":
                sidebar_prog_slot.success("✅ Mô phỏng hoàn tất (100%)")
            elif st.session_state.get("sim_status") == "error":
                sidebar_prog_slot.error("❌ Lỗi thực thi")

            st.divider()
            st.subheader(t("cfg_summary_header", lang))
            head_str = f"2 tấm ({cfg.motion.dual_head_angle_deg:.0f}°)" if cfg.motion.dual_head else "1 tấm"
            st.markdown(
                f"""
                - **Đầu dò:** `{head_str}` | `{cfg.collimator.preset}` | `{cfg.crystal.material}`
                - **Quỹ đạo:** `{cfg.motion.n_projections}` góc, ROR `{cfg.motion.radius_of_rotation_mm:.0f} mm`
                - **Phantom:** `{cfg.phantom.phantom_type}`
                - **Nguồn:** `{cfg.source.isotope}` — `{cfg.source.activity_mbq:.2f} MBq` (`{cfg.source.distribution}`)
                - **DoseActor:** `{'Bật' if cfg.dosimetry.enable_dose_actor else 'Tắt'}`
                """
            )

    # Render đúng trang được chọn từ Sidebar (không cần cuộn lên trên để chuyển tab)
    if selected_page == "nav_home":
        _render_page_home(lang)
    elif selected_page == "nav_detector":
        _render_page_detector(lang)
    elif selected_page == "nav_phantom":
        _render_page_phantom(lang)
    elif selected_page == "nav_physics":
        _render_page_physics_digitizer(lang)
    elif selected_page == "nav_run":
        _render_page_run(sidebar_sys_slot, sidebar_prog_slot, lang)
    elif selected_page == "nav_results":
        _render_page_results(lang)
    elif selected_page == "nav_settings":
        _render_page_settings(lang)


if __name__ == "__main__":
    main()
