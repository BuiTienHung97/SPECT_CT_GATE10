"""
Quản lý Dự án (Project Manager) cho phép:
  - Tạo dự án mới (khôi phục tham số mặc định)
  - Lưu cấu hình dự án hiện tại ra file `.spectproj.json` trong thư mục `projects/`
  - Mở lại dự án cũ từ danh sách hoặc từ file `.json` tải lên
  - Xoá dự án không cần thiết
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List


PROJECTS_DIR = Path("projects")


# Danh sách tất cả các khóa tham số được lưu trong dự án & st.session_state
PROJECT_STATE_DEFAULTS: Dict[str, Any] = {
    "project_name": "SPECT_Project_01",
    "project_dir": "projects",
    "project_description": "",
    "app_lang": "vi",
    # 1. Đầu dò & Quỹ đạo
    "cfg_coll_preset": "LEHR",
    "cfg_hole_d": 1.11,
    "cfg_septal_t": 0.16,
    "cfg_hole_l": 24.05,
    "cfg_detailed_holes": True,
    "cfg_crystal_mat": "NaI(Tl)",
    "cfg_cryst_x": 540.0,
    "cfg_cryst_y": 400.0,
    "cfg_cryst_z": 9.525,
    "cfg_lead_shield": 12.0,
    "cfg_back_comp": 25.0,
    "cfg_world_xyz": 1500.0,
    "cfg_n_proj": 12,
    "cfg_ror_mm": 250.0,
    "cfg_angle_start": 0.0,
    "cfg_angle_end": 360.0,
    "cfg_time_per_proj": 1.0,
    "cfg_dual_head": False,
    "cfg_dual_head_angle": 180.0,
    # 2. Phantom & SPECT/CT
    "cfg_phantom_type": "water_cylinder",
    "cfg_cyl_r": 100.0,
    "cfg_cyl_l": 200.0,
    "cfg_box_sx": 200.0,
    "cfg_box_sy": 200.0,
    "cfg_box_sz": 200.0,
    "cfg_box_mat": "G4_WATER",
    "cfg_torso_rx": 150.0,
    "cfg_torso_ry": 110.0,
    "cfg_torso_l": 220.0,
    "cfg_torso_organs": True,
    "imported_ct_path": None,
    "imported_organ_mask_path": None,
    "cfg_hu_conv_mode": "schneider_density",
    "cfg_dens_tol": 0.05,
    "cfg_hu_mat_path": None,
    "cfg_hu_dens_path": None,
    "cfg_organ_map_str": "1:Gan (Liver), 2:Thận trái (L Kidney), 3:Thận phải (R Kidney), 4:Lách (Spleen), 5:Khối u (Tumor)",
    # 3. Nguồn phóng xạ
    "cfg_isotope": "Tc-99m",
    "cfg_activity_mbq": 1.0,
    "cfg_dist_type": "point",
    "cfg_pos_x": 0.0,
    "cfg_pos_y": 0.0,
    "cfg_pos_z": 0.0,
    "cfg_sphere_r": 15.0,
    "cfg_src_cyl_r": 20.0,
    "cfg_src_cyl_l": 80.0,
    "cfg_src_box_x": 40.0,
    "cfg_src_box_y": 40.0,
    "cfg_src_box_z": 40.0,
    "cfg_bg_act_mbq": 0.0,
    "imported_spect_path": None,
    # 4. Vật lý, Digitizer & Liều lượng
    "cfg_physics_list": "QGSP_BERT_EMZ",
    "cfg_gamma_cut": 1.0,
    "cfg_electron_cut": 1.0,
    "cfg_positron_cut": 1.0,
    "cfg_crystal_cut": 0.1,
    "cfg_enable_decay": False,
    "cfg_adder_policy": "EnergyWeightedCentroidPosition",
    "cfg_det_eff": 1.0,
    "cfg_e_res": 9.5,
    "cfg_e_blur_method": "InverseSquare",
    "cfg_s_fwhm": 3.6,
    "cfg_use_trunc_gauss": True,
    "cfg_dead_time_us": 0.0,
    "cfg_dead_time_policy": "NonParalyzable",
    "cfg_mat_size": 128,
    "cfg_pix_size": 4.2,
    "cfg_photopeak_min": 126.0,
    "cfg_photopeak_max": 154.0,
    "cfg_scatter_min": 104.0,
    "cfg_scatter_max": 126.0,
    "cfg_enable_tew": False,
    "cfg_upper_sc_min": 154.0,
    "cfg_upper_sc_max": 174.0,
    "cfg_save_root": True,
    "cfg_enable_dose": False,
    "cfg_dose_score_in": "material",
    "cfg_dose_unc": True,
    "cfg_dose_res_hours": 1.0,
    "cfg_dose_ct_ds": 2,
    "cfg_dose_grid_n": 50,
    # 5. Thực thi
    "cfg_output_dir": "data/outputs",
    "cfg_output_prefix": "spect",
    "cfg_n_threads": 4,
    "cfg_visu_type": "qt",
    "cfg_seed_mode": "auto",
    "cfg_random_seed": 42,
    "cfg_random_engine": "MixMaxRng",
    "cfg_check_overlap": True,
    "cfg_progress_bar": True,
    "cfg_enable_aa": False,
    "cfg_enable_ff": False,
    "cfg_enable_ss": False,
    "cfg_ss_factor": 10,
}


def ensure_projects_dir() -> Path:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    return PROJECTS_DIR


def sanitize_project_filename(name: str) -> str:
    clean = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in (name or "").strip())
    return clean or "SPECT_Project"


def save_project(project_name: str, session_state: Any, save_dir: str = None) -> Path:
    """Lưu toàn bộ tham số cấu hình dự án hiện tại ra file JSON."""
    target_dir_str = (save_dir or session_state.get("project_dir") or str(PROJECTS_DIR)).strip()
    target_dir = Path(target_dir_str) if target_dir_str else PROJECTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_project_filename(project_name)
    payload: Dict[str, Any] = {
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_name": project_name or safe_name,
        "project_dir": str(target_dir),
        "project_description": session_state.get("project_description", ""),
        "state": {},
    }
    for key, default_val in PROJECT_STATE_DEFAULTS.items():
        payload["state"][key] = session_state.get(key, default_val)

    out_path = target_dir / f"{safe_name}.spectproj.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def load_project_from_dict(payload: Dict[str, Any], session_state: Any) -> str:
    """Nạp dữ liệu dự án từ dict JSON vào `st.session_state`."""
    state_dict = payload.get("state", payload)
    for key, default_val in PROJECT_STATE_DEFAULTS.items():
        if key in state_dict:
            session_state[key] = state_dict[key]
        else:
            session_state[key] = default_val
    proj_name = payload.get("project_name") or state_dict.get("project_name") or "Loaded_Project"
    session_state["project_name"] = proj_name
    for k in list(session_state.keys()):
        if isinstance(k, str) and k.startswith("_w_"):
            session_state.pop(k, None)
    session_state["_persisted_cfg"] = {
        k: session_state.get(k, v) for k, v in PROJECT_STATE_DEFAULTS.items()
    }
    return str(proj_name)


def load_project(project_path: Path, session_state: Any) -> str:
    """Đọc file `.spectproj.json` và nạp vào `st.session_state`."""
    with open(project_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return load_project_from_dict(payload, session_state)


def list_projects() -> List[Dict[str, str]]:
    """Liệt kê tất cả các dự án đã lưu trong thư mục `projects/`."""
    ensure_projects_dir()
    items: List[Dict[str, str]] = []
    for p in sorted(PROJECTS_DIR.glob("*.spectproj.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        stat = p.stat()
        mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        desc = ""
        proj_display = p.name.replace(".spectproj.json", "")
        try:
            with open(p, "r", encoding="utf-8") as f:
                meta = json.load(f)
            proj_display = meta.get("project_name") or proj_display
            desc = meta.get("project_description") or meta.get("state", {}).get("project_description", "")
        except Exception:
            pass
        items.append(
            {
                "name": str(proj_display),
                "description": str(desc),
                "filename": p.name,
                "path": str(p),
                "modified": mtime,
                "size_kb": f"{stat.st_size / 1024.0:.1f} KB",
            }
        )
    return items


def reset_project_state(session_state: Any, keep_lang: bool = True) -> None:
    """Khôi phục tất cả tham số về mặc định để tạo dự án mới."""
    cur_lang = session_state.get("app_lang", "vi")
    for key, default_val in PROJECT_STATE_DEFAULTS.items():
        session_state[key] = default_val
    if keep_lang:
        session_state["app_lang"] = cur_lang
    for k in list(session_state.keys()):
        if isinstance(k, str) and k.startswith("_w_"):
            session_state.pop(k, None)
    session_state["_persisted_cfg"] = {
        k: session_state.get(k, v) for k, v in PROJECT_STATE_DEFAULTS.items()
    }
    session_state.pop("sim_logs", None)
    session_state.pop("sim_status", None)
    session_state.pop("sim_status_msg", None)
