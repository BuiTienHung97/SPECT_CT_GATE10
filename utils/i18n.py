"""
Hệ thống đa ngôn ngữ (Tiếng Việt / English) cho giao diện SPECT/CT GATE 10 Simulator.
"""

from typing import Dict

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "vi": {
        "app_title": "🔬 Mô phỏng SPECT/CT GATE 10",
        "app_subtitle": "Nền tảng mô phỏng Monte Carlo SPECT/CT, Dual-Head, DICOM & Tính Liều Cơ quan",
        "nav_header": "🧭 Điều hướng Chức năng",
        "nav_home": "0. Trang chủ Dự án",
        "nav_detector": "1. Hình học SPECT",
        "nav_phantom": "2. Phantom",
        "nav_physics": "3. Vật lý & Ghi nhận",
        "nav_run": "4. Thực thi Mô phỏng",
        "nav_results": "5. Kết quả & Liều lượng",
        "nav_settings": "6. Cài đặt & Dự án",
        "proj_header": "📁 Dự án (Project)",
        "proj_current": "Dự án hiện tại",
        "proj_new": "🆕 Mới",
        "proj_save": "💾 Lưu",
        "proj_open": "📂 Mở",
        "proj_saved_ok": "Đã lưu dự án",
        "proj_loaded_ok": "Đã mở dự án",
        "proj_new_ok": "Đã tạo dự án mới (khôi phục mặc định).",
        "sys_res_header": "🖥️ Tài nguyên Hệ thống",
        "cfg_summary_header": "📋 Tóm tắt Cấu hình",
        "page0_title": "Khởi tạo & Quản lý Dự án Mô phỏng",
        "page0_subtitle": "Tạo dự án mới, mở dự án đã lưu hoặc xem lại các dự án gần đây",
        "page1_title": "1. Hình học SPECT",
        "page1_subtitle": "SPECT Geometry & Gantry — Đầu dò Gamma, Collimator & Quỹ đạo quay",
        "page2_title": "2. Phantom & Nguồn phóng xạ",
        "page2_subtitle": "Hình học Phantom, Dữ liệu SPECT/CT (DICOM) & Nguồn phóng xạ bên trong Phantom",
        "page4_title": "3. Vật lý & Ghi nhận tín hiệu",
        "page4_subtitle": "Geant4 Physics List · Chuỗi số hóa Digitizer · DoseActor & Liều cơ quan",
        "page5_title": "4. Thực thi Mô phỏng",
        "page5_subtitle": "Tham số thực thi · Tăng tốc giảm phương sai · Điều khiển GATE 10",
        "page6_title": "5. Kết quả & Liều lượng",
        "page6_subtitle": "Ảnh chiếu 2D · Sinogram · FWHM · Phổ năng lượng · Bản đồ Liều & DVH",
        "page7_title": "6. Cài đặt Phần mềm & Quản lý Dự án",
        "btn_run_sim": "🚀 Chạy Mô phỏng GATE 10",
        "btn_visu_3d": "👁️ Test Hình học 3D (0 sự kiện)",
        "btn_export_py": "📥 Xuất Script Python (.py)",
        "btn_clear_log": "🧹 Clear thông báo & Log",
        "lang_label": "Ngôn ngữ giao diện (Language)",
        "settings_general": "Cài đặt chung & Ngôn ngữ",
        "settings_projects": "Quản lý Dự án (Tạo mới / Mở / Lưu)",
        "gear_tooltip": "Cài đặt nhanh & Giới thiệu phần mềm",
        "about_title": "Giới thiệu Phần mềm",
        "about_version": "Phiên bản v2.0.0 (2026) · Nền tảng GATE 10 (OpenGATE / Geant4)",
        "about_author_label": "Tác giả / Phát triển",
        "about_author_val": "Hung B.T. · Medical Physics & Monte Carlo Simulation",
        "about_stack_label": "Công nghệ lõi",
        "about_stack_val": "OpenGATE 10 · Geant4 · SimpleITK · PyDICOM · Plotly · Streamlit",
        "about_desc": (
            "Phần mềm mô phỏng Monte Carlo SPECT/CT hỗ trợ đầu dò đơn & kép (Dual-Head), "
            "nhiều hình học Phantom & phân bố nguồn, nhập dữ liệu DICOM SPECT/CT bệnh nhân, "
            "chuyển đổi HU → Mật độ (Schneider), tính toán liều hấp thụ 3D & liều cơ quan (DVH), "
            "cùng trình xem ảnh TPS MPR & Organ Contours."
        ),
        "about_open_full": "⚙️ Mở Cài đặt & Dự án",
    },
    "en": {
        "app_title": "🔬 SPECT/CT GATE 10 Simulator",
        "app_subtitle": "Monte Carlo SPECT/CT Simulation, Dual-Head, DICOM & Organ Dosimetry Platform",
        "nav_header": "🧭 Navigation",
        "nav_home": "0. Project Home",
        "nav_detector": "1. SPECT Geometry",
        "nav_phantom": "2. Phantom",
        "nav_physics": "3. Physics & Digitizer",
        "nav_run": "4. Run Simulation",
        "nav_results": "5. Results & Dosimetry",
        "nav_settings": "6. Settings & Projects",
        "proj_header": "📁 Project",
        "proj_current": "Current Project",
        "proj_new": "🆕 New",
        "proj_save": "💾 Save",
        "proj_open": "📂 Open",
        "proj_saved_ok": "Project saved",
        "proj_loaded_ok": "Project loaded",
        "proj_new_ok": "Created new project (defaults restored).",
        "sys_res_header": "🖥️ System Resources",
        "cfg_summary_header": "📋 Configuration Summary",
        "page0_title": "Project Hub & Workspace",
        "page0_subtitle": "Create a new simulation project, open an existing file, or resume recent work",
        "page1_title": "1. SPECT Geometry",
        "page1_subtitle": "Gamma Detector, Collimator & Gantry Orbit Configuration",
        "page2_title": "2. Phantom & Radiation Source",
        "page2_subtitle": "Phantom Geometry, Patient SPECT/CT (DICOM) & Internal Source Configuration",
        "page4_title": "3. Physics & Digitizer",
        "page4_subtitle": "Geant4 Physics List · Digitizer Chain · DoseActor & Organ Dosimetry",
        "page5_title": "4. Run Simulation",
        "page5_subtitle": "Execution Parameters · Variance Reduction · GATE 10 Runner",
        "page6_title": "5. Results & Dosimetry",
        "page6_subtitle": "2D Projections · Sinogram · FWHM · Energy Spectrum · 3D Dose & DVH",
        "page7_title": "6. Application Settings & Project Management",
        "btn_run_sim": "🚀 Run GATE 10 Simulation",
        "btn_visu_3d": "👁️ Test 3D Geometry (0 events)",
        "btn_export_py": "📥 Export Python Script (.py)",
        "btn_clear_log": "🧹 Clear Logs & Status",
        "lang_label": "Interface Language",
        "settings_general": "General Settings & Language",
        "settings_projects": "Project Management (New / Open / Save)",
        "gear_tooltip": "Quick Settings & About Software",
        "about_title": "About Software",
        "about_version": "Version v2.0.0 (2026) · Powered by GATE 10 (OpenGATE / Geant4)",
        "about_author_label": "Author / Developer",
        "about_author_val": "Hung B.T. · Medical Physics & Monte Carlo Simulation",
        "about_stack_label": "Core Stack",
        "about_stack_val": "OpenGATE 10 · Geant4 · SimpleITK · PyDICOM · Plotly · Streamlit",
        "about_desc": (
            "Monte Carlo SPECT/CT simulation platform supporting Single/Dual-Head detectors, "
            "parametric phantoms & source distributions, clinical patient SPECT/CT DICOM import, "
            "Schneider HU → Density conversion, 3D Dose & Organ Dosimetry (DVH), "
            "and a TPS-style MPR & Organ Contours viewer."
        ),
        "about_open_full": "⚙️ Open Full Settings & Projects",
    },
}


def t(key: str, lang: str = "vi") -> str:
    """Lấy chuỗi dịch theo ngôn ngữ hiện tại (`vi` hoặc `en`)."""
    lang_dict = TRANSLATIONS.get(lang, TRANSLATIONS["vi"])
    return lang_dict.get(key, TRANSLATIONS["vi"].get(key, key))
