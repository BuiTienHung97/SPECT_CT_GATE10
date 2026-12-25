# SPECT-CT GATE 10 Simulator

Ứng dụng Web (Streamlit) thiết lập, chạy và phân tích dữ liệu mô phỏng hệ thống **SPECT** bằng engine Monte Carlo **GATE 10 (`opengate`)** sử dụng Python API thuần túy.

---

## 1. Yêu cầu hệ thống & Cài đặt môi trường

Khuyến nghị sử dụng **Conda** (Miniconda / Mambaforge) với **Python 3.10 – 3.12** (OpenGATE hỗ trợ tốt nhất trên Linux và macOS x86_64/arm64).

### Bước 1: Tạo môi trường Conda mới
```bash
conda create -n gate10_spect python=3.11 -y
conda activate gate10_spect
```

### Bước 2: Cài đặt thư viện phụ thuộc
Di chuyển vào thư mục dự án và cài đặt từ `requirements.txt`:
```bash
cd /Users/hungbt/Desktop/SPECT_CT_GATE10
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý cho macOS / Linux khi cài `opengate`:**
> - `pip install opengate` sẽ tự động tải gói `opengate-core` (Geant4 pre-compiled wheels) và dữ liệu hạt nhân Geant4 trong lần chạy đầu tiên (cần kết nối Internet, dung lượng ~1–2 GB).
> - Nếu muốn dùng chế độ hiển thị 3D **Qt/OpenGL** (`sim.visu = True`), trên Linux cần cài thêm `libgl1` / `qt6` hoặc chạy với `visu_type = "qt"`.

### Bước 3: Kiểm tra cài đặt `opengate`
```bash
python -c "import opengate as gate; print('OpenGATE version:', gate.__version__)"
```

---

## 2. Cách chạy ứng dụng Web (Streamlit)

Kích hoạt môi trường `gate10_spect` và chạy lệnh:
```bash
conda activate gate10_spect
streamlit run app.py
```
Trình duyệt sẽ tự động mở tại địa chỉ: `http://localhost:8501`.

---

## 3. Kịch bản chạy thử nghiệm mẫu (Tc-99m + Water Phantom + LEHR)

1. Mở giao diện Streamlit tại `http://localhost:8501`.
2. **Tab 1 (Hệ thống & Hình học):**
   - Số góc chiếu: `12`, Góc bắt đầu: `0°`, Góc kết thúc: `360°`, Bán kính quay ROR: `250 mm`, Thời gian/góc: `1.0 s`.
   - Collimator: Chọn `LEHR` (tự động điền đường kính lỗ `1.11 mm`, vách `0.16 mm`, chiều dài `24.05 mm`).
   - Tinh thể: `NaI(Tl)`, kích thước `540 x 400 x 9.525 mm`.
3. **Tab 2 (Nguồn & Phantom):**
   - Phantom: `Hình trụ nước chuẩn (Water Cylinder)` (`R = 100 mm`, `L = 200 mm`).
   - Nguồn: `Tc-99m` (`140.5 keV`), phân bố `point` tại `(0, 0, 0)`, hoạt độ `1.0 MBq` (hoặc `0.1 MBq` để chạy test nhanh).
4. **Tab 3 (Vật lý & Digitizer):**
   - Physics List: `QGSP_BERT_EMZ`, Production cuts: `1.0 mm`.
   - Energy resolution: `9.5%`, Spatial FWHM: `3.6 mm`.
   - Cửa sổ Photopeak: `126 – 154 keV`, Scatter: `104 – 126 keV`.
5. **Tab 4 (Chạy & Xuất Script):**
   - Chọn số luồng CPU ở Sidebar (ví dụ `4` luồng).
   - Nhấn **🚀 Chạy Mô phỏng GATE 10** và theo dõi log trực tiếp.
   - Có thể nhấn **📥 Xuất Script Python GATE 10 (.py)** để tải file chạy độc lập trên HPC/Cluster.
6. **Tab 5 (Phân tích Kết quả):**
   - Xem ảnh chiếu 2D từng góc quay, điều chỉnh Colormap / độ tương phản, lưu ảnh `.png`.
   - Xem phổ năng lượng tương tác (đánh dấu vùng Scatter & Photopeak) và các chỉ số **Total Counts**, **Sensitivity (cps/MBq)**, **Scatter-to-Primary Ratio (SPR)**.
