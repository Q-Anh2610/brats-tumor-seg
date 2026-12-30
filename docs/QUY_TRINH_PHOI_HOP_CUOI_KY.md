# QUY TRÌNH PHỐI HỢP & KẾ HOẠCH THỰC HIỆN (CUỐI KỲ)

**Đề tài:** Phân đoạn khối u não từ ảnh MRI (Whole Tumor – Semantic Segmentation 2D/2.5D, ghép mask 3D)  
**Môn học:** Một số vấn đề về thị giác máy tính | **Nhóm 12 (2 thành viên)** | **Định hướng:** Nghiên cứu  
**Thành viên A:** Vũ Nguyễn Quỳnh Anh | **Thành viên B:** Trịnh Thị Thu Huyền  
**Repo chung:** `https://github.com/Q-Anh2610/brats-tumor-seg` (cập nhật tới commit `4a2bc85`, 30/12/2026)

---

## 1. Hiện trạng đầu kỳ cuối (Đối chiếu từ GitHub)

### Đã hoàn thành ở Giữa kỳ (khóa cứng làm nền tảng)
- **Quy ước chung v1.1:** ảnh `224×224`, 4 kênh `[T1, T1ce, T2, FLAIR]` (`[t1n, t1c, t2w, t2f]` ở Africa), hướng `RAS+`, `configs/splits.json` (`seed=42`: 259 train / 55 val / 55 test), loss `0.5 BCEWithLogits + 0.5 SoftDiceLoss`.
- **Dataset đã tiền xử lý trên Kaggle:**
  - BraTS 2020 (369 ca): `anhvunguyenquynh/brats2020-preprocessed-224-v11`
  - BraTS-Africa (146 ca = 95 Glioma + 51 U khác): `trinhthuhuyenhuyen/brats-africa-preprocessed-224-v11`
- **Mô hình nền tảng U-Net++ 2D (A):**
  - Best Val 3D Dice (epoch 22): `0.9124 ± 0.0412`
  - Kết quả chính thức trên tập Test 55 ca (`results/unetpp_2d/eval_run02/summary.csv`):
    - **Dice 3D:** `0.9016 ± 0.0687` (trung vị `0.9218`)
    - **IoU 3D:** `0.8271 ± 0.1031` (trung vị `0.8550`)
    - **HD95:** `10.10 ± 16.99 mm` (trung vị `4.12 mm`, có ngoại lai `83.51 / 65.06 / 53.92 mm` do cụm dương tính giả rời rạc)
- **Module đánh giá & trực quan hóa dùng chung (B):** `src/eval/` và `src/viz/` (hiện tại mới hỗ trợ tập `BraTS20_Training_*` qua `splits.json`, cần mở rộng cho BraTS-Africa ở cuối kỳ).

### Tiến độ cuối kỳ mới nhất của Thành viên B trên GitHub (`4a2bc85` – 30/12/2026)
- **Đã xong phần mã nguồn & kiểm thử cho SegFormer-B0:**
  - `src/models/segformer.py`, `src/train/train_segformer.py`, `src/train/predict_segformer.py`
  - `configs/train_segformer_b0.yaml`, `requirements-segformer.txt`, `docs/SEGFORMER_B0.md`
  - `notebooks/B_train_segformer_b0.ipynb`, `tests/test_segformer.py`
  - *Cải tiến kỹ thuật tốt B đã áp dụng:* ghi đơn vị `mm` vào NIfTI header (`out_nii.header.set_xyzt_units("mm")`), lưu lịch sử đầy đủ cả epoch dừng sớm, chặn ghi đè thư mục output đang có file.
- **Chưa có kết quả thực nghiệm thật của SegFormer-B0** (trong `docs/SEGFORMER_B0.md` ghi rõ *"Đây là code thí nghiệm, chưa có kết quả huấn luyện trên dữ liệu thật"*).
- **Chưa triển khai:** TransUNet, chạy train/eval SegFormer-B0 thật, mở rộng `src/eval/` cho BraTS-Africa, ablation loss, phân tích domain shift trên đặc trưng encoder, bảng so sánh 3 họ kiến trúc + kiểm định Wilcoxon + chạy nhiều seed.

---

## 2. Mục tiêu cuối kỳ, Câu hỏi nghiên cứu & Thứ tự ưu tiên

Mọi thí nghiệm cuối kỳ đều phục vụ trả lời **3 câu hỏi nghiên cứu (RQ)**:
- **RQ1 (Ngữ cảnh liên lát 2D vs 2.5D — A chủ trì):** U-Net++ 2.5D (ghép 3 hoặc 5 lát lân cận) có cải thiện Dice 3D và đặc biệt là HD95 so với U-Net++ 2D không? (Nhất là ở biên u và các lát đầu/cuối khối u.)
- **RQ2 (So sánh 3 họ kiến trúc — B chủ trì, A cung cấp số liệu U-Net++):** CNN thuần (`U-Net++`), lai CNN–Transformer (`TransUNet`) và Transformer nhẹ (`SegFormer-B0`) khác nhau thế nào về độ chính xác, độ ổn định theo ca (Wilcoxon) và chi phí tính toán (số tham số, VRAM, thời gian huấn luyện/suy luận)?
- **RQ3 (Tổng quát hóa ngoài nguồn — A + B cùng chạy, B phân tích domain shift):** Mô hình huấn luyện trên BraTS 2020 giảm hiệu năng bao nhiêu khi kiểm thử trực tiếp trên BraTS-Africa (95 Glioma & 51 U khác), và khác biệt nào của dữ liệu giải thích mức giảm đó?

### Thứ tự ưu tiên (nếu quỹ thời gian gấp)
1. **Bắt buộc (phải xong trước tiên):** Đủ 3 họ kiến trúc (`U-Net++`, `SegFormer-B0`, `TransUNet`) có kết quả đánh giá 3D đầy đủ trên tập test BraTS 2020.
2. **Quan trọng cho định hướng Nghiên cứu:** U-Net++ 2.5D (RQ1), Hậu xử lý 3D, Kiểm thử ngoài nguồn BraTS-Africa (RQ3), Ablation (2–3 thí nghiệm), Phân tích lỗi (A) & Domain shift + Wilcoxon (B).
3. **Nâng cao / có thể cắt bớt nếu thiếu thời gian:** Tách vùng não nâng cao (brain extraction), Trực quan hóa 3D nâng cao (mesh 3D), Ablation thứ 3 (FLAIR đơn kênh vs 4 kênh).

---

## 3. Bảng tổng hợp phân công công việc Cuối kỳ

| STT | Hạng mục | Phụ trách | Trạng thái (31/12) | Sản phẩm đầu ra cần có |
| :-: | :--- | :---: | :---: | :--- |
| 1 | **U-Net++ 2.5D (3 lát & 5 lát)** — RQ1 | **A** | Chưa làm | Code `2.5D`, checkpoint, `per_case.csv` & `summary.csv` trên test BraTS 2020 |
| 2 | **Hậu xử lý 3D (LCC / lọc cụm nhỏ)** | **A** | Chưa làm | Script hậu xử lý, bảng đo cải thiện Dice & HD95 (tune trên val, báo trên test) |
| 3 | **Ablation (phần A):** số lát (1/3/5), có/không Augmentation *(tùy chọn: FLAIR-only)* | **A** | Chưa làm | Bảng kết quả ablation + phân tích nguyên nhân |
| 4 | **SegFormer-B0** (huấn luyện & đánh giá) — RQ2 | **B** | Xong code, chưa train thật | Checkpoint, `per_case.csv`, `summary.csv`, log chi phí (params/VRAM/time) |
| 5 | **TransUNet** (cài đặt, huấn luyện & đánh giá) — RQ2 | **B** | Chưa làm | Code, checkpoint, `per_case.csv`, `summary.csv`, log chi phí |
| 6 | **Ablation (phần B):** Dice thuần vs Dice + BCE | **B** | Chưa làm | Bảng so sánh 2 hàm loss |
| 7 | **Mở rộng `src/eval/` chấm BraTS-Africa (146 ca)** | **B** | Chưa làm | Script chấm chuẩn cho 95 Glioma + 51 U khác (dùng chung cho A và B) |
| 8 | **Kiểm thử ngoài nguồn (BraTS-Africa)** — RQ3 | **A + B** | Chưa làm | A chạy cho U-Net++ (2D & 2.5D tốt nhất); B chạy cho SegFormer-B0 & TransUNet |
| 9 | **Phân tích lỗi (Error Analysis)** | **A** | Chưa làm | Phân tích theo thể tích u (nhỏ/vừa/lớn), vị trí lát (đầu/giữa/cuối), ca lỗi nặng |
| 10 | **Phân tích Domain Shift** | **B** | Chưa làm | PCA/t-SNE trên đặc trưng encoder; liên hệ cường độ/thể tích với mức giảm Dice |
| 11 | **So sánh 3 kiến trúc & Kiểm định thống kê** | **B** | Chưa làm | Bảng tổng hợp 3 họ mô hình, chi phí tính toán, Wilcoxon signed-rank, 2–3 seed |
| 12 | **Nâng cao (tùy chọn):** Trực quan hóa 3D (3 mặt cắt / khối 3D) & Tách vùng não | **A** | Chưa làm | Hình 3 mặt cắt (Axial/Coronal/Sagittal) / 3D mesh; ghi chú kiểm tra skull-stripping |
| 13 | **Báo cáo cuối kỳ, Slide & Gói mã nguồn nộp** | **A + B** | Chưa làm | Báo cáo PDF đầy đủ RQ1–RQ3, Slide, README + link tái lập |

---

## 4. Lộ trình thực hiện chi tiết cho Thành viên A (Vũ Nguyễn Quỳnh Anh)

A hoàn toàn có thể **chủ động làm liên tục từ Bước A1 đến A4 và A6 mà không cần chờ B**, chỉ cần đồng bộ ở Bước A5 (chấm BraTS-Africa) và lúc ghép bảng so sánh cuối cùng.

### Bước A1 — Chuẩn hóa nhỏ pipeline hiện có (0,5 ngày)
1. Cập nhật `src/train/predict_3d.py` (hoặc tạo module chung cho cả 2D và 2.5D):
   - Thêm `out_nii.header.set_xyzt_units("mm")` khi lưu `*_pred_wt.nii.gz` (khắc phục cảnh báo `unknown` ở giữa kỳ, đồng bộ với `predict_segformer.py` của B).
   - Bổ sung chế độ đọc danh sách ca trực tiếp từ `--data-dir/metadata/*.json` (không bó cứng vào `configs/splits.json`) để dùng luôn cho tập **BraTS-Africa (146 ca)** ở Bước A5.
2. Ghi lại thông số **chi phí tính toán của U-Net++ 2D** (tổng số tham số, VRAM peak, thời gian/epoch ~231s trên L4, tổng số epoch 31, thời gian suy luận 1 ca) vào 1 file JSON/CSV chuẩn để giao B lập bảng RQ2.

### Bước A2 — Xây dựng & Huấn luyện U-Net++ 2.5D (Trả lời RQ1) (2–3 ngày)
1. **Thiết kế dữ liệu 2.5D (`src/datasets/brats25d_dataset.py`):**
   - Với lát tâm $z$ và số lát $S \in \{3, 5\}$ (bán kính $k = (S-1)/2 \in \{1, 2\}$): lấy các lát $[z-k, \dots, z, \dots, z+k]$ (kẹp biên `clip(0, Z-1)` ở hai đầu trục Z).
   - Ghép dọc theo chiều kênh → đầu vào có kích thước `[4*S, 224, 224]`:
     - **3 lát (`S=3`):** `12 kênh`
     - **5 lát (`S=5`):** `20 kênh`
   - Mask mục tiêu vẫn là lát tâm $z$ (`[1, 224, 224]`).
   - Giữ nguyên **tuyệt đối** mọi quy ước để so sánh công bằng với 2D: cùng `configs/splits.json` (`259/55/55`), cùng lấy mẫu lát train (`100%` lát có u + `50%` lát não không u), cùng Augmentation (áp dụng **cùng phép biến đổi hình học** cho cả $S$ lát trong 1 mẫu!), cùng loss `0.5 BCE + 0.5 SoftDice`, cùng `AdamW`, `CosineAnnealingLR`, `early_stopping_patience=10`.
2. **Mô hình (`src/models/unetpp.py`):**
   - Dùng `smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights="imagenet", in_channels=4*S, classes=1)` (SMP tự động khởi tạo trọng số tầng conv1 từ ImageNet sang 12 hoặc 20 kênh).
3. **Huấn luyện & Đánh giá trên Colab Pro (GPU L4 hoặc A100):**
   - Tạo `configs/train_unetpp_25d_s3.yaml`, `configs/train_unetpp_25d_s5.yaml` và notebook `notebooks/A_03_train_unetpp_25d.ipynb`.
   - Train 2 lần chạy tách biệt: `unetpp_25d_s3` và `unetpp_25d_s5` (lưu checkpoint riêng trên Drive, không ghi đè).
   - Lưu đầy đủ `training_history.csv`, `training_curves.png`, chi phí tính toán (params, VRAM peak, s/epoch).
   - Xuất 55 file `*_pred_wt.nii.gz` cho tập **val** và **test** (lưu cả tập val để phục vụ Bước A3!).
   - Chạy `python -m src.eval.evaluate` trên 55 ca test cho cả `2.5D-3` và `2.5D-5` → so sánh trực tiếp Dice 3D, IoU 3D, HD95 (mean ± SD & median) với U-Net++ 2D.

### Bước A3 — Hậu xử lý 3D (3D Post-processing) (1 ngày)
- **Động lực trực tiếp từ kết quả giữa kỳ:** U-Net++ 2D có HD95 trung vị rất tốt (`4.12 mm`) nhưng trung bình bị kéo lên `10.10 ± 16.99 mm` do các đốm dự đoán rời rạc ở xa khối u (như ca `217`: 83.51 mm, `280`: 65.06 mm, `259`: 53.92 mm).
- **Cách làm chuẩn nghiên cứu (tránh rò rỉ dữ liệu test):**
  1. Viết script `src/postprocess/postprocess_3d.py` (dùng `scipy.ndimage.label` 3D với liên thông 6 hoặc 26 hướng) thử các chiến lược:
     - **PP1 – Largest Connected Component (LCC):** chỉ giữ 1 thành phần liên thông lớn nhất (có bảo vệ trường hợp mask rỗng).
     - **PP2 – Lọc cụm nhỏ theo ngưỡng thể tích / tỷ lệ:** loại bỏ các thành phần có số voxel `< min_voxels` (ví dụ 200, 500, 1000 voxel) hoặc `< ratio * max_component_size` (ví dụ 5%, 10%) — vừa giữ được u đa ổ nếu có, vừa bỏ nhiễu nhỏ!
  2. **Chọn phương pháp & ngưỡng hậu xử lý trên tập `val` (55 ca)** dựa theo cải thiện Dice và HD95.
  3. **Khóa tham số đã chọn rồi áp dụng đúng 1 lần lên tập `test` (55 ca)** cho cả U-Net++ 2D và U-Net++ 2.5D tốt nhất.
  4. Chạy `src/eval/evaluate.py` để có bảng định lượng **Trước vs Sau hậu xử lý 3D** + vẽ overlay so sánh trên các ca ngoại lai HD95 (`217`, `280`, `259`).

### Bước A4 — Thí nghiệm Ablation (phần của A) (1–2 ngày)
1. **Ablation 1 (đã có từ A2):** Số lát lân cận — **1 lát (2D) vs 3 lát (2.5D) vs 5 lát (2.5D)**.
2. **Ablation 2 (bắt buộc làm):** **Có Augmentation vs Không Augmentation**
   - Giữ nguyên kiến trúc, seed `42`, splits, loss, optimizer; chỉ tắt toàn bộ augmentation (`aug_cfg: null`) trên U-Net++ 2D (hoặc bản 2.5D tốt nhất).
   - Chạy đánh giá trên tập test (và tốt nhất chạy thêm trên BraTS-Africa để thấy tác dụng của augmentation lên khả năng tổng quát hóa!).
3. **Ablation 3 (tùy chọn nếu còn thời gian):** **FLAIR đơn kênh (1 kênh) vs 4 chuỗi MRI (4 kênh)** trên U-Net++ 2D để đánh giá đóng góp của thông tin đa chuỗi.

### Bước A5 — Kiểm thử ngoài nguồn (External Test) trên BraTS-Africa (1 ngày)
- Dùng trực tiếp các checkpoint đã train trên BraTS 2020 (**không fine-tune**, không dùng Africa chỉnh siêu tham số):
  1. U-Net++ 2D (bản giữa kỳ)
  2. U-Net++ 2.5D tốt nhất (và bản có hậu xử lý 3D)
  3. *(Nếu có)* Bản không Augmentation (so sánh độ nhạy domain shift)
- Tải dataset Kaggle `trinhthuhuyenhuyen/brats-africa-preprocessed-224-v11` trên Colab → chạy predict cho toàn bộ **146 ca** → xuất 146 file `*_pred_wt.nii.gz` (ghi đơn vị `mm`).
- Chạy qua module đánh giá BraTS-Africa dùng chung do B chuẩn bị (tách riêng **95 ca Glioma**, **51 ca U khác** và tổng **146 ca**).

### Bước A6 — Phân tích lỗi chuyên sâu (Error Analysis) (1 ngày)
Viết script `src/analysis/error_analysis.py` và xuất bảng + biểu đồ cho tập test BraTS 2020 (và BraTS-Africa):
1. **Phân nhóm theo thể tích khối u WT (nhỏ / vừa / lớn):** chia theo tam phân vị (tertiles) hoặc ngưỡng cm³ của tập test → so sánh Dice & HD95 giữa 3 nhóm (kiểm tra xem mô hình yếu nhất ở nhóm u nhỏ hay u lớn).
2. **Phân nhóm theo vị trí lát cắt dọc trục Z (đầu / giữa / cuối khối u):** với mỗi ca, chia đoạn lát chứa u thành 3 vùng (20% lát đầu, 60% lát giữa, 20% lát cuối) → tính Dice theo vùng cho **2D vs 2.5D** để kiểm chứng trực tiếp giả thuyết **RQ1** (*"cải thiện rõ nhất ở các lát đầu/cuối khối u"*).
3. **Phân tích ca lỗi nặng nhất:** kiểm tra Top 5 ca Dice thấp nhất (như `048`, `275`) và Top 5 ca HD95 cao nhất (`217`, `280`, `259`), đối chiếu với overlay để phân loại nguyên nhân (bỏ sót vùng phù nề mờ, đốm FP xa, ranh giới không rõ, ca HGG/LGG).

### Bước A7 — Hạng mục nâng cao (Làm nếu còn thời gian) (0,5–1 ngày)
1. **Trực quan hóa 3D (`src/viz/viz_3d.py`):** chọn 2–3 ca tiêu biểu (1 ca tốt, 1 ca lỗi/đã sửa bằng hậu xử lý 3D) để vẽ:
   - Hình **3 mặt cắt trực giao** (Axial, Coronal, Sagittal) chồng GT và dự đoán.
   - Hình **khối bề mặt 3D (3D surface mesh)** dùng `skimage.measure.marching_cubes` + `matplotlib`/`plotly` đặt cạnh nhau GT vs Dự đoán.
2. **Tách vùng não (Brain extraction / skull-stripping):**
   - Kiểm tra & trình bày rõ trong báo cáo rằng cả BraTS 2020 và BraTS-Africa đều đã qua bước skull-stripping từ nguồn (voxel ngoài hộp sọ bằng 0).
   - Thực hiện kiểm tra định lượng bước tạo mask não bằng ngưỡng + phép toán hình thái học (closing/fill holes trên hợp 4 chuỗi MRI) để loại bỏ lỗ rỗng giả bên trong não hoặc các điểm nhiễu ngoài hộp sọ (nếu có) và đo ảnh hưởng lên chuẩn hóa/dự đoán.

### Bước A8 — Báo cáo, Slide & Đóng gói nộp cuối kỳ (2 ngày, phối hợp với B)
- Viết các phần báo cáo thuộc trách nhiệm A: U-Net++ 2.5D, Hậu xử lý 3D, Ablation (số lát + augmentation), kết quả External Test của U-Net++, Phân tích lỗi, Trực quan hóa 3D / Tách vùng não.
- Cùng B tổng hợp trả lời **RQ1–RQ3**, viết Kết luận, Hạn chế, Hướng cải tiến, hoàn thiện Slide và `README.md`.

---

## 5. Lộ trình thực hiện của Thành viên B (Trịnh Thị Thu Huyền)

1. **Hoàn tất SegFormer-B0 (đã xong code ở `4a2bc85`):**
   - Chạy huấn luyện thật trên Colab, xuất 55 mask test, chấm bằng `src/eval/evaluate.py`, lưu `per_case.csv`, `summary.csv`, `training_history.csv`, đường cong train, overlay và log chi phí tính toán (params, VRAM, thời gian).
2. **Cài đặt, huấn luyện & đánh giá TransUNet:**
   - Triển khai `src/models/transunet.py`, `src/train/train_transunet.py`, `src/train/predict_transunet.py`, `configs/train_transunet.yaml`, `notebooks/B_train_transunet.ipynb`.
   - Huấn luyện cùng giao thức v1.1 (`splits.json`, `224×224`, `Dice + BCE`), ghi nhận đầy đủ kết quả test 55 ca + chi phí tính toán.
3. **Mở rộng module đánh giá cho BraTS-Africa (`src/eval/evaluate_africa.py` hoặc cờ `--dataset africa`):**
   - Hỗ trợ cấu trúc file `*-seg.nii.gz` và tập nhãn `{0, 1, 2, 3}` (WT = `{1, 2, 3}`) của 146 ca Africa; xuất bảng riêng cho **95 Glioma**, **51 U khác** và tổng **146 ca**.
   - **Ưu tiên giao sớm cho A** để cả hai chạy External Test đồng bộ trên cùng một thước đo.
4. **Chạy External Test (BraTS-Africa) cho SegFormer-B0 và TransUNet.**
5. **Ablation Loss (phần B):** So sánh **Dice thuần** vs **0.5 Dice + 0.5 BCE** trên một mô hình cố định (ví dụ SegFormer-B0 hoặc U-Net++ 2D).
6. **Phân tích Domain Shift:**
   - Trích xuất đặc trưng từ encoder (ví dụ bottleneck của mô hình đã train trên BraTS 2020) cho cả BraTS 2020 và BraTS-Africa → vẽ **PCA / t-SNE**.
   - Phân tích tương quan giữa mức giảm Dice trên từng ca Africa với thể tích u, cường độ tín hiệu và phân nhóm bệnh lý (Glioma vs U khác).
7. **So sánh 3 kiến trúc & Kiểm định thống kê:**
   - Ghép `per_case.csv` của U-Net++ (A gửi), SegFormer-B0 và TransUNet → lập bảng tổng hợp 3 họ mô hình + bảng chi phí tính toán (RQ2).
   - Chạy kiểm định ghép cặp **Wilcoxon signed-rank** theo từng ca trên tập test (và trên BraTS-Africa) để xác nhận chênh lệch có ý nghĩa thống kê ($p < 0.05$) hay không.
   - Chạy **2–3 seed** (ví dụ `seed = 42, 123, 2024`) cho mô hình chính để đánh giá độ ổn định huấn luyện.
8. **Viết báo cáo & Slide phần B + tổng hợp cùng A.**

---

## 6. Các điểm chạm & Bàn giao bắt buộc giữa A và B

| Mốc chạm | Chiều bàn giao | Nội dung bàn giao cụ thể | Thời điểm cần xong |
| :--- | :---: | :--- | :--- |
| **Chạm 1 – Thống nhất chuẩn log cuối kỳ** | A ↔ B | Chốt 3 điểm: (1) mọi `predict_*.py` đều ghi `set_xyzt_units("mm")`; (2) thống nhất file `compute_cost.json` (params, trainable_params, peak_vram_mb, sec_per_epoch, total_train_sec, infer_sec_per_case, gpu_name, batch_size); (3) tên thư mục kết quả trong `results/`. | Ngay đầu giai đoạn cuối kỳ |
| **Chạm 2 – Module chấm BraTS-Africa** | **B → A** | B push `src/eval/evaluate_africa.py` (hoặc cập nhật `evaluate.py` hỗ trợ Africa 146 ca, tách 95 Glioma & 51 U khác) lên `main`. | Trước khi A chạy Bước A5 |
| **Chạm 3 – Số liệu U-Net++ cho bảng tổng hợp & Wilcoxon** | **A → B** | A push `per_case.csv`, `summary.csv`, `compute_cost.json` của U-Net++ 2D, U-Net++ 2.5D (3 & 5 lát), U-Net++ sau hậu xử lý 3D (trên BraTS 2020 test & BraTS-Africa) lên `main`. | Sau khi A xong A2, A3, A5 |
| **Chạm 4 – Kiểm tra chéo kết quả & Ghép báo cáo** | A ↔ B | Đối chiếu toàn bộ số liệu trong bảng RQ1–RQ3, kiểm tra không mâu thuẫn giữa text–bảng–biểu đồ, ghép báo cáo PDF, slide và cập nhật `README.md`. | 2–3 ngày trước hạn nộp |

---

## 7. Tổ chức Repo, Branch & Môi trường chạy Cuối kỳ

### Quy ước nhánh Git & cấu trúc thư mục bổ sung
- Mỗi người làm trên nhánh riêng, tránh đè file nhau:
  - **A:** `feat/a-unetpp-25d`, `feat/a-postprocess-error-analysis`, `feat/a-ablation-africa`
  - **B:** `feat/b-segformer-results`, `feat/b-transunet`, `feat/b-eval-africa-stats`
- Cấu trúc bổ sung trong repo:
```text
brats-tumor-seg/
├── configs/
│   ├── train_unetpp_25d_s3.yaml        # [A]
│   ├── train_unetpp_25d_s5.yaml        # [A]
│   ├── train_unetpp_no_aug.yaml        # [A]
│   ├── train_segformer_b0.yaml         # [B - đã có]
│   └── train_transunet.yaml            # [B]
├── src/
│   ├── datasets/brats25d_dataset.py    # [A]
│   ├── postprocess/postprocess_3d.py   # [A]
│   ├── analysis/error_analysis.py      # [A]
│   ├── viz/viz_3d.py                   # [A - tùy chọn]
│   ├── models/transunet.py             # [B]
│   ├── train/train_transunet.py        # [B]
│   ├── eval/evaluate_africa.py         # [B - dùng chung]
│   └── analysis/stats_and_domain.py    # [B]
├── notebooks/
│   ├── A_03_train_unetpp_25d.ipynb     # [A]
│   ├── A_04_postprocess_ablation_error.ipynb  # [A]
│   ├── A_05_eval_africa_unetpp.ipynb   # [A]
│   ├── B_train_segformer_b0.ipynb      # [B - đã có]
│   ├── B_train_transunet.ipynb         # [B]
│   └── B_domain_shift_wilcoxon.ipynb   # [B]
└── results/
    ├── unetpp_2d/                      # [A - đã có]
    ├── unetpp_25d_s3/                  # [A]
    ├── unetpp_25d_s5/                  # [A]
    ├── unetpp_postprocess/             # [A]
    ├── unetpp_ablation_no_aug/         # [A]
    ├── segformer_b0/                   # [B]
    ├── transunet/                      # [B]
    ├── africa_external_eval/           # [A + B, tách thư mục con theo từng model]
    └── final_comparison/               # [B - bảng 3 model, Wilcoxon, domain shift]
```

### Khuyến nghị tài nguyên Colab Pro cho Thành viên A
- **GPU L4 (24GB VRAM, AMP bật):** đủ thoải mái cho `U-Net++ 2.5D (3 lát / 5 lát)` và `Ablation no-aug` (ước lượng ~4–5 phút/epoch, ~2–2,5 giờ/lần train với early stopping).
- **GPU A100:** chỉ dùng nếu muốn chạy nhanh hơn gấp ~2 lần cho bản 5 lát (20 kênh) hoặc khi cần chạy gấp.
- **CPU / T4:** dùng cho Bước A3 (Hậu xử lý 3D), Bước A5 (Suy luận Africa 146 ca dùng T4/L4 chỉ mất vài phút), Bước A6 (Phân tích lỗi).
- **Lưu trữ:** giữ nguyên chiến lược giữa kỳ — tải dataset preprocessed từ Kaggle vào `/content/`, lưu checkpoint `.pth` và mask `.nii.gz` trên Google Drive theo thư mục riêng từng thí nghiệm (`brats_final_unetpp_25d_s3`, `brats_final_unetpp_25d_s5`,...), chỉ đẩy CSV, JSON, biểu đồ và mã nguồn lên GitHub.
