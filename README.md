# Phân đoạn khối u não từ ảnh MRI (BraTS 2020 & BraTS-Africa)

**Môn học:** Một số vấn đề về thị giác máy tính – Trường Đại học Khoa học Tự nhiên (Khoa Toán - Cơ - Tin học)  
**Giảng viên hướng dẫn:** Cao Văn Chung  
**Thành viên thực hiện:** Vũ Nguyễn Quỳnh Anh (A) · Trịnh Thị Thu Huyền (B)

---

## 1. Giới thiệu đề tài
Hệ thống tự động phân đoạn vùng khối u toàn phần (**Whole Tumor – WT**) trên ảnh MRI sọ não đa chuỗi (`T1`, `T1ce`, `T2`, `FLAIR`) theo hướng phân đoạn ngữ nghĩa 2D theo lát cắt axial và khôi phục về mặt nạ 3D trên lưới không gian giải phẫu gốc `(240, 240, 155)`.

- **Dữ liệu chính (`BraTS 2020`, 369 ca):** Chia theo bệnh nhân với `seed = 42` (`259 train / 55 val / 55 test`), dùng để huấn luyện, chọn checkpoint và đánh giá chính thức.
- **Dữ liệu bổ sung (`BraTS-Africa`, 146 ca: 95 Glioma + 51 Other Neoplasms):** Tiền xử lý đồng bộ để khảo sát sự dịch chuyển phân phối (domain shift), giảm chiều bằng PCA 2D và chuẩn bị kiểm thử ngoài nguồn ở cuối kỳ.
- **Mô hình báo cáo giữa kỳ:** `U-Net++ 2D` (`ResNet34` pretrained ImageNet, `in_channels = 4`, hàm loss `0.5 * BCEWithLogits + 0.5 * SoftDice`).

### Kết quả chính thức giai đoạn Giữa kỳ (Tập Test BraTS 2020 – 55 ca, lưới gốc)

| Mô hình | Val 3D Dice | Test Dice 3D ↑ | Test IoU 3D ↑ | Test HD95 (mm) ↓ | Ca dự đoán rỗng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net++ 2D** | `0,9124 ± 0,0412` | **`0,9016 ± 0,0687`** | **`0,8271 ± 0,1031`** | **`10,10 ± 16,99`** *(trung vị `4,12`)* | `0 / 55` |

---

## 2. Cấu trúc thư mục

```text
brats-tumor-seg/
├── configs/
│   ├── splits.json                 # Chia tập cố định 259 train / 55 val / 55 test (seed=42)
│   ├── train_config.yaml           # Cấu hình tiền xử lý, augmentation, model, loss, optimizer
│   └── compare_inputs.json         # Cấu hình đầu vào cho bước so sánh phân bố & PCA
├── src/
│   ├── preprocess/                 # Kiểm định NIfTI, EDA, tiền xử lý 7 bước (224x224), so sánh & PCA
│   ├── datasets/                   # PyTorch Dataset 2D, cache .npy memmap, Augmentation
│   ├── models/                     # Kiến trúc U-Net++ 2D (ResNet34) & hàm loss SoftDiceBCE
│   ├── train/                      # Huấn luyện AMP, tính Val 3D Dice và khôi phục mask 3D gốc
│   ├── eval/                       # Đánh giá 3D trên lưới gốc (Dice, IoU, HD95 mm, xử lý mask rỗng)
│   └── viz/                        # Vẽ ảnh chồng lớp (overlay) và ảnh mẫu MRI đa chuỗi
├── notebooks/                      # 5 sổ tay thực nghiệm chạy trên Google Colab
├── results/                        # Bảng kết quả CSV/JSON, biểu đồ EDA, PCA và ảnh overlay
├── tests/                          # Bộ kiểm thử tự động cho module eval, viz và PCA
└── requirements*.txt               # Danh sách thư viện Python
```

---

## 3. Nguồn dữ liệu

- **Dữ liệu gốc (Raw 3D NIfTI):**
  - [MICCAI BraTS 2020 TrainingData (369 ca – Kaggle)](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)
  - [BraTS-Africa (146 ca – TCIA)](https://www.cancerimagingarchive.net/collection/brats-africa/)
- **Dữ liệu đã qua pipeline tiền xử lý 7 bước (`RAS+`, crop bbox, z-score vùng não, pad vuông, resize `224×224`):**
  - [BraTS 2020 Preprocessed v1.1 (Kaggle)](https://www.kaggle.com/datasets/anhvunguyenquynh/brats2020-preprocessed-224-v11)
  - [BraTS-Africa Preprocessed v1.1 (Kaggle)](https://www.kaggle.com/datasets/trinhthuhuyenhuyen/brats-africa-preprocessed-224-v11)

---

## 4. Hướng dẫn chạy thực nghiệm

### Chạy qua 5 sổ tay Google Colab (`notebooks/`)
Mở tuần tự các sổ tay trong thư mục `notebooks/` trên Google Colab, kết nối Google Drive và xác thực Kaggle API (`kaggle.json`):
1. **`notebooks/A_01_check_and_preprocess.ipynb`**: Kiểm định 369 ca NIfTI BraTS 2020, thống kê & vẽ 4 biểu đồ EDA, tiền xử lý về `224×224`.
2. **`notebooks/B_africa_data.ipynb`**: Kiểm định 146 ca BraTS-Africa, tiền xử lý đồng bộ về `224×224` và kiểm tra hậu xử lý.
3. **`notebooks/B_africa_compare.ipynb`**: Ghép 515 ca, vẽ biểu đồ đối sánh phân bố BraTS 2020 vs BraTS-Africa và giảm chiều PCA 2D.
4. **`notebooks/A_02_train_unetpp.ipynb`** *(GPU L4)*: Huấn luyện U-Net++ 2D và khôi phục 55 mask 3D tập test (`<case_id>_pred_wt.nii.gz`) về lưới gốc.
5. **`notebooks/B_eval_overlay.ipynb`**: Tính chính thức `Dice 3D`, `IoU 3D`, `HD95 (mm)` trên 55 ca test và xuất 6 hình overlay đại diện.

### Kiểm thử tự động (Unit Tests)
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"
```
