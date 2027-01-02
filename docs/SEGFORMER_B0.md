# SegFormer-B0 theo pipeline U-Net++ của QA

Phần này được phát triển từ `train_unetpp.py`, `predict_3d.py`, `train_config.yaml`
và notebook `A_02_train_unetpp.ipynb` ở commit `9794cf7` của nhóm.
Kết quả thực nghiệm test 55 ca đã có trong [results/segformer_b0](../results/segformer_b0/README.md).
Xem ghi chú về VRAM train chưa được ghi và phạm vi thời gian khi so sánh chi phí.

## Tương ứng với code của QA

| File của QA | File SegFormer-B0 |
| --- | --- |
| `src/models/unetpp.py` | `src/models/segformer.py` |
| `src/train/train_unetpp.py` | `src/train/train_segformer.py` |
| `src/train/predict_3d.py` | `src/train/predict_segformer.py` |
| `configs/train_config.yaml` | `configs/train_segformer_b0.yaml` |
| `notebooks/A_02_train_unetpp.ipynb` | `notebooks/B_train_segformer_b0.ipynb` |

Train/predict giữ luồng xử lý của QA. Dùng trực tiếp `BraTS2DDataset`,
`prepare_mmap_cache` và `SoftDiceBCELoss` hiện có. Giữ cách lấy mẫu lát,
augmentation, AdamW, CosineAnnealingLR, AMP và lựa chọn checkpoint theo val Dice.
Code mới ghi đủ lịch sử của epoch dừng sớm và từ chối ghi đè thư mục train đã có file.

## Điểm riêng của SegFormer

- Encoder `nvidia/mit-b0` pretrained ImageNet-1k; decoder phân đoạn WT khởi tạo mới.
- Chuyển convolution đầu vào RGB sang bốn kênh MRI bằng trung bình trọng số RGB,
  lặp bốn lần rồi nhân 3/4. Đây là lựa chọn khởi tạo của thí nghiệm.
- Logits được nội suy bilinear về H x W, trả tensor `[B, 1, H, W]`, không sigmoid trong model.
- Dùng trực tiếp dữ liệu z-score của nhóm; không thêm ImageProcessor chuẩn hóa RGB.
- Khi predict, dựng model không pretrained rồi nạp toàn bộ checkpoint, không tải encoder.
- Batch size khởi đầu 8, num_workers 2; cấu hình QA là 32 và 4. Ghi rõ khi so sánh.
- Mask dự đoán từ metadata BraTS 2020 được ghi đơn vị mm, phù hợp affine mm của nguồn này.

Nguồn: https://huggingface.co/nvidia/mit-b0
và https://huggingface.co/docs/transformers/model_doc/segformer

## Chạy trên Colab

Mở notebook B_train_segformer_b0, chọn GPU và chạy từ trên xuống.
Notebook clone code trực tiếp từ nhánh `main` của GitHub, cài thư viện và chỉ gọi
code lõi trong `src/`. Không cần upload ZIP code; chọn `kaggle.json` khi xác thực dữ liệu.

Dataset QA: `anhvunguyenquynh/brats2020-preprocessed-224-v11`.
Dùng nguyên `configs/splits.json` với 259/55/55 ca, không chia lại.
Nếu Kaggle riêng tư cần tài khoản được QA cấp quyền.

Sau khi cài `requirements-segformer.txt`, các lệnh CLI tương tự QA:

```bash
python -m src.train.train_segformer --data-dir /content/data/brats2020 --output-dir /content/drive/MyDrive/BrainTumorProject/segformer_b0/run01/train
python -m src.train.predict_segformer --checkpoint /content/drive/MyDrive/BrainTumorProject/segformer_b0/run01/train/best_model.pth --data-dir /content/data/brats2020 --split-name test --out-dir /content/drive/MyDrive/BrainTumorProject/segformer_b0/run01/pred_test
python -m src.eval.evaluate --raw-dir /path/to/raw_cases --pred-dir /content/drive/MyDrive/BrainTumorProject/segformer_b0/run01/pred_test --out-dir /content/drive/MyDrive/BrainTumorProject/segformer_b0/run01/eval_test
```

RAW phải trực tiếp chứa các thư mục ca `BraTS20_Training_*`.
Nếu RAW còn lồng thư mục HGG/LGG, phải chuẩn bị cấu trúc như module eval của nhóm yêu cầu.
Không bật `--assume-unknown-mm` nếu chưa xác nhận đơn vị nguồn NIfTI.

Val Dice trong trainer giữ cách QA cộng voxel từng ca trên lưới 224, khác với
Dice chính thức trên lưới 3D gốc từ src/eval. Không dùng test/Africa để chọn cấu hình.
Trainer giữ checkpoint kiểu QA và chưa hỗ trợ resume trạng thái optimizer/scheduler.
Nếu Colab ngắt, best_model.pth vẫn dùng predict được; một lần train lại dùng thư mục run mới.

## Kiểm thử

```bash
python -m unittest discover -s tests -p "test_segformer.py" -v
```

Các kiểm thử không tải mạng: forward/backward ở 224, hình chữ nhật,
checkpoint round-trip, chuyển trọng số 3 -> 4 kênh và từ chối cấu hình không phù hợp.
Có thể chạy thử 2 epoch bằng `--epochs 2`, lưu vào thư mục riêng để kiểm tra pipeline
trước lần chạy chính thức.


## Dừng sớm khi cải thiện không đáng kể

- `early_stopping_patience: 10`, `early_stopping_min_delta: 0.001`.
- Sau mỗi epoch, xét Val Dice theo ca trên lưới 224; dừng sau 10 epoch không tăng
  **hơn** 0.001 so với mốc cải thiện đáng kể gần nhất, hoặc khi đạt 50 epoch.
- Ví dụ 0.9000 → 0.9004 → 0.9008 chưa đặt lại bộ đếm; 0.9012 đặt lại và trở thành mốc mới.
- `best_model.pth` vẫn lưu mọi mức tăng Dice, độc lập với min_delta; không bỏ mất
  checkpoint tốt nhất chỉ vì mức tăng nhỏ. Khi không cấu hình min_delta, mặc định 0
  giữ cách dừng cũ.
- CSV thêm `early_stop_reference` và `early_stop_wait`. Log in bộ đếm mỗi epoch.
- Notebook dùng thư mục Drive `run02_min_delta_001` cho lần train mới, không ghi đè
  lần trước. Thay đổi này không tự tiếp tục từ checkpoint cũ; trainer chưa hỗ trợ resume.

Kiểm thử điều kiện dừng không cần GPU hay dữ liệu:

```bash
python -m unittest discover -s tests -p "test_segformer_early_stopping.py" -v
```


## Kiểm thử ngoài nguồn BraTS-Africa

Mở [B_test_segformer_africa.ipynb](../notebooks/B_test_segformer_africa.ipynb) trên Colab,
chọn GPU T4/L4 và chạy lần lượt sáu ô. Notebook dùng best checkpoint tại
`MyDrive/brats_final_segformer_b0/run02_min_delta_001/best_model.pth`, không train lại.
Nếu dữ liệu Africa còn trong runtime thì dùng lại, nếu thiếu thì tải từ Kaggle.

Notebook tạo danh sách riêng cho 146 ca để module predict hiện có đọc qua khóa `test`,
không thay `configs/splits.json`. Kết quả chia 95 Glioma và 51 u khác, kiểm tra hình học
trước khi chấm, lưu vào thư mục mới có timestamp và xuất ZIP nhỏ để tải xuống.
Khi đưa lên Git, giải nén ZIP rồi thêm từng file kết quả, không commit file ZIP.

GT Africa khôi phục nearest từ NPZ 224, chưa đối chiếu trực tiếp GT NIfTI gốc.
Giữ HD95 vô hạn nếu có mask rỗng. Chi phí ghi trong notebook là thời gian toàn bộ
tiến trình predict, không so trực tiếp với thời gian forward riêng. Notebook chưa
trích xuất đặc trưng encoder cho PCA/t-SNE.

Đã kiểm tra cú pháp các ô, các cờ CLI và chạy predict bằng mạng SegFormer thật trên
CPU với checkpoint chưa train cùng dữ liệu giả mang ID Africa. Kiểm tra này xác nhận
luồng danh sách ca, khôi phục lưới và đơn vị mm, không phải kết quả kiểm thử Africa thật.


## Kết quả Africa đã chạy

Bộ kết quả đã giải nén nằm ở [results/africa_external_eval/segformer_b0](../results/africa_external_eval/segformer_b0/README.md).
Đủ 146 ca, Dice trung bình 0.82529 và một dự đoán rỗng. Xem ghi chú về HD95 vô hạn,
GT khôi phục từ NPZ và phạm vi đo thời gian trước khi sử dụng trong báo cáo.
