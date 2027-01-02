# TransUNet R50–ViT-B/16 cho phân đoạn Whole Tumor

Code chuẩn bị theo `docs/QUY_TRINH_PHOI_HOP_CUOI_KY.md` trên nhánh main tại
`eb6c415276806df71098a6344e68acb7b754e6e4`. Kết quả thực nghiệm đã được bổ sung
trong [results/transunet](../results/transunet/README.md), gồm phiên chính, ablation
Dice thuần và kiểm thử Africa. Xem phạm vi kiểm tra và hạn chế nguồn GT Africa ở đó.

## Kiến trúc

- CNN ResNetV2 với các stage `[3, 4, 9]` + ViT-B/16 (768 chiều, 12 block, 12 head),
  triển khai qua `timm==1.0.32`, encoder `vit_base_r50_s16_224.orig_in21k`.
- Bỏ CLS token/vị trí CLS sau khi nạp trọng số, giữ 196 patch token ở lưới 14×14.
- Decoder U-Net `[256,128,64,16]`, skip CNN từ các lưới 28,56,112 (512,256,64 kênh),
  xuất một kênh logits WT ở 224×224, không sigmoid trong model.
- Đây là tái triển khai cấu trúc TransUNet hybrid bằng timm, không phải bản sao
  nguyên trạng repository gốc. Stem/padding và tổ chức module theo timm; không
  dùng một ViT thuần rồi đặt tên là mô hình lai CNN–Transformer.
- Encoder tự tải pretrained ImageNet-21k; decoder WT khởi tạo mới. Khi predict,
  dựng mạng không pretrained rồi nạp toàn bộ checkpoint, không tải lại encoder.
- timm chuyển convolution RGB sang bốn kênh bằng quy tắc adapt_input_conv.
  Dùng trực tiếp dữ liệu MRI đã z-score, không chuẩn hóa RGB lần nữa.

Nguồn kiến trúc: https://github.com/Beckschen/TransUNet

Nguồn trọng số: https://huggingface.co/timm/vit_base_r50_s16_224.orig_in21k

**Khi báo cáo:** nguồn pretrained ImageNet-21k khác với ImageNet-1k của các baseline;
batch khởi đầu 4 cũng khác các baseline. Không quy mọi chênh lệch kết quả cho riêng
kiến trúc và không ghi rằng tất cả mô hình có điều kiện pretrained giống hệt nhau.

## Cấu trúc file

```text
configs/train_transunet.yaml
requirements-transunet.txt
src/models/transunet.py
src/train/train_transunet.py
src/train/predict_transunet.py
src/train/transunet_runtime.py
notebooks/B_train_transunet.ipynb
tests/test_transunet.py
docs/TRANSUNET.md
```

Các file dùng lại trực tiếp từ dự án: Dataset 2D/cache, SoftDiceBCELoss, hàm train
và validation từ train_unetpp, EarlyStopping, khôi phục 3D từ predict_3d,
src/eval/evaluate.py và src/viz/overlay.py. Không sửa code SegFormer/U-Net++.

## Giao thức huấn luyện

- Dùng dataset `anhvunguyenquynh/brats2020-preprocessed-224-v11` và metadata.
- Giữ nguyên `configs/splits.json`: 259 train, 55 val, 55 test, split seed 42.
- 4 kênh T1/T1ce/T2/FLAIR, ảnh 224×224, mask nhị phân WT.
- Giữ cách lấy mẫu và augmentation chung: toàn bộ lát có u, 50% lát não không u.
- Loss mặc định 0.5 BCEWithLogits + 0.5 SoftDice, AdamW lr 3e-4, weight decay 1e-4,
  CosineAnnealingLR, AMP khi có CUDA, tối đa 50 epoch.
- Dừng sau 10 epoch không tăng Val Dice quá 0.001 so với mốc cải thiện đáng kể.
  Mọi mức tăng Dice vẫn được lưu checkpoint tốt nhất, kể cả dưới min_delta.
- Chọn checkpoint bằng Dice theo ca trên lưới 224 như baseline. Điểm chính thức
  lấy từ evaluate trên NIfTI gốc; không dùng test hoặc Africa chọn tham số.
- Notebook dùng seed train 42 cho phiên chính và ablation loss, không train thêm
  seed 123/2024. Giữ nguyên split bệnh nhân. Seed không bảo đảm kết quả xác định
  tuyệt đối giữa phần cứng/thư viện; pipeline augmentation chung còn có RNG riêng.

## Chạy Colab

Tự đưa các file code mới lên GitHub trước; notebook chỉ clone code từ GitHub,
không yêu cầu upload ZIP. Upload `kaggle.json` của tài khoản có quyền dataset.

1. Chọn GPU T4/L4, mount Drive, cài requirements.
2. Tải dữ liệu và kiểm tra đủ ca/metadata, không trùng split.
3. Nếu cần, bật `DO_SMOKE=True` để chạy thử 2 epoch vào thư mục riêng.
4. Chạy train chính thức vào `MyDrive/brats_final_transunet/run02_seed42`.
5. Predict test 55 ca; script ghi mask NIfTI với đơn vị mm và thời gian inference.
6. Dùng NIfTI gốc để eval và overlay. Có thể chỉ định raw có sẵn trên Drive;
   nếu chưa có, notebook có bước tải dữ liệu gốc, cần đủ dung lượng ổ tạm.

Nếu hết VRAM, giảm batch trong YAML hoặc truyền `--batch-size 2`, ghi lại khi báo cáo.
Trainer từ chối ghi đè run đã có file khi không dùng `--resume`. Với resume,
được tiếp tục đúng run chứa checkpoint; muốn train từ đầu thì chọn run mới.
Code mới hỗ trợ resume đầy đủ từ `last_model.pth` định dạng 2. Checkpoint chỉ có
trọng số của phiên bản cũ không thể phục hồi optimizer đã mất; vẫn dùng predict được.

```bash
pip install -r requirements-transunet.txt
python -m src.train.train_transunet --data-dir /content/data --output-dir /content/drive/MyDrive/brats_final_transunet/run01_seed42
python -m src.train.predict_transunet --checkpoint /content/drive/MyDrive/brats_final_transunet/run01_seed42/best_model.pth --data-dir /content/data --out-dir /content/drive/MyDrive/brats_final_transunet/run01_seed42/preds_test_3d --save-features
python -m src.eval.evaluate --raw-dir /path/to/raw_cases --pred-dir /path/to/preds_test_3d --out-dir /path/to/eval_test
```

RAW trực tiếp chứa các thư mục `BraTS20_Training_*`. Không bật assume-unknown-mm
khi chưa xác nhận đơn vị vật lý từ nguồn dữ liệu.

## Đầu ra và chi phí tính toán

Train tạo best_model.pth, last_model.pth, training_history.csv, training_curves.png,
config_used.yaml, splits_used.json, environment.json và compute_cost.json.

`compute_cost.json` có params/total_params, trainable_params, peak_vram_mb,
sec_per_epoch/avg_sec_per_epoch, total_train_sec, gpu_name, batch_size, seed,
best_epoch/best_val_dice và epochs_completed. Thời gian epoch gồm train + validation,
đã đồng bộ CUDA, chưa gồm ghi checkpoint/biểu đồ. Tổng thời gian gồm vòng lặp và
ghi kết quả, không gồm tải pretrained/tạo cache. VRAM dùng max_memory_allocated,
không phải số MiB toàn hệ thống từ nvidia-smi.

Predict đủ test bổ sung infer_sec_per_case vào compute_cost.json cạnh checkpoint
(hoặc đường dẫn --compute-cost), giữ thông tin GPU/batch train và ghi GPU/batch
inference riêng. Predict một ca thử hoặc Africa không ghi đè chi phí test chính thức.
inference_cost.json có phạm vi thời gian: model + chuyển CPU/GPU, không gồm warm-up,
khôi phục lưới và ghi NIfTI. Khi so sánh các mô hình cần thống nhất phạm vi đo này.

`pred_summary_test.csv` là kiểm tra nhanh lưới 224. `per_case.csv`, `summary.csv`,
`run_manifest.json` và overlay từ module eval/viz mới là bộ kết quả chính thức
trên BraTS 2020. Giữ checkpoint và NIfTI trên Drive; chỉ đưa CSV/JSON/hình lên Git.

## Ablation loss và domain shift

```bash
# Dice thuần: cùng split, seed và kiến trúc, thư mục riêng.
python -m src.train.train_transunet --data-dir /content/data --output-dir /content/drive/MyDrive/brats_final_transunet/dice_only_seed42 --seed 42 --loss dice
# Dự đoán Africa, không fine-tune.
python -m src.train.predict_transunet --checkpoint /path/to/best_model.pth --data-dir /content/africa_data --dataset africa --cache-dir /content/africa_npy_cache --out-dir /path/to/africa_preds --save-features
```

`--save-features` lưu một vector 768 chiều mỗi bệnh nhân, lấy trung bình trên
các lát có não; không dùng mask u chọn lát. Có thể lấy train/val/test bằng
`--split-name` rồi kết hợp CSV cho phân tích PCA/t-SNE sau. Đây là chuẩn bị đầu vào,
chưa tự thực hiện PCA/t-SNE, Wilcoxon hay tổng hợp bảng ba kiến trúc.

Africa dùng index.json, cases/ và metadata/, đọc nhóm 95_Glioma/51_OtherNeoplasms.
Module eval_africa_from_npz hiện có có thể chấm và tách nhóm, nhưng ground truth
được khôi phục từ NPZ đã resize. Cần ghi rõ nguồn GT này và đối chiếu mask gốc
TCIA khi có; không coi đó là đánh giá trực tiếp trên GT NIfTI gốc chưa resize.

## Kiểm thử

```bash
python -m unittest discover -s tests -p "test_transunet.py" -v
```

Kiểm thử dùng mạng R50–ViT-B/16 thật trên CPU với pretrained=False, không tải
dataset hoặc train BraTS. Có kiểm tra tensor/skip, gradient CNN và Transformer,
SGD update, checkpoint round-trip, feature vector, chọn ca và schema chi phí.
Các kiểm thử có thể dùng hơn 1 GiB RAM và tệp checkpoint tạm vài trăm MiB.


## Kiểm tra khi chuẩn bị bản code này

- 7 kiểm thử tự động đã qua trên CPU: forward/skip, gradient và SGD update,
  checkpoint round-trip, feature vector, cấu hình, chọn ca và log chi phí.
- Đã chạy pipeline bằng dữ liệu giả: một epoch không pretrained → checkpoint →
  predict/feature → NIfTI 3D ở affine LPS → preflight/eval 3D; compute_cost có thời gian inference.
- Đã kiểm tra cú pháp các ô Colab. Chưa chạy train BraTS thật, chưa đo VRAM/thời gian
  trên GPU và chưa kiểm tra tải đầy đủ checkpoint pretrained trong môi trường này.
- Môi trường kiểm thử: Python 3.13, PyTorch 2.16.0+cpu, torchvision 0.29.2+cpu,
  timm 1.0.32. Phiên bản thực tế của mỗi lần train được ghi vào environment.json.


## Hoàn thiện và xuất bộ kết quả giống cấu trúc SegFormer

- Thứ tự đầu notebook: GPU/Drive → clone/cài thư viện → kiểm tra import → dữ liệu.
- Chưa train: giữ RUN_TRAINING=True, thư mục run mới. Train xong: đặt False để dùng
  checkpoint cũ, không chạy lại huấn luyện. Nếu dùng lại dự đoán đầy đủ, đặt RUN_PREDICTION=False.
- Predict/eval dùng splits_used.json đã lưu khi train. Eval và ảnh chỉ dùng tập test,
  không dùng quick Dice 224 làm kết quả chính thức.
- compute_cost.json giữ peak_vram_mb/gpu_name/batch_size của lần train; bổ sung riêng
  inference_peak_vram_mb/inference_gpu_name/inference_batch_size khi predict đầy đủ test.
  Không điền VRAM suy luận vào trường VRAM train.
- Sau eval, notebook hiển thị sáu overlay và kiểm tra chi phí trước khi xuất ZIP.
- ZIP có prefix results/transunet/<run>/, chứa CSV, JSON, cấu hình/split, môi trường,
  ảnh và đặc trưng encoder nếu có. Không chứa .pth, .nii.gz, NPZ hoặc kaggle.json.
- Module export đối chiếu ID test, full-split manifest, lưới gốc, hash mask và
  log inference; từ chối gói kết quả thiếu file, lẫn model hoặc mask đã đổi sau eval.
- Chạy lại ô ZIP sau khi cập nhật JSON/hình. Các phép đo chỉ có ý nghĩa theo phạm vi
  ghi trong JSON; VRAM là PyTorch allocated memory, không phải tổng VRAM nvidia-smi.

```bash
python -m src.eval.export_transunet_results --run-dir /content/drive/MyDrive/brats_final_transunet/run01_seed42
python -m unittest discover -s tests -p "test_transunet_results.py" -v
```


## Log trực tiếp và tiếp tục sau khi bị ngắt

- Notebook gọi Python `-u` qua `run_live`, truyền stdout/stderr trực tiếp vào Colab;
  in tiến độ theo từng 10% batch và kết quả ngay sau mỗi epoch, trước khi lưu checkpoint.
- Run mới mặc định là `brats_final_transunet/run02_seed42`, không thay đổi run01.
- `last_model.pth` định dạng 2 có model, AdamW, scheduler, AMP scaler, Early Stopping,
  lịch sử, bản split, RNG Python/NumPy/PyTorch/CUDA và bản best weights độc lập.
- Có checkpoint epoch 0 sau khi khởi tạo; cuối mỗi epoch ghi checkpoint đầy đủ.
  Ghi vào `.tmp` rồi thay thế file đích khi hoàn tất để giảm nguy cơ mất checkpoint trước.
- `best_model.pth` giữ định dạng nhẹ để predict. Full checkpoint lớn hơn đáng kể
  (có hai bản trọng số và các moment của AdamW); log báo rõ lúc đang lưu.
- Khi ngắt giữa epoch, tiếp tục từ epoch hoàn thành/ghi thành công gần nhất;
  phần epoch dang dở phải chạy lại, không tự quay về epoch 1.
- Notebook AUTO_RESUME=True tự thêm --resume nếu thấy last_model.pth của run hiện tại.
  Không đổi thư mục run khi muốn tiếp tục. Nếu runtime mất cache/dữ liệu, tải lại
  dữ liệu và mount Drive, rồi chạy ô train; không cần tải pretrained lại khi resume.
- Checkpoint cũ của run01 chỉ có trọng số sẽ bị từ chối resume, không giả lập optimizer.
  Lần này bắt đầu run02 từ đầu theo quyết định của người chạy.
- Không thay max epochs, batch size, seed, loss trong cùng một lần resume. Max epochs
  có nghĩa là mốc epoch cuối cùng, không phải số epoch cộng thêm.
- Khôi phục RNG đã ghi không bảo đảm bitwise giống nhau giữa phần cứng/phiên bản và
  RNG nội bộ worker/augmentation. Kiểm thử CPU với dữ liệu giả không augmentation
  đã xác nhận model, optimizer và scheduler của chạy liên tục và pause/resume trùng nhau.
- CSV và checkpoint lưu epoch toàn cục, không nhân đôi lịch sử. Total time loại
  downtime/setup và phần epoch bị mất khi ngắt; báo rõ số phiên resume trong JSON.
- Chỉ tải checkpoint của mình hoặc nguồn tin cậy vì `torch.load(weights_only=False)`
  cần đọc trạng thái Python/optimizer. Hướng dẫn nền: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html

```bash
# Chạy mới
python -u -m src.train.train_transunet --data-dir /content/data --output-dir /content/drive/MyDrive/brats_final_transunet/run02_seed42
# Tiếp tục chính run đó
python -u -m src.train.train_transunet --data-dir /content/data --output-dir /content/drive/MyDrive/brats_final_transunet/run02_seed42 --resume /content/drive/MyDrive/brats_final_transunet/run02_seed42/last_model.pth
# Tạm dừng có kế hoạch sau epoch 5, giữ lịch tối đa 50 epoch
python -u -m src.train.train_transunet --data-dir /content/data --output-dir /path/to/new_run --stop-after-epoch 5
python -m unittest discover -s tests -p "test_transunet_resume.py" -v
```


## Chạy đầy đủ thí nghiệm bổ sung trong notebook

Sau khi phiên chính hoàn thành, chạy lần lượt bốn ô cuối notebook:

1. Chuẩn bị chung và định nghĩa `run_experiment`, lấy cấu hình cùng bản split đã lưu của `DRIVE_CKPT`.
2. Dice thuần seed 42 vào `dice_only_seed42` để đối chiếu với Dice+BCE của phiên chính.
3. Kiểm thử Africa bằng best checkpoint của phiên chính, không fine-tune.
4. Tổng hợp `transunet_extra_comparison.csv`, so sánh Dice+BCE và Dice thuần cùng seed 42.

Chỉ ablation Dice thuần cần train riêng. Nếu đã hoàn thành ablation và có đủ kết quả,
bỏ qua ô train ablation để chuyển đến Africa. Notebook không chạy thêm seed.
Kết quả hiện có không dùng để kết luận độ ổn định giữa nhiều seed. SD trong bảng
đánh giá là SD giữa bệnh nhân, không phải SD giữa các lần train.
Nếu mở runtime mới, mount Drive và chuẩn bị lại môi trường, dữ liệu cùng raw test.
Đặt `RUN_TRAINING=False`, `RUN_PREDICTION=False` ở phần chính để dùng kết quả đã có.

Mỗi phiên bổ sung tự resume từ `last_model.pth` của chính thư mục đó. Không truyền
`--loss` khi resume. Epoch bị ngắt giữa chừng chạy lại từ checkpoint hoàn thành gần nhất.
Sau khi train hoàn thành hoặc dừng sớm, hàm chạy predict 55 ca, kiểm tra hình học,
đánh giá, vẽ sáu overlay và xuất ZIP CSV/JSON/hình. Mỗi lần xử lý kết quả tạo thư mục
predict/eval có timestamp mới, không ghi lẫn dự đoán dở. `extra_results.json` trỏ đến
bộ kết quả hoàn thành gần nhất. Các checkpoint và mask tiếp tục lưu trên Drive.

Africa được tải khi còn thiếu, kiểm tra đủ 146 ca và hai nhóm 95/51. ZIP Africa
tách khỏi ZIP test BraTS 2020, có chi phí inference và đặc trưng encoder. Ground truth
Africa được khôi phục nearest từ NPZ 224, chưa đối chiếu GT NIfTI gốc. Khi báo cáo
phải nêu rõ hạn chế này. Phần bổ sung chưa tự thực hiện PCA/t-SNE hoặc Wilcoxon.

`run_live` tự báo lỗi khi tiến trình thất bại, không nhận tham số `check=True`.
Tham số này chỉ giữ ở những lệnh dùng `subprocess.run`.
