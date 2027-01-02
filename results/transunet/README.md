# Kết quả TransUNet

## BraTS 2020 test, 55 bệnh nhân

| Phiên | Loss | Seed | Epoch đã chạy | Best epoch | Dice mean ± SD | IoU mean ± SD | HD95 mean ± SD, mm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| run02_seed42 | 0.5 BCE + 0.5 SoftDice | 42 | 32 | 30 | 0.89949 ± 0.06848 | 0.82357 ± 0.10256 | 12.17062 ± 19.05320 |
| dice_only_seed42 | SoftDice | 42 | 15 | 5 | 0.87962 ± 0.09365 | 0.79531 ± 0.12522 | 18.54565 ± 25.85425 |

Hai phiên dùng cùng kiến trúc, augmentation và split bệnh nhân 259/55/55. Các hash
GT trong manifest trùng theo từng bệnh nhân. Khác biệt cấu hình huấn luyện là loss,
ngoài đường dẫn tới cùng bản split. Cả hai dừng sớm và không có dự đoán rỗng trên test.

Trong hai phiên seed 42 này, Dice+BCE có Dice trung bình cao hơn khoảng 0.01987 và
HD95 trung bình thấp hơn khoảng 6.37504 mm. Đây là kết quả của một seed, không phải
bằng chứng về độ ổn định giữa nhiều lần huấn luyện. SD trong bảng tính giữa bệnh nhân,
với ddof=1. Không so trực tiếp trị số loss giữa hai công thức loss khác nhau.

## Kiểm thử BraTS-Africa bằng phiên chính

| Nhóm | Số ca | Dice mean ± SD | IoU mean ± SD | HD95 trung bình toàn nhóm, mm | HD95 trung bình hữu hạn, mm |
| --- | --- | --- | --- | --- | --- |
| Glioma | 95 | 0.84351 ± 0.13522 | 0.74706 ± 0.15625 | inf | 12.246, trên 94 ca |
| U khác | 51 | 0.70545 ± 0.24364 | 0.58912 ± 0.24281 | 24.057 | 24.057, trên 51 ca |
| Toàn bộ | 146 | 0.79528 ± 0.19153 | 0.69189 ± 0.20461 | inf | 16.400, trên 145 ca |

Dùng best checkpoint của run02_seed42, không fine-tune trên Africa. Ca
BraTS-SSA-00215-000 có dự đoán rỗng, nên HD95 là inf. Không thay inf bằng 0 và không
gọi 16.400 mm là HD95 trung bình toàn bộ 146 ca. Dice trung bình của nhóm u khác thấp
hơn Glioma trong bộ kết quả này, chưa đủ để quy nguyên nhân cho riêng kiến trúc.

GT Africa được khôi phục nearest từ NPZ 224, chưa đối chiếu trực tiếp GT NIfTI gốc.
Vì vậy, so sánh với BraTS 2020 cần ghi rõ khác biệt nguồn GT và quần thể bệnh nhân.

## Chi phí và phạm vi kiểm tra

Cả hai phiên dùng NVIDIA L4, batch 4, AMP và 105279057 tham số. Phiên chính ghi
27806.346 giây cho các epoch hoàn thành gồm ghi kết quả, Dice thuần ghi 13290.471 giây.
Peak train PyTorch allocated memory là 2392.62 MiB. Suy luận test ghi 1.492754 giây/ca
cho phiên chính và 1.590135 giây/ca cho Dice thuần. Xem scope trong JSON khi so sánh,
thời gian inference không gồm warm-up, khôi phục lưới và ghi NIfTI.

RESULTS_AUDIT.json ghi SHA256 ba ZIP nguồn và các kiểm tra đã qua. Các file gốc
trong ZIP được giữ nguyên, hash export_manifest.json đã được đối chiếu. Đã kiểm tra
ID bệnh nhân, tính lại thống kê từ CSV, số chiều và giá trị hữu hạn của đặc trưng
encoder, lịch sử epoch cùng tính toàn vẹn PNG. ZIP không có checkpoint hay mask
NIfTI, nên lần kiểm tra này không chạy lại metric từ volume hoặc kiểm chứng lại
trọng số checkpoint. Giữ nguyên commit tạo kết quả trong manifest, không đổi thành
commit tiếp nhận dữ liệu vào Git.

Các đường dẫn chính:

- run02_seed42/, phiên chính với kết quả test và đặc trưng encoder 55 ca.
- dice_only_seed42/, ablation loss cùng seed 42.
- ../africa_external_eval/transunet/run02_seed42/, kết quả và đặc trưng 146 ca Africa.
- transunet_extra_comparison.csv, bảng hai loss, không chứa seed bổ sung.

Chỉ lưu CSV, JSON, YAML, Markdown và PNG trong Git. Checkpoint, NIfTI, NPZ và
thông tin xác thực Kaggle không nằm trong bộ kết quả này.
