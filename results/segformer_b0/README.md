# Kết quả SegFormer-B0, run02_min_delta_001

## Kết quả BraTS 2020 test

| Chỉ số | Trung bình | SD giữa bệnh nhân |
| --- | --- | --- |
| Dice | 0.89739825 | 0.07288780 |
| IoU | 0.82088908 | 0.10820792 |
| HD95, mm | 8.68748906 | 14.44391628 |

Đủ 55 ca test, không có GT hoặc dự đoán rỗng. Cả 55 HD95 đều hữu hạn. Có sáu
overlay, lịch sử 21 epoch và đường cong train. Best epoch là 11, Val Dice được ghi
trong compute_cost.json là 0.9109859844607396.

## Chi phí và nguồn dữ liệu

3715969 tham số, NVIDIA L4, batch 8. Tổng thời gian epoch đã ghi là 4469.8 giây,
bao gồm train và validation nhưng không gồm toàn bộ thao tác ghi checkpoint/biểu đồ.
Thời gian inference được ghi là 0.460268 giây/ca trên 55 ca, không gồm warm-up,
khôi phục lưới và ghi NIfTI. Peak inference PyTorch allocated memory là 256.4214 MiB.

Peak VRAM train chưa được ghi và giữ null. Không thay bằng VRAM inference hoặc
số ước lượng. ZIP không có config_used.yaml, environment.json hoặc log inference
riêng, nên không bổ sung các snapshot này bằng cấu hình suy đoán.

provenance/evaluation_splits_from_recorded_commit.json được lấy từ Git commit ghi
trong run_manifest.json, có SHA256 trùng chính xác split dùng khi đánh giá. Đây là
bản tham chiếu split đánh giá, không giả nhận là snapshot của lần train. Danh sách
train/val/test 259/55/55 khớp split hiện tại và snapshot TransUNet.

RESULTS_AUDIT.json ghi hash ZIP nguồn, hash 15 file gốc và phạm vi kiểm tra. File gốc
được giữ nguyên byte khi đưa vào Git. Không có checkpoint hoặc NIfTI trong ZIP,
nên lần kiểm tra này chỉ đối chiếu metadata, CSV và ảnh, không chạy lại metric từ volume.

Gói test BraTS 2020 ban đầu không chứa kết quả Africa. Bộ kiểm thử Africa hiện đã
có ở [../africa_external_eval/segformer_b0/](../africa_external_eval/segformer_b0/README.md),
kèm cấu hình đọc từ checkpoint epoch 11. Chưa có đặc trưng encoder SegFormer.
Phần so sánh ba mô hình test 55 ca nằm ở ../final_comparison/. Không dùng một seed
để kết luận độ ổn định giữa nhiều lần huấn luyện.
