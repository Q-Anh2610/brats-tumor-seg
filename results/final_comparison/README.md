# So sánh ba kiến trúc trên BraTS 2020 test

| Mô hình | Dice mean ± SD | IoU mean ± SD | HD95 mean ± SD, mm |
| --- | --- | --- | --- |
| U-Net++ 2D | 0.90158 ± 0.06868 | 0.82711 ± 0.10312 | 10.10462 ± 16.98783 |
| SegFormer-B0 | 0.89740 ± 0.07289 | 0.82089 ± 0.10821 | 8.68749 ± 14.44392 |
| TransUNet | 0.89949 ± 0.06848 | 0.82357 ± 0.10256 | 12.17062 ± 19.05320 |

Cả ba bảng dùng đúng 55 bệnh nhân test. Các manifest có hash GT trùng theo từng
bệnh nhân, cùng shape, spacing và công thức metric. SD tính giữa bệnh nhân, ddof=1.
U-Net++ trong bảng là baseline 2D, không phải 2.5D hoặc phiên sau hậu xử lý.

U-Net++ 2D có Dice và IoU trung bình cao nhất trong ba phiên này. SegFormer-B0 có
HD95 trung bình thấp nhất và số tham số nhỏ nhất. Đây là so sánh mô tả trên một
seed, chưa kết luận ý nghĩa thống kê hoặc độ ổn định giữa các lần train.

architecture_test55.csv chứa trung bình, SD và trung vị tính từ các bảng per_case.
architecture_compute_cost.csv giữ nguyên số đo đã ghi và để trống số liệu chưa có.
Không điền peak VRAM train SegFormer hoặc chi phí inference U-Net++ bằng ước lượng.

Batch train lần lượt là 32, 8 và 4. TransUNet dùng pretrained ImageNet-21k, còn
U-Net++ và SegFormer dùng ImageNet-1k. Tổng thời gian SegFormer là tổng epoch,
trong khi TransUNet gồm cả ghi checkpoint/CSV/biểu đồ của các epoch hoàn thành.
Phạm vi thời gian U-Net++ chưa được mô tả trong compute_cost.json. Không dùng các
tổng thời gian này để khẳng định tỉ lệ tăng tốc khi chưa thống nhất phạm vi đo.

U-Net++ được đánh giá với assume_unknown_mm=true vì header dự đoán chưa ghi đơn vị.
Manifest vẫn ghi GT đơn vị mm và spacing số trùng với hai mô hình còn lại. Cần giữ
ghi chú này khi mô tả quy trình đánh giá lịch sử.

Nguồn:

- results/unetpp_2d/eval_run02/ và results/unetpp_2d/compute_cost.json.
- results/segformer_b0/run02_min_delta_001/.
- results/transunet/run02_seed42/.

Chưa có kiểm định Wilcoxon trong bộ tổng hợp này. Kết quả Africa SegFormer cũng
chưa được cung cấp, nên chưa tạo bảng Africa ba mô hình hoặc phân tích domain shift
đầy đủ. Các ô trống trong CSV chi phí có nghĩa là chưa có dữ liệu.
