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
HD95 trung bình thấp nhất và số tham số nhỏ nhất. Bảng này mô tả một seed
train. Kiểm định ghép cặp đã có trong statistics_domain_run01, không có đánh giá
độ ổn định giữa nhiều seed train.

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

## Africa, hai mô hình của thành viên B

africa_member_b_comparison.csv ghép ba nhóm của SegFormer và TransUNet trên cùng
146 ID và cùng phân nhóm 95/51, dùng cùng phương pháp GT khôi phục từ NPZ. SegFormer
đạt Dice toàn bộ 0.82529, TransUNet đạt 0.79528. Kiểm định ghép cặp có trong
statistics_domain_run01. Không quy nguyên nhân chênh lệch cho riêng kiến trúc.

Cả hai có một dự đoán rỗng ở BraTS-SSA-00215-000. HD95 toàn bộ là inf, các trung bình
14.292 mm và 16.400 mm chỉ tính trên 145 ca hữu hạn tương ứng. Không bỏ ca lỗi ra
khỏi mẫu mà không báo rõ, cũng không thay inf bằng 0.

africa_domain_gap_member_b.csv ghi chênh lệch trung bình Dice giữa test BraTS 2020
và Africa từ dữ liệu từng ca. Đây là hai quần thể bệnh nhân khác nhau, không phải
độ giảm ghép cặp theo cùng bệnh nhân. GT ở hai nguồn có cách chuẩn bị khác nhau,
vì vậy không quy toàn bộ chênh lệch cho domain shift hoặc kiến trúc.

Chi phí predict Africa SegFormer đo toàn tiến trình trên T4. TransUNet ghi model
inference và chuyển CPU/GPU trên L4, loại khôi phục lưới và ghi NIfTI. Không so
trực tiếp hai số này. Các ô trống trong CSV chi phí có nghĩa là chưa có dữ liệu.

## Kiểm định thống kê và domain shift đã có

Xem [statistics_domain_run01/KEY_FINDINGS.md](statistics_domain_run01/KEY_FINDINGS.md)
để đọc các kết luận từ Wilcoxon, ablation loss, PCA/t-SNE và tương quan đặc trưng.
README_RESULTS.md của run ghi rõ family Holm, 99999 hoán vị, cách loại cặp HD95
không hữu hạn và giới hạn fit PCA trên 55 source test vectors.

Code tái lập: src/analysis/stats_and_domain.py. Notebook CPU:
notebooks/B_domain_shift_wilcoxon.ipynb. Không cần tải MRI hoặc train lại mô hình.
U-Net++ Africa +LCC chỉ có trong bảng thăm dò riêng vì khác hậu xử lý.


## Phiên Colab Thu Huyền đã chạy

Kết quả người thực hiện chạy lại trên Colab nằm tại [run_20270102_094527_674796/KEY_FINDINGS.md](run_20270102_094527_674796/KEY_FINDINGS.md).
Notebook chạy đủ năm ô, code khớp bản Git và các kiểm định thống kê khớp phiên kiểm tra
CPU trước đó. Dùng bảng và hình trong cùng thư mục này khi viết báo cáo, không ghép
hình t-SNE từ các phiên thư viện khác nhau.

LATEST_USER_RUN.json chỉ đến phiên này. Kết quả statistics_domain_run01 vẫn giữ làm
bản kiểm tra tham chiếu, không bị ghi đè. Hai phiên dùng cùng dữ liệu và seed phân tích,
nhưng không phải hai seed huấn luyện hoặc hai thí nghiệm độc lập.
