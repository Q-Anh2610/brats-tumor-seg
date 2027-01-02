# Kết quả phân tích Colab của Thu Huyền

Phiên chạy: run_20270102_094527_674796. Số liệu và hình gốc giữ từ ZIP Colab đã gửi.

Các giá trị dưới đây dùng 99999 hoán vị Monte Carlo, seed phân tích 42 và hiệu chỉnh
Holm trong các family đã ghi trong CSV. Đây không phải thêm seed huấn luyện. Không
diễn giải p lớn hơn 0.05 là đã chứng minh hai mô hình tương đương.

## Ba kiến trúc, Dice trên cùng 55 ca test

| Mô hình A | Mô hình B | p thô | p Holm |
| --- | --- | --- | --- |
| U-Net++ 2D | SegFormer-B0 | 0.34326 | 1.00000 |
| U-Net++ 2D | TransUNet | 0.34200 | 1.00000 |
| SegFormer-B0 | TransUNet | 0.21228 | 1.00000 |

Không phát hiện khác biệt Dice có ý nghĩa thống kê sau hiệu chỉnh trong ba cặp này.
Kết luận chỉ dựa trên 55 bệnh nhân và một seed huấn luyện mỗi mô hình. Không kết
luận rằng các kiến trúc tương đương hoặc có cùng khả năng tổng quát hóa.

Trong ba metric được kiểm định, cặp U-Net++ 2D với TransUNet có HD95 khác biệt sau
hiệu chỉnh. Bảng thống kê chứa hướng hiệu ứng, số ca và sai khác trung bình để đọc
cùng p-value. Không chỉ lấy p để bỏ qua kích thước hiệu ứng hoặc ngoại lai.

## Ablation loss TransUNet

| Metric | p thô | p Holm |
| --- | --- | --- |
| dice | 0.00002 | 0.00006 |
| iou | 0.00002 | 0.00006 |
| hd95_mm | 0.00014 | 0.00014 |

Phiên Dice+BCE có Dice/IoU trung bình cao hơn và HD95 trung bình thấp hơn Dice thuần.
Ba chênh lệch đạt ngưỡng p Holm dưới 0.05 trong hai phiên seed 42 được so sánh. Không
mở rộng kết luận này thành ưu thế ổn định qua nhiều seed, vì chưa chạy thí nghiệm đó.

## Africa, SegFormer-B0 so với TransUNet

| Nhóm | Metric | Số cặp dùng | p Holm |
| --- | --- | --- | --- |
| All_146 | dice | 146 | 0.00018 |
| All_146 | iou | 146 | 0.00018 |
| All_146 | hd95_mm | 145 | 0.01608 |
| 95_Glioma | dice | 95 | 0.00018 |
| 95_Glioma | iou | 95 | 0.00018 |
| 95_Glioma | hd95_mm | 94 | 0.01608 |
| 51_OtherNeoplasms | dice | 51 | 0.00100 |
| 51_OtherNeoplasms | iou | 51 | 0.00100 |
| 51_OtherNeoplasms | hd95_mm | 51 | 0.36114 |

SegFormer có Dice cao hơn TransUNet trong ba nhóm All/95/51 và chênh lệch đạt ngưỡng
sau hiệu chỉnh. HD95 hữu hạn khác biệt ở All và Glioma, chưa phát hiện khác biệt ở
51 u khác. Kiểm định HD95 All/Glioma loại đúng ca cả hai dự đoán rỗng, nên không thay
thế báo cáo HD95 toàn nhóm vốn vẫn là inf.

GT Africa là GT khôi phục nearest từ NPZ, không phải đã đối chiếu GT NIfTI gốc. Hai
mô hình dùng pretrained khác nhau và có điều kiện tính toán khác nhau. Không quy
toàn bộ chênh lệch này cho riêng loại kiến trúc Transformer.

## Domain shift và đặc trưng encoder

PC1 và PC2 giải thích lần lượt 88.17% và 9.23% phương sai của 55 vector source test. Hai nguồn chồng lấp trong hình PCA/t-SNE, không có cơ sở từ riêng hình này để
khẳng định tách miền hoàn toàn. Việc chồng lấp cũng không chứng minh rằng không có
domain shift, vì chỉ quan sát một encoder và hai tọa độ trực quan hóa.

| Mô hình | Nhóm | Đặc trưng | Spearman rho | p Holm |
| --- | --- | --- | --- | --- |
| SegFormer-B0 | All_146 | wt_volume_ml | 0.57227 | 0.00060 |
| TransUNet | All_146 | wt_volume_ml | 0.50438 | 0.00060 |

Trong bộ Africa này, Dice có tương quan dương với thể tích WT ở cả hai mô hình B.
Đây là liên hệ thăm dò giữa bệnh nhân, không chứng minh tăng thể tích u gây cải thiện
Dice. Khi phân tích cường độ phải ghi rõ đặc trưng EDA là MRI raw trước z-score, khác
với tensor MRI đã chuẩn hóa mà mô hình nhận.

Các quy ước, giả định, nguồn phương pháp và hạn chế chi tiết nằm trong README_RESULTS.md.
Chỉ dùng các kết quả trong cùng run và cùng analysis_manifest.json khi viết bảng.
Không lấy p-value ở phiên ít hoán vị hơn để ghép lẫn với bảng hiện tại.
