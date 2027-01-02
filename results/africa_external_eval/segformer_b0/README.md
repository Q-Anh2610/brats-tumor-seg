# SegFormer-B0, kiểm thử ngoài nguồn BraTS-Africa

| Nhóm | Số ca | Dice mean ± SD | IoU mean ± SD | HD95 toàn nhóm, mm | HD95 hữu hạn, mm |
| --- | --- | --- | --- | --- | --- |
| Glioma | 95 | 0.86572 ± 0.13502 | 0.78121 ± 0.15574 | inf | 10.365, trên 94 ca |
| U khác | 51 | 0.74997 ± 0.21191 | 0.63732 ± 0.22753 | 21.530 | 21.530, trên 51 ca |
| Toàn bộ | 146 | 0.82529 ± 0.17427 | 0.73095 ± 0.19574 | inf | 14.292, trên 145 ca |

Dùng best checkpoint epoch 11 của run02_min_delta_001, không fine-tune trên Africa.
Ca BraTS-SSA-00215-000 dự đoán rỗng, Dice bằng 0 và HD95 vô hạn. Không thay inf bằng
0 hoặc gọi 14.292 mm là HD95 trung bình toàn bộ 146 ca. SD tính giữa bệnh nhân, ddof=1.

GT khôi phục nearest từ NPZ 224, chưa đối chiếu trực tiếp GT NIfTI gốc. Geometry log
ghi đủ 146 ca kiểm tra shape, affine, spacing và đơn vị header với metadata. ZIP không
có volume, nên lần kiểm tra tiếp nhận không chạy lại các phép đo từ NIfTI.

Tiến trình predict ghi 257.653616 giây trên Tesla T4, batch 8. Phạm vi này gồm nạp
checkpoint, cache, inference, khôi phục lưới và ghi NIfTI. Không coi đây là thời gian
forward riêng hoặc dùng để so tốc độ trực tiếp với phép đo inference L4 của TransUNet.

Hai PNG chứa ca cao nhất, trung vị và thấp nhất cho từng nhóm. Config trong gói được
đọc từ checkpoint và có nguồn trong checkpoint_reference.json. Source notebook chạy
đủ sáu ô, không có error output và AST của code khớp notebook sạch đã có trên Git.
Không commit bản notebook kèm output hoặc file ZIP, chỉ giữ các kết quả đã giải nén.

RESULTS_AUDIT.json ghi hash ZIP, hash notebook và 13 file gốc. SHA256 trong manifest
đóng gói đã được kiểm tra. Không có đặc trưng encoder hoặc kiểm định thống kê mới
trong lần tiếp nhận này.
