# TransUNet – dice_only_seed42

Đánh giá đầy đủ 55 ca test BraTS 2020 trên lưới gốc.
`per_case.csv`, `summary.csv` là điểm chính thức; pred_summary_test chỉ kiểm tra lưới 224.
compute_cost.json giữ GPU/batch/VRAM train và suy luận ở các trường riêng biệt.
Đọc epoch_time_scope, total_time_scope và inference_time_scope khi so sánh chi phí.
Checkpoint và mask NIfTI giữ trên Drive, không nằm trong gói này.
export_manifest.json ghi hash các file được đóng gói.
