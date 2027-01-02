# Wilcoxon và domain shift, thành viên B

Mở notebooks/B_domain_shift_wilcoxon.ipynb trên Colab, dùng CPU và chạy năm ô.
Không cần GPU, Kaggle, MRI hoặc checkpoint. Module đọc các bảng kết quả và CSV
đặc trưng đã có trong repo, không train hoặc thay đổi tham số mô hình.

## Chạy dòng lệnh

```bash
pip install -r requirements-analysis.txt
python -m unittest discover -s tests -p "test_stats_and_domain.py" -v
python -m src.analysis.stats_and_domain --repo-root . --out-dir /path/to/new_analysis --seed 42 --resamples 99999 --tsne
```

--seed là seed hoán vị và t-SNE, không khởi động train thêm seed. Thư mục đầu ra
phải mới để tránh trộn các phiên phân tích. Kết quả Colab lưu trên Drive, ZIP chỉ
dùng tải xuống, khi push cần giải nén thành từng file.

## Các bảng cần đọc

| File | Nội dung |
| --- | --- |
| wilcoxon_test55.csv | Ba cặp kiến trúc, ba metric, Holm chung 9 phép kiểm định |
| wilcoxon_loss.csv | Dice+BCE và Dice thuần của TransUNet, Holm chung 3 phép kiểm định |
| wilcoxon_africa_member_b.csv | SegFormer và TransUNet ở All/95/51, Holm chung 9 phép kiểm định |
| wilcoxon_africa_lcc_exploratory.csv | U-Net++ 2D +LCC với hai mô hình B, Holm chung 18 phép kiểm định, có khác biệt hậu xử lý |
| encoder_pca_scores.csv | Tọa độ PCA của 55 source test và 146 Africa, cùng encoder TransUNet |
| encoder_tsne_scores.csv | Tọa độ t-SNE nếu bật --tsne |
| africa_feature_correlations.csv | Spearman Dice với 10 đặc trưng EDA, hai mô hình và ba nhóm, Holm chung 60 phép kiểm định |

Wilcoxon được ghép theo case_id, từ chối ID thiếu, thừa hoặc trùng. Dùng hai phía,
zero_method=pratt, làm tròn sai khác 12 chữ số rồi tính p bằng hoán vị Monte Carlo.
Đọc p_holm và số cặp thực sự dùng, không chỉ chọn p_raw nhỏ nhất. Nếu tất cả sai
khác bằng 0, ghi p=1 và trạng thái rõ ràng.

HD95 vô hạn không đổi thành 0. Phép kiểm định HD95 chỉ dùng cặp hữu hạn và ghi ID
bị loại, không làm biến mất ca dự đoán rỗng khỏi kết quả Dice/IoU. Hiệu ứng có dấu
được định hướng để dương có nghĩa A tốt hơn, riêng HD95 thấp hơn là tốt hơn.

## Phạm vi phân tích domain shift

Đặc trưng là 768 chiều từ cùng best checkpoint TransUNet, lấy trung bình trên các
lát có não. Scaler và PCA chỉ fit trên 55 source test vectors do chưa có vector
train259. Đây là hậu kiểm mô tả, không dùng test/Africa để tune mô hình hoặc checkpoint.

t-SNE fit chung 201 ca để trực quan hóa, PCA 50 chiều trước đó chỉ fit source55.
Dùng perplexity 30, max_iter=1000 và seed cố định. Không dùng hình cụm để khẳng định
quan hệ nhân quả hoặc nói đã có phép chiếu ngoài mẫu của t-SNE.

Các đặc trưng cường độ EDA là MRI raw trước z-score. Tương quan Dice với raw intensity
không đồng nghĩa model nhìn thấy đúng raw intensity đó. Tương quan có p hoán vị vì
nhóm chỉ có 51, 95 hoặc 146 bệnh nhân, không dùng p xấp xỉ mẫu rất lớn.

GT Africa khôi phục nearest từ NPZ 224. Đặc điểm bệnh nhân, chuẩn bị GT, pretrained,
batch và hậu xử lý có thể khác, nên không quy mọi chênh lệch cho riêng kiến trúc.
Không có chạy nhiều seed train và không đưa ra kết luận về ổn định giữa các seed.

## Kiểm tra và tái lập

Sáu kiểm thử kiểm tra ghép ID, Holm, HD95 vô hạn, trường hợp tất cả sai khác bằng 0,
PCA không fit Africa và p hoán vị Spearman trên bài toán nhỏ có đáp án xác định.
analysis_manifest.json ghi nguồn, hash byte và hash chuẩn hóa LF, phiên bản thư viện,
seed, số hoán vị và hash code. Phần README_RESULTS.md kèm kết quả ghi nguồn tài liệu
phương pháp cùng tên mục, các trang tài liệu này không đánh số trang.


## Phiên Colab đã được thực hiện

Thu Huyền đã chạy đủ năm ô của notebook, kết quả lưu trong
results/final_comparison/run_20270102_094527_674796/. Review ghi hash ZIP, notebook, file xuất và
đối chiếu hash đầu vào cùng số liệu thống kê. Bản notebook trên Git giữ sạch output
vì source code không thay đổi.
