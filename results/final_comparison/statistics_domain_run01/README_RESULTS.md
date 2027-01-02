# Phân tích cuối kỳ, thành viên B

## Wilcoxon và cách đọc

Các bảng ghép theo case_id, từ chối ID thiếu, thừa hoặc trùng. Wilcoxon hai phía dùng
zero_method=pratt và hoán vị với seed cố định, mặc định 99999 lần. Đây là p-value
Monte Carlo, không gọi là p exact nếu không liệt kê đủ toàn bộ hoán vị. Sai khác được làm
tròn 12 chữ số trước khi xếp hạng để tránh chênh lệch dấu phẩy động tạo hạng giả.

Đọc p_holm và reject_holm_005, không chọn riêng p_raw nhỏ nhất. Các family Holm là
9 kiểm định kiến trúc test55, 3 kiểm định loss, 9 kiểm định Africa của hai mô hình B
và 18 kiểm định bổ sung với U-Net++ +LCC. Mỗi family được ghi trong CSV và không gộp
kết quả hậu xử lý LCC thành hiệu ứng kiến trúc thuần.

Dice/IoU giữ cả ca dự đoán rỗng. HD95 không hữu hạn không bị đổi thành 0, chỉ loại
cặp đó khỏi kiểm định HD95 và ghi n_pairs_used, n_nonfinite_pairs_excluded cùng ID.
Kết luận HD95 từ bảng là có điều kiện trên các cặp hữu hạn, không đại diện cho lỗi
rỗng bị loại. Giá trị rank_biserial_favoring_a dương có nghĩa A tốt hơn theo hướng metric.

Wilcoxon kiểm tra phân bố sai khác ghép cặp, với giả định đối xứng phù hợp để diễn
giải như kiểm định vị trí. Không tự chứng minh ưu thế lâm sàng hoặc kiến trúc là
nguyên nhân chênh lệch. Tất cả mô hình chính chỉ có một seed train.

## Đặc trưng encoder và domain shift

PCA dùng 768 chiều từ cùng checkpoint TransUNet, pooling theo các lát có não và
không dùng mask u để chọn lát. Scaler và PCA chỉ fit trên 55 vector test BraTS 2020,
vì chưa có vector của 259 ca train. Đây là phân tích mô tả hậu kiểm, không dùng để
chọn checkpoint, thay split hoặc chỉnh siêu tham số mô hình.

Nếu bật t-SNE, bước PCA 50 chiều trước đó fit trên source55. t-SNE fit chung 201 ca
để trực quan hóa với perplexity 30 và seed cố định, không có tuyên bố dự đoán ngoài
mẫu. Khoảng cách và cụm trong hình không đủ để chứng minh nguyên nhân domain shift.

Tương quan Spearman giữa Dice và 10 đặc trưng EDA được tính cho hai mô hình B ở ba
nhóm, tổng 60 phép kiểm định và hiệu chỉnh Holm chung. p được lấy bằng hoán vị hai
phía theo |rho| với hiệu chỉnh cộng 1, không dùng xấp xỉ mẫu lớn cho các nhóm 51/95/146.
Đặc trưng cường độ là raw MRI trước z-score, nên chỉ diễn giải như liên hệ thăm dò,
không gọi đó là cường độ thực tế mà model đã nhận sau chuẩn hóa.

GT Africa được khôi phục nearest từ NPZ 224, chưa đối chiếu GT NIfTI gốc. BraTS 2020
và Africa là hai quần thể khác nhau, chênh lệch Dice trung bình không phải giảm
ghép cặp theo cùng bệnh nhân. Các nhóm All/95/51 chồng lấn nhau và không phải ba
thí nghiệm độc lập, đã đưa chung vào family điều chỉnh tương ứng.

## Tài liệu phương pháp

- SciPy wilcoxon, Parameters và Notes: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html
- SciPy PermutationMethod, Parameters: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.PermutationMethod.html
- SciPy spearmanr, mô tả p-value và Examples: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
- statsmodels multipletests, method holm: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
- scikit-learn PCA, Parameters và Attributes: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
- scikit-learn TSNE, Parameters và Notes: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html

Các trang này không đánh số trang. Khi viết báo cáo, ghi tên mục thay vì tự đặt số
trang. Các lựa chọn family, seed, số hoán vị và phạm vi PCA là thiết lập phân tích
của nhóm, không phải thông số do các tài liệu trên bắt buộc.
