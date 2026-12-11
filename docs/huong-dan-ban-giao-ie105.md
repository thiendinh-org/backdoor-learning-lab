# Hướng dẫn bàn giao đồ án IE105

Tài liệu này giúp nhóm kiểm tra bản nộp; trạng thái nghiệm thu và yêu cầu chính thức của giảng viên cần được xác nhận riêng.

## Thành phần

- [Báo cáo Markdown](../reports/draft.md), [nguồn LaTeX](../reports/baocao.tex), hình và CSV nằm trong `reports/`.
- [Kế hoạch và đối chiếu Wiki](wiki-alignment.md), [protocol](experiment-protocol.md), [tài liệu tham khảo](references.bib) nằm trong `docs/`.
- Mã chạy nằm trong `src/`, cấu hình trong `configs/`, kiểm thử trong `tests/`; [README](../README.md) ghi lệnh cài, chạy và tái tạo hình.
- Workflow **Build LaTeX report** cung cấp artifact `latex-report` chứa PDF/log và `ie105-source-bundle` chứa nguồn báo cáo, hình, CSV, mã, cấu hình và tài liệu. Artifact có thời hạn; lưu bản cần nộp tại nơi nhóm quản lý trước khi hết hạn.

## Nguồn thực nghiệm cần phân biệt

| Bộ kết quả | Nguồn | Cách dùng trong báo cáo |
| --- | --- | --- |
| 4×4, 10%, ba seed | [Run 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030), commit `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0` | Kết quả lịch sử chính và đường cong huấn luyện |
| E2 4×4, 1%/5%/10%, ba seed mỗi mức | [Run 48582086394](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48582086394), commit `c9578f40a33aeeb8792aa4cbd0705e904ec75242` | So sánh tỷ lệ thăm dò; không gộp số liệu từ commit khác |
| 3×3, ba seed | [Run 48339759849](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48339759849) | Kết quả cũ giữ riêng, không coi là 4×4 |

CA và ASR được định nghĩa trong báo cáo; CSV lưu tử số/mẫu số và run ID. Kiểm tra checkpoint bằng đầu vào tổng hợp không đồng nghĩa với đo lại test GTSRB. E2 dùng tập test đã được dùng trước, số seed ít và một số run cùng seed có CA clean khác nhau chưa rõ nguyên nhân: đây là kết quả thăm dò, không phải đánh giá cuối độc lập.

## Trước khi nộp

1. Điền đúng giảng viên, lớp, họ tên/MSSV, thông tin nhóm và thời gian trên trang bìa; đối chiếu mẫu và quy định nộp IE105 mà giảng viên cung cấp.
2. Đối chiếu hình, số liệu, CSV, commit và tài liệu tham khảo; kiểm tra giấy phép và điều kiện sử dụng ảnh GTSRB. Chạy `python -m scripts.check_report_assets` và build PDF theo README.
3. Mở PDF, kiểm tra bìa, tiếng Việt, mục lục, hình và tài liệu tham khảo. Các liên kết tương đối trong PDF có thể cần repository/bundle đi kèm.
4. Thành viên khác review và ghi nhận kết quả theo [checklist BA-55](../reports/final-review-checklist.md) và Jira trước khi đánh dấu Done. Không điền thông tin hay xác nhận thay người review.

Không đưa dataset đầy đủ, checkpoint lớn, credential hoặc output cá nhân vào bản nộp. Năm ảnh GTSRB trong báo cáo là mẫu minh họa có nguồn; xác nhận điều kiện sử dụng trước khi phát hành.
