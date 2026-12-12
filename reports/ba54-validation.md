# BA-54 — README tái lập thực nghiệm

**Trạng thái:** Đã bổ sung hướng dẫn và kiểm chứng trên máy; cần review chéo trước nghiệm thu. Kết quả CI của revision hiện tại xem tại Checks của PR.

Yêu cầu: [BA-54](https://ie104.atlassian.net/browse/BA-54) và task cha [BA-16](https://ie104.atlassian.net/browse/BA-16). Đối chiếu từ main `07ce8e81886bfa1120335e18662f7338caaf0b53`, bao gồm phần bàn giao [PR #35](https://github.com/thiendinh-org/backdoor-learning-lab/pull/35), BA-42 đã tích hợp ở PR #34 và BA-43 ở PR #33.

## Phần có sẵn được giữ lại

Setup Python 3.11 và requirements đã ghim, smoke tổng hợp, audit GTSRB, pipeline clean/attack/defense, script nạp checkpoint/tổng hợp số liệu, CI hai hệ điều hành và hướng dẫn bàn giao đã tồn tại. Đợt này không thêm script, mô hình, config, phép đo hoặc bộ kiểm thử mới.

## Phần hướng dẫn còn thiếu đã bổ sung

- Vị trí clone và thư mục chạy; kiểm tra Python/pip, commit nguồn và dấu hiệu smoke thành công.
- PowerShell dùng `$labPython` trỏ trực tiếp vào venv; giải thích cách mở terminal mới và tránh dùng Python mặc định khác phiên bản.
- Lệnh audit/download GTSRB rồi chạy ba seed đã chọn, dừng vòng lặp khi lỗi. Giải thích JSON là config thực thi, YAML là mô tả; một CLI chạy lần lượt clean, attack và defense.
- Bảng file trong `outputs/<run_id>` hoặc output tùy chọn, điều kiện run hoàn tất, giới hạn không có resume và cách chọn ba thư mục để tổng hợp.
- Lệnh tải artifact cụ thể, nạp defense checkpoint và đọc/tổng hợp kết quả đã đo. Làm rõ thư mục giải nén của `gh run download` khác ZIP đầu vào extractor BA-43.
- Sửa bước build LaTeX để quay về gốc repo sau `cd reports`; nêu Pandoc/TeX/font/rsvg là bộ công cụ cài thêm. Dùng lại hướng dẫn bàn giao và kiểm tra hình của PR #35.
- Thêm `README.md` vào path trigger của [Setup smoke](../.github/workflows/setup-smoke.yml), dùng lại hai job Windows/Ubuntu và artifact môi trường hiện có.

Hướng dẫn chính nằm tại [README](../README.md); không sao chép checklist nghiệm thu BA-55 hoặc tự xác nhận thay reviewer.

## Kiểm chứng đã chạy

Trên Windows/PowerShell, Python 3.11.9 trong venv hiện có, PyTorch 2.5.1+cpu:

| Phép kiểm | Kết quả |
| --- | --- |
| `py -3.11`, Python/pip của venv | Đúng Python 3.11.9 và pip trong `.venv` |
| `pip check`, `scripts.check_environment` | Không xung đột; `PASS`, đủ thư viện, CPU |
| `scripts.smoke_test` | Forward/backward, gradient và cập nhật tham số qua; logits `(4, 43)` |
| `pytest -q` | 29 tests và 19 subtests qua |
| `scripts.check_report_assets` | 15 hình có nguồn và tham chiếu LaTeX khớp |
| Download → nạp checkpoint → aggregate theo README | Artifact seed 42 tải được; defense nạp strict, logits `(4, 43)` hữu hạn; tạo được summary một seed |
| Git ignore | Venv, dữ liệu và checkpoint/output thuộc đường dẫn bị bỏ qua |

Nguồn artifact đã dùng: [run 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030), run ID `20261210T065349.442604Z-seed42`, commit thực nghiệm `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0`. Log tại máy nằm trong `outputs/ba54-review/`, không được commit.

Các cờ data/train/checkpoint được đối chiếu bằng `--help` và mã nguồn. Audit dữ liệu thật đã có [run kiểm chứng thành công 48586049953](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48586049953); thí nghiệm ba seed đầy đủ có trong artifact lịch sử. Đợt BA-54 không tải lại GTSRB hoặc chạy lại full training. Build PDF được kiểm tra bởi workflow hiện có, không yêu cầu cài TeX lên máy người chỉ chạy smoke.

## Phạm vi CI và review

Workflow Setup smoke tạo venv mới, cài requirements, kiểm tra import/device, smoke và pytest trên `windows-latest`/`ubuntu-latest`. Artifact vẫn tên `ba24-environment-<os>` vì tái sử dụng workflow BA-24; chứa `environment.json`, `smoke-test.txt` và `pytest.txt`. Workflow Build LaTeX report hiện có cũng áp dụng khi README thay đổi.

Kiểm tra môi trường mới trên CI không thay thế một người khác tự làm theo README và review dữ liệu/protocol. Smoke/nạp weights dùng đầu vào tổng hợp; summary đọc số liệu đã đo, không chứng minh defense hiệu quả hoặc đánh giá lại test. Không commit dataset/checkpoint lớn và không tự chuyển Jira sang Done.
