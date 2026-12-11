# Backdoor Learning Lab

Nghiên cứu trên GTSRB (43 lớp): CNN sạch, BadNets dirty-label all-to-one và clean fine-tuning. Ba seed 4×4 đã chạy và có số liệu cần review chéo. E2/RQ2 đã có chín run thăm dò ở ba tỷ lệ; kết quả cần review chéo và không phải đánh giá độc lập.

## Thiết lập

Trên Fedora có thể cài interpreter và công cụ venv bằng `sudo dnf install python3.11 python3.11-pip` nếu gói có sẵn. Kiểm tra `python --version`, `python -m pip --version` và `which python` sau khi kích hoạt; đường dẫn Python phải trỏ vào `.venv`.

Yêu cầu Python 3.11 và pip. `requirements.txt` ghim phiên bản của torch, torchvision, numpy, pandas, matplotlib, PyYAML, pytest và Pillow. Ví dụ dưới dùng PyTorch CPU để kiểm chứng môi trường; bước train GTSRB cần thêm dung lượng tải dữ liệu.

Từ thư mục gốc repository, trên Linux/Fedora:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.check_environment
python -m scripts.smoke_test
python -m pytest -q
```

Trên Windows PowerShell, dùng trực tiếp Python của `.venv`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.check_environment
.\.venv\Scripts\python.exe -m scripts.smoke_test
.\.venv\Scripts\python.exe -m pytest -q
```

`check_environment` import đủ thư viện, in phiên bản và kiểm tra NumPy/pandas, PyYAML, Matplotlib headless, chuyển ảnh thành tensor và thiết bị PyTorch. `cuda_available=false` là kết quả bình thường với bản CPU; chỉ báo GPU hoạt động khi thực sự kiểm chứng được CUDA. `smoke_test` chạy forward/backward và một bước optimizer trên batch tổng hợp, không tải GTSRB. PyYAML phục vụ công cụ nghiên cứu; lệnh train hiện đọc JSON trong `configs/default.json`.

Kiểm thử tích hợp [BA-42](reports/ba42-validation.md) chạy pipeline trên tập ảnh tổng hợp nhỏ để kiểm tra nạp checkpoint attack, fine-tune bằng tập defense sạch và lưu/nạp lại checkpoint defense. Với thư mục run đã có, dùng `python -m scripts.check_checkpoint <run_dir> --model defense` để kiểm tra nạp checkpoint và logits hữu hạn; đây là suy luận tổng hợp, không đo lại CA/ASR trên GTSRB.

Sau khi các kiểm tra môi trường qua, trên Linux dùng môi trường đã kích hoạt:

```bash
python -m src.experiment --config configs/default.json --download
```

Trên Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m src.experiment --config configs/default.json --download
```

Các lần sau bỏ `--download`. Dữ liệu tải về `data/`; không commit dữ liệu hay checkpoint. Để lặp lại với seed khác, dùng `--seed 123` (các seed phải được xác định trước). Kết quả nằm tại `outputs/<run_id>/`: cấu hình, split, chỉ số poison, lịch sử, ba checkpoint và `metrics.csv`. Lưu commit, phiên bản, thiết bị và seed trong metadata. Không tải dữ liệu từ nguồn không tin cậy.

## Câu hỏi nghiên cứu và trạng thái

Theo phạm vi Wiki: RQ1 nghiên cứu hành vi clean/trigger (E0/E1), RQ2 khảo sát các mức poisoning (E2), RQ3 đánh giá trước/sau defense (E3). Thí nghiệm 4×4 cũ dùng 10%; [E2 mới](reports/results-e2-ratio.md) khảo sát 1%, 5%, 10% và ba seed, đang chờ review. Xem [protocol E2](docs/poisoning-ratio-e2.md), [kế hoạch](docs/research-plan.md), [đối chiếu Wiki](docs/wiki-alignment.md) và [báo cáo](reports/draft.md).

## Báo cáo LaTeX và bàn giao IE105

Nguồn nội dung là [reports/draft.md](reports/draft.md); [reports/baocao.tex](reports/baocao.tex) là bản LaTeX tạo từ nội dung đó. Khi sửa báo cáo, dùng Pandoc tạo lại TeX; để build PDF cần XeLaTeX, font Noto Serif, gói TikZ và `rsvg-convert`:

```bash
python -m scripts.build_report_latex
cd reports
for figure in ca-asr-4x4 cnn-architecture poisoning-schematic e2-ratio gtsrb-class-distribution e2-asr-by-seed gtsrb-split-42 training-validation-4x4 training-loss-4x4 defense-validation-4x4 split-class-distribution-42 metric-counts-example-42 metrics-by-seed-4x4 e2-poison-counts; do
  rsvg-convert --format=pdf --output="$figure.pdf" "$figure.svg"
done
xelatex -interaction=nonstopmode -halt-on-error baocao.tex
xelatex -interaction=nonstopmode -halt-on-error baocao.tex
```

Chạy hai lần XeLaTeX để cập nhật mục lục và danh mục hình. [Workflow build LaTeX](.github/workflows/latex-report.yml) lưu PDF trong artifact; báo cáo vẫn cần review chéo và đối chiếu yêu cầu trình bày của giảng viên.

Chạy `python -m scripts.check_report_assets` để phát hiện hình thiếu hoặc danh sách hình LaTeX không khớp Markdown. [Hướng dẫn bàn giao IE105](docs/huong-dan-ban-giao-ie105.md) nêu thành phần, nguồn thực nghiệm và các bước cần xác nhận; workflow còn lưu artifact `ie105-source-bundle` để nhóm tải nguồn và PDF cùng nhau.

Để tái tạo biểu đồ phân bố lớp và ASR theo seed: `python -m scripts.plot_report_details`. Nguồn tương ứng là `reports/gtsrb-dataset-audit.json` từ artifact audit và `reports/e2-per-run.csv`. Năm ảnh mẫu được trích từ artifact audit GTSRB; kiểm tra điều kiện sử dụng dữ liệu trước khi phát hành báo cáo.

Tạo biểu đồ split và các đường cong lịch sử 4×4: `python -m scripts.plot_training_history`. Input là `reports/gtsrb-dataset-audit.json` và `reports/history-4x4.csv`. Để trích lại CSV, tải ba artifact của run 48490946030, giải nén các tệp `metadata.json` và `*-history.json` vào các thư mục con dưới `raw-4x4/`, rồi chạy `python -m scripts.plot_training_history --extract raw-4x4`.

Tạo thêm biểu đồ phân bố lớp sau chia, ví dụ CA/ASR, kết quả theo seed và quy mô E2: `python -m scripts.plot_report_additional`. Để trích lại số đếm từng lớp, giải nén `dataset-manifests.json`, `splits.json` và `metadata.json` từ artifact seed 42 của run 48490946030 vào một thư mục, rồi chạy `python -m scripts.plot_report_additional --extract <thư-mục-run>`.

## Phương pháp

Các frame cùng class/track được chia cùng tập. Tập train chính thức chia theo track thành train, validation và defense riêng; tỷ lệ theo số track xấp xỉ 70/20/10, không đảm bảo đúng tỷ lệ ảnh. Chỉ train poisoning được đổi nhãn, đối tượng chọn từ ảnh non-target. Poison fraction có mẫu số là toàn bộ train; số lượng có thể bị chặn bởi số ảnh non-target. Validation sạch chọn checkpoint theo CA; test chính thức không tham gia train/chọn checkpoint. Clean fine-tuning bắt đầu từ checkpoint tấn công và chỉ dùng tập defense sạch. CA đo trên toàn bộ test sạch; ASR đo trên test non-target được gắn patch và tính tỷ lệ dự đoán target. Không áp normalization, patch trắng 4×4 góc phải dưới. Các tỷ lệ, learning rate và epoch có trong `configs/default.json`.

**Trạng thái:** mã và kiểm thử cần chạy trên môi trường có dependencies và GTSRB trước khi dùng để đưa ra kết luận. Việc chọn checkpoint theo CA có thể làm ASR thay đổi; không coi fine-tuning là bảo đảm loại bỏ backdoor. Một seed không đủ để ước lượng độ biến thiên.

Các kết quả trước đây trong `reports/results-2026-12-09.md` sử dụng patch 3×3, không áp dụng cho cấu hình 4×4 mới. Mỗi run mới ghi `dataset-manifests.json`; mã kiểm tra chỉ số, track và nhãn mẫu poison trước khi huấn luyện.

[Kiểm chứng BA-43](reports/ba43-validation.md) tái sử dụng CSV 4×4 trước/sau defense, bổ sung hash checkpoint và kiểm tra mẫu số theo manifest test. Khi trích ZIP artifact hiện đại, dùng `python -m scripts.extract_metrics <seed42.zip> <seed123.zip> <seed2026.zip> --verify-checkpoints --output outputs/verified-4x4-metrics.csv` trong venv đã kích hoạt. Đây là xác minh số liệu đã đo; không chạy lại huấn luyện hoặc đánh giá ảnh. Lệnh lịch sử không có cờ xác minh vẫn được hỗ trợ.



