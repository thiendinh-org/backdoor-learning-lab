# Backdoor Learning Lab

Nghiên cứu trên GTSRB (43 lớp): CNN sạch, BadNets dirty-label all-to-one và clean fine-tuning. Ba seed 4×4 đã chạy và có số liệu cần review chéo. E2/RQ2 đã có chín run thăm dò ở ba tỷ lệ; kết quả cần review chéo và không phải đánh giá độc lập.

## Lấy mã và chọn thư mục chạy

Cần Git, Python **3.11** có pip/venv và kết nối mạng khi cài thư viện hoặc tải GTSRB. Các lệnh chạy Python dưới đây bắt đầu từ thư mục gốc repo, nơi có `requirements.txt`:

```bash
git clone https://github.com/thiendinh-org/backdoor-learning-lab.git
cd backdoor-learning-lab
git rev-parse HEAD
git status --short
```

Nếu đã clone, mở terminal tại repo đó. Ghi commit và chốt thay đổi mã trước run mới để `metadata.json` truy vết đúng nguồn. Các run đã báo cáo có commit riêng trong [hướng dẫn bàn giao](docs/huong-dan-ban-giao-ie105.md); run ở commit mới được ghi thành bằng chứng mới.

## Thiết lập và smoke test

[requirements.txt](requirements.txt) ghim torch, torchvision, numpy, pandas, matplotlib, PyYAML, pytest và Pillow. Bộ lệnh này cài PyTorch CPU. Smoke dùng ảnh tổng hợp và không tải GTSRB.

Từ thư mục gốc repository, trên Linux/Fedora:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip --version
which python
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.check_environment
python -m scripts.smoke_test
python -m pytest -q
```

Trên Windows PowerShell, dùng trực tiếp Python của `.venv` để tránh gọi nhầm Python mặc định hoặc phụ thuộc chính sách kích hoạt script:

```powershell
py -3.11 -m venv .venv
$labPython = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $labPython --version
& $labPython -m pip --version
& $labPython -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
& $labPython -m pip install -r requirements.txt
& $labPython -m pip check
& $labPython -m scripts.check_environment
& $labPython -m scripts.smoke_test
& $labPython -m pytest -q
```

Các block PowerShell tiếp theo dùng cùng `$labPython`. Nếu mở terminal mới, quay lại gốc repo và gán lại biến bằng dòng `Resolve-Path` ở trên. Trên Linux, kích hoạt lại `.venv` mỗi terminal mới.

| Kiểm tra | Dấu hiệu thành công |
| --- | --- |
| Python/pip | Python 3.11; đường dẫn pip thuộc `.venv` |
| `pip check` | `No broken requirements found` |
| `scripts.check_environment` | JSON có `status: PASS`, `virtual_environment: true`, phiên bản thư viện và thiết bị |
| `scripts.smoke_test` | `PASS`, gradient/cập nhật tham số hữu hạn, input `(4, 3, 32, 32)`, logits `(4, 43)` |
| `pytest -q` | Các test đều qua; ảnh và checkpoint thử nghiệm được tạo trong thư mục tạm |

`check_environment` import đủ thư viện, in phiên bản và kiểm tra NumPy/pandas, PyYAML, Matplotlib headless, chuyển ảnh thành tensor và thiết bị PyTorch. `cuda_available=false` là kết quả bình thường với bản CPU; chỉ báo GPU hoạt động khi thực sự kiểm chứng được CUDA. `smoke_test` chạy forward/backward và một bước optimizer trên batch tổng hợp, không tải GTSRB. PyYAML phục vụ công cụ nghiên cứu; lệnh train hiện đọc JSON trong `configs/default.json`.

Kiểm thử tích hợp [BA-42](reports/ba42-validation.md) chạy pipeline trên tập ảnh tổng hợp nhỏ để kiểm tra nạp checkpoint attack, fine-tune bằng tập defense sạch và lưu/nạp lại checkpoint defense. Với thư mục run đã có, dùng `python -m scripts.check_checkpoint <run_dir> --model defense` để kiểm tra nạp checkpoint và logits hữu hạn; đây là suy luận tổng hợp, không đo lại CA/ASR trên GTSRB.

## Dữ liệu và thí nghiệm mới

Để kiểm chứng công việc đã chạy, dùng artifact ở phần tiếp theo. Chạy phần này khi cần tạo thí nghiệm mới; tải dữ liệu và train có thể mất nhiều thời gian hơn smoke.

Tham số thực thi nằm trong [configs/default.json](configs/default.json): patch 4×4, target 0, poison 10% train, batch 128, Adam LR 0,001 cho clean/attack trong 20 epoch và LR 0,0001 cho defense trong 5 epoch. `configs/experiment.yaml` chỉ mô tả protocol, không được CLI train đọc. Chọn config và các seed 42, 123, 2026 trước khi xem kết quả test. [Patience tùy chọn](docs/ba41-early-stopping.md) có config mẫu riêng; các kết quả lịch sử không sử dụng tùy chọn đó.

Trên Linux với venv đã kích hoạt:

```bash
if python -m scripts.audit_gtsrb_dataset --config configs/default.json --download --output outputs/gtsrb-audit; then
  for seed in 42 123 2026; do
    python -m src.experiment --config configs/default.json --seed "$seed" --output outputs/4x4 || break
  done
fi
```

Trên Windows PowerShell:

```powershell
& $labPython -m scripts.audit_gtsrb_dataset --config configs/default.json --download --output outputs/gtsrb-audit
if ($LASTEXITCODE -ne 0) { throw 'Dừng: cần kiểm tra lỗi audit dữ liệu trước khi train.' }
foreach ($seed in 42, 123, 2026) {
  & $labPython -m src.experiment --config configs/default.json --seed $seed --output outputs/4x4
  if ($LASTEXITCODE -ne 0) { throw "Dừng: kiểm tra log của seed $seed trước khi tiếp tục." }
}
```

Audit dùng `torchvision.datasets.GTSRB`, tải dữ liệu vào `data/`, kiểm tra nhãn và batch RGB 32×32, ghi `outputs/gtsrb-audit/dataset-audit.json` và `five-samples.png`. Khi dữ liệu đã có, có thể bỏ `--download` ở lệnh audit. Để dùng vị trí dữ liệu khác cho cả audit và train, đặt `data_dir` trong bản JSON cấu hình đã chốt rồi truyền `--config` tương ứng.

Mỗi lệnh `src.experiment` thực hiện trọn luồng **clean → attack → defense**: clean học dữ liệu gốc; attack dùng poison non-target được chọn theo seed; defense nạp checkpoint attack và học tập defense sạch giữ riêng. Validation sạch chọn checkpoint của từng pha; test chỉ đo CA/ASR. Đây là một CLI chạy ba pha, nên không cần viết thêm lệnh poison/eval/defense riêng. Để chạy một seed, dùng một lệnh trong vòng lặp thay cho cả vòng lặp.

## Đọc output và tổng hợp

Với `--output outputs/4x4`, mỗi run nằm trong `outputs/4x4/<run_id>/`. Nếu bỏ `--output`, mặc định là `outputs/<run_id>/`. Run ID gồm thời gian UTC và seed, được in cùng đường dẫn khi hoàn tất.

| File trong thư mục run | Nội dung |
| --- | --- |
| `metadata.json` | Run ID, config thực tế, seed, commit, Python/PyTorch, thiết bị và số mẫu |
| `dataset-manifests.json` | Danh sách đường dẫn/nhãn train và test cùng hash danh sách |
| `splits.json` | Chỉ số train/validation/defense và chỉ số poison |
| `clean.pt`, `attack.pt`, `defense.pt` | Weights của checkpoint được chọn bằng validation |
| `clean-history.json`, `attack-history.json`, `defense-history.json` | Epoch, loss và CA validation từng pha |
| `metrics.csv` | Ba hàng clean/attack/defense: CA, ASR, tử số và mẫu số |

Một run hoàn tất phải có đủ ba checkpoint và ba hàng `metrics.csv`. Nếu bị ngắt, giữ log để kiểm tra; pipeline hiện không có resume, lần chạy lại tạo run ID mới. Chỉ tổng hợp các run hoàn tất, cùng commit/config, mỗi seed đã chọn đúng một run. Thay các đường dẫn bên dưới bằng thư mục thật in trong log:

```bash
python -m scripts.aggregate outputs/4x4/<run-seed42> outputs/4x4/<run-seed123> outputs/4x4/<run-seed2026> --output outputs/4x4/summary.md
```

Trên PowerShell thay `python` bằng `& $labPython`. `summary.md` lưu kết quả từng run, trung bình và SD mẫu. Giữ số liệu 3×3, 4×4 và E2 ở các bộ riêng theo [nguồn thực nghiệm](docs/huong-dan-ban-giao-ie105.md). Dữ liệu và output được Git bỏ qua; không commit dataset hoặc checkpoint lớn.

## Kiểm chứng artifact đã có

Nguồn 4×4: [Actions run 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030). Có thể tải và giải nén artifact trên trang run, hoặc dùng GitHub CLI đã cài và đăng nhập. Nếu đã có artifact tại đường dẫn này, dùng lại và bỏ qua lệnh tải. Ví dụ tải một seed:

```bash
gh run download 48490946030 --repo thiendinh-org/backdoor-learning-lab --name four-pixel-seed-42 --dir outputs/review-4x4/seed42
```

Sau khi tải, chạy từ gốc repo trên Linux:

```bash
python -m scripts.check_checkpoint outputs/review-4x4/seed42/20261210T065349.442604Z-seed42 --model defense
python -m scripts.aggregate outputs/review-4x4/seed42/20261210T065349.442604Z-seed42 --output outputs/review-4x4/seed42-summary.md
```

Trên PowerShell:

```powershell
& $labPython -m scripts.check_checkpoint outputs/review-4x4/seed42/20261210T065349.442604Z-seed42 --model defense
& $labPython -m scripts.aggregate outputs/review-4x4/seed42/20261210T065349.442604Z-seed42 --output outputs/review-4x4/seed42-summary.md
```

Checkpoint check phải báo `model: defense`, `finite: true`, output `[4, 43]`. Đây là suy luận tổng hợp để kiểm tra nạp weights. Lệnh aggregate đọc số liệu đã đo, không train hoặc đo lại GTSRB. Một seed chưa có SD mẫu. Để đối chiếu CSV với manifest test và hash checkpoint từ ZIP gốc, dùng [kiểm chứng BA-43](reports/ba43-validation.md); `gh run download` cho thư mục đã giải nén, không phải ZIP đầu vào của extractor. Artifacts có thời hạn, nên lưu bằng chứng cần review trước khi hết hạn.

## Câu hỏi nghiên cứu và trạng thái

Theo phạm vi Wiki: RQ1 nghiên cứu hành vi clean/trigger (E0/E1), RQ2 khảo sát các mức poisoning (E2), RQ3 đánh giá trước/sau defense (E3). Thí nghiệm 4×4 cũ dùng 10%; [E2 mới](reports/results-e2-ratio.md) khảo sát 1%, 5%, 10% và ba seed, đang chờ review. Xem [protocol E2](docs/poisoning-ratio-e2.md), [kế hoạch](docs/research-plan.md), [đối chiếu Wiki](docs/wiki-alignment.md) và [báo cáo](reports/draft.md).

## Báo cáo LaTeX và bàn giao IE105

Nguồn nội dung là [reports/draft.md](reports/draft.md); [reports/baocao.tex](reports/baocao.tex) là bản LaTeX tạo từ nội dung đó. Phần build PDF cần cài thêm Pandoc, XeLaTeX, font Noto Serif, gói TikZ và `rsvg-convert`; các công cụ này không nằm trong pip requirements. Khối sau dùng Bash trên Linux, bắt đầu từ gốc repo và quay lại gốc khi hoàn tất:

```bash
python -m scripts.build_report_latex
cd reports
for figure in ca-asr-4x4 cnn-architecture poisoning-schematic e2-ratio gtsrb-class-distribution e2-asr-by-seed gtsrb-split-42 training-validation-4x4 training-loss-4x4 defense-validation-4x4 split-class-distribution-42 metric-counts-example-42 metrics-by-seed-4x4 e2-poison-counts; do
  rsvg-convert --format=pdf --output="$figure.pdf" "$figure.svg"
done
xelatex -interaction=nonstopmode -halt-on-error baocao.tex
xelatex -interaction=nonstopmode -halt-on-error baocao.tex
cd ..
```

Chạy hai lần XeLaTeX để cập nhật mục lục và danh mục hình. [Workflow build LaTeX](.github/workflows/latex-report.yml) lưu PDF trong artifact; báo cáo vẫn cần review chéo và đối chiếu yêu cầu trình bày của giảng viên.

Chạy `python -m scripts.check_report_assets` để phát hiện hình thiếu hoặc danh sách hình LaTeX không khớp Markdown. [Hướng dẫn bàn giao IE105](docs/huong-dan-ban-giao-ie105.md) nêu thành phần, nguồn thực nghiệm và các bước cần xác nhận; workflow còn lưu artifact `ie105-source-bundle` để nhóm tải nguồn và PDF cùng nhau.

Để tái tạo biểu đồ phân bố lớp và ASR theo seed: `python -m scripts.plot_report_details`. Nguồn tương ứng là `reports/gtsrb-dataset-audit.json` từ artifact audit và `reports/e2-per-run.csv`. Năm ảnh mẫu được trích từ artifact audit GTSRB; kiểm tra điều kiện sử dụng dữ liệu trước khi phát hành báo cáo.

Tạo biểu đồ split và các đường cong lịch sử 4×4: `python -m scripts.plot_training_history`. Input là `reports/gtsrb-dataset-audit.json` và `reports/history-4x4.csv`. Để trích lại CSV, tải ba artifact của run 48490946030, giải nén các tệp `metadata.json` và `*-history.json` vào các thư mục con dưới `raw-4x4/`, rồi chạy `python -m scripts.plot_training_history --extract raw-4x4`.

Tạo thêm biểu đồ phân bố lớp sau chia, ví dụ CA/ASR, kết quả theo seed và quy mô E2: `python -m scripts.plot_report_additional`. Để trích lại số đếm từng lớp, giải nén `dataset-manifests.json`, `splits.json` và `metadata.json` từ artifact seed 42 của run 48490946030 vào một thư mục, rồi chạy `python -m scripts.plot_report_additional --extract <thư-mục-run>`.

## Phương pháp

Các frame cùng class/track được chia cùng tập. Tập train chính thức chia theo track thành train, validation và defense riêng; tỷ lệ theo số track xấp xỉ 70/20/10, không đảm bảo đúng tỷ lệ ảnh. Chỉ train poisoning được đổi nhãn, đối tượng chọn từ ảnh non-target. Poison fraction có mẫu số là toàn bộ train; số lượng có thể bị chặn bởi số ảnh non-target. Validation sạch chọn checkpoint theo CA; test chính thức không tham gia train/chọn checkpoint. Clean fine-tuning bắt đầu từ checkpoint tấn công và chỉ dùng tập defense sạch. CA đo trên toàn bộ test sạch; ASR đo trên test non-target được gắn patch và tính tỷ lệ dự đoán target. Không áp normalization, patch trắng 4×4 góc phải dưới. Các tỷ lệ, learning rate và epoch có trong `configs/default.json`.

**Trạng thái:** các kết quả đã đo vẫn cần review chéo theo run và artifact. Việc chọn checkpoint theo CA có thể làm ASR thay đổi; không coi fine-tuning là bảo đảm loại bỏ backdoor. Một seed không đủ để ước lượng độ biến thiên.

Các kết quả trước đây trong `reports/results-2026-12-09.md` sử dụng patch 3×3, không áp dụng cho cấu hình 4×4 mới. Mỗi run mới ghi `dataset-manifests.json`; mã kiểm tra chỉ số, track và nhãn mẫu poison trước khi huấn luyện.

[Kiểm chứng BA-54](reports/ba54-validation.md) ghi phạm vi các lệnh đã chạy và kiểm tra môi trường mới trên CI. Checklist review và bàn giao tiếp tục nằm trong [hướng dẫn IE105](docs/huong-dan-ban-giao-ie105.md), không tự xác nhận nghiệm thu chỉ từ smoke test.



