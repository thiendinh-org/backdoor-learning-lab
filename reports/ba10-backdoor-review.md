# BA-10 — Rà soát huấn luyện và checkpoint backdoored

**Ngày rà soát:** 11/12/2026. **Trạng thái:** đã bổ sung phần kiểm chứng còn thiếu; chờ review chéo, chưa nghiệm thu Jira. Nhánh riêng từ main `07ce8e81886bfa1120335e18662f7338caaf0b53`, không merge vào main.

Phạm vi: [BA-10](https://ie104.atlassian.net/browse/BA-10) và BA-35/36/37. BA-35 của Trần Đức Mạnh, BA-36 của Võ Hữu Bảo Long và BA-37 của Pham Nguyen đều In Review khi đọc Jira. Mục tiêu là đối chiếu tính tương đương clean/attack, log/config/seed/run ID và checkpoint; không tạo lại phần triển khai đã có.

## Phần đã có và được tái sử dụng

- [Pipeline](../src/experiment.py) đã train clean/attack bằng cùng CNN và hàm `train()`, lưu config/metadata, split/poison indices, history, metrics và `attack.pt` theo thư mục run.
- [PR #9 đã merge](https://github.com/thiendinh-org/backdoor-learning-lab/pull/9) có [bảng đối chiếu cấu hình BA-35](../docs/ba35-config-comparison.md).
- [PR #18 đã merge](https://github.com/thiendinh-org/backdoor-learning-lab/pull/18) có [script kiểm checkpoint](../scripts/check_checkpoint.py); script đã được mở rộng cho ba loại model ở BA-42. Không viết script inference khác.
- [Run 4×4 ba seed](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030), commit `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0`, đã hoàn tất cả ba job; artifact hiện còn truy cập được. Đợt BA-36 trước đã kiểm chứng ba attack checkpoint; lần này tổng hợp thành hồ sơ trong repo và đối chiếu thêm với CSV/history đã công bố.
- [Test tích hợp](../tests/test_fine_tuning_pipeline.py) đã chạy pipeline thật trên fixture PIL nhỏ và chặn đọc ảnh test trong lúc train/validation. [Test chọn checkpoint](../tests/test_early_stopping.py) đã kiểm tra khôi phục epoch validation tốt nhất và giữ epoch đầu khi bằng điểm.

## Phần thiếu đã bổ sung

Test tích hợp trước chủ yếu kiểm đường đi attack → defense. Đã mở rộng chính test đó cho các điều kiện clean/attack:

- Cùng CNN, chỉ số train, validation sạch, batch size, epoch, LR và device; clean không có poison, attack dùng đúng `poison_indices` đã lưu.
- Trạng thái tham số khởi tạo khớp chính xác từng tensor; attack khác weights clean sau train, giúp phát hiện việc vô tình warm-start attack từ baseline đã học.
- Trạng thái RNG ban đầu của DataLoader khớp; dùng chung validation loader. Đây là kiểm tra trạng thái ban đầu, không phải log lại thứ tự mọi batch của run lịch sử.
- Attack có cập nhật tham số; `attack.pt` nạp strict, khớp trạng thái sau `train()` trả về và cho logits hữu hạn `(2,43)` trên đầu vào tổng hợp.

Chặn truy cập test trong train/validation và các kiểm tra defense cũ tiếp tục được giữ. Không thêm pipeline/test trùng, thay mã huấn luyện hoặc train lại GTSRB.

## Điều kiện so sánh clean/attack

| Yếu tố | Bằng chứng |
| --- | --- |
| Kiến trúc/đầu vào | Cùng CNN 43 logits; RGB resize 32×32, tensor `[0,1]`, không normalize |
| Khởi tạo | Mỗi pha reset cùng seed rồi tạo CNN mới; không nạp clean checkpoint cho attack |
| Train/validation | Cùng train indices và validation sạch trong từng seed; chỉ attack áp dụng poison |
| Optimizer/loss | Cùng `train()` dùng Adam và CrossEntropyLoss |
| Budget | Clean/attack đều 20 epoch, LR 0,001, batch 128; runtime lịch sử CPU |
| Checkpoint | CA validation cao nhất; bằng điểm giữ epoch đầu. Test dùng sau khi chọn weights |
| Thay đổi giữa hai điều kiện | 10% tổng train được chọn từ non-target, patch trắng 4×4 góc dưới phải và nhãn target 0 |

AST của CNN, `loaders()` và nhánh khởi tạo clean/attack khớp mã tại commit thực nghiệm. Artifact không lưu weights khởi tạo từng pha; vì vậy sự tương đương khởi tạo lịch sử được suy ra từ mã, không được chứng minh chỉ bằng checkpoint cuối. Test mới chứng minh hành vi pipeline hiện tại trên fixture.

Tên optimizer/loss chưa có trong metadata gốc; hồ sơ đánh dấu nguồn suy ra từ commit, không ghi ngược vào artifact. Việc bổ sung metadata cho run mới đã ở [PR BA-8 #39](https://github.com/thiendinh-org/backdoor-learning-lab/pull/39), không làm lại tại đây. Nguồn dữ liệu ở [PR BA-7 #38](https://github.com/thiendinh-org/backdoor-learning-lab/pull/38), poisoning và khác biệt mô tả normalize ở [PR BA-9 #40](https://github.com/thiendinh-org/backdoor-learning-lab/pull/40) vẫn cần review.

## Đối chiếu ba run đã có

[Hồ sơ JSON](ba10-backdoor-review.json) lưu config, môi trường, hash file nguồn, kiểm tra history/CSV và kết quả nạp lại. Mỗi seed có 18.600 train, 5.280 validation, 2.760 defense; 1.860 poison chỉ thuộc train non-target. `audit_split()` hiện có kiểm tra phân hoạch index/track. Không đọc lại pixel dữ liệu thật.

| Seed | Run ID | Attack epoch | Epoch đầu đạt validation CA cao nhất | CA attack đã ghi | ASR attack đã ghi |
| ---: | --- | ---: | ---: | --- | --- |
| 42 | `20261210T065349.442604Z-seed42` | 20 | 20 | 5.948 / 12.630 = 47,09% | 11.675 / 12.570 = 92,88% |
| 123 | `20261210T065338.304449Z-seed123` | 20 | 20 | 6.079 / 12.630 = 48,13% | 11.494 / 12.570 = 91,44% |
| 2026 | `20261210T065345.186146Z-seed2026` | 20 | 20 | 6.188 / 12.630 = 48,99% | 12.079 / 12.570 = 96,09% |

Đã đối chiếu 120 dòng history clean/attack với [CSV dùng cho biểu đồ](history-4x4.csv): đủ epoch liên tiếp, loss hữu hạn và CA validation trong `[0,1]`, từng giá trị khớp. Metrics attack và mẫu số khớp manifest, metadata và [CSV truy vết](ba44-4x4-metrics.csv). Hash attack/clean checkpoint khớp CSV; tham số attack khác clean đã train. Các file nguồn giữ nguyên sau kiểm tra.

Cả ba `attack.pt` được nạp lại bằng `python -m scripts.check_checkpoint <run_dir> --model attack`: strict load qua, tham số và logits `(4,43)` hữu hạn trên batch tổng hợp. Môi trường nạp lại Windows/Python 3.11.9/PyTorch 2.5.1+cpu được ghi riêng với môi trường run lịch sử Python 3.11.18.

## Chạy lại và kiểm chứng

Test tích hợp mở rộng qua trên Windows/Python 3.11.9/PyTorch 2.5.1+cpu; toàn bộ **29 tests và 19 subtests qua**. Số đếm thuộc nhánh BA-10 từ main nêu trên; không gộp các thay đổi BA-8/9 đang ở PR riêng.

Từ thư mục gốc với Python 3.11 và dependencies hiện có:

```bash
python -m unittest discover -s tests -p test_fine_tuning_pipeline.py -v
python -m pytest -q
python -m scripts.check_checkpoint <run_dir> --model attack
```

Trên PowerShell thay `python` bằng `.\.venv\Scripts\python.exe`. Tải artifact đúng seed trước khi dùng `<run_dir>`, ví dụ:

```bash
gh run download 48490946030 --repo thiendinh-org/backdoor-learning-lab --name four-pixel-seed-42 --dir outputs/ba10-review/seed42
python -m scripts.check_checkpoint outputs/ba10-review/seed42/20261210T065349.442604Z-seed42 --model attack
```

Lặp tên artifact/run ID cho seed 123 và 2026 theo bảng. JSON ghi SHA-256 từng file để đối chiếu nguồn; dữ liệu/checkpoint không đưa vào Git.

## Giới hạn và nghiệm thu còn lại

| Điều kiện Jira | Kết quả |
| --- | --- |
| BA-35: cùng kiến trúc và điều kiện train, bảng config diff | Bảng hiện có được cập nhật; thêm kiểm thử trạng thái khởi tạo và điều kiện chạy |
| BA-36: train hoàn tất, checkpoint/config/log/seed/run ID | Ba job thành công, history đủ 20 epoch, file nguồn và CSV khớp |
| BA-37: script độc lập nạp checkpoint, kiểm shape/NaN | Tái sử dụng script hiện có; ba checkpoint strict load và inference tổng hợp qua |
| Không dùng test trong train/chọn checkpoint | Test tích hợp chặn truy cập ảnh test trong train/validation; code chọn theo validation; index/track audit qua |
| Review toàn bộ BA-10 | Chờ xác nhận dữ liệu, protocol và review chéo; không tự Done |

Phép kiểm synthetic không đo lại CA/ASR trên ảnh GTSRB. Hash/checkpoint không chứng minh hiệu năng hoặc loại trừ mọi dạng leakage; index/track audit không phát hiện mọi ảnh gần trùng hay sai provenance. Review dữ liệu và audit RGB đã có thuộc BA-7/9, không chạy lại tại BA-10.

Attack đạt validation tốt nhất ở epoch cuối 20/20 trong cả ba seed; cần reviewer xem xét mức hội tụ và chất lượng clean/attack. Không tăng epoch hoặc chọn siêu tham số dựa trên test đã quan sát rồi gọi là đánh giá độc lập. Chỉ có ba seed, một trigger/target/model; kết quả không chứng minh tính tổng quát. Không merge vào main.
