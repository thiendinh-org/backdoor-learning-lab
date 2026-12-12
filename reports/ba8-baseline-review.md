# BA-8 — Rà soát CNN và clean baseline

**Ngày rà soát:** 11/12/2026. **Trạng thái:** đã bổ sung phần log còn thiếu và đối chiếu baseline; chưa nghiệm thu thay reviewer. Base main `07ce8e81886bfa1120335e18662f7338caaf0b53`; thay đổi ở nhánh riêng, không merge vào main.

Phạm vi: [BA-8](https://ie104.atlassian.net/browse/BA-8) và BA-29/30/31. [BA-7](https://ie104.atlassian.net/browse/BA-7) là dependency còn chờ review; hồ sơ nguồn dữ liệu ở [PR #38](https://github.com/thiendinh-org/backdoor-learning-lab/pull/38), không bị gộp vào nhánh này.

## Phần đã có được tái sử dụng

- [CNN và train loop](../src/experiment.py), [giải thích forward/loss/optimizer](../docs/nguyen-training-notes.md), [smoke dtype/gradient/update](../scripts/smoke_test.py) đã có. Không xây CNN hoặc ví dụ tương tự lần nữa.
- Train dùng clean train; validation sạch riêng chọn checkpoint theo CA lớn nhất, bằng điểm giữ epoch đạt trước; test được dùng sau khi chọn weights. Mã clean chạy đủ budget epoch, không áp dụng patience tùy chọn của defense.
- [Run 4×4 ba seed](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030) đã có clean.pt, metadata, history và metrics; [báo cáo số liệu](results-4x4-2026-12-10.md) và [CSV truy vết](ba44-4x4-metrics.csv) đã tồn tại.
- Test chọn/khôi phục checkpoint trong [test_early_stopping.py](../tests/test_early_stopping.py) và mini-batch pipeline trong [test_fine_tuning_pipeline.py](../tests/test_fine_tuning_pipeline.py) được tái sử dụng. Fixture pipeline chặn truy cập ảnh test trong lúc train/validation của cả ba pha.

## Phần thiếu đã bổ sung

Metadata cũ lưu seed/config/epoch/LR/batch/device nhưng chưa có tên optimizer hoặc hàm loss. Run mới ghi thêm **`optimizer`** và **`loss_function`**. `train()` và metadata dùng chung hai tham chiếu lớp; mặc định vẫn là Adam và CrossEntropyLoss, không đổi thuật toán, cấu hình hay quy tắc chọn checkpoint.

Đã mở rộng test tích hợp sẵn có: chạy subclass có ghi nhận tên của optimizer/loss, đối chiếu với metadata xuất ra và bảo đảm cả ba pha dùng đúng lớp đã ghi. Phép kiểm sẽ thất bại nếu metadata chỉ ghi tên mặc định nhưng runtime dùng lớp khác; không thêm bộ test hoặc pipeline song song.

Artifact lịch sử được giữ nguyên. Tên Adam/CrossEntropyLoss trong [hồ sơ JSON](ba8-baseline-review.json) được xác định từ [mã tại commit chạy](https://github.com/thiendinh-org/backdoor-learning-lab/blob/07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0/src/experiment.py), có đánh dấu không hiện diện trong metadata gốc; không ghi ngược hai trường mới vào bằng chứng cũ.

## Đối chiếu baseline ba seed

Cả ba run dùng 20 epoch, Adam LR 0,001, batch 128; metadata ghi Python 3.11.18, PyTorch 2.5.1+cpu, device CPU. Clean train có 18.600 ảnh, validation 5.280 ảnh; test 12.630 ảnh. Tái sử dụng kết quả phân hoạch/track/seed BA-7 của đúng các run ID và split này.

| Seed | Run ID | Epoch history | Epoch đầu đạt CA validation cao nhất | CA test đã ghi |
| ---: | --- | ---: | ---: | --- |
| 42 | `20261210T065349.442604Z-seed42` | 20 | 20 | 5.565 / 12.630 = 44,06% |
| 123 | `20261210T065338.304449Z-seed123` | 20 | 19 | 5.017 / 12.630 = 39,72% |
| 2026 | `20261210T065345.186146Z-seed2026` | 20 | 20 | 6.631 / 12.630 = 52,50% |

Đã kiểm tra:

- 60 dòng clean history có epoch liên tiếp, loss hữu hạn, CA validation trong [0,1]; từng giá trị khớp [CSV history đang dùng cho hình](history-4x4.csv).
- Tử số/mẫu số CA khớp phép chia, metadata, manifest test và CSV công bố; ba hash clean.pt khớp cột checkpoint hash trong CSV.
- Dùng [check_checkpoint.py](../scripts/check_checkpoint.py) với `--model clean`: nạp strict cả ba checkpoint, tham số/logits hữu hạn, output `(4, 43)` trên batch tổng hợp.

Epoch tốt nhất được suy ra từ history theo quy tắc trong mã; artifact không lưu weights từng epoch để replay việc chọn. Nạp checkpoint và khớp hash không tự chứng minh CA được đo lại từ ảnh. Đợt này không tải lại GTSRB, không train lại và không đánh giá lại ảnh test; giữ nguyên toàn bộ số liệu cũ.

## Kiểm chứng và lệnh dùng lại

Trên Windows/Python 3.11.9/PyTorch 2.5.1+cpu: test tích hợp mở rộng qua; toàn bộ **29 tests và 19 subtests qua**. JSON ghi môi trường nạp lại riêng với môi trường run lịch sử, nguồn optimizer/loss và hash từng clean checkpoint.

Từ gốc repo với venv đã kích hoạt:

```bash
python -m unittest discover -s tests -p test_fine_tuning_pipeline.py -v
python -m pytest -q
python -m scripts.check_checkpoint <run_dir> --model clean
```

Trên PowerShell thay `python` bằng `.\.venv\Scripts\python.exe`. `<run_dir>` là thư mục có metadata và clean.pt của artifact tương ứng. Lệnh nạp checkpoint dùng dữ liệu tổng hợp; không phải đo accuracy GTSRB.

## Đối chiếu điều kiện nghiệm thu và phần còn lại

| Điều kiện BA-8 | Bằng chứng | Kết luận |
| --- | --- | --- |
| CNN nhẹ và forward/backward đúng shape | CNN, smoke, test hiện có | Đã có; không viết lại |
| Chọn checkpoint bằng validation riêng | Train loop, test khôi phục/giữ tie đầu, fixture chặn test trong training | Có bằng chứng kỹ thuật |
| Seed/epoch/optimizer/LR/batch/device/log | Metadata/config/history; tên optimizer/loss mới ghi rõ, nguồn cũ được ghi riêng | Phần log thiếu đã bổ sung |
| CA test sau chốt cấu hình, có mẫu số | Ba artifact và CSV test 12.630 ảnh | Đối chiếu khớp, chưa phải đánh giá lại |
| Review và dependency | BA-29/30/31 In Review; BA-7 chưa nghiệm thu tại thời điểm đọc | Chờ reviewer xác nhận, không tự Done |

BA-29 còn cần người phụ trách giải thích forward/backward/loss/optimizer; không xác nhận học tập thay họ. Reviewer cần kiểm tra dependency dữ liệu, chọn checkpoint, chất lượng baseline và giới hạn thực nghiệm. CA clean hiện thấp, ba seed đổi cả split lẫn khởi tạo; không coi việc kiểm chứng file là baseline đã đạt chất lượng ứng dụng hoặc lý do tự điều chỉnh theo test rồi báo lại như đánh giá độc lập.
