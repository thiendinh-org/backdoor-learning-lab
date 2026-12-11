# BA-42 — Kiểm chứng clean fine-tuning

**Trạng thái:** Đã bổ sung kiểm thử tích hợp và kiểm chứng checkpoint; chờ review chéo, chưa tự nghiệm thu Jira.

Yêu cầu: [BA-42](https://ie104.atlassian.net/browse/BA-42) và task cha [BA-12](https://ie104.atlassian.net/browse/BA-12). Fine-tuning phải bắt đầu từ checkpoint backdoor, chỉ dùng dữ liệu defense sạch và validation riêng, có config/log/run ID và model defense nạp lại được.

## Phần đã có và phần bổ sung

Pipeline trong [src/experiment.py](../src/experiment.py) đã nạp `attack.pt`, dùng Adam mới với `defense_lr`, train trên tập defense sạch và lưu `defense.pt`. Ba run 4×4 đã có artifact và [kết quả riêng](results-4x4-2026-12-10.md); đợt kiểm chứng này không huấn luyện lại GTSRB hay thay số liệu cũ. Patience tùy chọn đã được bổ sung ở [PR #24](https://github.com/thiendinh-org/backdoor-learning-lab/pull/24); xem [protocol hiện tại](../docs/ba41-early-stopping.md). Các run lịch sử dưới đây không dùng patience.

Phần bổ sung tập trung vào luồng chưa được kiểm thử tích hợp:

- [test_fine_tuning_pipeline.py](../tests/test_fine_tuning_pipeline.py) chạy `main`, DataLoader, CNN, optimizer và ghi/đọc checkpoint thật trên tập PIL tổng hợp nhỏ. Chỉ nguồn GTSRB được thay bằng fixture, không tải dataset. Mỗi giai đoạn chạy một epoch; defense gồm một mini-batch hai ảnh.
- Kiểm tra tham số ban đầu của defense khớp checkpoint attack đã lưu; pipeline thực sự đọc checkpoint đó bằng `weights_only=True`; defense dùng đúng chỉ số của tập sạch, không có poison và tách khỏi train/validation; epoch/LR lấy từ config. Fixture sẽ báo lỗi nếu ảnh test bị đọc trong lúc train hoặc validation.
- Kiểm tra fine-tuning có cập nhật tham số, metadata/config/history được ghi, checkpoint defense nạp strict và khớp trạng thái sau train, logits hữu hạn với 43 lớp.
- Mở rộng [check_checkpoint.py](../scripts/check_checkpoint.py) bằng `--model clean|attack|defense`; mặc định vẫn là `attack`. Tái sử dụng script và [workflow kiểm chứng hiện có](../.github/workflows/nguyen-validation.yml), không tạo pipeline huấn luyện khác. Kiểm thử patience/chọn epoch tốt nhất tiếp tục do [test_early_stopping.py](../tests/test_early_stopping.py) phụ trách.

## Kết quả đã kiểm chứng

Mini-batch tích hợp qua. Toàn bộ kiểm thử trên Windows/Python 3.11.9/PyTorch 2.5.1+cpu: **21 tests và 5 subtests qua**.

Nguồn checkpoint thật: [Actions run 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030), commit thực nghiệm `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0`. Cấu hình defense: 2.760 ảnh sạch giữ riêng, batch 128, Adam LR 0,0001, budget 5 epoch; chọn checkpoint theo CA validation, bằng điểm giữ epoch đầu tiên.

| Seed | Run ID | Epoch đã chạy | Epoch tốt nhất từ history | Nạp defense strict + logits hữu hạn |
| ---: | --- | ---: | ---: | --- |
| 42 | `20261210T065349.442604Z-seed42` | 5 | 2 | Qua, `(4, 43)` |
| 123 | `20261210T065338.304449Z-seed123` | 5 | 1 | Qua, `(4, 43)` |
| 2026 | `20261210T065345.186146Z-seed2026` | 5 | 2 | Qua, `(4, 43)` |

Mỗi history có epoch liên tiếp, loss hữu hạn và CA validation trong [0,1]. Checkpoint defense khác checkpoint attack về tham số. Đã dùng `audit_split` hiện có để kiểm tra phân hoạch chỉ số/track và xác nhận defense không giao với poison. Hash checkpoint và kết quả kiểm chứng máy đọc được nằm trong [ba42-checkpoints.json](ba42-checkpoints.json).

## Chạy lại

Từ gốc repo với venv đã kích hoạt:

```bash
python -m unittest discover -s tests -p test_fine_tuning_pipeline.py -v
python -m pytest -q
python -m scripts.check_checkpoint <run_dir> --model defense
```

Trên PowerShell có thể thay `python` bằng `.\.venv\Scripts\python.exe`. `<run_dir>` phải là thư mục chứa `metadata.json` và `defense.pt` tải từ artifact tương ứng. Không commit dataset hoặc checkpoint.

## Giới hạn và review còn lại

Phép kiểm mini-batch dùng ảnh tổng hợp; checkpoint thật chỉ được nạp và suy luận trên đầu vào tổng hợp. Đây không phải đo lại GTSRB hoặc bằng chứng defense loại bỏ backdoor; hiệu quả CA/ASR thuộc BA-43 và báo cáo thực nghiệm đã có.

Phân hoạch chỉ số/track không loại trừ mọi dạng trùng nội dung ảnh hoặc sai provenance. Hash ghi ở đây nhận diện file đã tải, không tự chứng minh trạng thái khởi tạo của một run lịch sử. Luồng khởi tạo được đối chiếu với mã tại commit thực nghiệm và kiểm thử tích hợp hiện tại; không gán phép kiểm mới cho thời điểm trước khi run cũ bắt đầu. Cần thành viên khác review dữ liệu, artifact, cấu hình và bằng chứng trước khi chuyển Jira sang Done.

