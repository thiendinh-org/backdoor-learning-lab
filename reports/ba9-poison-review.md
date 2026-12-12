# BA-9 — Kiểm chứng trigger và poisoned dataset BadNets

**Ngày rà soát:** 11/12/2026. **Trạng thái:** đủ bằng chứng kỹ thuật để review; chưa nghiệm thu. Nhánh riêng từ main `07ce8e81886bfa1120335e18662f7338caaf0b53`, không merge vào main.

Phạm vi: [BA-9](https://ie104.atlassian.net/browse/BA-9) do Võ Hữu Bảo Long phụ trách tổng hợp. BA-32/33 của Trần Đức Mạnh và BA-34 của Pham Nguyen đều đang In Review khi đọc Jira; không triển khai lại hoặc xác nhận học tập thay người phụ trách.

## Phần đã có và được tái sử dụng

- [PR #15 đã merge](https://github.com/thiendinh-org/backdoor-learning-lab/pull/15): descriptor [experiment.yaml](../configs/experiment.yaml), [sơ đồ trigger](../docs/trigger-4x4.svg) và [test poisoning](../tests/test_poison_protocol.py).
- [Images/loaders](../src/experiment.py) đã chọn mẫu theo seed, gắn patch khi đọc tensor, đổi nhãn của ảnh poison trong attack train và lưu `splits.json` với `poison_indices`. File ảnh gốc không được ghi lại.
- [poison_comparison.py](../scripts/poison_comparison.py) đã tạo ảnh clean/poison cạnh nhau; đây là **ảnh tổng hợp**, không phải ảnh GTSRB. Đã chạy lại và xem PNG, không tạo thêm script hoặc hình tương tự.
- [Run 4×4 ba seed](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030) đã có metadata, manifests và chỉ số poison. Không tải lại GTSRB hoặc train lại.

## Protocol thực thi và điểm cần reviewer xác nhận

| Thành phần | Giá trị hiện có |
| --- | --- |
| Threat model | Dirty-label, all-to-one |
| Config được chương trình đọc | [configs/default.json](../configs/default.json); YAML chỉ mô tả protocol |
| Trigger | Trắng RGB `(255,255,255)`, tương đương tensor `1.0` trên cả ba kênh |
| Kích thước/vị trí | 4×4 pixel sau resize 32×32; góc dưới phải, hàng/cột 28–31 theo chỉ số từ 0 |
| Target | Lớp 0 |
| Chọn poison | `random.Random(seed).sample`, không hoàn lại, chỉ từ non-target thuộc train |
| Mẫu số tỷ lệ | Toàn bộ train: `min(số non-target, round(0.10 × train_size))` |
| Seed | Mặc định 42; các artifact được đối chiếu dùng 42, 123, 2026 |
| Preprocessing thực tế | RGB → resize → tensor float32 `[0,1]` → gắn patch; không normalize |
| Clean test / triggered test | Clean giữ nguyên ảnh và nhãn; triggered là view riêng của ảnh non-target, giữ nhãn gốc để đánh giá ASR |

**Chưa chốt điểm normalize:** Jira BA-9/32 nêu thứ tự resize → trigger → normalize, trong khi mã, YAML và [protocol hiện có](../docs/experiment-protocol.md) thống nhất không normalize. Việc này cần owner/reviewer xác nhận: chấp nhận protocol đã chạy hoặc yêu cầu thay đổi có kiểm chứng riêng. PR này không thêm normalize vào các run lịch sử và không khẳng định tiêu chí đó đã được nghiệm thu.

## Phần thiếu đã bổ sung

Test cũ chỉ dùng ảnh 32×32 và kiểm tra bất biến tại một mẫu. Đã mở rộng chính bộ test đó:

- Kiểm tra ảnh gốc 32×32, 17×29 và 61×47: đầu ra `(3,32,32)` float32, chỉ 16 pixel ở góc dưới phải thay đổi và patch vẫn là 4×4. Trường hợp khác kích thước giúp phát hiện việc gắn patch trước resize.
- Duyệt toàn bộ attack view của fixture: chỉ mẫu được chọn đổi nhãn/gắn patch; mẫu không chọn giữ nguyên.
- Sau khi đọc attack và triggered views, đối chiếu lại mọi ảnh/nhãn của clean train, validation, defense, clean test cùng bytes PIL nguồn.

Đây là kiểm thử tensor bằng ảnh tổng hợp; không được diễn giải thành việc đã kiểm tra pixel của toàn bộ GTSRB. Không thay đổi mã train, config, seed hoặc kết quả đã đo.

## Đối chiếu artifact ba seed

[Hồ sơ JSON](ba9-poison-review.json) ghi hash file nguồn, manifest, các kiểm tra và năm mẫu poison đầu của từng run. Dùng artifact đã tải trước đó, xác nhận hash path/label rồi đưa các manifest qua `loaders()` hiện có bằng dataset thay thế **không cho phép đọc pixel**. Split và danh sách poison phải khớp đúng thứ tự đã lưu. AST của năm định nghĩa liên quan đến split/poison/manifest khớp [mã tại commit chạy](https://github.com/thiendinh-org/backdoor-learning-lab/blob/07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0/src/experiment.py).

| Seed | Run ID | Train | Non-target đủ điều kiện | Poison |
| ---: | --- | ---: | ---: | ---: |
| 42 | `20261210T065349.442604Z-seed42` | 18.600 | 18.510 | 1.860 |
| 123 | `20261210T065338.304449Z-seed123` | 18.600 | 18.510 | 1.860 |
| 2026 | `20261210T065345.186146Z-seed2026` | 18.600 | 18.510 | 1.860 |

Cả ba run: poison không trùng chỉ số, chỉ có nhãn gốc khác target, thuộc train và không giao validation/defense. Các view sạch không nhận poison indices. Clean test có 12.630 ảnh, triggered non-target có 12.570 ảnh. Hash của metadata/manifests/splits giữ nguyên sau kiểm tra.

Đây là đối chiếu danh sách và logic đã lưu, không phải đọc lại ảnh thật, kiểm tra ảnh gần trùng hoặc đo lại CA/ASR. Manifest hash bao gồm đường dẫn/nhãn, không bao gồm nội dung ảnh. Nguồn dữ liệu và các giới hạn BA-7 tiếp tục cần [review riêng ở PR #38](https://github.com/thiendinh-org/backdoor-learning-lab/pull/38).

## Cách kiểm tra lại

Tại thư mục gốc repo, với Python 3.11 và dependencies hiện có:

```bash
python -m unittest discover -s tests -p test_poison_protocol.py -v
python -m pytest -q
python -m scripts.poison_comparison
```

Trên PowerShell có thể thay `python` bằng `.\.venv\Scripts\python.exe`. Ảnh so sánh nằm ở `outputs/poison-comparison.png`, có ghi rõ synthetic. Sơ đồ đã có trong `docs/trigger-4x4.svg`.

Kết quả trên Windows/Python 3.11.9/PyTorch 2.5.1+cpu: **4 test poisoning qua; toàn bộ 30 tests và 22 subtests qua**. Script ảnh chạy thành công và PNG đã được xem. Các số đếm này thuộc nhánh BA-9 từ main nêu trên, không gộp thay đổi BA-8 đang ở PR #39.

Để đọc chỉ số nguồn, tải đúng artifact từ run đã dẫn, ví dụ:

```bash
gh run download 48490946030 --repo thiendinh-org/backdoor-learning-lab --name four-pixel-seed-42 --dir outputs/ba9-review/seed42
```

Lặp tên artifact với seed 123/2026. Trong thư mục run, đối chiếu `metadata.json`, `splits.json` (`splits` và `poison_indices`) và `dataset-manifests.json`. JSON của hồ sơ này ghi SHA-256 từng file để reviewer kiểm tra đúng nguồn. Các file dữ liệu/checkpoint không đưa vào Git.

## Điều kiện nghiệm thu còn lại

| Jira | Bằng chứng | Kết luận |
| --- | --- | --- |
| BA-32: thông số trigger/target/seed/config và hình patch | JSON/YAML, code, sơ đồ và bảng protocol trên | Có bằng chứng; cần chốt diễn giải normalize |
| BA-33: chọn non-target theo seed, đổi nhãn, lưu manifest, giữ dữ liệu gốc | Replay ba danh sách, `splits.json`, test tensor | Kiểm chứng qua trong phạm vi nêu trên |
| BA-34: test và ảnh clean/poison | Bộ test được mở rộng, script/ảnh tổng hợp hiện có | Có bằng chứng; reviewer cần xác nhận phạm vi ảnh minh họa |
| BA-9: review chéo và dependency dữ liệu | Hồ sơ này và PR #38 | Chờ người phụ trách xác nhận; không tự Done |

Reviewer cần xác nhận protocol, khả năng giải thích cơ chế dirty-label và giới hạn của bằng chứng tổng hợp so với dữ liệu thật. Không merge vào main.
