# BA-7 — Rà soát nguồn dữ liệu, mẫu và cách chia GTSRB

**Ngày rà soát:** 11/12/2026. **Trạng thái:** bằng chứng kỹ thuật đã được đối chiếu; chưa nghiệm thu thay reviewer. Nhánh này chỉ bổ sung hồ sơ, không đổi dữ liệu/config/loader, không train lại và không merge vào main.

Phạm vi: [BA-7](https://ie104.atlassian.net/browse/BA-7), BA-26/27 và bằng chứng BA-28 đã có. Kết quả máy đọc được nằm trong [ba7-data-review.json](ba7-data-review.json). Base main là `07ce8e81886bfa1120335e18662f7338caaf0b53`; không gộp PR README #36 hoặc hồ sơ #37 đang chờ review.

## 1. Xác định đúng gói nguồn

Trang `benchmark.ini.rub.de` hiện chuyển tới [trang phân phối của nhóm GTSRB](https://github.com/houbensebastian/GermanTrafficSignBenchmarks/tree/f0f443544a7ae09d4e1c1b985709f991fbfc510b). Nguồn này mô tả 43 lớp và các track gồm 30 frame của một biển báo; [tài liệu tham khảo](../docs/references.bib) đã có bài GTSRB.

[Danh mục ERDA](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) phân biệt gói training tại cuộc thi 2011 với `GTSRB_Final_Training_Images.zip`. [Loader torchvision v0.20.1](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/datasets/gtsrb.py) được dự án ghim dùng **`GTSRB-Training_fixed.zip`**. Vì vậy 26.640 ảnh train ghi trong báo cáo là quan sát của đúng gói đang dùng, không tự diễn giải thành toàn bộ gói Final Training hoặc tự thay gói để khớp số lượng khác.

| Vai trò trong loader | File tại ERDA | MD5 kỳ vọng ghi trong torchvision |
| --- | --- | --- |
| Train | `GTSRB-Training_fixed.zip` | `513f3c79a4c5141765e10e952eaa2478` |
| Test images | `GTSRB_Final_Test_Images.zip` | `c7e4e6327067d32654124b0fe9e82185` |
| Test labels | `GTSRB_Final_Test_GT.zip` | `fe31e9c9270bbcd7b84b7f21a9d9d9e5` |

Đây là giá trị kỳ vọng từ source loader, không phải hash ZIP vừa tải lại trong lần review này. Loader đọc train theo thư mục lớp và test theo `GT-final_test.csv`. Khi thư mục dữ liệu đã tồn tại, kiểm tra tồn tại của torchvision không thay thế kiểm tra toàn vẹn nội dung ảnh.

## 2. Bằng chứng thực tế đã có

- [Run 4×4 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030), commit `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0`, cung cấp manifest/split/config cho ba seed. Requirements tại commit này ghim torchvision 0.20.1; bản được đọc trên máy là 0.20.1+cpu.
- [Audit dữ liệu 48586049953](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48586049953) có [JSON thống kê/batch](gtsrb-dataset-audit.json) và [ảnh mẫu](gtsrb-samples.png). Batch ghi nhận `(128, 3, 32, 32)`, `float32`; script kiểm giá trị hữu hạn trong [0,1]. Mã dùng RGB → resize 32×32 → ToTensor, không trừ mean/chia std.
- Đã tính lại hash JSON path/label của cả ba artifact, đối chiếu với audit: train **26.640**, test **12.630**, nhãn 0–42. Phân bố mỗi lớp khớp [bảng BA-26](ba26-dataset-audit.md); không tạo lại bảng/hình tương tự.

Hash manifest train là `4a41e0373ceeb4ac2a0d6964377a1a7b9c6e1e1998cde09288a650f01c8aedbd`, test là `79e973c34dd394fab239e9c0271dd098b26a8fe37ee41b629b27e9c21af44a80`. Hash này nhận diện thứ tự path/label, không băm pixel.

## 3. Split và provenance của defense

Đã dùng lại `split_tracks` và `audit_split` trong [src/experiment.py](../src/experiment.py), tái tạo chính xác split từ seed và đối chiếu từng chỉ số đã lưu. Có 888 khóa `(label, track)` trong train gốc, mỗi khóa 30 frame. Mọi frame cùng khóa ở một tập; nhãn lớp là một phần của khóa vì số track có thể lặp giữa các lớp.

| Seed | Train ảnh/track | Validation ảnh/track | Defense ảnh/track | Kết quả |
| ---: | ---: | ---: | ---: | --- |
| 42 | 18.600 / 620 | 5.280 / 176 | 2.760 / 92 | Phân hoạch đủ, track không giao, tái tạo khớp |
| 123 | 18.600 / 620 | 5.280 / 176 | 2.760 / 92 | Phân hoạch đủ, track không giao, tái tạo khớp |
| 2026 | 18.600 / 620 | 5.280 / 176 | 2.760 / 92 | Phân hoạch đủ, track không giao, tái tạo khớp |

Cả ba phần có đủ 43 nhãn. Tỷ lệ được làm tròn theo số track từng lớp, không ép đúng tỷ lệ ảnh 70/20/10. Test là tập riêng từ gói test, không đưa vào phép chia train. Chỉ số train/test thuộc hai không gian khác nhau; cùng một số index không có nghĩa là cùng ảnh.

Nguồn defense là **train gốc → nhóm class/track theo seed → chỉ số defense giữ riêng → `Images` ở chế độ clean, không có poison indices**. Ba artifact xác nhận defense không giao train/validation hoặc danh sách 1.860 poison; code dùng tập này fine-tune và validation riêng chọn checkpoint. Đây là bằng chứng về luồng xử lý, không phải xác minh thủ công mọi nhãn hoặc bảo đảm nguồn ảnh sạch trước mọi tác động bên ngoài.

[Log audit RGB 48493770891](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48493770891) ghi **18/18 cặp split của ba seed có 0 hash RGB trùng hoàn toàn**. Đợt này đọc lại kết quả đã lưu, không hash lại toàn bộ ảnh. Audit không loại trừ ảnh gần trùng hoặc cùng biển báo thực tế.

## 4. Truy vết năm ảnh mẫu

`dataset_index` trong JSON audit là vị trí trong **train subset**, không phải index train gốc. Đã tính `splits['train'][dataset_index]` ở seed 42 với hai hash manifest khớp audit:

| Nhãn | Vị trí trong subset | Index train gốc | File trong manifest |
| ---: | ---: | ---: | --- |
| 0 | 0 | 60 | `00000/00002_00000.ppm` |
| 1 | 90 | 1350 | `00001/00040_00000.ppm` |
| 2 | 1140 | 3000 | `00002/00045_00000.ppm` |
| 3 | 2190 | 3300 | `00003/00005_00000.ppm` |
| 4 | 2880 | 4680 | `00004/00019_00000.ppm` |

Đã xem trực tiếp PNG hiện có: năm biển giới hạn tốc độ, lần lượt đọc được 20, 30, 50, 60, 70. Đây là quan sát trên ảnh minh họa độ phân giải thấp cùng nhãn metadata, không phải xác nhận độc lập toàn bộ ground truth. Không tải lại PPM để tái dựng hoặc đối chiếu pixel PNG; JSON review lưu hash PNG để nhận diện file đã xem.

## 5. Đối chiếu điều kiện nghiệm thu

| Điều kiện BA-7 | Bằng chứng | Kết luận của lần rà soát |
| --- | --- | --- |
| Dataset/DataLoader `(N,3,32,32)`, 43 nhãn | Loader và audit thật, JSON batch/phân bố | Có bằng chứng kỹ thuật |
| Báo cáo nguồn và phân bố nhãn | BA-26 và chuỗi nguồn/archive ở trên | Đã làm rõ gói train được dùng |
| Split có seed, giữ track, giữ test riêng | Ba artifact tái tạo khớp; 888 track | Có bằng chứng kỹ thuật |
| Kiểm thử leakage | Test split/manifest có sẵn và log RGB ba seed | Đúng phạm vi đã kiểm, không kết luận mọi leakage bằng 0 |
| Provenance defense sạch | Chỉ số riêng, không poison; code clean wrapper | Luồng code rõ, độ tin cậy nguồn/nhãn vẫn là giả định cần review |

Chạy `python -m unittest discover -s tests -p test_experiment.py -v` trong venv: **9 test hiện có qua**, gồm deterministic/group split, manifest và các trường hợp cố ý track leakage/target poison. Không thêm test hoặc loader song song.

## 6. Phần cần xác nhận trước Done

- Các trang phân phối và README mã ví dụ đã đọc không thiết lập rõ điều khoản tái phân phối ảnh; chưa gán license từ mirror. Nhóm cần xác nhận điều kiện sử dụng ảnh/bundle từ nguồn có thẩm quyền. Yêu cầu trích dẫn bài GTSRB đã được ghi trong nguồn và tài liệu tham khảo.
- Reviewer khác cần xác nhận nguồn/nhãn mẫu, giả định defense sạch và giới hạn ảnh gần trùng. Không điền reviewer hoặc tự nghiệm thu BA-7 thay người review.
- Báo cáo khoa học khi mô tả nguồn nên dẫn đúng gói training đã dùng; không đổi gói, seed hoặc số liệu lịch sử để sửa cách gọi nguồn.
