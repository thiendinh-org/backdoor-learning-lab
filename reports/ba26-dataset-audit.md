# BA-26 — Thống kê nhãn GTSRB từ manifest

Nguồn: [Actions run 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030), artifact `four-pixel-seed-42`, run `20261210T065349.442604Z-seed42`, commit `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0`. Thống kê được tính từ `dataset-manifests.json` lưu trong artifact; không tự nhận là kết quả kiểm tra lại toàn bộ file ảnh hoặc xác thực độc lập nhãn. Dữ liệu được pipeline đọc qua torchvision.datasets.GTSRB; tham khảo [bài giới thiệu GTSRB](https://benchmark.ini.rub.de/gtsrb_news.html).

Trong manifest, train gốc có **26,640** ảnh, test có **12,630** ảnh; cả hai có nhãn 0–42. Train gốc có 888 khóa (nhãn, tiền tố track) khác nhau theo quy tắc tên tệp của pipeline. Split theo seed 42 có 18,600 train, 5,280 validation, 2,760 defense. Số lượng là quan sát từ run này, không suy diễn tổng số ảnh của các biến thể phân phối khác.

[Rà soát nguồn BA-7](ba7-data-review.md) bổ sung tên gói/checksum kỳ vọng từ loader đã ghim, phân biệt phiên bản training, truy vết năm mẫu và kiểm tra split ba seed; không thay dữ liệu hay số liệu ở bảng này. Khi dẫn số lượng ở đây, dùng đúng gói được hồ sơ đó xác định.

| Nhãn | Train gốc | Test |
| ---: | ---: | ---: |
| 0 | 150 | 60 |
| 1 | 1500 | 720 |
| 2 | 1500 | 750 |
| 3 | 960 | 450 |
| 4 | 1320 | 660 |
| 5 | 1260 | 630 |
| 6 | 300 | 150 |
| 7 | 960 | 450 |
| 8 | 960 | 450 |
| 9 | 990 | 480 |
| 10 | 1350 | 660 |
| 11 | 900 | 420 |
| 12 | 1410 | 690 |
| 13 | 1440 | 720 |
| 14 | 540 | 270 |
| 15 | 420 | 210 |
| 16 | 300 | 150 |
| 17 | 750 | 360 |
| 18 | 810 | 390 |
| 19 | 150 | 60 |
| 20 | 240 | 90 |
| 21 | 240 | 90 |
| 22 | 270 | 120 |
| 23 | 360 | 150 |
| 24 | 180 | 90 |
| 25 | 1020 | 480 |
| 26 | 420 | 180 |
| 27 | 180 | 60 |
| 28 | 360 | 150 |
| 29 | 180 | 90 |
| 30 | 300 | 150 |
| 31 | 540 | 270 |
| 32 | 180 | 60 |
| 33 | 480 | 210 |
| 34 | 300 | 120 |
| 35 | 810 | 390 |
| 36 | 270 | 120 |
| 37 | 150 | 60 |
| 38 | 1380 | 690 |
| 39 | 210 | 90 |
| 40 | 240 | 90 |
| 41 | 180 | 60 |
| 42 | 180 | 90 |

Train gốc có tối thiểu 150 và tối đa 1.500 ảnh mỗi lớp trong manifest; phân bố không đồng đều. Với test, nhãn 0 có 60 ảnh, nên mẫu số ASR khi loại target 0 là 12.630 − 60 = 12.570.

Đã tính lại SHA-256 của chuỗi JSON danh sách path/label theo quy tắc trong code và đối chiếu thành công: train `4a41e0373ceeb4ac2a0d6964377a1a7b9c6e1e1998cde09288a650f01c8aedbd`, test `79e973c34dd394fab239e9c0271dd098b26a8fe37ee41b629b27e9c21af44a80`. Hash này không băm nội dung ảnh. Ví dụ mục đầu tiên của manifest train: `00000/00000_00000.ppm`, nhãn `0`; đây là metadata, không phải ảnh đã kiểm tra trực tiếp.

**Còn thiếu:** kiểm tra trực tiếp ảnh mẫu, nguồn và giấy phép/tải dữ liệu với thành viên khác; review phân bố và provenance. Không đánh dấu Done chỉ từ thống kê manifest.
