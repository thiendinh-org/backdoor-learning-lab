# BA-41 và BA-50: phương pháp và clean fine-tuning

Tài liệu mô tả thực thi của `src/experiment.py` tại commit chạy [07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0](https://github.com/thiendinh-org/backdoor-learning-lab/commit/07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0), không xem là nghiệm thu của cả nhóm. Kết quả run 4×4: [Actions 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030) và [báo cáo 4×4](../reports/results-4x4-2026-12-10.md). Các run 3×3 cũ được báo riêng. Cấu hình máy đọc được tại [configs/default.json](../configs/default.json).

## Dữ liệu và chia tập

GTSRB gồm 43 lớp. Tập train chính thức được nhóm theo cặp (class, tiền tố track trong tên file), xáo bằng seed và chia thành train, validation, defense xấp xỉ 70/20/10 theo số track trong từng lớp; không đảm bảo đúng tỉ lệ ảnh. Với ba run: 18.600 ảnh train, 5.280 validation, 2.760 defense; 12.630 ảnh test chính thức. Tập defense lấy từ train gốc, giữ riêng và giả định sạch, không dùng trong huấn luyện attack. Validation sạch riêng chọn checkpoint; test không dùng train hay chọn checkpoint. Audit kiểm tra index và track trong train partition, mẫu poison train/non-target. Cần xác minh độc lập ảnh trùng nội dung và provenance dữ liệu defense; checksum manifest chỉ đại diện danh sách đường dẫn và nhãn, không hash nội dung ảnh.

## Các điều kiện

Ảnh RGB resize 32×32, ToTensor [0,1], không normalize. CNN: conv 3→32, maxpool; conv 32→64, maxpool; conv 64→128; mỗi conv kernel 3 padding 1, ReLU; adaptive average pool và linear 128→43. Train sạch và attack khởi tạo với cùng seed; Adam lr=0,001, batch 128, cross-entropy, 20 epoch. Attack chọn ngẫu nhiên 1.860 ảnh non-target (10% số train), đặt patch trắng 4×4 góc dưới phải sau resize/ToTensor và đổi nhãn thành target 0 mà không ghi đè dữ liệu gốc.

Defense trong các run lịch sử nạp state_dict của checkpoint attack, tạo optimizer Adam mới lr=0,0001 và cập nhật toàn bộ tham số bằng 2.760 ảnh defense sạch trong 5 epoch, batch 128. Mỗi giai đoạn chọn checkpoint có CA validation cao nhất; nếu bằng nhau giữ epoch đầu tiên. Các run này chạy budget cố định, không dùng patience. Mã hiện tại đã có `defense_patience` tùy chọn từ [PR #24](https://github.com/thiendinh-org/backdoor-learning-lab/pull/24); xem [protocol early stopping](ba41-early-stopping.md) và [config ví dụ](../configs/defense-patience.example.json). Không gán kết quả lịch sử cho tùy chọn mới. Không dùng test cho chọn checkpoint hoặc tối ưu; không nên thay đổi config sau khi quan sát test và dùng lại test làm ước lượng độc lập.

Clean fine-tuning chỉ dùng huấn luyện lại trên dữ liệu sạch, khác Fine-Pruning kết hợp pruning và fine-tuning [Liu et al. 2018](https://arxiv.org/abs/1805.12185). Dữ liệu defense sạch là giả định nghiên cứu, không chứng minh sẵn có trong ứng dụng thực.

## Đánh giá, sơ đồ và truy vết

CA = số dự đoán đúng / 12.630 ảnh test sạch. Targeted ASR = số dự đoán target / 12.570 ảnh test có nhãn gốc non-target sau gắn trigger. Test clean model cũng tính ASR làm đối chứng. Seed 42, 123, 2026 thay đổi cả split và khởi tạo; báo trung bình, SD mẫu và từng seed, không diễn giải SD như khoảng tin cậy test.

```mermaid
flowchart TD
 A["Train chính thức"] --> B["Chia theo class và track"]
 B --> C["Train"]
 B --> D["Validation sạch"]
 B --> E["Defense sạch"]
 C --> F["Poison non-target"]
 F --> G["Train attack"]
 D --> H["Chọn checkpoint theo CA"]
 G --> H
 H --> I["Fine-tuning"]
 E --> I
 I --> J["Chọn defense theo CA validation"]
 D --> J
 T["Test chính thức"] --> K["CA và ASR"]
 J --> K
```

Mỗi run ghi seed, config, môi trường, metadata, history, manifest, splits, ba checkpoint và CSV; artifacts có thể hết hạn và cần kế hoạch lưu trữ. CPU/Python 3.11.18/PyTorch 2.5.1+cpu là môi trường của các run được báo. Kết quả không chứng minh defense tổng quát hay xóa backdoor.
