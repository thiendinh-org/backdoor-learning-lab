# BA-41 — Clean fine-tuning với patience tùy chọn

Clean fine-tuning nạp checkpoint attack, tiếp tục cập nhật trên tập defense sạch tách theo track, và theo dõi CA trên validation sạch; test không được dùng để chọn checkpoint. Khác Fine-Pruning, pipeline này không cắt tỉa neuron.

## Quy tắc

Mặc định `configs/default.json` không có `defense_patience`: defense chạy đủ `defense_epochs` như các run lịch sử, giữ checkpoint có CA validation cao nhất. Nếu cấu hình `defense_patience` là số nguyên dương, defense dừng sau số epoch liên tiếp không cải thiện CA validation đó; giá trị bằng checkpoint tốt nhất được tính là không cải thiện. Khi dừng hoặc hết budget, khôi phục checkpoint tốt nhất; nếu bằng điểm thì giữ checkpoint đạt trước. Clean và attack vẫn chạy đủ epoch.

[Config ví dụ](../configs/defense-patience.example.json) chỉ minh họa patience 3, không khẳng định đây là lựa chọn tối ưu hoặc quyết định chính thức. [Config mặc định](../configs/default.json) giữ hành vi chạy đủ budget khi không có patience. Lịch sử defense ghi từng epoch thực sự đã chạy; metadata lưu config, trong đó có patience khi được cấu hình. Chọn patience và training budget trước khi đo test, ghi commit, seed, split và checkpoint. Nếu thay đổi quy tắc sau khi xem test, cần đánh giá độc lập hoặc công khai giới hạn.

## Phạm vi bằng chứng

Các run 4×4 lịch sử và E2 đã khởi động trước thay đổi này **không dùng patience**. Không gán kết quả cũ cho cấu hình mới. Unit test trên dữ liệu tổng hợp kiểm tra điều kiện dừng, bằng điểm, khôi phục checkpoint và tương thích khi bỏ tùy chọn. Test này không tạo hoặc chứng minh hiệu quả CA/ASR thực tế; cần chạy thí nghiệm mới và review chéo trước khi nghiệm thu.

## Kiểm thử tích hợp BA-12

[Test pipeline hiện có](../tests/test_fine_tuning_pipeline.py) chạy cả trường hợp bỏ patience và cấu hình patience 1. Mỗi pha dùng một epoch trên ảnh tổng hợp: phép kiểm xác nhận `main()` chỉ truyền patience vào defense và ghi đúng config vào metadata; không kiểm lại quy tắc dừng sớm tại đây. [Test early stopping](../tests/test_early_stopping.py) tiếp tục kiểm tra riêng điều kiện dừng và khôi phục checkpoint tốt nhất.

Cùng test tích hợp kiểm tra cả clean/attack/defense dùng chung clean test loader cho CA, chung triggered non-target loader cho ASR và đúng target. Ảnh test bị chặn trong train/validation; các tử số, mẫu số và tỷ lệ trong CSV phải khớp kết quả của hàm đánh giá thực sự được gọi sau train. Các kiểm tra nạp attack, tập defense sạch và checkpoint defense round-trip được giữ nguyên.

```bash
python -m unittest discover -s tests -p test_fine_tuning_pipeline.py -v
python -m unittest discover -s tests -p test_early_stopping.py -v
```

Không thay đổi training config, công thức CA/ASR hoặc số liệu lịch sử. Bằng chứng thật đã có ở [BA-42](../reports/ba42-validation.md), [BA-43](../reports/ba43-validation.md) và [phân tích trước/sau defense](../reports/ba44-ba46-analysis.md); ASR sau defense vẫn cao và có seed tăng. Review dữ liệu sạch, protocol và kết quả không hiệu quả vẫn cần được ghi nhận.
