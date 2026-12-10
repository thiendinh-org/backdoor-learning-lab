# BA-41 — Clean fine-tuning với patience tùy chọn

Clean fine-tuning nạp checkpoint attack, tiếp tục cập nhật trên tập defense sạch tách theo track, và theo dõi CA trên validation sạch; test không được dùng để chọn checkpoint. Khác Fine-Pruning, pipeline này không cắt tỉa neuron.

## Quy tắc

Mặc định `configs/default.json` không có `defense_patience`: defense chạy đủ `defense_epochs` như các run lịch sử, giữ checkpoint có CA validation cao nhất. Nếu cấu hình `defense_patience` là số nguyên dương, defense dừng sau số epoch liên tiếp không cải thiện CA validation đó; giá trị bằng checkpoint tốt nhất được tính là không cải thiện. Khi dừng hoặc hết budget, khôi phục checkpoint tốt nhất; nếu bằng điểm thì giữ checkpoint đạt trước. Clean và attack vẫn chạy đủ epoch.

`configs/defense-patience.example.json` chỉ minh họa patience 3, không khẳng định đây là lựa chọn tối ưu hoặc quyết định chính thức. Lịch sử defense ghi từng epoch thực sự đã chạy; metadata lưu config, trong đó có patience khi được cấu hình. Chọn patience và training budget trước khi đo test, ghi commit, seed, split và checkpoint. Nếu thay đổi quy tắc sau khi xem test, cần đánh giá độc lập hoặc công khai giới hạn.

## Phạm vi bằng chứng

Các run 4×4 lịch sử và E2 đã khởi động trước thay đổi này **không dùng patience**. Không gán kết quả cũ cho cấu hình mới. Unit test trên dữ liệu tổng hợp kiểm tra điều kiện dừng, bằng điểm, khôi phục checkpoint và tương thích khi bỏ tùy chọn. Test này không tạo hoặc chứng minh hiệu quả CA/ASR thực tế; cần chạy thí nghiệm mới và review chéo trước khi nghiệm thu.
