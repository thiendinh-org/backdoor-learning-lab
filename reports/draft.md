# Nghiên cứu BadNets và clean fine-tuning trên GTSRB

**Bản nháp chờ review.** Số liệu sơ bộ lấy từ log GitHub Actions; artifacts và phép chia cần được kiểm tra độc lập.

## Chương 1. Tổng quan

Hệ thống học sâu phụ thuộc vào dữ liệu và quá trình huấn luyện. Nếu một bên không đáng tin cậy tác động vào dữ liệu hoặc mô hình, hệ thống có thể học một hành vi sai chỉ xuất hiện khi đầu vào mang dấu hiệu cụ thể. Gu và cộng sự mô tả rủi ro này trong bối cảnh chuỗi cung ứng mô hình và huấn luyện thuê ngoài [1]. Đối với nhận dạng biển báo, một dự đoán sai có điều kiện là vấn đề cần được đánh giá cẩn trọng.

Mục tiêu là xây dựng một thí nghiệm có thể tái lập trên GTSRB, so sánh một CNN sạch, một CNN bị poisoning theo BadNets và checkpoint của mô hình đó sau clean fine-tuning. Nghiên cứu đặt ba câu hỏi: (1) CA của CNN sạch là bao nhiêu? (2) poisoning ảnh hưởng CA và ASR như thế nào? (3) fine-tuning bằng dữ liệu sạch ảnh hưởng hai chỉ số ra sao? Phạm vi gồm một kiến trúc, một vị trí patch, một lớp mục tiêu và một tỷ lệ poisoning; do đó không đại diện mọi loại backdoor. Lưu ý các run hiện tại dùng patch 3×3, trong khi BA-9 và BA-32 yêu cầu 4×4; đây là kết quả thăm dò, chưa đáp ứng cấu hình nghiệm thu.

## Chương 2. Cơ sở lý thuyết

GTSRB là bộ dữ liệu nhận dạng biển báo 43 lớp, phân bố không cân bằng [3]. Các ảnh cùng một biển trong một chuỗi gần nhau về nội dung; vì vậy phân chia theo track quan trọng khi đánh giá trên tập con trích từ train. Một CNN biến đổi tensor ảnh qua các lớp tích chập và phi tuyến, rồi tạo một logit cho mỗi lớp. Lớp dự đoán là lớp có logit lớn nhất; softmax chuyển logits thành các giá trị tổng bằng một.

Poisoning thay đổi một phần dữ liệu huấn luyện nhằm tác động hành vi học được. Trong dirty-label all-to-one, ảnh không thuộc lớp mục tiêu được gắn trigger và đổi nhãn thành lớp mục tiêu. Clean-label giữ nhãn phù hợp với nội dung gốc, vì vậy cần phân biệt hai hình thức. BadNets cho thấy mô hình có thể biểu hiện tốt trên đầu vào bình thường nhưng tạo sai lệch khi có trigger [1]. Clean fine-tuning tiếp tục huấn luyện checkpoint bằng dữ liệu sạch tin cậy. Fine-Pruning [2] kết hợp cắt tỉa và fine-tuning; phương pháp của nhóm chỉ dùng bước sau và không phải toàn bộ Fine-Pruning. Các tác giả [2] cũng chỉ ra fine-tuning riêng không luôn đủ trước attacker mạnh.

## Chương 3. Phương pháp thực nghiệm

GTSRB train được chia theo track trong từng lớp thành các phần train, validation và defense độc lập. Tỷ lệ theo track xấp xỉ 70/20/10. Validation chỉ chọn checkpoint; test chính thức chỉ đánh giá cuối. Nhóm cần kiểm tra trùng lặp ảnh vượt phạm vi track và xác minh provenance của tập sạch dùng để fine-tune.

Ảnh RGB được resize 32×32 và chuyển thành tensor [0,1]. CNN gồm ba lớp convolution với 32, 64 và 128 kênh, ReLU sau mỗi lớp, max pooling sau hai lớp đầu, adaptive average pooling và lớp tuyến tính 43 đầu ra. Tối ưu Adam với learning rate 0,001 trong 20 epoch; fine-tuning dùng learning rate 0,0001 trong 5 epoch, batch size 128. Điều kiện attack chọn ngẫu nhiên các ảnh train non-target, gắn patch trắng 3×3 góc dưới phải và đổi nhãn sang target 0. Số lượng chọn bằng 10% kích thước train nếu đủ mẫu non-target. Mô hình clean và attack dùng cùng kiến trúc và cấu hình; defense bắt đầu từ checkpoint attack và chỉ dùng tập defense sạch. Từng giai đoạn chọn checkpoint theo CA validation. Các giá trị và lệnh cụ thể nằm trong cấu hình và README.

CA bằng số dự đoán đúng trên ảnh test sạch chia cho toàn bộ ảnh test. ASR bằng số ảnh test gốc non-target sau gắn trigger được dự đoán là target, chia cho toàn bộ ảnh test gốc non-target. Cả tử số và mẫu số được lưu. Ba seed 42, 123, 2026 được chọn trước; do seed thay đổi cả split và khởi tạo, biến thiên phản ánh cả hai nguồn.

## Chương 4. Kết quả và thảo luận

Ba job với seed 42, 123 và 2026 đều hoàn tất trên CPU, PyTorch 2.5.1 và Python 3.11.18. Mỗi run có 18.600 ảnh train, 5.280 validation và 2.760 defense; 1.860 ảnh train được chọn poisoning. CA đo trên 12.630 ảnh test và ASR trên 12.570 ảnh non-target. Các tập chỉ số train, validation và defense đôi một không giao nhau; điều này chưa xác minh ảnh trùng giữa các track. CA trung bình (độ lệch chuẩn mẫu) của clean, attack, defense lần lượt là 45,37 ± 6,29%, 47,03 ± 0,85%, 48,74 ± 0,36%; ASR lần lượt là 0,19 ± 0,04%, 90,77 ± 4,72%, 89,94 ± 1,14%. Bảng theo seed, run ID, mẫu số và liên kết log nằm trong [results-2026-12-09.md](results-2026-12-09.md).

Chênh lệch ASR sau trừ trước fine-tuning theo từng seed 42, 123, 2026 lần lượt là -1,30, +5,25 và -6,44 điểm phần trăm (giá trị làm tròn). Trung bình ASR giảm khoảng 0,83 điểm phần trăm và vẫn gần 90%. CA sau fine-tuning tăng trung bình 1,70 điểm phần trăm so với attack; đây là so sánh mô tả của ba cặp run, không phải bằng chứng nhân quả khái quát. Vì vậy kết quả này không cho thấy backdoor được loại bỏ. CA clean chỉ 40,63–52,50%, cần thận trọng khi dùng làm baseline. Ba seed thay đổi cả split lẫn khởi tạo; kết quả chỉ mô tả một cấu hình và không suy rộng sang attacker thích ứng. Ba seed cùng đánh giá trên một tập test; độ lệch chuẩn giữa seed không phải khoảng tin cậy theo ảnh và không đo được bất định do chọn tập test. Ở cả ba seed, checkpoint attack chọn theo CA validation tại epoch cuối 20/20, vì vậy có thể chưa hội tụ. Defense cũng chọn checkpoint theo CA validation, không theo ASR; chọn như vậy có thể giữ lại checkpoint có ASR cao. Cần review độc lập artifacts, nhãn, track, ảnh trùng, phân bố lớp và nguồn clean data.

## Chương 5. Kết luận và hướng phát triển

Trong ba run, trigger đạt ASR cao và clean fine-tuning không loại bỏ được backdoor; CA baseline còn thấp. Đây là kết quả sơ bộ của cấu hình hiện tại, cần review artifacts và các giả định trước khi chốt. Các hướng mở rộng gồm nhiều target, kích thước/vị trí trigger, poison rate, kiến trúc và dataset; những phần này nằm ngoài protocol tối thiểu hiện tại.

## Tài liệu tham khảo

[1] T. Gu, B. Dolan-Gavitt, S. Garg, *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, arXiv:1708.06733, 2017. https://arxiv.org/abs/1708.06733

[2] K. Liu, B. Dolan-Gavitt, S. Garg, *Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks*, 2018. https://arxiv.org/abs/1805.12185

[3] J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, *The German Traffic Sign Recognition Benchmark: A Multi-Class Classification Competition*, IJCNN 2011. https://www.ini.rub.de/upload/file/1470692848_f03494010c16c36bab9e/StallkampEtAl_GTSRB_IJCNN2011.pdf
