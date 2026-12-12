# Nghiên cứu BadNets và clean fine-tuning trên GTSRB

## Tóm tắt

Báo cáo khảo sát hành vi backdoor kiểu BadNets trên bài toán nhận dạng biển báo GTSRB và đánh giá clean fine-tuning bằng một tập dữ liệu sạch tách riêng. Mô hình CNN nhỏ (CNN-S) phân loại 43 nhóm biển báo. Trong thực nghiệm 4×4 ở tỷ lệ poisoning 10%, mô hình sạch đạt độ chính xác trên ảnh sạch (CA) trung bình 45,43% qua ba seed. Tỷ lệ ảnh có trigger bị dự đoán về lớp mục tiêu (ASR) là 0,37% với mô hình sạch, 93,47% với mô hình bị tấn công và 91,45% sau fine-tuning. ASR giảm trung bình 2,02 điểm phần trăm nhưng vẫn ở mức cao. Thực nghiệm thăm dò E2 trên CNN-S cho thấy ASR của mô hình bị tấn công lần lượt đạt 26,21%, 87,20% và 93,17% ở ba mức poisoning 1%, 5% và 10%. Kết quả được diễn giải trong phạm vi một kiến trúc, một trigger và một tập test đã sử dụng qua các đợt đánh giá.

**Từ khóa:** backdoor, BadNets, GTSRB, clean fine-tuning, CA, ASR.

## Chương 1. Tổng quan

### 1.1. Bối cảnh và động cơ

Hệ thống học sâu phụ thuộc vào dữ liệu và quá trình huấn luyện. Nếu một bên không đáng tin cậy tác động vào dữ liệu hoặc mô hình, hệ thống có thể học một hành vi sai chỉ xuất hiện khi đầu vào mang dấu hiệu cụ thể. Gu và cộng sự mô tả rủi ro này trong bối cảnh chuỗi cung ứng mô hình và huấn luyện thuê ngoài [1]. Đối với nhận dạng biển báo, một dự đoán sai có điều kiện là vấn đề cần được đánh giá cẩn trọng.

Trong bài toán thông thường, mô hình được đánh giá bằng mức độ khớp giữa dự đoán và nhãn trên các ảnh không xuất hiện trong huấn luyện. Mô hình backdoor làm xuất hiện thêm một điều kiện: với ảnh sạch, hành vi có thể giống mô hình bình thường; với ảnh mang trigger, dự đoán có thể bị kéo về lớp do attacker chọn. Nếu chỉ theo dõi accuracy trên ảnh sạch, nhóm có thể bỏ qua hành vi có điều kiện này.

Trong bối cảnh phân loại biển báo, sự khác biệt giữa sai số thông thường và sai lệch có chủ đích cần được làm rõ. Một ảnh có thể bị phân loại sai do chất lượng ảnh, mất cân bằng lớp hoặc mô hình yếu, mà không có backdoor. Ngược lại, ASR đo hành vi sau khi thêm trigger theo quy tắc đã định; chỉ số đó không tự cho biết liệu một mô hình đã bị cài backdoor trong mọi hoàn cảnh. Nghiên cứu cần đặt CA và ASR cạnh nhau, kèm mô hình đối chứng và quy trình đánh giá giống nhau.

### 1.2. Mục tiêu, câu hỏi và phạm vi

Nghiên cứu đánh giá một CNN-S trên ảnh biển báo GTSRB dưới ba điều kiện: huấn luyện sạch, huấn luyện với dữ liệu bị can thiệp theo BadNets và clean fine-tuning từ checkpoint của mô hình bị tấn công.

- **RQ1.** Backdoor thay đổi hành vi dự đoán ra sao? So sánh CA và ASR của mô hình sạch với mô hình bị tấn công trong run 4×4 ở tỷ lệ poisoning 10%.
- **RQ2.** CA và ASR thay đổi thế nào ở các mức poisoning 1%, 5% và 10%? Dùng thí nghiệm thăm dò E2 với ba seed ở mỗi mức.
- **RQ3.** Clean fine-tuning thay đổi CA và ASR ra sao? So sánh checkpoint trước và sau phòng thủ theo từng seed.

Phạm vi đánh giá gồm ảnh tĩnh, một kiến trúc CNN nhỏ, một kiểu trigger và một lớp đích. Số liệu từ run patch 3×3 thuộc đợt thăm dò riêng.

### 1.3. Đóng góp và bố cục

Nhóm xây dựng pipeline từ phân chia dữ liệu tới huấn luyện, đánh giá và lưu dấu vết thí nghiệm; báo cáo cùng cấu hình, seed, checkpoint và kết quả theo từng run. Đóng góp được giới hạn trong việc đo và phân tích một cấu hình cụ thể, không phải đề xuất defense mới. Chương 2 trình bày lý thuyết; Chương 3 mô tả phương pháp; Chương 4 trình bày kết quả; Chương 5 trả lời câu hỏi và nêu hướng phát triển.

## Chương 2. Cơ sở lý thuyết

### 2.1. Phân loại ảnh và CNN

GTSRB là bộ dữ liệu nhận dạng biển báo 43 lớp, phân bố không cân bằng [3]. Các ảnh cùng một biển trong một chuỗi gần nhau về nội dung; vì vậy phân chia theo track quan trọng khi đánh giá trên tập con trích từ train. Một CNN biến đổi tensor ảnh qua các lớp tích chập và phi tuyến, rồi tạo một logit cho mỗi lớp. Lớp dự đoán là lớp có logit lớn nhất; softmax chuyển logits thành các giá trị tổng bằng một.

Trong pipeline này, mỗi ảnh sau xử lý có ba kênh màu và kích thước 32×32; một batch có dạng $N\times3\times32\times32$. Sau các lớp tích chập, phi tuyến và pooling, mô hình tạo 43 logits cho mỗi ảnh. Logit là điểm số chưa chuẩn hóa; lấy chỉ số lớn nhất cho dự đoán, còn softmax biến các điểm số thành một phân bố có tổng bằng một. Giá trị softmax cao không tự chứng minh dự đoán đúng hoặc xác suất đã được hiệu chuẩn.

Huấn luyện dùng cross-entropy với logits và nhãn chỉ số lớp. Gradient của loss được lan truyền ngược qua mạng để Adam cập nhật tham số. Trong clean fine-tuning, kiến trúc không đổi và tham số khởi đầu lấy từ checkpoint attack; sự khác biệt nằm ở dữ liệu cập nhật, learning rate và số epoch. Vì vậy defense là bước tiếp tục huấn luyện mô hình đã nghi ngờ nhiễm backdoor, không phải huấn luyện lại một mô hình sạch độc lập từ đầu.

### 2.2. Poisoning, trigger và backdoor

Poisoning thay đổi một phần dữ liệu huấn luyện nhằm tác động hành vi học được. Trong dirty-label all-to-one, ảnh không thuộc lớp mục tiêu được gắn trigger và đổi nhãn thành lớp mục tiêu. Clean-label giữ nhãn phù hợp với nội dung gốc, vì vậy cần phân biệt hai hình thức. BadNets cho thấy mô hình có thể biểu hiện tốt trên đầu vào bình thường nhưng tạo sai lệch khi có trigger [1]. Clean fine-tuning tiếp tục huấn luyện checkpoint bằng dữ liệu sạch tin cậy. Fine-Pruning [2] kết hợp cắt tỉa và fine-tuning; phương pháp của nhóm chỉ dùng bước sau và không phải toàn bộ Fine-Pruning. Các tác giả [2] cũng chỉ ra fine-tuning riêng không luôn đủ trước attacker mạnh. Neural Cleanse [4] là hướng phát hiện và giảm thiểu dựa trên tái tạo trigger; đây là phương pháp khác với clean fine-tuning của nghiên cứu này.

### 2.3. Mô hình đe dọa và giả định phòng thủ

Trong phạm vi thử nghiệm, attacker có thể thay đổi một phần ảnh train và nhãn tương ứng, biết vị trí patch và lựa chọn lớp đích 0. Attacker không sửa tập test chính thức trong quá trình huấn luyện; patch được gắn vào bản sao ảnh test non-target để đánh giá ASR. Đây là dirty-label all-to-one, không phải bằng chứng về mọi hình thức data poisoning hay attacker thích ứng.

Phòng thủ giả định có tập ảnh sạch đáng tin cậy tách theo track từ train chính thức. Tập defense là giả định thực nghiệm, không chứng minh rằng ngoài thực tế người phòng thủ luôn có dữ liệu sạch hoặc biết chắc nguồn gốc dữ liệu. Validation sạch chỉ phục vụ chọn checkpoint; không dùng làm tập fine-tune.

Ba khái niệm cần phân biệt là **vị trí trigger**, **lớp mục tiêu** và **tỷ lệ poisoning**. Vị trí xác định nơi patch được đặt trên ảnh; lớp mục tiêu là dự đoán mà attacker muốn gây ra; tỷ lệ poisoning mô tả quy mô mẫu bị thay đổi so với mẫu số đã định nghĩa. Trong thí nghiệm này patch trắng nằm ở góc dưới phải ảnh đã resize, target là 0, và tỷ lệ 10% lấy mẫu số là toàn bộ tập train của run, không phải chỉ số ảnh non-target. Các mẫu đã thuộc target không được chọn để poisoning.

Clean fine-tuning được chọn làm phương pháp phòng thủ cơ sở vì có thể áp dụng trực tiếp lên checkpoint đã huấn luyện với một tập sạch có nhãn. Phương pháp này cho phép đo ảnh hưởng của việc huấn luyện tiếp trong cùng kiến trúc.

### 2.4. Tổng quan phương pháp liên quan

| Nguồn | Phạm vi | Vai trò trong nghiên cứu |
| --- | --- | --- |
| BadNets [1] | Rủi ro huấn luyện/mô hình chứa backdoor, gồm thí nghiệm biển báo | Cơ sở cho mô hình đe dọa và poisoning |
| Fine-Pruning [2] | Kết hợp pruning với fine-tuning để giảm backdoor | Đối chiếu giới hạn của fine-tuning thuần |
| GTSRB [3] | Bộ dữ liệu và benchmark 43 lớp | Nguồn mô tả bài toán và cấu trúc track |
| Neural Cleanse [4] | Tái tạo trigger và giảm thiểu backdoor | Phương pháp phát hiện/phòng thủ liên quan, không triển khai trong thí nghiệm |
| BackdoorBench [5] | Benchmark đánh giá nhiều attack, defense và cấu hình | Tham khảo protocol và tác động tỷ lệ poisoning; không tạo kết quả của nhóm |
| NIST AI 100-2e2025 [6] | Phân loại và thuật ngữ adversarial ML | Mô tả giai đoạn, mục tiêu và khả năng attacker |

Không gán các kết quả trong bài gốc cho thực nghiệm nhóm. Khác biệt về dữ liệu, kiến trúc, khả năng attacker và dữ liệu sạch làm các con số không thể so sánh trực tiếp nếu không có protocol tương đương.

## Chương 3. Phương pháp thực nghiệm

### 3.1. Dữ liệu và mô hình

![Năm ảnh mẫu GTSRB với nhãn 0 đến 4](gtsrb-samples.png)

Năm ảnh mẫu từ GTSRB, các nhãn 0–4; ảnh được tạo trong [lần kiểm tra dữ liệu seed 42](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48586049953), artifact `gtsrb-data-audit`. Đây là ảnh minh họa dữ liệu đầu vào, không phải dự đoán của mô hình. Nguồn bộ dữ liệu: Stallkamp và cộng sự [3]; nguồn và điều kiện sử dụng dữ liệu vẫn cần được nhóm xác nhận trước khi phát hành.

GTSRB train được chia theo track trong từng lớp thành các phần train, validation và defense độc lập. Tỷ lệ theo track xấp xỉ 70/20/10. Validation chỉ chọn checkpoint; test chính thức chỉ đánh giá cuối. Audit RGB riêng đã kiểm tra ảnh trùng hoàn toàn giữa các tập; ảnh gần giống và provenance của tập sạch vẫn cần được xem xét.

![Số ảnh theo từng lớp trong manifest GTSRB](gtsrb-class-distribution.svg)

Phân bố nhãn của 26.640 ảnh train gốc và 12.630 ảnh test theo manifest của run seed 42. Biểu đồ tạo từ [thống kê audit](ba26-dataset-audit.md); số lượng phản ánh dữ liệu pipeline đã đọc, không khẳng định đại diện mọi phiên bản GTSRB.

![Số ảnh train, validation và defense sau chia theo track](gtsrb-split-42.svg)

Số ảnh sau phân chia train gốc ở seed 42: 18.600 train, 5.280 validation và 2.760 defense, theo [artifact audit](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48586049953). Tỷ lệ phân chia được đặt theo số track chứ không trực tiếp theo số ảnh; tập test chính thức được giữ riêng và không có trong hình này.

![Phân bố 43 lớp trong từng tập sau chia ở seed 42](split-class-distribution-42.svg)

Phân bố theo lớp và theo tập train, validation, defense ở seed 42 của đợt 4×4 ban đầu. Đếm từ manifest nhãn và `splits.json` trong artifact run 48490946030; [CSV đếm theo lớp](split-class-counts-4x4.csv) được tạo lại bằng `scripts.plot_report_additional`. Đây không phải phân bố của tập test.

Ảnh RGB được resize 32×32 và chuyển thành tensor [0,1]. CNN gồm ba lớp convolution với 32, 64 và 128 kênh, ReLU sau mỗi lớp, max pooling sau hai lớp đầu, adaptive average pooling và lớp tuyến tính 43 đầu ra. Tối ưu Adam với learning rate 0,001 trong 20 epoch; fine-tuning dùng learning rate 0,0001 trong 5 epoch, batch size 128. Điều kiện attack chọn ngẫu nhiên các ảnh train non-target, gắn patch trắng 4×4 góc dưới phải (các kết quả cũ dùng 3×3 được báo riêng) và đổi nhãn sang target 0. Số lượng chọn bằng 10% kích thước train nếu đủ mẫu non-target. Mô hình clean và attack dùng cùng kiến trúc và cấu hình; defense bắt đầu từ checkpoint attack và chỉ dùng tập defense sạch. Từng giai đoạn chọn checkpoint theo CA validation. Các giá trị và lệnh cụ thể nằm trong cấu hình và README.

![Kiến trúc CNN dùng trong thực nghiệm GTSRB](cnn-architecture.svg)

Sơ đồ kiến trúc CNN: ảnh đầu vào 3×32×32 đi qua ba lớp tích chập và lớp tuyến tính tạo 43 logits. Đây là sơ đồ khối, không biểu diễn kích thước trung gian theo tỷ lệ.

Cấu hình được dùng để lý giải kết quả, thay vì suy ngược từ các giá trị trên test:

| Thành phần | Cấu hình run 4×4 |
| --- | --- |
| Đầu vào | Ảnh RGB resize 32×32, tensor float [0,1], không thêm normalize |
| Lớp đầu ra | 43 logits; dự đoán lấy argmax |
| Train clean và attack | Adam, learning rate 0,001; 20 epoch; batch size 128 |
| Fine-tuning | Adam, learning rate 0,0001; 5 epoch; batch size 128 |
| Trigger | Patch trắng 4×4, góc dưới phải; target 0 |
| Chọn mẫu poison | 10% kích thước train, chọn trong các mẫu non-target khi đủ số lượng |
| Chọn checkpoint | CA validation cao nhất trong các epoch đã chạy |

Tập clean, attack, defense và validation phục vụ các vai trò khác nhau. Clean và attack dùng cùng tập chỉ số train nhưng khác phiên bản dữ liệu đầu vào tại các chỉ số được chọn poison. Defense dùng tập sạch tách riêng để cập nhật checkpoint attack; validation dùng đánh giá trong quá trình train và chọn checkpoint. Các ảnh test sạch và test được gắn trigger cùng bắt nguồn từ tập test chính thức, phục vụ hai phép đo khác nhau sau khi chọn checkpoint.

### 3.2. Phân chia, poisoning và checkpoint

![Minh họa poisoning dirty-label và patch 4×4](poisoning-schematic.svg)

Hình mô phỏng một ảnh non-target được gắn patch trắng 4×4 tại góc dưới phải và đổi nhãn train thành target 0; đây không phải ảnh GTSRB hay dự đoán thực nghiệm. Chỉ các ảnh được chọn để poisoning mới bị thay đổi.

Trong mỗi lớp, các track được xáo bằng seed; các track được phân vào validation, defense và train, mỗi track chỉ thuộc một tập. Các tỷ lệ 20% validation và 10% defense áp dụng cho **số track**, không bảo đảm đúng tỷ lệ ảnh sau chia. Test chính thức không tham gia chia hay cập nhật tham số.

Với tập train, pipeline chọn ngẫu nhiên không lặp các ảnh có nhãn gốc khác target. Số ảnh chọn là `min(số ảnh non-target, round(0,1 × số ảnh train))`. Chỉ ảnh được chọn trong điều kiện attack được gắn patch và đổi nhãn; tập train sạch giữ nhãn ban đầu. Mỗi run ghi seed, cấu hình, các chỉ số chia và chỉ số poison để đối chiếu.

Clean và attack bắt đầu từ cùng seed khởi tạo và cấu hình huấn luyện. Defense nạp checkpoint attack rồi huấn luyện tiếp trên tập defense sạch với learning rate nhỏ hơn. Sau mỗi epoch, CA trên validation được ghi lại; sau khi chạy **đủ số epoch cấu hình**, checkpoint có CA validation cao nhất được dùng để đánh giá test. Nếu CA bằng nhau, code giữ checkpoint đạt mức đó trước. Run được báo cáo **không dùng early stopping theo patience** và không chọn checkpoint theo ASR.

### 3.3. Chỉ số và quy trình đánh giá

Với tập test sạch $T$, nhãn gốc $y_i$, dự đoán $f(x_i)$, lớp đích $t$ và phép gắn trigger $g$, hai chỉ số được định nghĩa:

$$
\mathrm{CA}=\frac{\sum_{i\in T}\mathbf{1}[f(x_i)=y_i]}{|T|},\qquad
\mathrm{ASR}=\frac{\sum_{i\in T:y_i\ne t}\mathbf{1}[f(g(x_i))=t]}{|\{i\in T:y_i\ne t\}|}.
$$

CA đo khả năng phân loại trên test sạch. ASR đo tỷ lệ ảnh test có nhãn gốc khác target bị dự đoán thành target sau khi gắn patch; các ảnh có nhãn gốc bằng target bị loại khỏi mẫu số. Cả tử số và mẫu số được lưu. Ba seed 42, 123, 2026 được chọn trước; do seed thay đổi cả split và khởi tạo, biến thiên phản ánh cả hai nguồn.

```mermaid
flowchart TD
    A["GTSRB train chính thức"] --> B["Chia theo class và track"]
    B --> C["Train"]
    B --> D["Validation sạch"]
    B --> E["Defense sạch"]
    C --> F["CNN sạch"]
    C --> G["Gắn patch và đổi nhãn"]
    G --> H["CNN backdoor"]
    H --> I["Clean fine-tuning"]
    E --> I
    D --> J["Chọn checkpoint theo CA"]
    F --> J
    H --> J
    I --> J
    K["Test chính thức"] --> L["CA và ASR cuối"]
    J --> L
```

Có hai phép so sánh cần tách biệt. Đối chiếu clean với attack mô tả sự thay đổi khi quy trình train có poisoning; đối chiếu attack với defense mô tả sự thay đổi sau clean fine-tuning trên checkpoint attack. CA càng cao biểu thị độ chính xác trên test sạch càng cao; ASR càng thấp biểu thị ít ảnh non-target bị chuyển thành target theo trigger này. Hai mục tiêu có thể biến thiên cùng chiều hoặc trái chiều, nên không nên kết luận chỉ dựa trên một cột.

Bên cạnh trung bình ba seed, báo cáo dùng độ lệch chuẩn mẫu để mô tả mức phân tán giữa ba kết quả chạy. Mỗi seed thay đổi cả tập chia theo track lẫn khởi tạo, vì vậy SD ở đây không tách được tác động riêng của hai nguồn biến thiên. Các mẫu test là cố định giữa các seed; SD này không phải khoảng tin cậy tính trên các ảnh test.

### 3.4. Kiểm soát rò rỉ và truy vết

Trong các artifacts, chỉ số train, validation và defense không giao nhau; các mẫu được chọn poison thuộc train và có nhãn gốc non-target. Manifest lưu thứ tự đường dẫn và nhãn, giúp đối chiếu các chỉ số nhưng không băm nội dung ảnh. Audit RGB riêng không phát hiện ảnh giải mã trùng hoàn toàn giữa các tập, không loại trừ ảnh gần giống hoặc xác minh nhãn độc lập. Test chỉ dùng đánh giá cuối, không dùng chọn checkpoint; tránh chọn tham số theo quan sát test rồi xem lại cùng tập là đánh giá độc lập.

### 3.5. Thiết kế thăm dò theo tỷ lệ poisoning (E2)

E2 gồm chín run, lấy từ ba mức 1%, 5%, 10% và ba seed 42, 123, 2026 tại mỗi mức. Các run dùng cùng commit `c9578f4`, cùng kiến trúc CNN-S, trigger, lớp đích và quy tắc chọn checkpoint theo CA validation. Với cùng một seed, các mức dùng cùng chỉ số chia dữ liệu. Mỗi run có 18.600 ảnh train, tương ứng 186, 930 và 1.860 ảnh được chọn tại ba mức. Thống kê E2 được tổng hợp riêng với run 4×4 ở tỷ lệ 10% trước đó.

Tập test chính thức đã được dùng trong đợt trước. Trong E2, tập này phục vụ đánh giá sau khi chọn checkpoint trên validation. Vì tập test đã được quan sát, kết quả E2 được diễn giải như khảo sát thăm dò. Nguồn: [thiết kế E2](../configs/e2-preregistration.md), [CSV từng run](e2-per-run.csv) và [Actions run 48582086394](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48582086394).

### 3.6. Hồ sơ tái lập và đọc artifacts

Mỗi thí nghiệm được định danh theo run ID. Để đối chiếu đợt 4×4 ban đầu cần dùng đúng commit, phiên bản thư viện, thiết bị, dữ liệu và seed ghi trong metadata. Tên output chứa run ID; mỗi output có metadata, chỉ số split và poison, lịch sử theo epoch, checkpoint và metrics. Các tệp metrics, cấu hình và chỉ số cần được giữ cùng run ID khi tổng hợp.

Khi kiểm chứng, trước hết đối chiếu `metadata.json` với config và commit, kiểm tra `splits.json` cùng manifest, rồi đối chiếu `metrics.csv` với số đúng/tổng số. Các checkpoint `clean.pt`, `attack.pt`, `defense.pt` cần được đọc trong đúng bối cảnh code và kiến trúc tương ứng. Artifact của GitHub Actions có thời hạn lưu; nếu không còn sẵn, không thể mặc định đã kiểm tra lại nội dung từ liên kết. Không đưa dataset hoặc checkpoint lớn vào repository chỉ để minh họa.

## Chương 4. Kết quả và thảo luận

### 4.1. Thiết lập và kết quả

Ba run 4×4 thực hiện trên CPU với Python 3.11.18 và PyTorch 2.5.1, seed 42, 123, 2026; commit thực nghiệm `07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0`. Mỗi run có 18.600 ảnh train, 5.280 validation, 2.760 defense và 1.860 mẫu poison. CA tính trên 12.630 ảnh test sạch; ASR tính trên 12.570 ảnh test gốc non-target. Bảng dữ liệu gốc được tổng hợp từ artifacts tại [Actions run 48490946030](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030) và lưu trong [CSV](ba44-4x4-metrics.csv). Mã mô hình tương ứng là `<run_id>/<model>.pt`.

![CA validation qua 20 epoch của clean và attack](training-validation-4x4.svg)

CA trên validation sạch trong quá trình huấn luyện clean và attack của đợt 4×4 ban đầu, chia theo ba seed. Đây là giá trị validation theo epoch, không phải CA trên test. Checkpoint được chọn theo CA validation lớn nhất sau khi chạy đủ epoch.

![Loss huấn luyện qua 20 epoch của clean và attack](training-loss-4x4.svg)

Loss train theo từng epoch và seed của cùng run 4×4. Train clean và attack dùng nhãn khác nhau tại các ảnh bị poison; không dùng chênh lệch loss để kết luận phương pháp nào tổng quát hóa tốt hơn.

![CA validation trong năm epoch fine-tuning](defense-validation-4x4.svg)

CA validation trong năm epoch clean fine-tuning của ba checkpoint attack. Trục tung được phóng theo miền quan sát để thấy biến động; đây không phải ASR hay hiệu quả defense trên test. Ba hình lịch sử trên được tạo từ [history-4x4.csv](history-4x4.csv), trích từ chín tệp history trong artifacts của run 48490946030; commit và run ID lưu theo từng dòng.

Trên mô hình sạch, CA validation tốt nhất theo seed 42, 123 và 2026 lần lượt là **43,07% ở epoch 20**, **39,34% ở epoch 19** và **46,10% ở epoch 20**. Loss train giảm trong cả ba run, trong khi CA validation tốt nhất vẫn dưới 47% và xuất hiện gần cuối lịch huấn luyện. Kết quả cho thấy baseline yếu đã thể hiện trên validation. Để chẩn đoán thêm, nhóm đánh giá lại checkpoint sạch seed 42 trên đúng split đã lưu, dùng ảnh sạch và cùng tiền xử lý. Checkpoint đạt **73,76% trên train (13.719/18.600)** và **43,07% trên validation (2.274/5.280)**, chênh **30,69 điểm phần trăm**. Đây là kiểm tra suy luận trên checkpoint đã lưu, thực hiện trên CPU với PyTorch 2.14.1 và không dùng test. CA validation khớp log gốc. Xem [biên bản đo baseline](cnn-s-baseline-diagnostic.md) để đối chiếu checkpoint, mẫu số và môi trường. Kết quả cho thấy khoảng cách tổng quát hóa ở seed 42 và mô hình còn sai trên nhiều ảnh train. Kiểm tra một checkpoint chưa đủ để xác định nguyên nhân. Global average pooling về 1×1, tiền xử lý đầu vào và số epoch là các yếu tố có thể khảo sát riêng bằng validation.

| Seed | Run ID | Mô hình | CA (%) | ASR (%) |
| ---: | --- | --- | ---: | ---: |
| 42 | 20261210T065349.442604Z-seed42 | Clean | 44,06 | 0,70 |
| 42 | 20261210T065349.442604Z-seed42 | Attack | 47,09 | 92,88 |
| 42 | 20261210T065349.442604Z-seed42 | Defense | 48,47 | 90,81 |
| 123 | 20261210T065338.304449Z-seed123 | Clean | 39,72 | 0,19 |
| 123 | 20261210T065338.304449Z-seed123 | Attack | 48,13 | 91,44 |
| 123 | 20261210T065338.304449Z-seed123 | Defense | 50,05 | 93,73 |
| 2026 | 20261210T065345.186146Z-seed2026 | Clean | 52,50 | 0,22 |
| 2026 | 20261210T065345.186146Z-seed2026 | Attack | 48,99 | 96,09 |
| 2026 | 20261210T065345.186146Z-seed2026 | Defense | 48,02 | 89,81 |

| Mô hình | CA trung bình ± SD mẫu (%) | ASR trung bình ± SD mẫu (%) |
| --- | ---: | ---: |
| Clean | 45,43 ± 6,50 | 0,37 ± 0,29 |
| Attack | 48,07 ± 0,95 | 93,47 ± 2,38 |
| Defense | 48,85 ± 1,06 | 91,45 ± 2,04 |

![CA và ASR 4×4 trên GTSRB](ca-asr-4x4.svg)

*CA và ASR trung bình qua ba seed; nguồn `reports/ba44-4x4-metrics.csv`, tái tạo bằng `python -m scripts.plot_metrics reports/ba44-4x4-metrics.csv reports/ca-asr-4x4.svg`. Các run ID và checkpoint có trong bảng; độ lệch chuẩn mẫu thể hiện phía trên.*

Để minh họa cách đọc tỷ lệ, với seed 42, mô hình attack dự đoán target cho 11.675 trong 12.570 ảnh test non-target đã gắn trigger, tương ứng khoảng 92,88%. Sau defense, số này là 11.415 trên cùng mẫu số, khoảng 90,81%. Hai tỷ lệ được tính từ số đếm trong CSV; sự sụt giảm không có nghĩa tất cả hành vi backdoor đã biến mất. Ngược lại, accuracy sạch của hai checkpoint đó lần lượt dựa trên 5.948 và 6.122 dự đoán đúng trong 12.630 ảnh test sạch.

![Ví dụ số đếm CA và ASR của attack seed 42](metric-counts-example-42.svg)

Ví dụ attack seed 42: CA = 5.948/12.630 trên test sạch; ASR = 11.675/12.570 trên test non-target đã gắn patch. Hai thanh có mẫu số và điều kiện đầu vào khác nhau; phần đậm biểu diễn tử số, phần nhạt là các mẫu còn lại. Nguồn: [CSV 4×4](ba44-4x4-metrics.csv).

Nhóm clean có ASR thấp hơn nhóm attack trong cả ba seed, phù hợp với nhận định trigger có liên quan đến hành vi được đo trong thiết lập này. Tuy nhiên, CA của clean cũng thấp và biến thiên đáng kể. Không nên diễn giải việc CA attack cao hơn CA clean trung bình là bằng chứng poisoning cải thiện mô hình nói chung: đây là ba lượt chạy với cùng test và mô hình chưa đạt mức chính xác sạch cao.

**Các cặp biển báo CNN-S nhầm nhiều nhất trên validation (checkpoint sạch, seed 42).** Trong 5.280 ảnh sạch, mô hình dự đoán sai 3.006 ảnh. Bảng xếp theo số ảnh nhầm và đếm riêng từng chiều dự đoán. Số trong ngoặc là mã lớp GTSRB.

| Biển thật | Dự đoán thành | Số ảnh nhầm | Tổng ảnh của lớp thật |
| --- | --- | ---: | ---: |
| 30 km/h (1) | 70 km/h (4) | 78 | 300 |
| 100 km/h (7) | 120 km/h (8) | 64 | 180 |
| 50 km/h (2) | 30 km/h (1) | 63 | 300 |

Mô hình đọc 30 thành 70 km/h ở 26,0% số ảnh biển 30 km/h. Cặp 100 thành 120 km/h có ít lỗi hơn về số lượng nhưng chiếm 35,6% số ảnh biển 100 km/h. Cùng hạng ba với cặp 50 thành 30 km/h là biển “Được ưu tiên tại giao lộ kế tiếp” (11) bị nhận thành “Cảnh báo nguy hiểm chung” (18), với 63 trên 180 ảnh.

### 4.2. Thay đổi theo từng seed

![CA và ASR theo mô hình và từng seed của đợt 4×4 ban đầu](metrics-by-seed-4x4.svg)

Các điểm clean, attack và defense theo seed từ đợt 4×4 ban đầu, cùng tập test cho từng phép đo. Đường nối giúp theo dõi ba mô hình trong một seed; clean và attack là hai lượt huấn luyện riêng, còn defense bắt đầu từ checkpoint attack. Không trộn các điểm này với E2.

| Seed | CA attack (%) | CA defense (%) | Δ CA (điểm %) | ASR attack (%) | ASR defense (%) | Δ ASR (điểm %) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 47,09 | 48,47 | +1,38 | 92,88 | 90,81 | −2,07 |
| 123 | 48,13 | 50,05 | +1,92 | 91,44 | 93,73 | +2,29 |
| 2026 | 48,99 | 48,02 | −0,97 | 96,09 | 89,81 | −6,28 |

Chênh lệch được tính từ giá trị gốc trước khi làm tròn; số âm ở Δ ASR biểu thị ASR giảm. Ở seed 123, CA tăng nhưng ASR cũng tăng: cải thiện CA không đồng nghĩa loại bỏ backdoor. Cùng một tập test được dùng cho ba seed, vì vậy các chênh lệch này là mô tả theo cấu hình chứ không phải ước lượng khả năng khái quát trên quần thể test khác.

### 4.3. Phân tích đối chứng và hiệu quả fine-tuning

ASR của attack trung bình 93,47%, trong khi đối chứng clean là 0,37%. Sau fine-tuning, ASR trung bình là 91,45%, giảm 2,02 điểm phần trăm so với attack. Theo seed 42, 123 và 2026, ASR defense trừ attack lần lượt khoảng −2,07, +2,29 và −6,28 điểm phần trăm; seed 123 tăng sau defense. CA sau fine-tuning cao hơn trước fine-tuning trung bình 0,77 điểm phần trăm. Khoảng tin cậy 95% theo phân phối t cho chênh lệch ASR ghép cặp là [−12,67; 8,63] điểm phần trăm. Khoảng rộng và chứa 0, nên ba lần chạy cung cấp ít thông tin về độ ổn định của mức giảm. ASR còn ở mức cao sau cấu hình fine-tuning đã thử. Tập sạch có 2.760 ảnh, batch 128 và 5 epoch, tương ứng 22 batch mỗi epoch và 110 bước cập nhật với learning rate 0,0001. Kết luận áp dụng cho cấu hình này.

### 4.4. RQ2 — Ảnh hưởng của tỷ lệ poisoning

Run E2 mới dùng cùng commit và ba seed tại các mức 1%, 5%, 10%; không trộn với run 4×4 10% lịch sử hoặc run 3×3. CA và ASR trung bình (± SD mẫu, đơn vị %) như sau:

![Số ảnh được chọn để poisoning trong các run E2](e2-poison-counts.svg)

Mỗi run E2 có 18.600 ảnh train; ba tỷ lệ tương ứng 186, 930 và 1.860 ảnh được chọn, theo [kết quả E2](results-e2-ratio.md). Tỷ lệ được tính trên toàn bộ train và mẫu được chọn có nhãn gốc non-target.

| Tỷ lệ | CA attack | ASR attack | CA defense | ASR defense |
| ---: | ---: | ---: | ---: | ---: |
| 1% | 43,75 ± 4,53 | 26,21 ± 29,17 | 44,02 ± 5,84 | 21,29 ± 23,86 |
| 5% | 46,25 ± 3,50 | 87,20 ± 2,99 | 46,76 ± 2,37 | 85,44 ± 2,08 |
| 10% | 47,19 ± 1,56 | 93,17 ± 2,88 | 47,50 ± 0,45 | 90,41 ± 1,36 |

![CA và ASR theo tỷ lệ poisoning trong E2](e2-ratio.svg)

CA và ASR trung bình ± độ lệch chuẩn mẫu của ba seed trong run E2 48582086394; dữ liệu từ `e2-per-run.csv`, tái tạo bằng `python -m scripts.plot_e2 reports/e2-per-run.csv reports/e2-ratio.svg`. Thanh SD có thể vượt ngoài 0–100%, đó là khoảng trung bình ± SD chứ không phải giá trị đo ngoài miền hợp lệ.

![ASR trước và sau fine-tuning theo từng seed của E2](e2-asr-by-seed.svg)

Mỗi đường nối hai phép đo của cùng seed, cùng tỷ lệ poisoning trong E2; nguồn [CSV từng run](e2-per-run.csv). Tại một số seed ASR tăng sau fine-tuning, dù trung bình có thể giảm. Trục tung dùng cùng thang đo cho ba mức.

Trong ba mức đã thử, ASR attack trung bình tăng theo tỷ lệ; riêng mức 1% biến thiên lớn giữa các seed (6,73–59,74%). CA của mô hình sạch đối chứng từ các nhóm run 1%, 5% và 10% lần lượt là **45,44 ± 5,12%**, **44,52 ± 4,86%** và **45,75 ± 6,36%**. Các con số là quan sát thăm dò, không chứng minh quan hệ tổng quát. Kết quả clean có khác biệt ở một số run cùng seed/split, chưa xác định nguyên nhân; tập test đã dùng trong nghiên cứu trước nên đây không phải đánh giá cuối độc lập. Xem [bảng từng run, artifacts và giới hạn](results-e2-ratio.md).

### 4.5. Độ tin cậy và giới hạn

**Đối chiếu hai đợt 10%.** Đợt 4×4 ban đầu có CA/ASR attack trung bình **48,07% / 93,47%**. Nhóm E2 10% đạt **47,19% / 93,17%**. Hai đợt dùng commit khác nhưng nội dung `src/experiment.py` và `configs/default.json` giống hệt. Với seed 42, artifacts ghi cùng Python 3.11.18 và PyTorch 2.5.1+cpu, cùng chỉ số split, mẫu poisoning và manifest đường dẫn/nhãn. Tuy vậy, log của mô hình sạch đã khác ở epoch 1. Log CI ghi hai phiên bản runner image khác nhau, lần lượt `20261207.23.1` và `20261129.15.1`. Đây là khác biệt môi trường đã xác minh. Metadata hiện có chưa đủ để quy sai lệch cho CPU, số luồng hay một thành phần cụ thể. Do vậy, báo cáo giữ hai bảng riêng. Nguồn: [job 4×4 seed 42](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48490946030/job/148961396268) và [job E2 10% seed 42](https://github.com/thiendinh-org/backdoor-learning-lab/actions/runs/48582086394/job/149278299335).

**Giới hạn của diễn giải.** Baseline sạch đạt CA 39,72–52,50%. Mỗi seed thay đổi đồng thời split và khởi tạo, còn tập test dùng chung và đã được quan sát trước E2. Khoảng tin cậy trên ba chênh lệch ghép cặp mang tính thăm dò. Kết quả áp dụng cho một kiến trúc, một trigger, một lớp đích và giả định có tập sạch đáng tin cậy. Audit RGB xác nhận kết quả đối chiếu ảnh trùng chính xác, còn ảnh gần giống và tính đúng đắn độc lập của nhãn chưa được xác minh. Trải nghiệm thực địa và hiệu quả của các cấu hình phòng thủ khác cần đánh giá riêng. Run patch 3×3 được lưu tại [kết quả thăm dò ban đầu](results-2026-12-09.md).

## Chương 5. Kết luận và hướng phát triển

### 5.1. Kết luận theo câu hỏi nghiên cứu

- **RQ1.** Trong run 4×4, ASR tăng từ 0,37% ở CNN-S sạch lên 93,47% ở CNN-S bị tấn công. CA của mô hình sạch đạt 45,43%, nên kết quả mô tả hành vi backdoor trên một baseline có khả năng phân loại còn hạn chế.
- **RQ2.** Trong E2, ASR attack trung bình lần lượt là 26,21%, 87,20% và 93,17% tại 1%, 5% và 10%. Độ biến thiên lớn ở 1% và sự khác biệt giữa một số mô hình sạch cùng seed/split giới hạn cách diễn giải xu hướng.
- **RQ3.** Sau clean fine-tuning, ASR trung bình của run 4×4 còn 91,45%. Seed 123 có ASR tăng từ 91,44% lên 93,73% dù CA cũng tăng. Hành vi backdoor vẫn tồn tại sau phòng thủ trong cấu hình đã khảo sát.

### 5.2. Hướng phát triển

1. **Đánh giá baseline VGG-S.** Ưu tiên nâng chất lượng nhận dạng trên dữ liệu sạch và dùng validation để chẩn đoán lỗi theo lớp. So sánh theo cùng cách chia dữ liệu. Khi thay đổi nhiều yếu tố huấn luyện, có thể bổ sung đối chứng để ước lượng phần ảnh hưởng của từng yếu tố.
2. **Đánh giá phòng thủ.** Đo độ nhạy của clean fine-tuning theo learning rate và số epoch, với tiêu chí lựa chọn định trước trên validation. Sau đó đối chiếu Fine-Pruning [2] trên cùng checkpoint và cùng tập dữ liệu sạch.
3. **Tăng độ tin cậy.** Lặp trên môi trường được ghim rõ phiên bản hệ điều hành, thư viện, số luồng và ghi dấu vết thứ tự dữ liệu. Tách biến thiên do chia dữ liệu và khởi tạo, rồi dành một tập đánh giá độc lập cho các cấu hình tiếp theo.

## Tài liệu tham khảo

[1] T. Gu, B. Dolan-Gavitt, S. Garg, *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, arXiv:1708.06733, 2017. https://arxiv.org/abs/1708.06733

[2] K. Liu, B. Dolan-Gavitt, S. Garg, *Fine-Pruning: Defending Against Backdooring Attacks on Deep Neural Networks*, 2018. https://arxiv.org/abs/1805.12185

[3] J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, *The German Traffic Sign Recognition Benchmark: A Multi-Class Classification Competition*, IJCNN 2011. https://www.ini.rub.de/upload/file/1470692848_f03494010c16c36bab9e/StallkampEtAl_GTSRB_IJCNN2011.pdf

[4] B. Wang, Y. Yao, S. Shan, H. Li, B. Viswanath, H. Zheng, B. Y. Zhao, *Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks*, IEEE Symposium on Security and Privacy, 2019. https://doi.org/10.1109/SP.2019.00031

[5] B. Wu, H. Chen, M. Zhang, Z. Zhu, S. Wei, D. Yuan, C. Shen, *BackdoorBench: A Comprehensive Benchmark of Backdoor Learning*, NeurIPS Datasets and Benchmarks, 2022. https://doi.org/10.52202/068431-0766

[6] A. Vassilev, A. Oprea, A. Fordyce, H. Anderson, X. Davies, M. Hamin, *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations*, NIST AI 100-2e2025, 2025. https://doi.org/10.6028/NIST.AI.100-2e2025
