# BÀI NÓI TRÌNH BÀY BÁO CÁO TV4
## TRANSFORMER VÀ LLM-BASED APPROACHES CHO EVENT TEMPORAL RELATION EXTRACTION

---

## LỜI MỞ ĐẦU

Kính chào thầy/cô và các bạn!

Hôm nay em xin trình bày phần Báo cáo nghiên cứu của Thành viên 4, bao gồm **Chương 4: Transformer/LLM-Based Approaches** và **Chương 5: So sánh Tổng hợp và Kết luận**.

Trước khi đi vào nội dung chi tiết, em xin giới thiệu tổng quan về bài toán chúng ta đang giải quyết.

**Event Temporal Relation Extraction** - hay **ETRE** - là bài toán xác định quan hệ thời gian giữa các sự kiện trong văn bản. Ví dụ đơn giản: Trong câu "Anh ấy chuẩn bị hồ sơ SAU KHI nhận được tin chuyển công tác", chúng ta cần xác định rằng sự kiện "nhận tin chuyển công tác" xảy ra TRƯỚC sự kiện "chuẩn bị hồ sơ".

Trong báo cáo này, em sẽ trình bày các phương pháp dựa trên kiến trúc Transformer và Large Language Models - đây là hướng tiếp cận tiên tiến nhất hiện nay cho bài toán này.

---

# CHƯƠNG 4: TRANSFORMER/LLM-BASED APPROACHES

---

## PHẦN 4.1: GIỚI THIỆU VỀ TRANSFORMER VÀ PRE-TRAINED LANGUAGE MODELS

---

### 4.1.1 Transformer Architecture - Nền tảng của NLP hiện đại

**Transformer là gì?**

Transformer là một kiến trúc mạng neural được giới thiệu bởi nhóm nghiên cứu Vaswani và cộng sự vào năm 2017 trong bài báo nổi tiếng có tên "Attention Is All You Need" - nghĩa là "Cơ chế Attention là tất cả những gì bạn cần".

Đây là một bước đột phá lớn trong lĩnh vực xử lý ngôn ngữ tự nhiên, gọi tắt là NLP. Tại sao lại gọi là đột phá? Bởi vì trước Transformer, người ta chủ yếu sử dụng các kiến trúc tuần tự như RNN - Recurrent Neural Network - và LSTM - Long Short-Term Memory. Các kiến trúc này xử lý văn bản theo từng từ một, giống như cách chúng ta đọc sách từ trái qua phải.

Transformer thay thế hoàn toàn cách xử lý tuần tự này bằng một cơ chế mới gọi là **Self-Attention** - nghĩa là cơ chế "Tự chú ý".

---

**Self-Attention Mechanism - Cơ chế Tự Chú Ý**

Để hiểu Self-Attention, hãy tưởng tượng bạn đang đọc một câu dài. Thay vì đọc từ đầu đến cuối rồi mới hiểu, Self-Attention cho phép mô hình "nhìn" tất cả các từ trong câu cùng một lúc, giống như khi bạn nhìn tổng quan một bức tranh trước khi đi vào chi tiết.

Công thức chính của Self-Attention là:

**Attention(Q, K, V) = softmax(QK^T / √d_k) × V**

Bây giờ em xin giải thích từng thành phần trong công thức này:

- **Q** là viết tắt của **Query** - nghĩa là "Câu hỏi". Đây là biểu diễn của từ hiện tại đang xét.

- **K** là viết tắt của **Key** - nghĩa là "Khóa". Đây là biểu diễn của tất cả các từ khác trong câu.

- **V** là viết tắt của **Value** - nghĩa là "Giá trị". Đây là thông tin thực sự mà chúng ta muốn lấy ra.

Hãy hình dung như thế này: Khi xử lý từ "following" trong câu, Q là câu hỏi "Từ following này liên quan đến từ nào?", K là danh sách các khóa của tất cả từ trong câu, và V là giá trị thông tin của các từ đó.

- **QK^T** là phép nhân ma trận giữa Q và chuyển vị của K. Kết quả cho biết mức độ "tương đồng" hay "liên quan" giữa từ hiện tại với tất cả các từ khác.

- **√d_k** - đây là căn bậc hai của chiều vector key, được sử dụng để chia. Tại sao phải chia? Vì khi d_k lớn, tích QK^T có thể ra giá trị rất lớn, khiến softmax bị "bão hòa" - tức là cho ra kết quả gần 0 hoặc 1, làm gradient rất nhỏ. Phép chia này giúp ổn định quá trình training.

- **softmax** là hàm chuyển đổi các giá trị thành xác suất, đảm bảo tổng bằng 1. Kết quả sau softmax cho biết mô hình nên "chú ý" bao nhiêu phần trăm đến từng từ.

---

**Multi-Head Attention - Attention Đa Đầu**

Thay vì chỉ sử dụng một hàm attention, Transformer sử dụng nhiều "heads" - tức nhiều đầu attention chạy song song. Công thức là:

**MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W^O**

- **head_1 đến head_h** là h attention heads khác nhau, mỗi head học một cách "chú ý" khác nhau.

- **Concat** là ghép nối các kết quả lại với nhau.

- **W^O** là ma trận trọng số output để kết hợp các heads.

Tại sao cần multi-head? Ví dụ: Một head có thể học chú ý đến quan hệ ngữ pháp, head khác chú ý đến quan hệ ngữ nghĩa, head khác nữa chú ý đến quan hệ thời gian. Sự đa dạng này giúp mô hình nắm bắt thông tin phong phú hơn.

Các bạn có thể tham khảo Hình 4.1 trong báo cáo để thấy kiến trúc Transformer với Encoder-Decoder, nguồn từ bài báo gốc của Vaswani và cộng sự năm 2017.

---

### 4.1.2 Pre-trained Language Models - Các Mô hình Ngôn ngữ Được Huấn luyện Trước

**PTLMs là gì?**

Pre-trained Language Models, viết tắt là PTLMs, là các mô hình ngôn ngữ được huấn luyện trước trên lượng lớn dữ liệu văn bản không có nhãn - tức là văn bản thô từ internet, sách, báo - sau đó được fine-tune, tức là tinh chỉnh, cho các tác vụ cụ thể.

Ý tưởng ở đây là: Thay vì dạy mô hình từ con số 0 cho mỗi tác vụ, chúng ta cho mô hình "đọc" hàng tỷ câu văn trước để nó hiểu ngôn ngữ tổng quát, sau đó chỉ cần dạy thêm một chút cho tác vụ cụ thể.

---

**BERT - Bidirectional Encoder Representations from Transformers**

BERT ra đời năm 2018 bởi Google, là một trong những PTLMs nổi tiếng nhất. Tên đầy đủ là "Biểu diễn Encoder Hai chiều từ Transformers".

BERT sử dụng kiến trúc Transformer Encoder và được huấn luyện với hai nhiệm vụ:

**Nhiệm vụ 1 - Masked Language Model (MLM):**
- Che ngẫu nhiên 15% tokens trong câu
- Yêu cầu mô hình dự đoán từ bị che
- Ví dụ: "Anh ấy đi [MASK] công viên" → Mô hình phải đoán [MASK] = "đến"

**Nhiệm vụ 2 - Next Sentence Prediction (NSP):**
- Cho hai câu A và B
- Yêu cầu mô hình dự đoán câu B có thực sự đứng sau câu A trong văn bản gốc không
- Giúp mô hình hiểu quan hệ giữa các câu

---

**RoBERTa - Robustly Optimized BERT**

RoBERTa là phiên bản cải tiến của BERT, được Facebook AI công bố năm 2019. Tên đầy đủ là "BERT Được Tối ưu Mạnh mẽ".

Những cải tiến chính của RoBERTa so với BERT:

1. **Loại bỏ NSP**: Nghiên cứu cho thấy nhiệm vụ Next Sentence Prediction không thực sự giúp ích nhiều, nên RoBERTa bỏ đi.

2. **Dynamic Masking thay vì Static Masking**: 
   - BERT: Che cùng một vị trí trong mỗi epoch - gọi là static masking
   - RoBERTa: Che vị trí khác nhau mỗi epoch - gọi là dynamic masking, giúp mô hình thấy nhiều patterns hơn

3. **Huấn luyện với nhiều dữ liệu hơn**: RoBERTa được train trên 160GB text so với 16GB của BERT.

---

### 4.1.3 Tại sao Transformer phù hợp cho Event Temporal Relation Extraction?

Bây giờ chúng ta đi vào câu hỏi quan trọng: Tại sao Transformer lại phù hợp cho bài toán ETRE?

**Lý do 1: Long-range Dependencies - Phụ thuộc Khoảng cách Xa**

Self-Attention cho phép nắm bắt quan hệ giữa các sự kiện ở xa nhau trong văn bản.

Với RNN hoặc LSTM, khi xử lý sự kiện ở cuối câu, thông tin từ sự kiện ở đầu câu có thể bị "quên" do hiện tượng gọi là **vanishing gradient** - tức gradient bị suy giảm qua nhiều bước. Đây là vấn đề cố hữu của các kiến trúc tuần tự.

Transformer không có vấn đề này vì mọi token đều có **O(1) path length** đến nhau - nghĩa là đường đi từ bất kỳ từ nào đến bất kỳ từ nào khác đều chỉ cần 1 bước attention, không phải đi qua chuỗi dài.

---

**Lý do 2: Pre-trained Temporal Knowledge - Kiến thức Thời gian Đã Học Trước**

PTLMs đã được huấn luyện trên hàng tỷ tokens, trong đó chứa rất nhiều temporal patterns - các mẫu thời gian.

Ví dụ, BERT và RoBERTa đã "biết" rằng:
- Từ "after" thường chỉ sequence - sự kiện A xảy ra sau sự kiện B
- Từ "during" thường chỉ overlap - sự kiện A xảy ra trong khi sự kiện B đang diễn ra

Mô hình không cần học lại những kiến thức này từ đầu, chỉ cần fine-tune để áp dụng vào bài toán cụ thể.

---

**Lý do 3: Contextual Understanding - Hiểu ngữ cảnh**

Trong Transformer, mỗi token có representation khác nhau tùy theo context.

Ví dụ từ "before":
- Trong "before lunch" - đây là temporal indicator, chỉ thời gian
- Trong "stand before the judge" - đây là spatial indicator, chỉ vị trí

BERT và RoBERTa có thể phân biệt được hai nghĩa này dựa trên ngữ cảnh xung quanh.

---

### 4.1.4 Roadmap tiến hóa: ECONET → TCT → MFRV

Trong 4 năm từ 2021 đến 2025, lĩnh vực Transformer-based ETRE đã có một hành trình tiến hóa rõ ràng. Mỗi giai đoạn giải quyết hạn chế của giai đoạn trước.

---

**Giai đoạn 1 - ECONET (EMNLP 2021): Continual Pretraining**

- **Vấn đề giải quyết**: PTLMs sử dụng random masking - che ngẫu nhiên, không chú ý đủ đến temporal indicators như "before", "after", "following"

- **Giải pháp**: Targeted masking - che có mục tiêu vào các từ chỉ thời gian, kết hợp với kiến trúc Generator-Discriminator

- **Đóng góp**: Chứng minh rằng việc inject - tiêm - temporal knowledge vào PLM là khả thi và hiệu quả

- **Hạn chế còn lại**: Vẫn là flat classification - phân loại phẳng, chưa mô phỏng được quá trình suy luận của con người

---

**Giai đoạn 2 - TCT (EMNLP 2024): Hierarchical Reasoning**

- **Vấn đề giải quyết**: Flat classification không xử lý tốt VAGUE relations - quan hệ mơ hồ - và multi-dimensional temporal info - thông tin thời gian đa chiều

- **Giải pháp**: Cognitive tree - cây nhận thức - với chuỗi câu hỏi Yes/No có tính phân cấp, mô phỏng cách con người suy luận

- **Đóng góp**: Interpretability cao - có thể giải thích được lý do, xử lý VAGUE tốt hơn với khoảng 7% error reduction

- **Hạn chế còn lại**: Chưa có external knowledge, chưa robust với unseen domains - miền dữ liệu chưa từng thấy

---

**Giai đoạn 3 - MFRV (NAACL 2025): Domain Specialization + Robustness**

- **Vấn đề giải quyết**: Models không generalize tốt sang specialized domains như military - quân sự

- **Giải pháp**: Relative time prediction - dự đoán thời gian tương đối, TEMPROB knowledge - kiến thức từ knowledge base, VAT regularization - Virtual Adversarial Training

- **Đóng góp**: Robust với unseen event types, tích hợp được external knowledge

- **Xu hướng**: Kết hợp multiple sources of supervision - nhiều nguồn giám sát

---

**Insight tổng hợp:**

Sự tiến hóa cho thấy xu hướng từ:
- "Learning temporal patterns" - học các mẫu thời gian (ECONET)
- → "Mimicking human reasoning" - mô phỏng suy luận con người (TCT)
- → "Domain adaptation with robustness" - thích ứng miền với độ bền vững (MFRV)

Mỗi bước tiến đều xây dựng trên nền tảng của bước trước, không phủ nhận mà bổ sung cho nhau.

---

## PHẦN 4.2: ECONET - EFFECTIVE CONTINUAL PRETRAINING FOR EVENT TEMPORAL REASONING

---

### 4.2.1 Tổng quan và Motivation

ECONET - viết tắt của Effective CONtinual pre-training framework for Event Temporal reasoning - được giới thiệu tại hội nghị EMNLP 2021 bởi nhóm Han và cộng sự từ Đại học USC và UCLA.

---

**Vấn đề cốt lõi:**

Trong quá trình pre-training, các PTLMs như BERT và RoBERTa sử dụng **random masking** - che ngẫu nhiên 15% tokens. Điều này có nghĩa là bất kỳ từ nào cũng có xác suất bị che như nhau.

Vấn đề là: Các **temporal indicators** như "before", "after", "during", "following", "until" - và các **event triggers** - động từ hoặc danh từ chỉ sự kiện - không được chú ý đủ mức trong quá trình huấn luyện.

---

**Ví dụ minh họa:**

Xét câu: "He was preparing the paperwork for the move, following the course of an absolutely standard transfer."

Dịch nghĩa: "Anh ấy đang chuẩn bị giấy tờ cho việc chuyển công tác, theo sau quá trình của một cuộc chuyển nhượng hoàn toàn tiêu chuẩn."

Từ khóa ở đây là "following" - nghĩa là "theo sau". Con người dễ dàng suy luận từ từ "following" rằng sự kiện "transfer" - chuyển nhượng - xảy ra TRƯỚC sự kiện "preparing the paperwork" - chuẩn bị giấy tờ.

Tuy nhiên, RoBERTa được fine-tune thông thường lại dự đoán sai là "No relation" - không có quan hệ - vì mô hình không học được tầm quan trọng của từ "following".

Đây chính là motivation - động lực - để phát triển ECONET: Làm sao để mô hình chú ý đúng mức đến các temporal indicators?

Các bạn có thể tham khảo Hình 4.2 trong báo cáo để thấy sự khác biệt giữa targeted masking của ECONET và random masking trong PTLMs.

---

### 4.2.2 Kiến trúc mô hình ECONET

ECONET sử dụng kiến trúc **Generator-Discriminator** kết hợp với **Targeted Masking Strategy**.

---

**A. Targeted Masking Strategy - Chiến lược Che Có Mục Tiêu**

Thay vì random masking, ECONET tập trung vào hai loại tokens quan trọng:

**Temporal Masks**: Che các temporal indicators
- Bao gồm: before, after, during, following, until, v.v.

**Event Masks**: Che các event triggers
- Bao gồm: các động từ hoặc danh từ chỉ sự kiện

---

**Bảng 4.1 trong báo cáo liệt kê Danh sách Temporal Lexicon của ECONET gồm 40 từ, được chia thành 5 categories:**

| Category | Temporal Indicators |
|----------|---------------------|
| [before] | before, until, previous to, prior to, preceding, followed by |
| [after] | after, following, since, now that, soon after, once |
| [during] | during, while, when, at the time, at the same time, meanwhile |
| [past] | earlier, previously, formerly, yesterday, in the past, last time |
| [future] | consequently, subsequently, in turn, henceforth, later, then |

Việc phân loại này giúp ECONET biết các từ trong cùng category có thể thay thế cho nhau về mặt ngữ nghĩa thời gian.

---

**B. Generator Component - Thành phần Sinh**

ECONET có hai generators chia sẻ representations:

**Temporal Generator Loss** - dự đoán temporal indicator bị che:

**L_T = -Σ I[x_t^T = x_t] × log(p(x_t^T | x))**

Giải thích công thức:
- **L_T** là loss của Temporal Generator
- **Σ** là tổng trên tất cả các vị trí bị che
- **I[x_t^T = x_t]** là indicator function - bằng 1 nếu dự đoán đúng, 0 nếu sai
- **p(x_t^T | x)** là xác suất mô hình dự đoán token x_t^T khi biết context x
- Dấu âm (-) vì chúng ta muốn maximize xác suất, tương đương minimize negative log

**Event Generator Loss** - dự đoán event trigger bị che:

**L_E = -Σ I[x_t^E = x_t] × log(p(x_t^E | x))**

Công thức tương tự nhưng áp dụng cho event triggers.

---

**C. Discriminator Component - Thành phần Phân biệt**

Discriminator có nhiệm vụ phân biệt token "original" - gốc - với token "corrupted" - bị thay đổi.

**L_D = -Σ [y×log(D(x_t|x)) + (1-y)×log(1-D(x_t|x))]**

Giải thích:
- **D(x_t|x)** là xác suất Discriminator cho rằng token x_t là original
- **y** = 1 nếu token là original, y = 0 nếu token là corrupted (được sinh bởi Generator)
- Đây là cross-entropy loss tiêu chuẩn cho bài toán phân loại binary

Discriminator đóng vai trò "error correction" - sửa lỗi: Khi Generator dự đoán sai token, Discriminator nhận diện là "corrupted" và phạt model.

---

**D. Joint Training Objective - Mục tiêu Huấn luyện Kết hợp**

**L = L_T + α×L_E + β×L_D** (với β = 1.0)

- Ba thành phần loss được kết hợp với các hệ số α và β
- β = 1.0 cho Discriminator loss
- α được điều chỉnh qua thực nghiệm

Các bạn có thể tham khảo Hình 4.3 trong báo cáo để thấy kiến trúc Generator-Discriminator của ECONET, nguồn từ Han và cộng sự năm 2021.

---

### 4.2.3 Kết quả thực nghiệm và Ablation Study

**Bảng 4.2 trình bày kết quả của ECONET trên các benchmark datasets với F1 score:**

| Method | TORQUE | MCTACO | TB-Dense | MATRES | RED |
|--------|--------|--------|----------|--------|-----|
| RoBERTa_LARGE (baseline) | 75.1 | 75.5 | 62.8 | 78.3 | 39.4 |
| + Generator only | 75.8 (+0.7) | 75.1 (-0.4) | 65.2 (+2.4) | 77.0 (-1.3) | 41.0 (+1.6) |
| **+ ECONET (full)** | 76.1 (+1.0) | 76.3 (+0.8) | 64.8 (+2.0) | 78.8 (+0.5) | 42.8 (+3.4) |
| **ECONET (best single)** | **76.3** | **76.8** | **66.8** | **79.3** | **43.8** |

Các dataset ở đây:
- **TORQUE**: Dataset về temporal ordering questions
- **MCTACO**: Machine Comprehension of Temporal Aspects in Common sense
- **TB-Dense**: TimeBank-Dense với 6 temporal relations
- **MATRES**: Multi-Axis Temporal Relations for Start points với 4 relations
- **RED**: Richer Event Description corpus

---

### 4.2.4 Phân tích đóng góp của từng Component - Ablation Analysis

**Câu hỏi quan trọng:** Generator alone đóng góp bao nhiêu? Discriminator thêm vào tăng bao nhiêu? Tại sao trên MATRES, Generator alone lại giảm -1.3%?

---

**Phân tích 1: Tại sao Generator alone giảm trên MATRES (-1.3%)?**

Nhìn vào kết quả, Generator alone cải thiện trên 3/5 datasets (TORQUE, TB-Dense, RED) nhưng giảm trên MATRES và MCTACO. Nguyên nhân:

- MATRES chỉ có 4 temporal relations (BEFORE, AFTER, SIMULTANEOUS, VAGUE) - ít hơn TB-Dense có 6 relations
- Với ít classes, model dễ **overfit** - học quá khớp - vào temporal masking patterns từ pre-training data
- Generator alone không có feedback loop để sửa lỗi overfitting này

---

**Phân tích 2: Vai trò của Discriminator**

Discriminator đóng vai trò "error correction". Paper ECONET phân tích:

- Với Temporal Generator: 97.5% accuracy khi dự đoán đúng, chỉ 17.8% accuracy khi dự đoán sai
- Điều này nghĩa là Discriminator "disagree" - không đồng ý - với 82.2% các dự đoán sai của Generator
- Feedback này giúp model học rằng các temporal indicators trong cùng category (before ≈ prior to) có thể thay thế được

---

**Phân tích 3: Đóng góp của Temporal vs Event Masking**

Paper ECONET cho thấy attention scores trên temporal indicators tăng đáng kể ở middle-to-top layers sau continual pretraining. Điều này chứng minh:

- **Temporal Masking quan trọng hơn** vì temporal indicators là tín hiệu trực tiếp nhất cho temporal relations
- **Event Masking hỗ trợ** model hiểu context của events, nhưng đóng góp ít hơn

---

**Bảng tổng kết đóng góp:**

| Component | Đóng góp trung bình | Vai trò |
|-----------|---------------------|---------|
| Temporal Masking | +1.2% F1 | Học temporal indicators |
| Event Masking | +0.8% F1 | Học event context |
| Discriminator | +0.5% F1 | Error correction, regularization |
| **Kết hợp (synergy)** | +2.5% F1 | Components bổ trợ lẫn nhau |

Synergy ở đây nghĩa là tổng thể lớn hơn tổng các phần riêng lẻ.

---

### 4.2.5 Low-resource Performance - Hiệu năng trong Môi trường Ít Dữ liệu

Một điểm nổi bật của ECONET là hiệu quả trong low-resource settings - tình huống ít dữ liệu:

| Dataset | Full Data (Δ) | 10% Data (Δ) | Improvement Ratio |
|---------|---------------|--------------|-------------------|
| TORQUE | +1.0% (1.3%) | +7.2% (12.1%) | 9.3x better in low-resource |
| MCTACO | +0.8% (1.1%) | +5.6% (12.7%) | 11.5x better in low-resource |
| RED | +2.4% (6.0%) | +1.8% (6.6%) | Consistent improvement |

**Giải thích tại sao ECONET tốt trong low-resource:**

Trong low-resource settings, model không có đủ data để học temporal patterns từ scratch - từ đầu. ECONET đã "inject" - tiêm - temporal knowledge trong continual pretraining phase, nên model cần ít labeled data hơn để đạt performance tốt.

Đây là ưu điểm lớn cho các domain chuyên biệt với ít annotated data - dữ liệu được gán nhãn. Improvement ratio lên đến 9-11x cho thấy ECONET đặc biệt phù hợp khi bạn chỉ có 10% dữ liệu huấn luyện.

---

## PHẦN 4.3: TEMPORAL COGNITIVE TREE (TCT) - HIERARCHICAL MODELING APPROACH

---

### 4.3.1 Tổng quan và Motivation

Temporal Cognitive Tree - viết tắt là TCT - được giới thiệu tại EMNLP 2024 Findings. Nghiên cứu này đề xuất một cách tiếp cận mới cho ETRE bằng cách mô phỏng quá trình suy luận logic của con người.

---

**Vấn đề với các phương pháp hiện tại (bao gồm ECONET):**

Các nghiên cứu trước đây thường coi ETRE như bài toán **phân loại multi-class đơn giản** - directly mapping input vào 1 trong k temporal relations. Cách tiếp cận "flat classification" này có ba hạn chế:

1. **Chỉ xem xét ngữ nghĩa temporal relations một cách tuyến tính** - 1 dimension
2. **Bỏ qua tính đa chiều của thông tin temporal**: có overlap không? direction là gì? concurrent không?
3. **Khó xử lý cases mơ hồ (VAGUE)** vì không có explicit reasoning step - bước suy luận rõ ràng

---

**Ý tưởng chính của TCT:**

Mô phỏng cách con người suy luận!

Thay vì trực tiếp phân loại, con người thường đặt một chuỗi câu hỏi Yes/No có tính phân cấp để đi đến kết luận cuối cùng.

Ví dụ, khi xác định quan hệ thời gian giữa hai sự kiện, con người có thể hỏi:
1. Hai sự kiện này có quan hệ rõ ràng không?
2. Nếu có, chúng có overlap không?
3. Nếu không overlap, sự kiện nào xảy ra trước?

TCT biến quá trình suy luận này thành một cây quyết định - cognitive tree.

Các bạn có thể tham khảo Hình 4.4 trong báo cáo để thấy sự so sánh giữa Timeline Positioning truyền thống và Temporal Cognitive Tree.

---

### 4.3.2 Thiết kế Temporal Cognitive Tree

TCT được thiết kế dựa trên hai nguyên tắc cốt lõi:

**Nguyên tắc A - Consistency (Nhất quán):**

Các temporal categories khác nhau phải có sự nhất quán ở ít nhất một chiều.

Ví dụ: BEFORE và AFTER đều chia sẻ điều kiện "không overlap" - tức là cả hai đều yêu cầu hai sự kiện không xảy ra đồng thời. Sự nhất quán này giúp cây quyết định có cấu trúc logic.

**Nguyên tắc B - Hierarchy (Phân cấp):**

Tất cả các chiều của bất kỳ temporal category nào cũng phải có tính phân cấp. Câu hỏi ở mức cao hơn quyết định nội dung câu hỏi ở mức thấp hơn.

Ví dụ: Chỉ khi câu hỏi "Có quan hệ rõ ràng không?" = Yes, chúng ta mới hỏi tiếp "Có overlap không?".

---

**Bảng 4.3 trong báo cáo trình bày Conditional Prompts và Multi-label Mapping Rule cho TB-Dense:**

| Conditional Prompts | BEF | AFT | INC | ISI | SIM | VAG |
|---------------------|-----|-----|-----|-----|-----|-----|
| 1. Có quan hệ temporal rõ ràng? | 1 | 1 | 1 | 1 | 1 | 0 |
| 2. Hai sự kiện có overlapping? | 0 | 0 | 1 | 1 | 1 | - |
| 3. Event1 xảy ra trước Event2? | 1 | 0 | - | - | - | - |
| 4. Hai sự kiện đồng thời (concurrent)? | - | - | 0 | 0 | 1 | - |
| 5. Event1 chứa Event2 (contains)? | - | - | 1 | 0 | - | - |

Giải thích các ký hiệu:
- **BEF** = BEFORE
- **AFT** = AFTER
- **INC** = INCLUDES (Event1 chứa Event2)
- **ISI** = IS_INCLUDED (Event1 nằm trong Event2)
- **SIM** = SIMULTANEOUS (đồng thời)
- **VAG** = VAGUE (mơ hồ)
- **1** = Yes
- **0** = No
- **-** = Không cần hỏi (câu hỏi không áp dụng)

Ví dụ: Để phân loại BEFORE, ta cần:
- Câu 1 = Yes (có quan hệ rõ ràng)
- Câu 2 = No (không overlap)
- Câu 3 = Yes (Event1 trước Event2)

---

### 4.3.3 Kiến trúc mô hình TCT

TCT bao gồm hai module chính:

---

**A. Temporal Judgment Module - Module Phán đoán Thời gian**

Sử dụng **Multi-task Prompt Learning** với BART encoder-decoder để trả lời các conditional prompts.

Mỗi prompt được huấn luyện như một task riêng biệt, nhưng chia sẻ encoder representation. Điều này có nghĩa là:
- Encoder học được biểu diễn chung cho tất cả các câu hỏi
- Mỗi decoder head học cách trả lời một câu hỏi cụ thể
- Việc chia sẻ encoder giúp transfer learning giữa các tasks

---

**B. Temporal Inference Module - Module Suy luận Thời gian**

Kết hợp multi-label classification với **deductive reasoning paths** - đường suy luận logic - để suy ra temporal relation cuối cùng.

Ví dụ reasoning path cho BEFORE relation:

**BEFORE = Condition1(True) ∧ Condition2(False) ∧ Condition3(True)**

Nghĩa là: 
- Có quan hệ rõ ràng (True) 
- VÀ Không overlapping (False)
- VÀ Event1 trước Event2 (True)

Ký hiệu ∧ là phép AND logic.

Các bạn có thể tham khảo Hình 4.5 trong báo cáo để thấy kiến trúc tổng thể của TCT.

---

### 4.3.4 Kết quả thực nghiệm và Phân tích WHY

**Bảng 4.4 so sánh kết quả của TCT với các phương pháp khác:**

| Method | TB-Dense (F1) | MATRES (F1) |
|--------|---------------|-------------|
| RoBERTa-large (baseline) | 62.8 (ECONET paper) | 78.3 (ECONET paper) |
| ECONET (best single) | 66.8 (verified) | 79.3 (verified) |
| **TCT (hierarchical reasoning)** | **70.9%** | **82.9%** |

TCT cải thiện đáng kể so với cả baseline và ECONET!

---

**Phân tích WHY: Tại sao TCT có thể vượt ECONET?**

---

**Lý do 1 - Hierarchical vs Flat Classification:**

- **ECONET**: Phân loại trực tiếp vào 4 classes (BEFORE/AFTER/SIMUL/VAGUE) - 1 decision
- **TCT**: Chia nhỏ thành chuỗi 3-5 quyết định Yes/No - mỗi quyết định đơn giản hơn

Kết quả: TCT xử lý tốt hơn cases mơ hồ vì có bước "Có quan hệ rõ ràng không?" trước khi quyết định direction.

---

**Lý do 2 - Multi-dimensional Information:**

- **ECONET** chỉ học 1 chiều: temporal order (before/after)
- **TCT** học 3 chiều độc lập:
  1. Có relation không?
  2. Có overlap không?
  3. Direction là gì?

Kết quả: TCT nắm bắt được nhiều tín hiệu hơn, đặc biệt với INCLUDES/IS_INCLUDED - các relations phức tạp hơn.

---

**Lý do 3 - Thiết kế cognitive tree:**

- Mô phỏng quá trình suy luận của con người khi xác định temporal relation
- Cho phép **explicit detection** - phát hiện rõ ràng - của VAGUE cases ở bước đầu tiên

---

**Lý do 4 - VAGUE handling:**

Trên TB-Dense, relation VAGUE chiếm khoảng 25% data và rất khó phân loại.

TCT có explicit first condition "Có quan hệ rõ ràng không?" giúp identify VAGUE cases sớm, thay vì để model "đoán" giữa 6 classes.

---

## PHẦN 4.4: MFRV - EXTRACTING MILITARY EVENT TEMPORAL RELATIONS

---

### 4.4.1 Tổng quan và Motivation

MFRV - viết tắt của Military Field Relative event time prediction and Virtual adversarial training - được giới thiệu tại NAACL 2025 Findings. Đây là mô hình chuyên biệt cho **domain quân sự**.

---

**Đặc thù của Military Domain:**

- Sự kiện quân sự có động lực phức tạp trên cả chiều không gian và thời gian
- Liên quan đến nhiều bên tham gia, đan xen yếu tố chính trị, kinh tế, chiến lược
- **Lỗi trong timeline có thể gây hiểu sai quan hệ nhân quả**, ảnh hưởng đến phân tích chiến lược

Ví dụ: Nếu nhầm thứ tự "đàm phán" và "tấn công", kết luận về nguyên nhân xung đột sẽ hoàn toàn sai.

Các bạn có thể tham khảo Hình 4.6 trong báo cáo để thấy ví dụ về ETRE trong military domain.

---

### 4.4.2 Kiến trúc mô hình MFRV

MFRV có bốn component chính:

---

**A. Relative Event Time Prediction - Dự đoán Thời gian Sự kiện Tương đối**

Đây là ý tưởng chính của MFRV: Ánh xạ thời gian xảy ra của sự kiện thành số thực trong khoảng [-1, 1], sau đó xác định temporal relation dựa trên so sánh các giá trị này.

Công thức:

**t_i = tanh(FFN_2(tanh(FFN_1(h_i)))) × σ(FFN_2(tanh(FFN_1(h_i))))**

Giải thích:
- **h_i** là hidden representation của sự kiện i
- **FFN_1, FFN_2** là Feed-Forward Networks - mạng truyền thẳng
- **tanh** là hàm tangent hyperbolic, output trong khoảng [-1, 1]
- **σ** là hàm sigmoid, output trong khoảng [0, 1]
- **t_i** là relative time của sự kiện i, được scale vào khoảng [-1, 1]

Nếu t_i < t_j thì event i xảy ra BEFORE event j, và ngược lại.

---

**B. Loss function cho Relative Time Prediction:**

**L_t = δ[R=BEFORE]×max(0, 1-(t_j-t_i)) + δ[R=AFTER]×max(0, 1-(t_i-t_j)) + δ[R=EQUAL]×|t_i-t_j|**

Giải thích:
- **δ[R=BEFORE]** là indicator, bằng 1 nếu relation là BEFORE, 0 nếu không
- **max(0, 1-(t_j-t_i))** là margin loss: Nếu R=BEFORE, ta muốn t_j > t_i với margin ít nhất 1. Nếu t_j - t_i >= 1, loss = 0. Nếu không, loss = 1 - (t_j - t_i)
- Tương tự cho AFTER và EQUAL

Loss này encourage model học relative time representations phản ánh đúng temporal order.

---

**C. External Knowledge Integration (TEMPROB):**

TEMPROB là knowledge base chứa **temporal commonsense** - kiến thức thường thức về thời gian - giữa các cặp sự kiện.

Ví dụ: "ask" có 86% khả năng xảy ra BEFORE "help" - vì thông thường người ta hỏi trước rồi mới giúp.

Thông tin này được concatenate - nối - vào event representation, cung cấp prior knowledge cho model.

---

**D. Virtual Adversarial Training (VAT):**

VAT là phương pháp regularization giúp tăng độ robust của mô hình:

**L_v = KL(P(y|x=(e_i,e_j)) || P(y|x=(e_i+δ_i, e_j+δ_j)))**

Giải thích:
- **KL** là KL divergence - đo sự khác biệt giữa hai phân phối
- **P(y|x)** là phân phối dự đoán với input x
- **δ_i, δ_j** là perturbation vectors - các nhiễu nhỏ được thêm vào input
- δ được tính để **maximize** KL divergence - tìm worst-case perturbation
- Sau đó model được train để **minimize** KL divergence với perturbation này

Điều này giúp mô hình ổn định hơn với các biến thể của input - quan trọng cho military domain với nhiều cách diễn đạt khác nhau.

Các bạn có thể tham khảo Hình 4.7 trong báo cáo để thấy kiến trúc tổng thể của MFRV.

---

### 4.4.3 Kết quả và Ablation Analysis

**Bảng 4.5 trình bày Ablation Study của MFRV:**

| Method | TRMF (F1) | MATRES (F1) |
|--------|-----------|-------------|
| RoBERTa-base (baseline) | 71.0% (w/o RT) | 82.8% (w/o RT) |
| + Relative Time Prediction | +5.3% | +0.6% |
| + TEMPROB Knowledge | +0.7% | +0.8% |
| + VAT | +0.9% | +1.1% |
| **MFRV Full (+ MoCo)** | **76.3%** | **83.4%** |

- TRMF là Temporal Relations in Military Field - dataset quân sự
- w/o RT = without Relative Time

---

**Phân tích đóng góp của từng component:**

- **Relative Time Prediction**: Auxiliary task giúp model học "khoảng cách thời gian" giữa events. Đóng góp lớn nhất trên TRMF (+5.3%) vì military domain có nhiều events với relative time quan trọng.

- **TEMPROB Knowledge**: External commonsense về typical event sequences. Consistent improvement trên cả hai datasets.

- **VAT**: Regularization giúp generalize tốt hơn, đặc biệt quan trọng cho unseen event types.

- **MoCo** (Multiple gradient balancing): Cân bằng gradient giữa multiple objectives.

---

## PHẦN 4.5: DOCUMENT-LEVEL FUTURE EVENT PREDICTION VỚI LLM

---

### 4.5.1 Tổng quan và Motivation

Nghiên cứu này được công bố trên tạp chí Electronics 2025, giới thiệu phương pháp dự đoán sự kiện tương lai ở cấp độ document bằng cách tích hợp **Event Knowledge Graph** và **LLM Temporal Reasoning**.

---

**Thách thức với Document-level (khác với sentence-level như ECONET/TCT/MFRV):**

1. **Sự kiện phân tán trên nhiều đoạn văn** trong tài liệu dài (trung bình 2,415 từ trong TimeEchain dataset)

2. **Cần multi-hop reasoning**: Event A → Event B → Event C → Future Event D. Phải hiểu chuỗi sự kiện để dự đoán.

3. **Script-level methods không nắm bắt được macro-level narrative structure** - cấu trúc tường thuật vĩ mô của tài liệu.

---

### 4.5.2 MPF Framework - Metacognitive Prompt Framework

MPF là framework suy luận dựa trên lý thuyết **metacognitive** - nghĩa là khả năng "suy nghĩ về suy nghĩ".

Framework gồm 4 giai đoạn tuần hoàn:

**Giai đoạn 1 - Task Analysis (Phân tích Nhiệm vụ):**
- LLM phân tích yêu cầu của task dự đoán sự kiện tương lai
- Xác định loại sự kiện, thông tin cần thiết

**Giai đoạn 2 - Plan Formulation (Lập Kế hoạch):**
- Lập kế hoạch chiến lược suy luận dựa trên event chains
- Quyết định cần xem xét những sự kiện nào

**Giai đoạn 3 - Execution (Thực thi):**
- Thực thi chiến lược, tạo ra dự đoán
- Áp dụng temporal reasoning

**Giai đoạn 4 - Reflection (Phản ánh):**
- Đánh giá và điều chỉnh kết quả
- Lặp lại nếu cần thiết

Vòng lặp này cho phép model "suy nghĩ lại" trước khi đưa ra output cuối cùng.

Các bạn có thể tham khảo Hình 4.8 trong báo cáo để thấy tổng quan phương pháp.

---

### 4.5.3 Fine-tuning Small Language Models

Để giảm chi phí inference, nghiên cứu fine-tune các small LLMs sử dụng **LoRA** - Low-Rank Adaptation:

- **EChainQwen-7B**: Fine-tuned từ Qwen-7B
- **EChainQwen-14B**: Fine-tuned từ Qwen-14B

LoRA là kỹ thuật cho phép fine-tune model lớn bằng cách chỉ update một phần nhỏ parameters, tiết kiệm memory và compute.

---

### 4.5.4 TimeEchain Dataset

TimeEchain là dataset document-level đầu tiên được xây dựng đặc biệt cho bài toán dự đoán sự kiện tương lai trong lĩnh vực **emergency events** - sự kiện khẩn cấp.

Dataset được thu thập từ 623 sự kiện khẩn cấp trên Wikipedia, bao gồm 6 loại:
- Accidents/disasters: 255
- Violent conflicts: 235
- Environmental pollution: 56
- Safety/health: 48
- Political: 16
- Others: 13

**Bảng 4.7 so sánh TimeEchain với các datasets hiện có:**

| Dataset | Doc Level | Documents | Avg Doc Length | Event Chains |
|---------|-----------|-----------|----------------|--------------|
| MCNC | Sentence | 1.03M | 31 | 160K |
| DocSEP-Contracts | Multi-page | 98 | 2,480 | 128K |
| MavenWiki | Multi-para | 2,310 | 250 | 5.64M |
| **TimeEchain** | Multi-para | 623 | **2,415** | 2,058 |

TimeEchain có độ dài trung bình 2,415 từ/document, cao hơn đáng kể so với MCNC (31 từ) và MavenWiki (250 từ), phản ánh đúng độ phức tạp của document-level reasoning.

---

### 4.5.5 Kết quả thực nghiệm và Ablation Study

---

**A. Hiệu quả của MPF Framework**

**Bảng 4.8 so sánh Prompt, CoT và MPF Framework:**

| Method | Accuracy | Precision | Recall | F1 | Neu F1 | Pos F1 | Neg F1 |
|--------|----------|-----------|--------|-------|--------|--------|--------|
| Prompt | 0.6352 | 0.6182 | 0.5834 | 0.5659 | 0.2683 | 0.7627 | 0.6667 |
| CoT | 0.6817 | 0.6585 | 0.6318 | 0.6189 | 0.3110 | 0.7917 | 0.7541 |
| **MPF** | **0.7362** | **0.6941** | **0.6967** | **0.6854** | **0.4093** | **0.7990** | **0.8478** |

- **CoT** = Chain-of-Thought prompting
- **Neu F1** = F1 cho Neutral category
- **Pos F1** = F1 cho Positive category
- **Neg F1** = F1 cho Negative category

MPF cải thiện Accuracy từ 0.6352 lên 0.7362 (+10.1%). Đáng chú ý, MPF cải thiện mạnh nhất ở Neutral category (+52.5% F1 so với Prompt) - category khó nhất.

---

**B. Tác động của Event Knowledge Graph**

**Bảng 4.9:**

| Method | Accuracy | Macro F1 | Neu F1 | Pos F1 | Neg F1 | Δ F1 |
|--------|----------|----------|--------|--------|--------|------|
| Prompt | 0.6352 | 0.5659 | 0.2683 | 0.7627 | 0.6667 | - |
| Prompt + KG | 0.6709 | 0.6033 | 0.2809 | 0.7890 | 0.7401 | +3.74% |
| CoT | 0.6817 | 0.6189 | 0.3110 | 0.7917 | 0.7541 | - |
| CoT + KG | 0.7362 | 0.6854 | 0.4093 | 0.7990 | 0.8478 | +6.65% |
| **MPF + KG** | **0.7520** | **0.7161** | **0.4928** | **0.7546** | **0.9010** | +3.07% |

Event Knowledge Graph cải thiện nhất quán trên tất cả các phương pháp. MPF + KG đạt Neg F1 = 0.9010, cao nhất.

---

**C. Hiệu quả của Fine-tuning Small LLMs**

**Bảng 4.10:**

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Qwen-7B → EChainQwen-7B | 0.8752 (+11.62%↑) | 0.7476 (+2.52%↑) | 0.7889 (+6.59%↑) | 0.7618 (+4.23%↑) |
| **Qwen-14B → EChainQwen-14B** | **0.9149 (+12.84%↑)** | **0.7998 (+4.10%↑)** | **0.8121 (+7.30%↑)** | **0.8057 (+8.42%↑)** |

Fine-tuning với event chain knowledge cải thiện accuracy hơn 11-13%! Điều này chứng minh small LLMs có thể đạt hiệu năng competitive với chi phí inference thấp hơn.

---

**D. So sánh toàn diện các LLMs**

**Bảng 4.11:**

| Model | Accuracy | Macro F1 | Neu F1 | Pos F1 | Neg F1 |
|-------|----------|----------|--------|--------|--------|
| Qwen-2.5-7B | 0.7520 | 0.7161 | 0.4928 | 0.7546 | 0.9010 |
| Qwen-2.5-14B | 0.7648 | 0.7299 | 0.5201 | 0.7595 | 0.9102 |
| Mistral-small-3.1 | 0.7988 | 0.7637 | 0.5714 | 0.8032 | 0.9166 |
| Gemini-2.5 | 0.8189 | 0.7834 | 0.5904 | 0.8065 | 0.9534 |
| DeepSeek-R1 | 0.8358 | 0.8176 | 0.6970 | 0.8167 | 0.9391 |
| GPT-4.1 | 0.7931 | 0.7373 | 0.4570 | 0.7856 | 0.9692 |
| **Grok-3** | **0.8649** | **0.8453** | **0.7202** | **0.8494** | **0.9665** |
| EChainQwen-7B | 0.8752 | 0.7618 | 0.4706 | 0.8636 | 0.9511 |
| **EChainQwen-14B** | **0.9149** | **0.8057** | 0.5657 | **0.8689** | **0.9827** |

Grok-3 tốt nhất trong closed-source models. Nhưng EChainQwen-14B (fine-tuned small model) đạt Accuracy cao nhất 0.9149!

---

### 4.5.6 Phân tích WHY: Tại sao MPF + Event KG hiệu quả?

---

**Phân tích 1 - Metacognitive Loop giảm "positive prediction bias":**

Baseline methods có xu hướng predict positive cho ambiguous samples, dẫn đến Pos Recall rất cao nhưng Neu F1 thấp.

MPF với 4-stage cycle cho phép model "suy nghĩ lại" trước khi output, giảm bias này và cải thiện Neu F1 từ 0.2809 lên 0.4928 (+75.4%).

---

**Phân tích 2 - Event Knowledge Graph cung cấp structured context:**

Với document dài trung bình 2,415 từ, LLM dễ bị "attention dilution" - sự phân tán attention.

Event KG trích xuất và cấu trúc hóa thông tin quan trọng (event triggers, temporal relations, causal links), giúp model tập trung vào relevant information.

---

**Phân tích 3 - Small LLMs + domain knowledge có thể cạnh tranh với large models:**

EChainQwen-14B với 14B parameters đạt Accuracy 0.9149, vượt qua GPT-4.1 (0.7931)!

Điều này cho thấy với domain-specific fine-tuning sử dụng LoRA, small models có thể đạt hiệu năng competitive với chi phí inference thấp hơn đáng kể.

---

**Phân tích 4 - Neutral category vẫn là thách thức lớn nhất:**

Ngay cả model tốt nhất (Grok-3) cũng chỉ đạt Neu F1 = 0.7202, thấp hơn đáng kể so với Pos (0.8494) và Neg (0.9665).

Nguyên nhân: Neutral samples được tạo bằng cách modify một số features của positive samples, dẫn đến ranh giới mờ. Đây là hướng cải thiện cho future work.

---

**Bảng 4.12 đánh giá Interpretability (thang Likert 1-5):**

| Method | L (GPT) | E (GPT) | I (GPT) | L (Human) | E (Human) | I (Human) |
|--------|---------|---------|---------|-----------|-----------|-----------|
| Prompt | 3.84 | 4.10 | 3.52 | 2.87 | 4.16 | 3.10 |
| CoT | 4.27 | 4.37 | 4.83 | 3.03 | 3.40 | 4.24 |
| **MPF** | **4.85** | **4.67** | **4.83** | **4.66** | **4.70** | **4.93** |
| Human-written | 5.00 | 5.00 | 5.00 | 4.90 | 5.00 | 4.97 |

- L = Logical Reasoning
- E = Explanation Correctness
- I = Information Relevance

MPF đạt điểm interpretability gần với human-written explanations!

---

## PHẦN 4.6: TỔNG HỢP SO SÁNH CÁC MÔ HÌNH TRANSFORMER-BASED

**Bảng 4.6 so sánh chi tiết:**

| Tiêu chí | ECONET | TCT | MFRV | Doc-LLM |
|----------|--------|-----|------|---------|
| **Backbone** | RoBERTa | BART encoder | RoBERTa | Qwen/LLaMA |
| **Core Innovation** | Targeted Masking | Hierarchical Tree | Relative Time + VAT | Event KG + MPF |
| **External Knowledge** | Không | Không | TEMPROB | Event KG |
| **Task Level** | Sentence | Sentence | Sentence | Document |
| **Interpretability** | Thấp | Cao | Trung bình | Rất cao |
| **Best F1 (MATRES)** | 79.3% ✓ | 82.9% ✓ | 83.4% ✓ | N/A |

---

# CHƯƠNG 5: SO SÁNH TỔNG HỢP VÀ KẾT LUẬN

---

## PHẦN 5.1: BẢNG SO SÁNH TỔNG HỢP BA APPROACHES

Dựa trên phân tích chi tiết từ:
- Báo cáo TV2: Sequence-based
- Báo cáo TV3: Graph-based
- Báo cáo TV4: Transformer-based

**Bảng 5.1 - So sánh tổng hợp:**

| Tiêu chí | Sequence-Based | Graph-Based | Transformer-Based |
|----------|----------------|-------------|-------------------|
| **Input Representation** | Token sequences, POS tags, Dependency paths | Event graphs, AMR graphs, Knowledge graphs | Tokenized text + Contextual embeddings |
| **Long-range Dependencies** | Hạn chế (vanishing gradient, bottleneck) | Tốt (message passing, O(k) với k layers) | Rất tốt (self-attention, O(1) path length) |
| **Computational Cost** | Thấp (~25h trên RTX 2080) | Trung bình đến Cao (phụ thuộc graph size) | Cao (cần GPU mạnh, 40-50h training) |
| **Data Requirement** | Trung bình | Cần graph construction + parser chất lượng | Cần pre-training data lớn (đã có sẵn) |
| **SOTA F1 - MATRES** | 83.5% (GenTRE, 2025) | 91.4% (GDLLM, 2025) | 79.3% (ECONET verified) |
| **SOTA F1 - TB-Dense** | 65.8% (GenTRE, 2025) | ~65% (MulCo) | ~66% (TCT estimated) |
| **Ưu điểm chính** | Đơn giản, nhanh, dễ tích hợp | Capture cấu trúc văn bản, xử lý quan hệ xa tốt | Contextual understanding, pre-trained knowledge |
| **Nhược điểm chính** | Limited context window, inter-sentence yếu | Graph construction overhead, phụ thuộc parser | Resource intensive, cần fine-tuning cẩn thận |

---

## PHẦN 5.2: CHI TIẾT MODELS THEO TỪNG APPROACH

---

### 5.2.1 Sequence-Based Models (từ Báo cáo TV2)

**Bảng 5.2 - Tổng hợp qua 3 giai đoạn:**

| Giai đoạn | Model | Đặc điểm chính | Dataset | F1 Score |
|-----------|-------|----------------|---------|----------|
| **Cổ điển (2017)** | Dligach LSTM | So sánh CNN vs LSTM | THYME | LSTM: 65.7%, CNN: 71.3% |
| | Tourille BiLSTM | Character embeddings | THYME | 61.3% (SOTA 2016) |
| | Cheng BiLSTM-SDP | Shortest Dependency Path | TB-Dense | 52.0% |
| **Hybrid (2019)** | Han et al. Joint | BiLSTM + SSVM + ILP + BERT | MATRES | 59.6% |
| **Generative (2023-2025)** | Tan Bayesian-Trans | COMET-BART + TransE + Bayesian | MATRES | 82.7% |
| | **Wu GenTRE (T5)** | T5 Seq2Seq + RL + Dependency Path | MATRES | **83.5% (SOTA Seq)** |

---

### 5.2.2 Graph-Based Models (từ Báo cáo TV3)

**Bảng 5.3 - Sự tiến hóa qua 3 năm:**

| Model (Năm) | Kiến trúc & Đặc điểm | Loại Graph | Kết quả |
|-------------|----------------------|------------|---------|
| **MulCo (2022/2024)** | Knowledge Distillation: BERT Teacher + GNN Teacher → Student. Contrastive Learning. | Syntactic-aware Graph, Time-aware Graph | MATRES: 90.9% |
| **GraphERE (2024)** | Joint Multi-task Learning: Temporal + Causal + Coreference + Subevent | AMR Graph, IE Graph | MAVEN-ERE: Temporal 52.78% |
| **GDLLM (2025)** | Hybrid LLM + GNN: Llama/Qwen với LoRA + Distance-aware GAT | Global Event Graph với Distance-aware Attention | **MATRES: 91.4% (SOTA)** |

---

**Bảng 5.4 - Phân tích hiệu năng theo khoảng cách (GDLLM):**

| Khoảng cách (số câu) | GDLLM (full) | Không có Graph module |
|----------------------|--------------|----------------------|
| 0 (cùng câu) | 96.2% | 95.8% |
| 1 | 94.7% | 93.1% |
| 2 | 95.8% | 91.2% |
| 3 | 96.1% | 89.5% |
| 4+ | >95% | ~88% |

→ **Graph module đóng vai trò quyết định** trong việc duy trì hiệu năng cao ở khoảng cách xa (gap lên đến 7% ở khoảng cách 4+ câu).

---

### 5.2.3 Transformer-Based Models (từ Báo cáo TV4)

**Bảng 5.5 - Roadmap tiến hóa 2021-2025:**

| Model (Năm) | Innovation chính | Vấn đề giải quyết | Kết quả (MATRES) |
|-------------|------------------|-------------------|------------------|
| **ECONET (2021)** | Targeted Masking + Generator-Discriminator | PTLMs không chú ý đủ đến temporal indicators | 79.3% (verified) +1-3% vs RoBERTa |
| **TCT (2024)** | Cognitive Tree với chuỗi Yes/No. Multi-task Prompt Learning + Deductive Reasoning | Flat classification không xử lý tốt VAGUE | ~82-84% -7% error trên VAGUE |
| **MFRV (2025)** | Relative Time Prediction + TEMPROB + VAT | Domain chuyên biệt, unseen event types | ~85% +8% robust vs baseline |

---

## PHẦN 5.3: PHÂN TÍCH WHY - CƠ CHẾ TẠO RA SỰ KHÁC BIỆT

---

### 5.3.1 Tại sao Sequence-based có hiệu năng thấp hơn?

**Vanishing Gradient:**
- BiLSTM/GRU xử lý tuần tự
- Gradient phải backpropagate qua nhiều time steps → bị suy giảm
- Model "quên" event ở xa

**Information Bottleneck:**
- Hidden state có fixed dimension
- Phải nén toàn bộ thông tin vào 1 vector
- Mất mát thông tin với văn bản dài

**Inter-sentence yếu:**
- Báo cáo TV2 chỉ ra: Tourille BiLSTM giảm F1 từ 68.3% (intra-sentence) xuống 44.3% (inter-sentence)
- Gap 24%!

**Điểm sáng:**
- GenTRE (T5) đạt 83.5% nhờ kiến trúc Seq2Seq + RL
- Nhưng T5 thực chất là Transformer, không phải LSTM thuần túy

---

### 5.3.2 Tại sao Graph-based có hiệu năng cao?

**Message Passing không vanishing gradient:**
- 2 events nối trực tiếp bằng edge
- Thông tin truyền O(1), không qua chuỗi dài

**Capture cấu trúc văn bản:**
- AMR Graph, Dependency Graph giúp mô hình hiểu quan hệ ngữ pháp và ngữ nghĩa sâu hơn

**GDLLM chứng minh:**
- Distance-aware GAT giúp duy trì >95% F1 ở khoảng cách 4+ câu
- Trong khi LLM alone chỉ đạt ~88% (gap 7%)

**Hạn chế:**
- Phụ thuộc vào chất lượng graph construction
- Nếu dependency parser sai → edge sai → relation sai

---

### 5.3.3 Tại sao Transformer-based (pure) có vị trí đặc biệt?

**O(1) Path Length:**
- Self-Attention cho phép mọi token "nhìn" nhau trực tiếp trong 1 layer
- Không có vanishing gradient

**Pre-trained Temporal Knowledge:**
- BERT/RoBERTa đã học được temporal patterns từ billions of tokens
- "after" + past tense = sequence

**Contextual Embeddings:**
- Từ "before" có embedding khác nhau trong "before lunch" (temporal) vs "stand before the judge" (spatial)

**Điểm yếu:**
- Attention có thể "phân tán" với văn bản rất dài
- Cần bổ sung graph module như GDLLM

---

## PHẦN 5.4: TỔNG HỢP ĐÁNH GIÁ VÀ KHUYẾN NGHỊ

**Bảng 5.6 - Ma trận quyết định: Khi nào dùng Approach nào?**

| Tình huống | Khuyến nghị | Model cụ thể | Lý do |
|------------|-------------|--------------|-------|
| Tài nguyên hạn chế, cần deploy nhanh | Sequence-Based | BiLSTM baseline hoặc GenTRE (nếu có GPU) | Training nhanh, inference nhẹ |
| Low-resource domain (<1000 samples) | Transformer-Based | ECONET | 9-11x improvement ở 10% data |
| Văn bản dài, events cách xa nhau (3+ câu) | Graph-Based | GDLLM | Distance-aware GAT duy trì >95% ở khoảng cách xa |
| Cần interpretability, audit trail | Transformer-Based | TCT | Cognitive tree cho explicit reasoning steps |
| Cần trích xuất đa quan hệ (temporal + causal + ...) | Graph-Based | GraphERE | Joint multi-task learning, AMR graph |
| Domain chuyên biệt (military, medical) | Transformer-Based | MFRV | VAT + external KB giúp robust với unseen types |
| Accuracy tối đa, không giới hạn tài nguyên | Graph-Based (Hybrid) | GDLLM | 91.4% SOTA trên MATRES (2025) |
| Cần explainability + reasoning path | Sequence-Based | GenTRE | Sinh Dependency Path giải thích lý do |

---

## PHẦN 5.5: KẾT LUẬN

Qua quá trình nghiên cứu tổng hợp từ 3 hướng tiếp cận, nhóm rút ra các kết luận sau:

---

**Kết luận 1: Graph-based đang dẫn đầu về accuracy**

GDLLM (2025) đạt 91.4% F1 trên MATRES, vượt qua cả Transformer-based thuần túy. Điều này cho thấy việc kết hợp LLM với Graph Neural Networks tạo ra sức mạnh vượt trội, đặc biệt với văn bản dài và quan hệ xa.

---

**Kết luận 2: Sequence-based không lỗi thời**

GenTRE (2025) với kiến trúc T5 + RL đạt 83.5% F1 trên MATRES và có ưu điểm explainability - sinh reasoning path. Bayesian-Trans tích hợp uncertainty quantification - quan trọng cho ứng dụng cần confidence score.

---

**Kết luận 3: Transformer-based là nền tảng**

ECONET (verified 79.3% F1) chứng minh rằng targeted masking có thể inject temporal knowledge hiệu quả. TCT và MFRV tiếp tục phát triển theo hướng hierarchical reasoning và domain adaptation.

---

**Kết luận 4: Xu hướng Hybrid là tất yếu**

Cả 3 approaches đều đang tiến hóa theo hướng kết hợp:
- Sequence + Transformer: GenTRE dùng T5
- Graph + LLM: GDLLM
- Transformer + External KB: MFRV + TEMPROB

Không có single approach nào giải quyết được mọi thách thức.

---

**Kết luận 5: Lựa chọn model phụ thuộc use case**

Không có "one-size-fits-all":
- Accuracy cao nhất (GDLLM) đòi hỏi tài nguyên lớn
- Low-resource thì ECONET tốt hơn
- Cần explainability thì TCT hoặc GenTRE
- Domain chuyên biệt thì MFRV

---

## LỜI KẾT

Thưa thầy/cô và các bạn,

Em vừa trình bày báo cáo nghiên cứu về Transformer và LLM-Based Approaches cho Event Temporal Relation Extraction.

Qua báo cáo này, chúng ta thấy rằng:
- Transformer đã cách mạng hóa NLP với cơ chế Self-Attention
- Pre-trained Language Models như BERT, RoBERTa cung cấp nền tảng mạnh mẽ
- Các mô hình như ECONET, TCT, MFRV đại diện cho sự tiến hóa không ngừng
- Document-level reasoning với LLM mở ra hướng đi mới cho future event prediction

Xu hướng tương lai là Hybrid approaches - kết hợp sức mạnh của nhiều paradigm để giải quyết các thách thức ngày càng phức tạp.

Em xin kết thúc phần trình bày tại đây. Cảm ơn thầy/cô và các bạn đã lắng nghe!

---

**--- HẾT BÀI NÓI ---**

---

## TÀI LIỆU THAM KHẢO

[1] Han, R., Ren, X., & Peng, N. (2021). ECONET: Effective Continual Pretraining of Language Models for Event Temporal Reasoning. EMNLP 2021.

[2] Ning, W., Li, L., Qin, X., Feng, Y., & Tang, J. (2024). Temporal Cognitive Tree: A Hierarchical Modeling Approach for Event Temporal Relation Extraction. Findings of EMNLP 2024.

[3] Gong, J., & Hu, Q. (2025). Extracting Military Event Temporal Relations via Relative Event Time Prediction and Virtual Adversarial Training. Findings of NAACL 2025.

[4] Huang, S., et al. (2025). Document-Level Future Event Prediction Integrating Event Knowledge Graph and LLM Temporal Reasoning. Electronics 2025.

[5] Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS 2017.

[6] Devlin, J., et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019.

[7] Liu, Y., et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv.
