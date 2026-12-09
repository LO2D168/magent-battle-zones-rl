# Report 2. Heuristic-Guided Multi-Agent Reinforcement Learning

**Phạm vi:** Phương pháp sử dụng H8 trong QTRAN-base, Kaggle v55 và v56.

## 1. Động lực

Trong MARL quy mô lớn, không gian joint action tăng theo cấp số nhân, quan sát của mỗi agent bị giới hạn, credit assignment khó và exploration ngẫu nhiên có thể tạo nhiều kinh nghiệm chất lượng thấp.

Heuristic khai thác tri thức miền để cung cấp hành vi có chất lượng tương đối tốt mà không cần huấn luyện, nhưng bị giới hạn bởi quy tắc thiết kế thủ công và không nhất thiết tối ưu cumulative reward.

| Heuristic | Reinforcement Learning |
|---|---|
| Tri thức miền có sẵn | Khả năng tự học từ tương tác |
| Định hướng exploration | Tối ưu reward dài hạn |
| Không cần huấn luyện | Thích nghi với tình huống mới |
| Bị giới hạn bởi quy tắc | Có khả năng vượt heuristic |

Mục tiêu của phương pháp là sử dụng H8 như một nguồn tri thức ban đầu, đồng thời cho phép MARL điều chỉnh và phát triển tri thức đó thông qua reward thật từ môi trường.

## 2. Tổng quan phương pháp

H8 được sử dụng ở ba vị trí:

| Vai trò | Cơ chế | Tác dụng kỳ vọng |
|---|---|---|
| Đối thủ Blue | Opponent sampling | Tạo tình huống tương tác có cấu trúc |
| Gợi ý hành động Red | Guided exploration | Tập trung khám phá hành động tiềm năng |
| Nhãn học phụ Red | Set-valued imitation | Chuyển giao tri thức vào AgentQ |

```mermaid
flowchart TD
    H[H8 Heuristic] --> O[Opponent sampling]
    H --> E[Guided exploration]
    H --> I[Top-action labels]
    O --> D[Environment interaction]
    E --> D
    D --> B[Replay buffer]
    I --> B
    B --> L[RL + imitation + risk learning]
    L --> A[AgentQ]
    A --> X[Decentralized execution without H8]
```

H8 không được đưa trực tiếp vào đầu vào của AgentQ. Khi đánh giá trên Kaggle, agent chỉ nhận crop cục bộ và chọn hành động greedy từ Q-value đã học.

## 3. Heuristic-based Opponent Sampling

H8 được sử dụng như một chính sách đối thủ có sẵn. Mỗi trận lấy mẫu một đối thủ theo cấu hình:

| Cấu hình | H8 | Live self-play | Random |
|---|---:|---:|---:|
| H100 | 100% | 0% | 0% |
| HT50Self | 50% | 30% | 20% |
| H50Self50 | 50% | 50% | 0% |

Phân phối đối thủ có dạng:

$$p_{\mathrm{opp}}=\alpha p_{H8}+\beta p_{\mathrm{self}}+\gamma p_{\mathrm{random}},$$

$$\alpha+\beta+\gamma=1.$$

H8 tạo ra các tương tác có cấu trúc; Random tăng đa dạng hành vi; self-play cung cấp đối thủ thay đổi theo quá trình học. Kết hợp các đối thủ có thể giúp giảm overfitting vào một chính sách duy nhất.

Đây là mixed-opponent training, không nhất thiết là curriculum learning theo nghĩa chặt vì tỷ lệ đối thủ không được mô tả là thay đổi theo thời gian.

**Lưu ý:** 50% H8 trong HT50Self là xác suất chọn H8 làm đối thủ theo trận. Gợi ý và nhãn H8 dành cho Red vẫn được tính trong các trận gặp self-play hoặc Random.

## 4. Heuristic-Guided Exploration

### 4.1. Hạn chế của exploration ngẫu nhiên

Trong epsilon-greedy truyền thống:

$$\pi(a|o)=(1-\epsilon)\pi_{\mathrm{greedy}}(a|o)+\epsilon U(a).$$

Với 21 hành động, xác suất chọn một hành động cụ thể khi exploration đều là:

$$P(a|\mathrm{explore})=\frac{1}{21}\approx4.76\%.$$

Uniform exploration không khai thác tri thức miền, có thể dẫn tới nhiều tương tác không hữu ích trong không gian joint action lớn.

### 4.2. H8 cung cấp action prior

H8 chấm 21 hành động từ crop cục bộ:

$$\mathbf h_i=[H_8(o_i,a_1),\ldots,H_8(o_i,a_{21})].$$

Xác định tập hành động được ưu tiên:

$$\mathcal H_i(o_i)=\arg\max_a H_8(o_i,a).$$

Phân phối H8 dành 75% khối xác suất cho nhóm hành động ưu tiên, phần còn lại phân theo điểm mềm. Sau đó, hệ thống điều chỉnh phân phối dựa trên nguy cơ, các ứng viên rút lui và Q-value hiện tại.

Phân phối cuối cùng trong nhánh exploration, khi có gợi ý phù hợp:

$$p_{\mathrm{explore}}(a|o)=0.7p_{\mathrm{guided}}(a|o)+0.3U(a).$$

Nếu không có gợi ý phù hợp, code lấy mẫu đều.

| Thành phần | Vai trò |
|---|---|
| H8 score | Tri thức miền và ưu tiên hành động |
| Retreat guidance | Điều chỉnh gợi ý theo nguy cơ cục bộ |
| Q-value | Xếp lại ưu tiên dựa trên tri thức đã học |
| Uniform sampling | Duy trì khả năng thử hướng khác |

Ví dụ minh họa: giả sử phân phối guided đặt 40% xác suất lên A, 30% lên B. Sau pha trộn, xác suất tương ứng là $0.7\times0.4+0.3/21\approx29.43\%$ và $0.7\times0.3+0.3/21\approx22.43\%$. Mỗi hành động vẫn có xác suất ít nhất $0.3/21\approx1.43\%$ trong nhánh exploration.

### 4.3. Adaptive exploration

Epsilon cơ sở giảm theo chu kỳ bán rã 1.000 bước, với mức nền 0,08. Dạng mô hình hóa:

$$\epsilon_{\mathrm{base}}(t)=0.08+(\epsilon_0-0.08)2^{-t/1000}.$$

Ví dụ minh họa với giả định $\epsilon_0=1$:

| Bước | Epsilon cơ sở |
|---:|---:|
| 0 | 1.0000 |
| 1.000 | 0.5400 |
| 2.000 | 0.3100 |
| 3.000 | 0.1950 |
| 5.000 | 0.1088 |
| 10.000 | 0.0809 |

Xác suất exploration còn tăng khi Q-network khó phân biệt hai hành động tốt nhất hoặc agent ở trạng thái nguy cơ cao. Khoảng cách hai Q-value là tín hiệu đại diện cho sự phân vân, không phải ước lượng bất định đã được hiệu chỉnh.

Chính sách thu thập dữ liệu có dạng:

$$\pi_{\mathrm{behavior}}(a|o)=(1-\epsilon_i)\pi_{\mathrm{greedy}}(a|o)+\epsilon_i p_{\mathrm{explore}}(a|o).$$

**Tác dụng kỳ vọng:** cải thiện chất lượng trải nghiệm, giảm cold-start và tăng sample efficiency, đồng thời vẫn giữ khả năng khám phá ngoài tri thức H8.

## 5. Set-valued Heuristic Imitation Learning

### 5.1. Động lực

Behavior cloning với một expert action thường tối ưu:

$$L_{\mathrm{BC}}=-\log\pi(a^H|o).$$

Điều này có thể ràng buộc quá mạnh nếu teacher không tối ưu hoặc tồn tại nhiều hành động tốt tương đương.

Phương pháp hiện tại sử dụng một tập hành động tốt nhất của H8 thay vì một nhãn duy nhất.

### 5.2. Hàm loss

Đặt:

$$Q_i^+=\max_{a\in\mathcal H_i}Q_i(o_i,a),$$

$$Q_i^-=\max_{a\notin\mathcal H_i}Q_i(o_i,a).$$

Với tập H8 có ít nhất một hành động và tồn tại hành động ngoài tập, imitation loss có dạng:

$$L_{\mathrm{imit},i}=w_i[m+Q_i^--Q_i^+]_+,$$

trong đó $m=0.2$ và $w_i$ là độ tin cậy của nhãn.

Loss này chỉ yêu cầu ít nhất một hành động trong tập H8 có Q-value vượt tất cả hành động ngoài tập một khoảng margin. Nó không ép các hành động trong tập có Q-value bằng nhau.

Cơ chế có liên hệ với large-margin imitation learning của DQfD, nhưng sử dụng tập nhãn thay cho một expert action duy nhất.

### 5.3. Ý nghĩa hình học

Giả sử H8 ưu tiên A và B, còn C nằm ngoài tập:

$$\max(Q_A,Q_B)-Q_C\geq0.2.$$

Đặt $x=Q_A-Q_C$ và $y=Q_B-Q_C$. Điều kiện zero loss là:

$$x\geq0.2\quad\lor\quad y\geq0.2.$$

Miền zero-loss là hợp của hai nửa mặt phẳng. Miền bị phạt là giao của hai điều kiện $x<0.2$ và $y<0.2$.

Như vậy H8 xác định một miền ưu tiên trong không gian Q-value, không chỉ định duy nhất một nghiệm. Đây là soft constraint nên RL vẫn có thể đưa nghiệm ra ngoài miền đó nếu lợi ích từ các loss khác đủ lớn.

### 5.4. Ví dụ tính imitation loss

Giả sử $w_i=1$ và $m=0.2$:

| $Q_A$ | $Q_B$ | $Q_C$ | Greedy action | Imitation loss |
|---:|---:|---:|---|---:|
| 0.8 | 0.5 | 0.6 | A | 0.0 |
| 0.5 | 0.9 | 0.6 | B | 0.0 |
| 0.7 | 0.5 | 0.6 | A | 0.1 |
| 0.5 | 0.4 | 0.9 | C | 0.6 |

Hai trường hợp đầu cho thấy student có thể tự chọn A hoặc B mà không chịu penalty. Trường hợp cuối minh họa khả năng chọn ngoài tập H8, nhưng phải trả imitation penalty.

## 6. Confidence-aware Heuristic Learning và Risk Head

H8 không phải lúc nào cũng cung cấp gợi ý phù hợp. Khi tập gợi ý H8 xung đột với tập hành động rút lui, code giảm độ tin cậy của nhãn lưu trong replay.

$$L_{\mathrm{imit}}=\frac{1}{N}\sum_i w_i[m+Q_i^--Q_i^+]_+.$$

| Trạng thái | Cách xử lý |
|---|---|
| H8 nhất quán với tín hiệu nguy cơ | Duy trì độ tin cậy |
| H8 xung đột với tín hiệu rút lui | Giảm độ tin cậy |

Đây là confidence-aware imitation, giúp giảm áp lực học theo gợi ý có dấu hiệu không phù hợp. Trọng số cụ thể chưa được cung cấp trong mô tả.

Risk head là đầu học phụ dự đoán thay đổi nguy cơ sau hành động đã thực hiện. Nó sử dụng biểu diễn hành động dùng chung với AgentQ. Trong rollout, ưu tiên rút lui được tính trực tiếp từ đặc trưng crop, không phải từ dự đoán risk head theo mô tả hiện tại.

Risk auxiliary task có thể giúp học representation hữu ích hơn, nhưng không trực tiếp đảm bảo hành động được chọn ít rủi ro hơn.

## 7. Kiến trúc AgentQ

Mỗi agent nhận crop cục bộ kích thước $13\times13\times7$ và trả về 21 Q-value.

| Nhánh | Kiến trúc | Thông tin học được |
|---|---|---|
| Spatial | 2 convolution, vector 128 chiều, đầu ra 21 Q | Bố cục cục bộ, vật cản, các thực thể và vùng hồi phục |
| Statistics | 10 đặc trưng, MLP 10–16–21 | Trạng thái và tương quan cục bộ |
| Action | 32 chiều context CNN + 23 đặc trưng mỗi action, MLP 55–32–1 | Đặc trưng riêng của từng hành động |

$$Q_i(o_i,a)=Q_{\mathrm{spatial}}(o_i,a)+Q_{\mathrm{stat}}(o_i,a)+Q_{\mathrm{action}}(o_i,a).$$

```mermaid
flowchart TD
    O[Local crop 13 x 13 x 7] --> S[Spatial branch]
    O --> T[Statistics branch]
    O --> A[Action branch]
    S --> Q[Sum: 21 Q-values]
    T --> Q
    A --> Q
    A --> R[Risk head]
    H[H8 labels] -. Imitation loss .-> Q
    Q --> G[Greedy action]
```

Điểm H8 không xuất hiện trực tiếp trong công thức forward của AgentQ. Tri thức H8 được chuyển giao thông qua distribution thu thập dữ liệu và imitation loss.

## 8. Quá trình học và thực thi

Replay lưu action đã thực hiện, reward thật, crop trước/sau, trạng thái đội và nhãn H8.

Centralized critic của QTRAN nhận embedding bản đồ toàn cục và gộp biểu diễn quan sát–hành động của các agent sống.

Objective hiện tại:

$$L=L_{\mathrm{TD}}+L_{\mathrm{opt}}+L_{\mathrm{nonopt}}+0.2L_{\mathrm{risk}}+0.5L_{\mathrm{imit}}.$$

- TD loss học từ reward đội và bootstrap.
- Optimality/non-optimality loss căn chỉnh local utility với joint critic.
- Risk loss học dự đoán thay đổi nguy cơ.
- Imitation loss chuyển giao ưu tiên hành động từ H8.

Khi đánh giá trên Kaggle, agent chỉ sử dụng:

$$a_i^*=\arg\max_aQ_\theta(o_i,a).$$

Không cần H8, centralized critic hoặc nhãn imitation trong quá trình thực thi. Đây là mô hình centralized training, decentralized execution (CTDE).

## 9. Tác dụng tổng thể

| Vấn đề | Cơ chế | Tác dụng kỳ vọng |
|---|---|---|
| Cold-start | H8 teacher | Học nhanh hành vi cơ bản |
| Exploration kém hiệu quả | Guided exploration | Tăng chất lượng kinh nghiệm |
| Không gian hành động lớn | Action prior | Tập trung vào miền tiềm năng |
| Teacher không tối ưu | Set-valued imitation | Giảm ràng buộc bắt chước cứng |
| Teacher thiếu tin cậy | Confidence weighting | Hạn chế học theo nhãn không phù hợp |
| Overfitting đối thủ | Mixed-opponent training | Tăng khả năng thích nghi |
| Representation hạn chế | Risk auxiliary task | Học biểu diễn hữu ích hơn |
| Phụ thuộc heuristic | Heuristic-free inference | Thực thi độc lập |

Các tác dụng này là giả thuyết cần kiểm chứng bằng ablation: bỏ riêng H8 exploration, bỏ imitation, bỏ cả hai, bỏ confidence weighting hoặc risk loss, và thay đổi opponent distribution dưới cùng ngân sách huấn luyện. So sánh win rate, reward, sample efficiency và khả năng tổng quát hóa qua nhiều seed.

## 10. Kết luận

Phương pháp hiện tại có thể được mô tả là **Heuristic-Guided Value Decomposition**, với ba thành phần chính:

$$\text{Opponent Sampling}+\text{Guided Exploration}+\text{Set-valued Imitation}.$$

H8 cung cấp prior cho exploration và thứ tự ưu tiên hành động. Reward môi trường cung cấp tín hiệu tối ưu dài hạn. AgentQ tích lũy tri thức vào tham số và có thể thực thi độc lập khỏi H8.

Mục tiêu cuối cùng không phải sao chép H8, mà là học từ H8, kế thừa ưu điểm của heuristic và tìm kiếm những chính sách phối hợp vượt ra ngoài giới hạn của teacher.

## Tài liệu tham khảo

- Hester et al. (2018). [Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732). AAAI.
- Son et al. (2019). [QTRAN: Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement Learning](https://proceedings.mlr.press/v97/son19a.html). ICML.

*Giới hạn: Báo cáo dựa trên mô tả QTRAN-base v55/v56 do người dùng cung cấp; chưa kiểm tra trực tiếp source code hoặc kết quả Kaggle. Các phân phối, bảng tính loss và epsilon minh họa không phải số liệu thực nghiệm.*
