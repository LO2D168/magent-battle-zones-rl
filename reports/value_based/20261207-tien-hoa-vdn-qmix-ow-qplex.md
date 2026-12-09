# Tiến hóa của bốn họ thuật toán value-based trong Battle Zones

**VDN, QMIX, OW-QMIX và QPLEX · Báo cáo kỹ thuật · 07/12/2026**

## 1. Cây phát triển và bài toán chung

Battle Zones đặt tối đa 81 tác tử trong mỗi đội. Một mạng Q dùng chung tham số nhận vùng quan sát cục bộ `13 × 13 × 7` của từng tác tử và xuất giá trị cho 21 hành động. Khi huấn luyện, bộ học có thể dùng dữ liệu của cả đội, mặt nạ quân sống và trạng thái toàn bản đồ. Khi chạy, mỗi tác tử chọn hành động từ đầu ra của mạng cục bộ. Đây là cách áp dụng **huấn luyện tập trung, thực thi phân tán** (CTDE). [Cây thiết kế V5, §1–2](../../local/battle_zones_algorithm_evolution_v5.md) · [Mã actor VDN-H8](../../worktrees/remove-fixed/notebooks/submission/versions/source/VDN-H8/cell_11_network.py)

Trong cây dưới đây, mũi tên biểu thị quan hệ kế thừa **thiết kế hoặc mã triển khai**. `VDN-H8-S` và `QMIX-H8` là hai con trực tiếp của `VDN-H8`. `QMIX-H8-V2-PE`, `OW-QMIX-H8-V0` và `QPLEX-base` là ba nhánh song song từ `QMIX-H8`. Theo registry, `V2-PE` kế thừa thiết kế `V2`, còn `QPLEX-base` kết hợp thiết kế QPLEX của bài báo với actor của `QMIX-H8`. Một bản dùng để đối chứng có thể khác với cha trực tiếp. Ví dụ, đối chứng của `QMIX-H8` là `VDN-H8-S` cùng lịch huấn luyện. [Cây phiên bản](../../local/value-issues/CAY-WORKFLOW.md) · [Registry](../../worktrees/remove-fixed/notebooks/submission/versions/registry.json) · [Các nhánh OW và QPLEX](../../worktrees/ow-qmix-variants/notebooks/submission/versions/README.md)

```text
V5a → VDN-H8
      ├─ VDN-H8-Survival
      ├─ VDN-H8-S
      │  ├─ VDN-H8-S-V7 ────────────────┐
      │  ├─ VDN-H8-S1 ───────────────→ VDN-H8-S2 (S1 + V7)
      │  ├─ VDN-H8-S-H50
      │  ├─ VDN-H8-S-N3-H50Self
      │  ├─ VDN-H8-S-Rejoin-H50Self
      │  └─ VDN-H8-S-PELinear
      └─ QMIX-H8
         ├─ QMIX-H8-V2-PE
         ├─ OW-QMIX-H8-V0
         │  ├─ OW-QMIX-H8-EMA
         │  ├─ OW-QMIX-H8-DuelingQ
         │  └─ OW-QMIX-H8-ContextMixer
         └─ QPLEX-base
            ├─ QPLEX-EMA
            ├─ QPLEX-DuelingQ
            └─ QPLEX-ActionHeads
```

Gọi $o_i$ là quan sát cục bộ, $a_i$ là hành động, $s$ là trạng thái chung, $m_i$ là mặt nạ sống, $N=81$ là số slot cố định và $q_i=Q_i(o_i,a_i)$. Bài báo gốc thường viết lịch sử quan sát–hành động riêng của tác tử thay cho $o_i$. Nguyên lý **Individual–Global–Max** (IGM) đòi hỏi các lựa chọn greedy cục bộ ghép lại thành một lựa chọn chung tối ưu theo hàm giá trị đội. Trong cập nhật Double DQN, mạng online chọn $a'_{g,i}=\arg\max_{a'_i}Q_i(o'_i,a'_i)$, còn mạng đích đánh giá tổ hợp đã chọn. Công thức TD dùng chung trong các bản gốc của dự án có dạng $y=r_{\rm team}+\gamma(1-d)Q_{\rm tot}^{-}(s',\mathbf a'_g)$, với $d$ là cờ dừng bootstrap cấp đội. OW thay hàm đánh giá ở vế phải bằng critic phụ. [Double DQN [5]](https://arxiv.org/abs/1509.06461) · [QMIX, §4 [2]](https://proceedings.mlr.press/v80/rashid18a/rashid18a.pdf#page=4) · [QPLEX, §2–3 [4]](https://arxiv.org/pdf/2008.01062)

## 2. Họ VDN · Từ giá trị cá nhân tới giá trị của đội

### `V5a → VDN-H8`

H8 là bot luật của nhóm, chấm điểm hành động cục bộ theo các tín hiệu như hỗ trợ đồng đội, nguy cơ và cơ hội hồi phục. V5a học TD theo từng tác tử và dùng nhãn H8 để tạo biên giữa hành động được bot đề xuất và các hành động cạnh tranh. Cạnh sang VDN-H8 chuyển sang lưu replay theo **bước của cả đội** để các quan sát, hành động và phần thưởng thuộc cùng một thời điểm. VDN gốc học từ phần thưởng đội bằng tổng $Q_{\rm tot}=\sum_i q_i$. Battle Zones dùng tổng có mặt nạ và chia cho số slot cố định, tức $Q_{\rm tot}=N^{-1}\sum_i m_i q_i$. Phần thưởng đội trong mã cũng được chia cho số slot. Sai số TD đội truyền qua phép cộng về mạng Q dùng chung. Với cấu hình gốc, tổng loss là TD đội dùng Smooth L1, cộng loss dự đoán thay đổi rủi ro với hệ số 0,2 và loss biên H8 với hệ số 0,5. H8 còn hướng dẫn một phần lượt khám phá trong lúc thu replay. Khi xuất actor, hành động được chọn từ Q cục bộ. [VDN, §2 [1]](https://aamas.csc.liv.ac.uk/Proceedings/aamas2018/pdfs/p2085.pdf#page=2) · [DQfD [7]](https://research.google/pubs/deep-q-learning-from-demonstrations/) · [Thiết kế H8, §3](../../local/battle_zones_algorithm_evolution_v5.md) · [Mã huấn luyện VDN-H8](../../worktrees/remove-fixed/notebooks/submission/versions/source/VDN-H8/cell_13_learning.py)

Ở một trạng thái cố định, tác tử sống đóng góp vào tổng với cùng hệ số $1/N$. Tổng đạt cực đại khi từng $q_i$ đạt cực đại, nên có thể chọn action riêng. Giới hạn của phép cộng là mức thay đổi $Q_{\rm tot}$ khi một tác tử đổi hành động chỉ phụ thuộc vào chênh lệch hai giá trị Q của chính tác tử đó. Sự phụ thuộc vào đội hình chung cần một cách trộn linh hoạt hơn. [VDN [1]](https://aamas.csc.liv.ac.uk/Proceedings/aamas2018/pdfs/p2085.pdf) · [QMIX [2]](https://proceedings.mlr.press/v80/rashid18a.html)

### `VDN-H8 → VDN-H8-S` và các nhánh con

`VDN-H8-S` thêm giá trị nền $b(s,c)$ vào tổng VDN ở cả mạng online và mạng đích. Ngữ cảnh $c$ gồm thống kê cấp đội và thời gian. Đầu ra của nhánh này khởi tạo bằng 0 để bắt đầu với giá trị đội của cha. Sau khi học, $b(s,c)$ có thể biểu diễn mức thuận lợi của bản đồ hoặc tình hình chung. Vì cùng một giá trị nền được cộng cho mọi hành động ở trạng thái cố định, thứ tự hành động theo phép trộn vẫn do các Q cục bộ quyết định. [QMIX mở rộng, thí nghiệm VDN-S [6]](https://jmlr.org/papers/v21/20-081.html) · [Mã VDN-H8-S](../../worktrees/remove-fixed/notebooks/submission/versions/source/VDN-H8-S/cell_11_network.py)

| Cạnh cha → con | Bước thay đổi và lý do |
| --- | --- |
| `VDN-H8 → VDN-H8-Survival` | Thêm mặt nạ hành động theo tình trạng cục bộ và tăng phạt khi mất quân. Nhánh kiểm tra mức độ hữu ích của việc ưu tiên sống sót ở cả khâu chọn hành động và tín hiệu học. |
| `VDN-H8-S → VDN-H8-S-V7` | Thêm đầu Double DQN cá nhân trên bộ mã hóa chung. Loss TD cá nhân có trọng số 0,5, bổ sung tín hiệu trực tiếp cho từng tác tử bên cạnh TD đội. |
| `VDN-H8-S → VDN-H8-S-H50` | Đổi lịch đối thủ sang 50% H8 và 50% Random theo episode. Đây là thí nghiệm về dữ liệu huấn luyện. |
| `VDN-H8-S → VDN-H8-S-N3-H50Self` | Dùng tối đa ba phần thưởng đội đã chiết khấu rồi bootstrap từ cuối đoạn bằng Double VDN-S. Phần thưởng tới sau có thể truyền về hành động sớm hơn. Đối chứng dùng cùng lịch HT50Self. [Rainbow, phương trình (2) [8]](https://ojs.aaai.org/index.php/AAAI/article/view/11796) |
| `VDN-H8-S → VDN-H8-S-Rejoin-H50Self` | Thêm năm đặc trưng tại ô đích của hành động để mô tả cơ hội hồi phục, vùng xanh và tái nhập với đồng đội sẵn sàng. Một nhánh hiệu chỉnh Q khởi tạo bằng 0 học từ các đặc trưng này. |
| `VDN-H8-S → VDN-H8-S-PELinear` | Thêm trọng số dương $w_i$ theo quan sát trước hành động và ngữ cảnh. Công thức thành $b(s,c)+N^{-1}\sum_i m_i w_i q_i$. Hàm tạo trọng số dùng chung giữa các slot và khởi tạo $w_i=1$. Mixer có thể tăng tín hiệu cho tác tử phù hợp với tình huống. [Qatten [9]](https://arxiv.org/abs/2002.03939) · [Deep Sets [10]](https://papers.neurips.cc/paper/6931-deep-sets.pdf) |
| `VDN-H8-S → VDN-H8-S1`, rồi `S1 + V7 → S2` | S1 đưa mặt nạ hành động và phạt mất quân của Survival lên nền VDN-S. S2 kết hợp S1 với đầu TD cá nhân của V7. Cây ghi nhánh S1/S2 đã dừng sau sàng lọc. |

[Chi tiết và đối chứng từng cạnh VDN](../../worktrees/remove-fixed/notebooks/submission/versions/registry.json) · [Mã PELinear](../../worktrees/remove-fixed/notebooks/submission/versions/source/VDN-H8-S-PELinear/build.py)

## 3. Họ QMIX · Thay phép cộng bằng mixer đơn điệu phụ thuộc trạng thái

### `VDN-H8 → QMIX-H8`

QMIX giữ các utility cục bộ và học một hàm trộn phi tuyến $Q_{\rm tot}=f_s(q_1,\ldots,q_N)$ với $\partial Q_{\rm tot}/\partial q_i\geq0$. Hypernetwork đọc trạng thái chung để sinh trọng số của mixer. Bản Battle Zones mã hóa bản đồ và ngữ cảnh, dùng `softplus` để sinh hai ma trận trọng số dương, dùng ELU ở tầng ẩn và áp mặt nạ sống trước khi trộn. Vì mỗi $q_i$ tăng thì $Q_{\rm tot}$ không giảm, ghép argmax cục bộ vẫn cho một cực đại đội. So với VDN, độ nhạy của giá trị đội đối với mỗi tác tử có thể thay đổi theo trạng thái và các utility khác. Khi một tác tử phải đảo thứ tự ưu tiên giữa hai hành động chỉ vì đồng đội đổi hành động, tính đơn điệu giới hạn khả năng khớp đầy đủ bảng Q chung. [QMIX, §4, phương trình (4)–(6) [2]](https://proceedings.mlr.press/v80/rashid18a/rashid18a.pdf#page=4) · [Mixer QMIX-H8](../../worktrees/remove-fixed/notebooks/submission/versions/source/QMIX-H8/cell_11_network.py)

### `QMIX-H8 → QMIX-H8-V2-PE`

Hypernetwork của cha sinh các hàng $W_{1,i}$ theo chỉ số slot, trong khi cùng một slot có thể chứa tác tử ở hoàn cảnh khác nhau giữa các trận. V2-PE sinh mỗi hàng bằng cùng một hàm có trọng số dương, nhận mã hóa toàn cục, thời gian còn lại và đặc trưng quan sát cục bộ trước hành động. Khi hoán vị đồng thời Q, quan sát và mặt nạ, các hàng trọng số hoán vị tương ứng và đầu ra đội giữ nguyên. Cách này đưa ngữ cảnh tác tử vào mixer phi tuyến. `VDN-H8-S-PELinear` áp dụng ý tưởng tương tự ở nhánh VDN bằng tổng có trọng số. [Mã V2-PE](../../worktrees/remove-fixed/notebooks/submission/versions/source/V2-PE/context_mixer.py) · [Qatten [9]](https://arxiv.org/abs/2002.03939) · [Deep Sets [10]](https://papers.neurips.cc/paper/6931-deep-sets.pdf)

## 4. Họ OW · Đổi cách học từ sai số TD của QMIX

### `QMIX-H8 → OW-QMIX-H8-V0`

Trong phân tích của Weighted QMIX, nếu phép chiếu dùng bình phương sai số với trọng số đều, mô hình đơn điệu có thể khớp nhiều hành động chung kém và làm sai thứ hạng của hành động tốt nhất. **Optimistically Weighted QMIX (OW-QMIX)** vẫn lấy hành động greedy từ actor cục bộ, rồi dùng một critic tập trung riêng để ước lượng giá trị hành động đó. Trong dự án, critic có mạng cục bộ và bộ mã hóa trạng thái riêng, dùng MLP trộn các giá trị đã chọn với trọng số tự do. [Weighted QMIX, §4–5 [3]](https://proceedings.neurips.cc/paper_files/paper/2020/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf#page=6) · [Critic của dự án](../../worktrees/ow-qmix-variants/notebooks/submission/versions/source/OW-QMIX-H8-V0/critic.py)

Với $C$ là critic tập trung và $Q_{\rm mix}$ là đầu ra mixer đơn điệu, mỗi bước cập nhật gồm ba thao tác.

1. Dùng actor online lấy $\mathbf a'_g$. Tính mục tiêu đã tách gradient $y=r_{\rm team}+\gamma(1-d)C^{-}(s',\mathbf a'_g)$, trong đó đã lược bỏ ký hiệu quan sát và mặt nạ tương ứng.
2. Học mixer theo $L_{\rm OW}=\mathbb E[w(Q_{\rm mix}-y)^2]$. Mẫu có $Q_{\rm mix}<y$ nhận $w=1$, các mẫu còn lại nhận $w=\alpha$. Bản V0 dùng $\alpha=0{,}1$. Như vậy, một sai số theo hướng đánh giá thấp có lực cập nhật lớn hơn một sai số cùng độ lớn theo hướng đánh giá cao.
3. Học critic song song theo $L_C=\mathbb E[(C-y)^2]$, dùng hệ số 1 trong tổng loss của bản V0. Các loss rủi ro và biên H8 vẫn tham gia cập nhật actor. Khi thực thi, actor cục bộ cung cấp toàn bộ điểm hành động.

Định lý của bài báo về khôi phục hành động cực đại xét phép chiếu lý tưởng với $\alpha$ đủ nhỏ. Trong notebook, hiệu quả của trọng số và critic phụ thuộc vào dữ liệu replay, độ chính xác của mục tiêu và thời gian huấn luyện. [Weighted QMIX, định lý 2 và §5 [3]](https://proceedings.neurips.cc/paper_files/paper/2020/file/73a427badebe0e32caa2e1fc7530b7f3-Paper.pdf) · [Loss và mục tiêu của V0](../../worktrees/ow-qmix-variants/notebooks/submission/versions/source/OW-QMIX-H8-V0/objective.py) · [Cấu hình V0](../../worktrees/ow-qmix-variants/notebooks/submission/versions/source/OW-QMIX-H8-V0/build.py)

| Cạnh từ `OW-QMIX-H8-V0` | Bước thay đổi và mục tiêu |
| --- | --- |
| `→ OW-QMIX-H8-EMA` | Thay sao chép cứng định kỳ bằng $\theta^-\leftarrow(1-\tau)\theta^-+\tau\theta$, với $\tau=2/151$ để khớp độ trễ trung bình của chu kỳ 150 cập nhật. Áp dụng cho mạng Q cục bộ, mixer và critic tập trung để làm mượt mục tiêu TD. [Cập nhật đích mềm [11]](https://arxiv.org/abs/1509.02971) |
| `→ OW-QMIX-H8-DuelingQ` | Tách đầu Q của actor thành $V(o)+A(o,a)-\operatorname{mean}_{a'}A(o,a')$. Khởi tạo để tái tạo Q đầu ra của cha. Nhánh này thử học riêng giá trị của tình huống và chênh lệch giữa các hành động. Critic tập trung vẫn dùng kiến trúc gốc. [Dueling DQN [12]](https://proceedings.mlr.press/v48/wangf16.html) |
| `→ OW-QMIX-H8-ContextMixer` | Tính cổng ngữ cảnh trước hành động $g_i=0{,}5+\sigma(z_i)$ và chuẩn hóa theo trung bình trên quân sống. Sau đó nhân mỗi hàng $W_{1,i}$ theo slot của mixer gốc với cổng đã chuẩn hóa. Cách này điều chỉnh trọng số tương đối giữa các tác tử, đồng thời giữ tính đơn điệu. [Mã biến thể OW](../../worktrees/ow-qmix-variants/notebooks/submission/versions/source/OW-QMIX-H8-V0/build_variants.py) |

## 5. Họ QPLEX · Đổi cách biểu diễn giá trị đội bằng advantage

### `QMIX-H8 → QPLEX-base`

QPLEX bắt đầu từ $V_i=\max_{a_i}Q_i(o_i,a_i)$ và $A_i=Q_i(o_i,a_i)-V_i\leq0$. Bài gốc biến đổi mỗi thành phần bằng hệ số dương phụ thuộc ngữ cảnh, rồi cộng các giá trị nền và trộn các advantage với trọng số dương $\lambda_i$ phụ thuộc tổ hợp hành động của cả đội. Vì mọi $A_i\leq0$ và $\lambda_i>0$, tổng advantage đội đạt 0 đúng khi mọi tác tử chọn một hành động greedy. Do đó tập cực đại đội là tích của các tập cực đại cục bộ. Bài gốc chứng minh tính đầy đủ biểu diễn trong lớp hàm thỏa IGM dưới giả định năng lực xấp xỉ phù hợp. [QPLEX, §3.2, phương trình (7)–(11) và mệnh đề 2 [4]](https://arxiv.org/pdf/2008.01062)

`QPLEX-base` dùng cùng actor cục bộ của QMIX-H8 và triển khai biến thể có phép gộp trung bình trên quân sống. Cụ thể, mixer học

$$Q_{\rm tot}=b(s,c)+\frac{1}{N}\sum_i m_i V_i+\frac{1}{N}\sum_i m_i\lambda_i(s,c,\mathbf a)A_i.$$

Mỗi trọng số dùng embedding hành động đã chọn của tác tử, embedding trung bình các hành động đã chọn của quân sống và mã hóa trạng thái. Đầu `softplus + 10⁻⁴` giữ các trọng số dương. Giá trị nền khởi tạo bằng 0 và trọng số khởi tạo bằng 1, nên đầu ra mixer lúc đầu bằng VDN có mặt nạ. Mixer trả 0 khi toàn bộ slot bị che. Bộ học dùng Double TD và Smooth L1 kế thừa từ QMIX-H8. Lập luận bằng dấu của advantage áp dụng trực tiếp cho cấu trúc này. Khả năng biểu diễn của mixer thực tế còn phụ thuộc vào thông tin được giữ lại qua phép gộp và dung lượng mạng. [Mã mixer QPLEX-base](../../worktrees/value-qplex-source/notebooks/submission/versions/source/QPLEX-base/mixer.py) · [Mã ghép learner](../../worktrees/value-qplex-source/notebooks/submission/versions/source/QPLEX-base/build.py)

**Ví dụ minh họa.** Hai tác tử có thể chọn A hoặc B. Giả sử giá trị chung của AA, AB, BA và BB lần lượt là 8, −12, −12 và 6. Nếu đồng đội chọn A thì A tốt hơn B. Nếu đồng đội chọn B thì B tốt hơn A. Mixer QMIX đơn điệu gặp giới hạn khi khớp đủ cả bốn giá trị bằng một thứ tự Q cục bộ cố định. Dùng phép tổng của QPLEX gốc, lấy $V_1=V_2=4$, $A_i(A)=0$, $A_i(B)=-1$. Trọng số 20 cho tác tử chọn B ở AB hoặc BA và trọng số 1 cho cả hai ở BB tái tạo đủ bốn giá trị. AA vẫn là lựa chọn greedy của cả hai. Các trọng số trong ví dụ nhân **advantage trong hàm Q**, còn trọng số OW ở §4 nhân **sai số TD bình phương trong loss**.

| Cạnh từ `QPLEX-base` | Bước thay đổi và mục tiêu |
| --- | --- |
| `→ QPLEX-EMA` | Thay sao chép cứng bằng EMA cho mạng Q cục bộ và mixer, với $\tau=2/(K+1)$ cho chu kỳ sao chép cũ $K$. Mục tiêu là giảm các bước nhảy của giá trị bootstrap. [Cập nhật đích mềm [11]](https://arxiv.org/abs/1509.02971) |
| `→ QPLEX-DuelingQ` | Học đầu giá trị quan sát riêng trên actor và trừ trung bình các điểm hành động, đồng thời khởi tạo theo Base. Đây là thay đổi **bên trong mạng Q cục bộ**. Mixer vẫn tính $A_i=Q_i-\max Q_i$ từ đầu ra Q để duy trì IGM. [Dueling DQN [12]](https://proceedings.mlr.press/v48/wangf16.html) |
| `→ QPLEX-ActionHeads` | Thay một đầu dự đoán $\lambda_i$ bằng bốn đầu dương phụ thuộc hành động. Một cổng softmax chỉ nhận trạng thái hợp bốn đầu thành trọng số cuối. Hỗn hợp vẫn dương và có thể học các cách phân bổ trọng số khác nhau theo tình huống. |

[Mã ba biến thể QPLEX](../../worktrees/value-qplex-source/notebooks/submission/versions/source/QPLEX-base/build_variants.py)

## 6. Bằng chứng theo từng cạnh

`H100` dùng H8 trong mọi episode. `HT50Self`, còn được gọi là `H50Self` trong nhánh QPLEX, dùng 50% H8, 30% self-play và 20% Random. `H50Self50` dùng 50% H8 và 50% self-play. Các lịch mô tả **đối thủ huấn luyện**. Staff Base được dùng để đánh giá. Đối chiếu một cạnh cần ghép đúng lịch, thời lượng Easy/Hard, phần cứng và seed. Số phiên bản Kaggle ghi lần chạy, còn cạnh trong cây ghi thay đổi thiết kế. [Cấu hình lịch đối thủ](../../worktrees/remove-fixed/notebooks/submission/versions/README.md)

| Cạnh | Bằng chứng hiện có và cách đọc |
| --- | --- |
| `VDN-H8 → VDN-H8-S`; `VDN-H8 → QMIX-H8` | Các mốc v11, v15 và v17 có bằng chứng thực nghiệm. Các cặp VDN-H8-S v30/v31/v34 và QMIX-H8 v32/v33/v35 ghép theo ba lịch H100, HT50Self và H50Self50. [Danh mục run](../../worktrees/remove-fixed/notebooks/submission/versions/README.md) |
| `QMIX-H8 → V2-PE` và `QMIX-H8 → OW-V0` | Kết quả sàng lọc theo lịch cho cả mức tăng và mức giảm. Ví dụ, trung bình hai hàng Staff cùng map của V2-PE H50Self50 v49 cao hơn QMIX v35 **0,8377 điểm**, còn OW H50Self50 v53 thấp hơn cùng mốc **0,9333 điểm**. Mỗi cấu hình có một seed train mỗi setting. [Cây kết quả v47–v53](../../local/value-issues/CAY-WORKFLOW.md) |
| `OW-V0 → EMA / DuelingQ / ContextMixer` | Hồ sơ ngày 07/12 ghi tám lượt hậu duệ hoàn tất ở **25/35 phút** Easy/Hard. Các mốc OW-V0 lịch sử dùng **25/30**, vì vậy chênh lệch điểm Hard bao gồm cả chênh lệch ngân sách. [Kiểm tra các lượt OW](../../local/kaggle-evidence/20261207-argebmunt/ow-refresh/evaluation.md) |
| `QMIX-H8 → QPLEX-base`; `QPLEX-base → EMA / ActionHeads` | Base v58–v60 đã chạy **25/35 phút**. Đối chứng QMIX-H8 lịch sử trong manifest dùng **25/30**. Các bản EMA v64, v66, v69 có lượt hoàn tất **25/30**. ActionHeads có kiểm thử đơn vị trong registry, và ba liên kết Kaggle của đợt kiểm tra ngày 07/12 trả HTTP 403. [Manifest Base v58](../../worktrees/remove-fixed/runs/20261205-qplex-base-h50self-v58/manifest.json) · [Đối chiếu EMA](../../local/kaggle-evidence/20261207-lo2dcoder/evaluation.md) · [Hồ sơ kiểm tra ActionHeads](../../local/kaggle-evidence/20261207-argebmunt/evaluation.md) |
| `QPLEX-base → QPLEX-DuelingQ` | v71–v73 có đối chứng Base cùng lịch và **25/35 phút**. Chênh lệch Staff Hard→Hard lần lượt là **+0,2370** (H50Self50), **−0,5086** (H100) và **+0,2864** (H50Self), trên thang 100. Kết quả cho thấy tác động thay đổi theo lịch trong đợt sàng lọc một seed train mỗi setting. [So sánh v71–v73](../../local/kaggle-evidence/20261207-lo2dcoder/evaluation.md) |

Các số liệu Staff ở trên phục vụ sàng lọc thuật toán. Điểm Subtask B chính thức tính trên danh sách đối thủ của đề. [Quy trình chấm và xác nhận](../../worktrees/remove-fixed/docs/VERSION_WORKFLOW.md#experimental-scoring)

## 7. Tài liệu tham khảo

1. P. Sunehag và cộng sự, “Value-Decomposition Networks for Cooperative Multi-Agent Learning Based on Team Reward,” *AAMAS*, tr. 2085–2087, 2018. [Kỷ yếu AAMAS](https://aamas.csc.liv.ac.uk/Proceedings/aamas2018/pdfs/p2085.pdf)
2. T. Rashid và cộng sự, “QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning,” *ICML*, PMLR 80, tr. 4295–4304, 2018. [Kỷ yếu ICML](https://proceedings.mlr.press/v80/rashid18a.html)
3. T. Rashid, G. Farquhar, B. Peng và S. Whiteson, “Weighted QMIX: Expanding Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning,” *NeurIPS*, tập 33, 2020. [Kỷ yếu NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/73a427badebe0e32caa2e1fc7530b7f3-Abstract.html)
4. J. Wang, Z. Ren, T. Liu, Y. Yu và C. Zhang, “QPLEX: Duplex Dueling Multi-Agent Q-Learning,” *ICLR*, 2021. [Bản công bố ICLR](https://openreview.net/forum?id=Rcmk0xxIQV) · [Bản toàn văn của tác giả](https://arxiv.org/abs/2008.01062)
5. H. van Hasselt, A. Guez và D. Silver, “Deep Reinforcement Learning with Double Q-Learning,” *AAAI*, 2016. [Bản toàn văn của tác giả](https://arxiv.org/abs/1509.06461)
6. T. Rashid và cộng sự, “Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning,” *JMLR*, 21(178), tr. 1–51, 2020. [Bản tạp chí có thí nghiệm VDN-S](https://jmlr.org/papers/v21/20-081.html)
7. T. Hester và cộng sự, “Deep Q-learning from Demonstrations,” *AAAI*, 2018. [Trang công bố của nhóm tác giả](https://research.google/pubs/deep-q-learning-from-demonstrations/)
8. M. Hessel và cộng sự, “Rainbow: Combining Improvements in Deep Reinforcement Learning,” *AAAI*, 2018. [Bài báo trong kỷ yếu AAAI](https://cdn.aaai.org/ojs/11796/11796-13-15324-1-2-20201228.pdf)
9. Y. Yang và cộng sự, “Qatten: A General Framework for Cooperative Multiagent Reinforcement Learning,” arXiv:2002.03939, 2020. [Bản tiền ấn phẩm của tác giả](https://arxiv.org/abs/2002.03939)
10. M. Zaheer và cộng sự, “Deep Sets,” *NeurIPS*, 2017. [Bài báo trong kỷ yếu](https://papers.neurips.cc/paper/6931-deep-sets.pdf)
11. T. P. Lillicrap và cộng sự, “Continuous Control with Deep Reinforcement Learning,” *ICLR*, 2016. [Bản toàn văn của tác giả](https://arxiv.org/abs/1509.02971)
12. Z. Wang và cộng sự, “Dueling Network Architectures for Deep Reinforcement Learning,” *ICML*, PMLR 48, tr. 1995–2003, 2016. [Kỷ yếu ICML](https://proceedings.mlr.press/v48/wangf16.html)
