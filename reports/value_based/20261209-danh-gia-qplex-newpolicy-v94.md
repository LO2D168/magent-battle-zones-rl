# Đánh giá QPLEX-DuelingQ-H50Self50-NewPolicy v94

Ngày 09/12/2026 ICT. Kaggle CLI 2.2.5 tải v94 của `lo2dcoder/value-based-baseline-59ec68`. Kaggle SDK xác nhận đầu ra của ordinal `94` thuộc `scriptVersionId=380209742`. Mã nguồn 22 cell khớp giữa bản CLI, notebook đã chạy tải theo ID và gói LTFF cục bộ. v94 thắng 240/240 trận Task A. Tính theo kill/death, v94 cải thiện 5/6 dòng so với v93 và thấp hơn v71 ở cả 6 dòng. [Kaggle v94](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=380209742) · [Notebook đã chạy](../../local/kaggle-evidence/20261209-lo2dcoder-380209742/executed-380209742.ipynb) · [Kết quả JSON v94](../../local/kaggle-evidence/20261209-lo2dcoder-380209742/94/results_A.json)

## Kiến trúc và dữ liệu huấn luyện

Đối chứng trực tiếp là **QPLEX v71**. So sánh theo nội dung cell cho thấy hai thay đổi ở §4 và §5. §4 đổi tên run. §5 giữ 10 đặc trưng cục bộ và 23 đặc trưng theo hành động của v71, rồi thêm **8 đặc trưng cục bộ và 14 đặc trưng theo hành động** của `LocalTacticalFormationFeatures` (LTFF). Hai phép chiếu khởi tạo bằng 0 thêm `16×8 + 32×14 = 576` trọng số. Các cột mới đi vào trước ReLU, với cùng đầu ra khởi tạo và cùng chuỗi RNG khởi tạo như v71. So với v93, v94 thay nhóm bốn tín hiệu dồn đòn, rủi ro theo HP và hỗ trợ mục tiêu duy nhất bằng LTFF. [Thiết kế LTFF](../../local/versions/QPLEX-NewPolicy/README.md) · [Kaggle v71](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=379080540) · [Kaggle v93](https://www.kaggle.com/code/lo2dcoder/value-based-baseline-59ec68?scriptVersionId=380115434)

LTFF chuyển ba nhóm quan hệ hình học thành tín hiệu cho Q từ từng crop `13×13×7`.

- **Đội hình.** Đo hỗ trợ gần và xa, độ kết cụm và khoảng cách tới đồng minh. Đặc trưng theo hành động đo cả mức tại ô đến và mức thay đổi so với đứng yên.
- **Biên bản đồ.** Nhận vành tường từ kênh 0, ước lượng khoảng trống quanh ô đến và độ phủ quan sát. `known_free` loại tường, ngoài biên đã quan sát và quân địch. Quân đồng minh còn trong chỉ số này vì nó đo khoảng trống theo địa hình và địch. Chỉ số chặn ô đi là đầu vào học được. Logic này dựa vào hình học biên của hai map được phát hành.
- **Rút lui.** So sánh binh lực gần đó theo HP, thay đổi khoảng cách tới địch, mức phơi nhiễm và hỗ trợ ở ô đến. Tích của lợi ích rút lui với mức bất lợi làm rõ ngữ cảnh để mạng học. Tám hành động đánh dùng chung ô đứng yên cho LTFF và dùng bộ Q23 sẵn có cho đặc trưng riêng của từng mục tiêu.

Learner giữ Double DQN, mixer QPLEX theo trạng thái đội, replay GPU `512` transition chung, batch `4`, Adam `2e-4`, target copy sau `150` cập nhật, loss TD + `0,2` risk + `0,5` teacher margin. Agent khi triển khai chọn greedy Q từ quan sát cục bộ, xuất logits `(N,21)`. Mỗi episode train chọn H8 đã ghim hoặc online self-play xác suất `50/50`. H8 còn cung cấp hướng thăm dò và nhãn teacher. Staff Base dùng ở §9. Comment đầu §6 vẫn ghi VDN/QMIX và lịch H8/Random cũ. Cấu hình, bộ lấy mẫu và telemetry xác nhận lịch H8/self-play thực tế. [Notebook v94, §§4–8](../../local/kaggle-evidence/20261209-lo2dcoder-380209742/executed-380209742.ipynb)

## Kết quả Task A trên Kaggle

Seed môi trường bắt đầu tại `20261216`, giới hạn 500 bước. Điểm `/100` dưới đây áp dụng `score_b` của repo lên từng dòng Task A để phân biệt các actor sau khi win rate bão hòa. Điểm tham chiếu bằng `80 × (win + 0,5 × draw) + 0,1 × (kill% − death% + 100)`. `win` và `draw` là tỷ lệ trong `[0,1]`. Staff Base lấy mẫu hành động từ logits, nên các run dùng cùng seed môi trường vẫn có thể khác chuỗi hành động của đối thủ. [Hàm điểm](../../src/battle_rl/evaluation.py) · [JSON v71](../../local/kaggle-evidence/20261207-lo2dcoder/379080540/results_A.json) · [JSON v93](../../local/kaggle-evidence/20261209-lo2dcoder-380115434/380115434/results_A.json) · [JSON QMIX v33](../../local/versions/phase2/track-a/runs/377409821/results_A.json)

| Train → Eval | Đối thủ | v94 thắng | Kill / Death v94 | Bước TB v94 | v94 | v93 | v71 | QMIX v33 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Easy → Easy | Random | 20/20 | 99,81% / 1,36% | 178,60 | 99,8457 | 99,5988 | 99,9753 | 100,0000 |
| Easy → Easy | Staff Base | 20/20 | 99,57% / 56,36% | 157,45 | 94,3210 | 94,1235 | 94,8889 | 94,2222 |
| Hard → Hard | Random | 50/50 | 99,95% / 1,01% | 89,02 | 99,8938 | 99,7580 | 99,9605 | 99,9975 |
| Hard → Hard | Staff Base | 50/50 | 99,88% / 49,19% | 97,42 | 95,0691 | 94,6099 | 95,1778 | 95,2642 |
| Easy → Hard | Random | 50/50 | 99,98% / 0,30% | 103,38 | 99,9679 | 99,4370 | 99,9778 | 99,9951 |
| Easy → Hard | Staff Base | 50/50 | 99,95% / 52,94% | 60,54 | 94,7012 | 94,7556 | 95,1531 | 94,6963 |

- **So với v71.** Cả ba dòng Staff Base giảm `0,5679`, `0,1086`, `0,4519` điểm. Hard → Hard kết thúc sớm hơn 44,98 bước và hạ thêm 0,42 điểm phần trăm quân địch, đồng thời mất thêm 1,51 điểm phần trăm quân nhà. Easy → Hard mất thêm 4,52 điểm phần trăm quân nhà trong khi tốc độ và tỷ lệ hạ quân gần như bằng nhau.
- **So với v93.** Hard → Hard trước Staff Base tăng `0,4593` điểm, chủ yếu nhờ giảm tỷ lệ chết 4,69 điểm phần trăm, với thời lượng tăng từ 58,84 lên 97,42 bước. Easy → Hard trước Staff Base mất thêm 1,16 điểm phần trăm quân nhà và giảm nhẹ `0,0543` điểm, dù kết thúc sớm hơn 97 bước.
- **So với QMIX v33.** Trung bình ba dòng Staff Base gần nhau (`94,6971` và `94,7276`). v94 nhỉnh hơn ở hai dòng, QMIX hơn `0,1951` điểm ở Hard → Hard và mất ít quân hơn ở cả ba dòng Random. QMIX dùng kiến trúc, thời lượng và tỷ lệ tự đấu khác, phù hợp để so sánh các checkpoint đã có.
- **So với VDN V0.** V0 thắng 120/120 trận trước Random và đi `5–4–111` trước Staff Base. v94 thắng 120/120 trước cả hai đối thủ. Giữa V0 và v94 có nhiều thay đổi đồng thời về mạng, mixer, khám phá, teacher và đối thủ train. [Báo cáo VDN V0](../results/20261127-vdn-v0.md)

## Chi phí huấn luyện

Các run QPLEX dùng Tesla T4, seed train `123/456`, ngân sách Easy/Hard `25/35` phút và cùng H8 SHA-256. v94 ghi `3.597,02 s` train và export, dưới giới hạn `3.600 s`. [Telemetry v94](../../local/kaggle-evidence/20261209-lo2dcoder-380209742/94) · [Manifest v71](../../local/kaggle-evidence/20261207-lo2dcoder/379080540/manifest.json) · [Manifest v93](../../local/kaggle-evidence/20261209-lo2dcoder-380115434/380115434/manifest.json)

| Pha | v71 bước / cập nhật | v93 bước / cập nhật | v94 bước / cập nhật | Δ cập nhật v94 / v71 | Δ cập nhật v94 / v93 |
|---|---:|---:|---:|---:|---:|
| Easy | 90.220 / 22.540 | 77.719 / 19.414 | 68.807 / 17.186 | −23,75% | −11,48% |
| Hard | 131.296 / 32.809 | 109.857 / 27.449 | 99.972 / 24.977 | −23,87% | −9,01% |

Chi phí phụ thuộc cả phép tính và quỹ đạo. LTFF thêm vài phép chiếu khoảng cách, reduction trên crop, convolution đo độ cụm và phép tính FP32 ở cả rollout lẫn quá trình tối ưu. Hai run có thể tạo số quân sống và số bước mỗi episode khác nhau, khiến thời gian trên một bước thay đổi. Chẳng hạn, số bước H8 của v94 lần lượt chiếm 42,20% và 53,26% Easy/Hard dù xác suất chọn H8 là 50% theo episode. Điểm Task A đo được ở ngân sách thời gian cố định. Một lần train cho mỗi biến thể và số cập nhật khác nhau vẫn để mở hiệu quả của LTFF ở cùng số bước hoặc của từng nhóm đặc trưng.

## Đối đầu trực tiếp trên CPU

Chạy 120 trận từ các actor đã xuất bằng evaluator trong `starter_kit.ipynb`. Mỗi cặp có 10 seed và đổi màu tại từng seed. Easy dùng `909001–909010`, Hard dùng `910001–910010`, giới hạn 500 bước. Chênh lệch quân sống là quân v94 trừ quân đối thủ khi kết thúc, lấy trung bình qua 20 trận. [Giao thức và từng trận](../../local/kaggle-evidence/20261209-lo2dcoder-380209742/head-to-head.json) · [Hàm đối đầu dùng lại](../../local/kaggle-evidence/20261209-lo2dcoder-380115434/eval_wsl.py)

| Map | Đối thủ | Thắng–Hòa–Thua | v94 cầm đỏ | v94 cầm xanh | Δ quân sống/trận |
|---|---|---:|---:|---:|---:|
| Easy | QPLEX v71 | 2–0–18 | 0–0–10 | 2–0–8 | −10,10 |
| Easy | QPLEX v93 | 15–2–3 | 5–2–3 | 10–0–0 | +8,10 |
| Hard | QPLEX v71 | 10–0–10 | 0–0–10 | 10–0–0 | −0,95 |
| Hard | QPLEX v93 | 10–1–9 | 0–1–9 | 10–0–0 | +2,50 |
| Hard | QMIX v33 | 9–1–10 | 0–0–10 | 9–1–0 | −1,15 |
| Hard | H8 đã ghim | 11–0–9 | 1–0–9 | 10–0–0 | −0,15 |

Easy phân biệt rõ ba bản. v94 hơn v93 với cả hai màu, nhưng v71 thắng v94 8/10 ngay cả khi v94 cầm xanh. Trên Hard, phía xanh thắng 77/80 trận. Các tỷ số tổng gần 10–10 cần đọc cùng kết quả theo màu và quân sống. Ví dụ trước v71, mỗi màu thắng cả 10 trận và v71 còn nhiều hơn trung bình 0,95 quân. Trước H8, hơn hai trận thắng đi cùng chênh lệch −0,15 quân. Đây là kiểm tra các checkpoint cụ thể trên bộ seed này. [Dữ liệu đối đầu](../../local/kaggle-evidence/20261209-lo2dcoder-380209742/head-to-head.json)

## Đánh giá

Trong ngân sách 60 phút, v94 là bước cải thiện so với v93 trên hầu hết các dòng Task A và ở đối đầu Easy. v71 có bằng chứng mạnh hơn để chốt trong họ QPLEX, nhờ điểm cao hơn cả sáu dòng và thắng rõ ở Easy. Chi phí của v94 đi cùng mức giảm khoảng 24% số cập nhật so với v71. Trên Hard, khoảng cách điểm Staff Base giữa v94 và v71 chỉ `0,1086` và đối đầu có tỷ số `10–0–10` với lợi thế màu lớn. Kết quả hiện tại hỗ trợ kết luận về checkpoint dưới ngân sách thời gian cố định. Thiếu checkpoint cùng số cập nhật và nhiều seed huấn luyện để kết luận về hiệu quả riêng của LTFF.

## Xác minh

Các lệnh tải bản cố định và kiểm tra cell được chạy thành công.

```powershell
kaggle kernels pull lo2dcoder/value-based-baseline-59ec68/94 -m -p local/kaggle-evidence/20261209-lo2dcoder-380209742/cli-latest
kaggle kernels output lo2dcoder/value-based-baseline-59ec68/94 -q --file-pattern '(^results_A[.]json$|_training[.]json$|_(easy|hard)[.]pt$)' -p local/kaggle-evidence/20261209-lo2dcoder-380209742/94
python -m unittest discover -s tests -p test_kaggle_cells.py -v
```

Hai test repo đều pass. Kiểm tra chỉ đọc qua `python -X utf8 -B -` xác nhận nội dung 22 cell, biên dịch 11 code cell, đối chiếu sáu dòng JSON với output notebook, tính lại điểm bằng `score_b`, xác nhận hash tám actor và tính lại W/D/L, số quân sống và fixture của 120 trận từ log. Notebook thực thi có SHA-256 `3cf05316c091388407d6907fbf0587ff054cd1e1a16768aa5007ed3012e2434c`. `wsl -d Ubuntu-22.04 --cd /mnt/c/RL_BTL/magent-battle-zones-rl -- env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/lo2d/.venvs/rl-btl/bin/python -B -` chạy đối đầu qua `_run_h2h_game_starter` và reload actor ở batch `1/7/81`, cho logits hữu hạn đúng shape ở mọi batch. [Actor smoke và SHA-256](../../local/kaggle-evidence/20261209-lo2dcoder-380209742/actor-smoke.json)
