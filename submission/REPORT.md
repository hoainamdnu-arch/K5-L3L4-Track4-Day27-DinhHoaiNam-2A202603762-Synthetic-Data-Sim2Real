# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603762
- **Họ và tên:** Đinh Hoài Nam
- **Lớp:** K5 · L3–L4 (theo tên thư mục bài lab)
- **Ngày thực hiện:** 14/12/2026
- **Ngày kiểm tra hồ sơ nộp:** 15/12/2026
- **Môi trường:** Windows, Python 3.13.13; NumPy 2.4.6, Matplotlib 3.11.2, pytest 8.4.2; CPU, không dùng GPU/API.
- **Nguồn số liệu:** gói `data/my_data/` sinh tất định từ MSHV; mọi JSON/PNG trong `results/` do `run.py` sinh, không chỉnh tay.

## 1. Dự đoán

Năm dự đoán dưới đây được ghi trước lần chạy `python run.py all` đầu tiên. CP0 được kiểm tra đạt trước khi chạy thí nghiệm; dự đoán được giữ nguyên để đối chiếu ở mục 6.

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall sẽ tăng giả tạo vì các khung cùng cảnh chia sẻ đặc trưng và xuất hiện ở cả train lẫn val; mô hình được chấm trên cảnh đã thấy. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Dự đoán Recall đêm mưa có thể tăng nhẹ nhưng kém ổn định và kém hơn dữ liệu đã lọc; nhãn sai và lệch miền có thể làm giảm Precision/F1 ban ngày, ngay cả khi Recall ban ngày vẫn cao. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Chỉ có 24 quan sát gốc; nhân trọng số không thêm cảnh độc lập. ESS của riêng 24 mẫu có cùng trọng số 15 vẫn bằng 24, còn ESS toàn tập phải tính theo công thức Kish. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Targeted DR khớp thống kê log thật sẽ tốt hơn: căn chỉnh từng kênh và tỷ lệ dropout thực tế, trong khi nhiễu quá rộng phá tín hiệu phân lớp. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Theo dõi F1, Precision, Recall và FPR của day_clear. Dự đoán F1/Precision có thể giảm và FPR tăng dù Recall vẫn cao; phải bảo vệ cả F1 và Recall so với α = 0. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

Tập thật có 1.296 mẫu: 684 mẫu train và 612 mẫu validation theo `honest_val_mask`. Train chỉ có **12 khung đêm mưa**, còn validation có 120 khung đêm mưa, trong đó 60 mẫu dương. Đây là kích thước thực tế của gói MSHV này; ví dụ 24 khung trong câu hỏi không phải số đo của gói dữ liệu đang chạy.

| Lát cắt / chỉ số | Honest: Recall | Leaky: Recall | Số mẫu honest val |
|---|---:|---:|---:|
| `day_clear` | 99,44% | 97,92% | 360 |
| `day_occluded` | 100,00% | 100,00% | 72 |
| `night_clear` | 93,33% | 100,00% | 60 |
| `night_rain` | **55,00%** | **95,45%** | 120 |
| `overall` | 90,20% | 98,15% | 612 |
| `macro_recall` | 86,94% | 98,34% | — |

`optimism_gap = 0,954545 − 0,55 = +0,404545`, tức **+40,45 điểm phần trăm**. Bản chia honest không có cảnh chung; bản leaky có **216 cảnh chung**, **432/432 khung validation bị rò rỉ (100%)**. Bản chia tự xây dựng bằng `group_scene_split(seed=42)` cũng có 0 cảnh chung.

Điểm overall cao chủ yếu nhờ các nhóm dễ và đông mẫu: 360/612 mẫu validation là ban ngày quang đãng, trong khi mô hình bỏ sót 27/60 mẫu dương đêm mưa. Macro Recall giảm ảnh hưởng của độ lệch kích thước lát cắt, nhưng vẫn cần xem trực tiếp `night_rain`. Chia theo khung cho mô hình thấy các khung cùng cảnh ở train; tương quan cảnh làm validation trở nên quá dễ. Hai bản chia có kích thước và thành phần khác nhau, vì vậy độ chênh là bằng chứng chẩn đoán rò rỉ, không phải ước lượng nhân quả trên hai tập test giống hệt nhau.

Số đo nền đêm mưa 55% và gap 40,45 điểm phần trăm khác khoảng tham chiếu trong README/BENCHMARK. Báo cáo giữ số đo thực tế, không thay bằng số tham chiếu.

Nguồn: [cp1_audit.json](../results/cp1_audit.json).

![Recall theo lát cắt và cách chia tập](../results/fig_cp1_slices.png)

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Chưa tin cậy nhãn và tính độc lập của các mẫu |
| Loại do thiếu vật / lệch hộp / vật ma | 76 / 76 / 76; còn **412** | Giữ 64,375%; clean precision trên tập kiểm tay = **100% (33/33 mẫu được giữ)** |
| Loại do rò rỉ validation | 21; còn 391 | Cosine similarity với real validation ≥ 0,95 |
| Loại do gần trùng nội bộ | 75; còn **316** | So với các mẫu đã giữ, theo thứ tự chỉ số tăng dần |
| Chọn tập giàu thông tin ở CP3 | **140** | Độ bất định cao, quota tối thiểu 40% mỗi lớp khi đủ ứng viên |
| Cỡ mẫu hiệu dụng khi oversample ×15 | **ESS = 215,274021** | **852 lượt danh nghĩa**, thấp hơn cả 684 quan sát gốc vì trọng số rất lệch |

Cổng Label Trust dùng `min_score = 0,55`, `min_iou = 0,60`, `max_ghosts = 0`. Thứ tự loại là thiếu vật → IoU thấp → vật ma, nên mỗi mẫu chỉ vào một nguyên nhân và `412 + 76 + 76 + 76 = 640`. Trên 60 mẫu kiểm tay, `dirty_rejection_recall = 100%`, `residual_noise_rate = 0`. Độ tinh sạch 100% trên tập con không chứng minh toàn bộ 412 mẫu đều sạch; detector độc lập cũng có thể sai.

Sau khử rò rỉ và trùng lặp: `412 − 21 − 75 = 316`. Phải khử rò rỉ trước vì một mẫu nhiễm validation không được trở thành đại diện để loại nhầm mẫu khác. Vector bằng 0 được chuẩn hoá với chặn dưới norm `1e-12`.

Với 672 mẫu thường có trọng số 1 và 12 khung đêm mưa có trọng số 15:

```text
Tổng trọng số = 672 + 12 × 15 = 852
Tổng bình phương trọng số = 672 + 12 × 15² = 3.372
ESS = 852² / 3.372 = 215,274021
```

Nếu có 852 quan sát độc lập trọng số bằng nhau thì ESS bằng 852. Với riêng 12 khung hiếm lặp ×15, ESS vẫn chỉ là 12. Oversampling tăng ảnh hưởng của một số cảnh, không tạo ra thông tin hoặc tình huống độc lập mới.

**Phân biệt hai đầu ra CP3:** `informative_budget_selected = 140` minh hoạ lựa chọn mẫu dưới ngân sách. Pipeline đóng băng ở CP5 dùng **toàn bộ 316 mẫu gen đã làm sạch**, kết hợp 407 mẫu sim đã thích nghi, tổng cộng **723 mẫu tổng hợp**; CP5 không dùng mặt nạ 140 mẫu. Phần mở rộng ST2 khảo sát riêng việc giảm kích thước kho này.

Nguồn: [cp2_label_trust.json](../results/cp2_label_trust.json), [cp3_curation.json](../results/cp3_curation.json).

![Phễu làm sạch và chọn mẫu](../results/fig_cp3_funnel.png)

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Simulator có 420 mẫu. Bước vệ sinh loại **9 mẫu NaN/Inf** trước, sau đó loại **4 mẫu outlier** có trị tuyệt đối đặc trưng > 20; còn **407 mẫu**. Nếu không xử lý, chỉ một NaN/Inf cũng có thể làm hỏng toàn bộ thống kê và quá trình tối ưu.

Ước lượng từ 90 khung đêm mưa thật chưa gán nhãn cho `dropout_p = 0,2625` (**26,25% phần tử**) và `mean_l2_gap = 10,477489`. Đây là dropout ở mức phần tử đặc trưng, không phải 26,25% khung bị mất hoàn toàn.

Targeted DR chuẩn hoá sim theo từng kênh, đưa về mean/std của các phần tử thật còn tín hiệu, thêm jitter ±15% và áp dropout 26,25% với seed 12. Loại số 0 khỏi thống kê active để tránh co phương sai hai lần khi tiếp tục áp dropout. Kênh thật mất toàn bộ tín hiệu dùng mean 0, std 1; std luôn được chặn dưới `1e-6`.

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày | Macro Recall |
|---|---:|---:|---:|---:|
| `real_only` | 55,00% | 99,44% | 98,90% | 86,94% |
| `raw_sim` | 55,00% | 45,00% | 53,11% | 72,64% |
| `wide_dr` | 88,33% | 96,67% | 97,48% | 94,58% |
| `targeted_dr` | **100,00%** | 94,44% | 95,24% | **96,39%** |

Ba cấu hình dùng sim đều có tổng trọng số bằng số mẫu train thật và `α = 0,30`; các số đo dùng ngưỡng 0,50. Raw sim có nhãn sạch nhưng lệch mean/thang đo và thiếu dropout, nên không cứu được đêm mưa và làm hỏng ban ngày. Wide DR (dropout 78%, jitter 340%) cũng cải thiện so với raw, nhưng làm mất quá nhiều tín hiệu nên Recall đêm mưa thấp hơn Targeted DR **11,67 điểm phần trăm**. Targeted DR tăng **45 điểm phần trăm** so với raw sim.

Tuy nhiên, Targeted DR ở CP4 làm Recall ban ngày tụt **5 điểm phần trăm** so với real-only. Vì vậy không thể chọn cấu hình chỉ bằng Recall đêm mưa; CP5 cần tìm tỷ lệ trộn thoả cả hai ràng buộc bảo vệ ban ngày.

Nguồn: [cp4_sim_adapt.json](../results/cp4_sim_adapt.json).

![So sánh bốn cấu hình Sim-to-Real](../results/fig_cp4_sim_dr.png)

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

Tổng ngân sách trọng số luôn bằng **B = 684**. Mỗi mẫu thật nhận trọng số `1 − α`, mỗi mẫu tổng hợp nhận `α × 684 / 723`. Tại `α = 0,20`, tổng trọng số thật là **547,2**, tổng trọng số tổng hợp là **136,8**. Tổng số hàng có thể tăng, nhưng tổng trọng số huấn luyện vẫn giữ nguyên.

Ràng buộc `max_day_drop = 0,04` là **4 điểm phần trăm tuyệt đối**, áp dụng riêng cho cả F1 và Recall ban ngày. Ngưỡng tối thiểu là **F1 ≥ 94,8950%**, **Recall ≥ 95,4444%** so với `α = 0`.

| α | Recall đêm mưa tại ngưỡng 0,50 | F1 ban ngày | Recall ban ngày | Quyết định |
|---|---:|---:|---:|---|
| 0,00 | 55,00% | 98,90% | 99,44% | Hợp lệ, baseline |
| 0,10 | 90,00% | 97,80% | 98,89% | Hợp lệ |
| **0,20** | **98,33%** | **96,95%** | **97,22%** | **Chọn** |
| 0,30 | 100,00% | 95,53% | 95,00% | Loại do Recall; F1 vẫn đạt |
| 0,45 | 100,00% | 93,26% | 92,22% | Loại do cả F1 và Recall |
| 0,65 | 100,00% | 91,62% | 91,11% | Loại do cả F1 và Recall |
| 0,85 | 100,00% | 82,82% | 81,67% | Loại do cả F1 và Recall |

`α* = 0,20` tối đa hoá Recall đêm mưa trong các tỷ lệ hợp lệ. Tổng danh sách bị loại là **[0,30; 0,45; 0,65; 0,85]**, nhưng riêng các tỷ lệ vi phạm **F1** là **[0,45; 0,65; 0,85]**. Trường hợp 0,30 cho thấy không thể chỉ kiểm tra F1. Nếu hoà Recall trong sai số `1e-9`, hàm ưu tiên α nhỏ hơn.

Quét 15 ngưỡng `[0,15; 0,20; …; 0,85]` trên validation thật cho **`calibrated_threshold = 0,45`**, FPR ban ngày **3,33% ≤ 5%**, F1 đêm mưa **99,17%**. ECE xác suất là **0,060116**. Thay đổi ngưỡng quyết định không thay đổi xác suất nên không tự làm giảm ECE; ECE này còn cao hơn baseline **0,034861**.

| Phương án cùng ngân sách | Ngưỡng | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|---:|
| `v1`, α = 0 | 0,50 | 55,00% | 98,90% |
| Oversample thật ×15, chuẩn hoá lại tổng trọng số | 0,50 | 71,67% | 97,22% |
| Gen chưa lọc + sim chưa DR, α = 0,30 | 0,50 | **46,67%** | **79,66%** |
| Đã lọc + Targeted DR, α* = 0,20 | 0,50 | 98,33% | 96,95% |
| **Ứng viên bàn giao `det-v2`** | **0,45** | **100,00%** | **97,52%** |

Sau chọn ngưỡng, ban ngày có Precision **96,72%**, Recall **98,33%**; so với baseline, F1 giảm **1,37 điểm phần trăm** và Recall giảm **1,11 điểm phần trăm**, đều còn trong giới hạn 4 điểm phần trăm. Đêm mưa có TP = 60, FN = 0, FP = 1, Precision **98,36%** và F1 **99,17%**. Recall 100% ở đây chỉ là 60/60 mẫu dương validation, không phải bảo đảm phát hiện hoàn hảo khi triển khai.

**Bẫy tập test có mẫu sinh.** `corrupted_synth_test_recall` tăng từ **88,24% ở α = 0,20** lên **97,39% ở α = 0,85**, trong khi F1 ban ngày thật giảm từ **96,95% xuống 82,82%**. Tập bẫy dùng lại các mẫu trong kho tổng hợp dùng huấn luyện và chỉ một phần nhỏ validation thật, nên vừa lệch phân phối vừa không độc lập với train. Dùng điểm này để phát hành sẽ khuyến khích tăng α quá mức và che khuất lỗi ban ngày.

**Bốn lỗi đã sửa:**

| Lỗi | Vị trí | Hậu quả và cách sửa |
|---|---|---|
| B1 | `starter/audit.py::optimism_gap` | Trừ ngược làm điểm thổi phồng mang dấu âm. Sửa thành `leaky − honest`. |
| B2 | `starter/label_trust.py::box_area` | Hai cạnh âm nhân nhau thành diện tích dương, có thể tạo IoU giả cho hộp rời nhau. Chặn riêng chiều rộng và chiều cao ở 0 trước khi nhân. |
| B3 | `starter/sim_adapt.py::channel_mean_std` | Gộp toàn bộ kênh thành một mean/std, không sửa được lệch từng đặc trưng. Dùng `axis=0`, chặn std ở `1e-6`. |
| B4 | `starter/mixing.py::expected_calibration_error` | Trung bình đều các bin cho bin ít mẫu ảnh hưởng quá lớn. Cộng sai số với trọng số `n_bin / N`. |

**Thử thách mở.** `build_v2_recipe` làm sạch và khử rò rỉ gen; vệ sinh sim; gộp ba bản Targeted DR với các seed cố định; cân bằng tổng trọng số giữa nguồn/lớp; thử các tỷ lệ vừa phải. Chỉ dùng validation thật để chọn F1 đêm mưa, phạt mềm ECE và bảo vệ F1/Recall ban ngày với mức giảm 0,025. Hàm thử cả xác suất gốc và Platt scaling đơn điệu, rồi quét ngưỡng với ràng buộc FPR. Không có hằng số theo MSHV hoặc nhãn test ẩn.

Điểm xem trước phần này là **14,71/15**, tổng máy chấm công khai **69,71/70**. Hai fixture cho kết quả làm tròn: P1 NR F1 0,92, DC F1 0,96, ECE 0,023; P2 NR F1 0,97, DC F1 0,96, ECE 0,017. Điểm này được chọn/đo trên validation công khai, chưa thay cho điểm Release Pack E1–E5. Hàm thử thách mở độc lập với công thức CP5 cố định sinh `candidate_v2.json`.

Nguồn: [cp5_mixing.json](../results/cp5_mixing.json), [candidate_v2.json](../results/candidate_v2.json). Tệp `results/score_public.json` được máy chấm sinh nhưng bị Git bỏ qua theo cấu hình đề bài.

![Đường cong trộn và bẫy test sinh](../results/fig_cp5_mixing.png)

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

| Dự đoán | Đối chiếu kết quả | Giải thích |
|---|---|---|
| 1. Chia theo khung làm điểm tăng giả | Đúng: Recall đêm mưa 55,00% → 95,45%, gap +40,45 điểm phần trăm | 100% khung leaky validation có cảnh trùng train |
| 2. Trộn thẳng có thể tăng nhẹ Recall nhưng gây hại nhóm cũ | **Lệch ở chiều thay đổi Recall đêm mưa:** thực tế giảm 55,00% → 46,67%; đúng ở tác hại ban ngày, F1 98,90% → 79,66% | Đối chứng đồng thời có gen nhiễu nhãn và sim lệch miền; không thể quy toàn bộ mức giảm cho riêng gen |
| 3. Lặp mẫu không tương đương mẫu mới | Đúng: 852 lượt danh nghĩa nhưng ESS 215,27; riêng 12 khung hiếm vẫn ESS 12 | Trọng số lớn làm tăng sự phụ thuộc vào rất ít cảnh; Recall sau oversampling chỉ 71,67% |
| 4. Targeted DR tốt hơn nhiễu quá rộng | Đúng về Recall đêm mưa: 100,00% so với 88,33%; có đánh đổi ở Recall ban ngày 94,44% so với 96,67% | Khớp dropout và thống kê active tốt hơn cho ca hiếm, nhưng vẫn phải giảm tỷ lệ trộn để bảo vệ nhóm cũ |
| 5. α rất cao có thể làm hỏng nhóm ban ngày | Đúng: α = 0,85 làm F1/Recall ban ngày còn 82,82%/81,67% | Trong gói này cả Recall cũng giảm rõ, không chỉ Precision; cần đo nhiều chỉ số thay vì giả định một kiểu hỏng duy nhất |

Đề xuất bàn giao Day 28:

1. Khoá `candidate_v2.json`, MSHV, phiên bản bộ sinh, seed và hash bằng chứng. Giữ baseline v1 để so sánh và quay lui.
2. Thu log thật độc lập theo cảnh, địa điểm và thời gian; tách tập kiểm tra cuối khỏi các cảnh đã dùng chọn α/ngưỡng. Bổ sung nhiều đêm mưa, cường độ mưa, che khuất và loại vật cản.
3. Replay cùng các log cho v1/v2; đo Precision, Recall, F1, FPR và ECE theo lát cắt. Báo khoảng tin cậy/bootstrap theo **cảnh**, tránh coi các khung liền nhau là độc lập. Mẫu dương đêm mưa validation hiện chỉ có 60.
4. Kiểm thử vòng kín các tình huống bỏ sót người/xe đạp, phanh muộn, phanh giả, quỹ đạo né và độ trễ; mở rộng ngoài các vector đặc trưng của bài lab.
5. Chỉ qua cổng phát hành khi hiệu năng nhóm cũ và an toàn vận hành đạt yêu cầu trên test độc lập; triển khai giới hạn, giám sát drift/dropout/báo động giả và chuẩn bị rollback. Kiểm chứng thêm hiệu chuẩn xác suất vì ECE của ứng viên đang cao hơn v1.

Phần mở rộng ST1/ST2 cùng kết quả có thể tái chạy nằm trong [STRETCH.md](STRETCH.md). Trên gói này, chỉnh ngưỡng Label Trust không tăng Recall; hard-mining 50% cũng không vượt chọn ngẫu nhiên 50% về Recall đêm mưa. Kết quả âm được giữ nguyên.

## 7. Kiểm chứng và tái lập

Các lệnh PowerShell dưới đây dùng môi trường đã cài từ `requirements.lock`; đặt UTF-8 để in tiếng Việt và đặt cache Matplotlib trong workspace:

```powershell
$env:PYTHONUTF8 = '1'
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.cache\matplotlib'
.\.venv\Scripts\python.exe run.py preflight
.\.venv\Scripts\python.exe run.py check CP0
.\.venv\Scripts\python.exe run.py test
.\.venv\Scripts\python.exe run.py all
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe -m stretch.tune_trust
.\.venv\Scripts\python.exe -m stretch.hard_mining
.\.venv\Scripts\python.exe run.py submit-check
```

Kết quả kiểm chứng: **25 tests passed**; CP1–CP5 đều `ok`; không có vi phạm hash tệp đóng băng; public score **69,71/70**; bộ hồ sơ cục bộ qua `submit-check`. Phần chính có đủ 7 JSON bắt buộc và 4 PNG, bên cạnh `preflight.json`. Các thí nghiệm mở rộng ghi riêng trong `stretch/outputs/`.

Chưa có Release Pack E1–E5 trong workspace nên chưa đo điểm chính thức của thử thách mở. Bộ hồ sơ nộp bao gồm `MSHV.txt`, `starter/`, `results/`, `submission/` và toàn bộ `stretch/`. Không đưa `.venv/`, `data/my_data/` hoặc `results/score_public.json` vào Git. Thông tin nộp LMS là URL trang chính của fork Public kèm SHA đầy đủ 40 ký tự của commit đã push; việc tạo commit hoặc push chưa đồng nghĩa đã nộp trên LMS. Các số liệu trong báo cáo được làm tròn; JSON giữ 6 chữ số thập phân.
