# Phần mở rộng ST1–ST2 · Lab Day 27

- MSHV: **2A202603762** · Đinh Hoài Nam.
- Tập dữ liệu, split, seed DR và ngân sách giống phần chính. Chỉ dùng train để huấn luyện v1; dùng real validation để chọn α/ngưỡng. Kết quả không phải điểm test độc lập.
- Script không thay đổi pipeline đóng băng hoặc các bằng chứng trong `results/`; đầu ra sinh tự động ở `stretch/outputs/`.

## ST1. Chọn ngưỡng Label Trust từ tập kiểm tay

Chạy `python -m stretch.tune_trust`. Script quét **90 cặp ngưỡng**: IoU từ 0,40 đến 0,80, bước 0,05; verifier score từ 0,35 đến 0,80, bước 0,05; `max_ghosts = 0`.

Chỉ dùng 60 mẫu có `audit_mask` để chọn cặp đạt `clean_precision_kept ≥ 0,98` và giữ nhiều mẫu audit nhất. Khi hoà, ưu tiên IoU rồi score cao hơn để chọn một cấu hình tất định. Nhãn real validation không tham gia chọn ngưỡng Label Trust.

Ngưỡng được chọn: **`min_iou = 0,75`, `min_score = 0,70`**, precision **100%**, giữ **33 mẫu audit**. Ngưỡng mặc định cũng giữ 33 mẫu audit sạch; do đó không có bằng chứng rằng cặp mới tốt hơn cặp mặc định trên tập audit này.

| Chỉ số | Mặc định (0,60; 0,55) | Hiệu chỉnh audit (0,75; 0,70) |
|---|---:|---:|
| Gen qua Label Trust | 412 | 408 |
| Gen sau dedup/decontamination | 316 | 312 |
| Tổng gen + sim thích nghi | 723 | 719 |
| α được chọn | 0,20 | 0,20 |
| Ngưỡng quyết định | 0,45 | 0,45 |
| Recall đêm mưa sau chọn ngưỡng | 100,00% | 100,00% |
| F1 ban ngày sau chọn ngưỡng | 97,52% | 97,52% |
| ECE | 0,060116 | 0,060130 |

**Mức thay đổi Recall đêm mưa: 0 điểm phần trăm.** Cặp ngưỡng mới loại thêm 4 mẫu nhưng không cải thiện các chỉ số quyết định trên gói này. Giữ cấu hình mặc định cho ứng viên chính. Precision trên cùng tập audit dùng để chọn ngưỡng có thể lạc quan; muốn khẳng định tổng quát cần một tập kiểm tay mới độc lập.

Bằng chứng: [st1_trust.json](../stretch/outputs/st1_trust.json), gồm toàn bộ lưới 90 cặp và số đo hai pipeline.

![Đường cong với ngưỡng mặc định và ngưỡng chọn từ audit](../stretch/outputs/st1_trust.png)

## ST2. Hard-mining 50% so với chọn ngẫu nhiên 50%

Chạy `python -m stretch.hard_mining`. Kho sạch gồm **316 mẫu gen + 407 mẫu sim thích nghi = 723 mẫu**. Dùng v1 huấn luyện trên real train để tính `abs(p − 0,5)`, chọn **361 mẫu** gần biên nhất; khi hoà ưu tiên chỉ số nhỏ. Đối chứng lấy đúng 361 mẫu không hoàn lại với seed **42**. Vì 723 là số lẻ, số mẫu giữ là `floor(723/2)`.

Hai cách dùng cùng lưới α và tổng trọng số **684**; so sánh với toàn kho để có mốc tham chiếu. Margin trung bình của random là **0,272726**, của hard-mining là **0,137357**, xác nhận tập hard gần biên hơn.

| α, ngưỡng cố định 0,50 | Random: Recall đêm mưa | Hard: Recall đêm mưa | Random: F1 ban ngày | Hard: F1 ban ngày |
|---|---:|---:|---:|---:|
| 0,00 | 55,00% | 55,00% | 98,90% | 98,90% |
| 0,10 | 90,00% | 86,67% | 98,07% | 97,80% |
| 0,20 | 100,00% | 91,67% | 96,67% | 97,79% |
| 0,30 | 100,00% | 96,67% | 95,53% | 96,94% |
| 0,45 | 100,00% | 98,33% | 93,56% | 94,94% |
| 0,65 | 100,00% | 100,00% | 90,76% | 92,66% |
| 0,85 | 100,00% | 100,00% | 81,36% | 89,71% |

| Kết quả sau chọn α và ngưỡng | Toàn kho | Random 50% | Hard 50% |
|---|---:|---:|---:|
| Số mẫu tổng hợp | 723 | 361 | 361 |
| Số mẫu dương tổng hợp | 365 | 181 | 175 |
| α* | 0,20 | 0,20 | 0,30 |
| Ngưỡng quyết định | 0,45 | 0,50 | 0,45 |
| Recall đêm mưa | 100,00% | 100,00% | 98,33% |
| F1 đêm mưa | 99,17% | 100,00% | 98,33% |
| F1 ban ngày | 97,52% | 96,67% | 96,97% |
| FPR ban ngày | 3,33% | 3,33% | 3,89% |
| ECE | 0,060116 | 0,067106 | 0,048233 |

Hard-mining bảo vệ F1 ban ngày tốt hơn ở phần lớn tỷ lệ trộn cao và có ECE thấp hơn, nhưng **không vượt random về Recall đêm mưa**. Ở α = 0,20, chênh lệch Recall là **−8,33 điểm phần trăm** tại cùng ngưỡng 0,50. Khi chọn α/ngưỡng riêng theo cùng quy tắc, hard-mining vẫn thấp hơn random **1,67 điểm phần trăm**. Có thể tập gần biên làm mất một phần mẫu dễ nhưng đại diện cho miền đêm mưa; số đo này chưa xác định duy nhất nguyên nhân.

Đối chứng random chỉ có một seed và toàn bộ lựa chọn dùng cùng validation; chưa có khoảng tin cậy hay kiểm tra trên tập test mới. Vì thế không thay ứng viên chính bằng random hoặc hard chỉ từ kết quả mở rộng này. Muốn kết luận về phương pháp chọn mẫu cần nhiều seed, nhiều gói dữ liệu và test độc lập.

Bằng chứng: [st2_hard_mining.json](../stretch/outputs/st2_hard_mining.json), lưu cả chỉ số mẫu được chọn để tái lập.

![So sánh toàn kho, random 50% và hard-mining 50%](../stretch/outputs/st2_hard_mining.png)
