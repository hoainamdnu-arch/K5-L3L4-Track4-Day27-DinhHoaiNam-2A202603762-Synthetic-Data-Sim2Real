# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- **Công cụ:** OpenAI Codex trong workspace cục bộ.
- **Phạm vi sử dụng thực tế:** trợ lý đọc README và các tài liệu giao diện/rubric, ghi dự đoán trước thí nghiệm, triển khai toàn bộ 5 mô-đun `starter/`, sửa B1–B4, thiết kế `build_v2_recipe`, viết các script ST1/ST2, chạy pipeline/test và soạn báo cáo từ kết quả JSON. Đây là mức hỗ trợ trực tiếp vào mã và báo cáo, không chỉ tra cứu cú pháp.
- **Nguồn:** chỉ dùng đề bài, mã thư viện và fixture có sẵn trong repo; không dùng lời giải bên ngoài, API mô hình để sinh dữ liệu hay dịch vụ mạng trong pipeline. Mạng chỉ dùng lúc cài thư viện theo lockfile và kiểm tra hash gói.
- **Trách nhiệm học viên:** cần đọc lại mã và số liệu, kiểm tra quy định sử dụng AI của lớp, tự giải thích được khi vấn đáp. Không tuyên bố đã tự viết toàn bộ mã hoặc đã tự kiểm chứng thủ công ngoài các phép kiểm tra được ghi dưới đây. Các phép kiểm tra dưới đây do trợ lý thực thi bằng công cụ.

## 2. Kiểm chứng độc lập

Đã dùng các kiểm thử đóng băng của đề và số đo tính lại từ dữ liệu, tách khỏi nhận xét do AI sinh:

| Nội dung | Phép kiểm chứng và kết quả |
|---|---|
| B1, dấu của optimism gap | Test truyền honest 0,42 và leaky 0,72; kết quả phải là **+0,30**, không phải −0,30. |
| B2, hộp đảo chiều | Hộp `[30, 50, 10, 20]` có hai cạnh âm nhưng diện tích phải **0**, không phải +600; IoU hai hộp rời nhau bằng 0. |
| B3, thống kê theo kênh | Ma trận `[[0,100,5],[2,200,5],[4,300,5]]` cho mean `[2,200,5]`, kênh hằng có std `1e-6`. |
| B4, trọng số ECE | Với nhãn đều 1 và xác suất `[0,85] × 9 + [0,05]`, tính trực tiếp `0,9 × 0,15 + 0,1 × 0,95 = 0,23`; trung bình đều hai bin sẽ sai thành 0,55. |
| ESS trên gói MSHV | Đếm lại train: 684 mẫu, có 12 khung đêm mưa. Tính `852² / (672 + 12 × 225) = 215,274021`, khớp CP3. Không dùng ví dụ 24 khung trong đề thay cho số đo. |
| Ngân sách trộn | Public test xác nhận tổng trọng số bằng số mẫu thật; ở α = 0,20 trên gói này, thật 547,2 + tổng hợp 136,8 = **684**. |
| Ràng buộc ban ngày | Đối chiếu α = 0,30: F1 95,53% còn đạt, Recall 95,00% thấp hơn mức tối thiểu 95,44%; phải loại dù Recall đêm mưa đạt 100%. |
| Tính toàn vẹn | Chạy kiểm tra hash `FROZEN.sha256`: không có vi phạm. Không sửa `run.py`, `evaluate.py`, `lib/`, `tests/` hoặc kết quả JSON/PNG bằng tay. |

Toàn bộ `python run.py test` đạt **25/25**. `python evaluate.py` chạy lại hàm trên P1/P2 và dữ liệu kiểm thử của đề, đạt **69,71/70**; 20 tiêu chí kỹ thuật đạt đủ điểm, phần thử thách mở đạt **14,71/15** theo thang liên tục. Bộ test không được chỉnh để khớp lời giải. Điểm chính thức trên Release Pack chưa có.

## 3. Điều học được từ kết quả trái dự đoán

Dự đoán ban đầu cho rằng trộn bừa có thể tăng nhẹ Recall đêm mưa. Kết quả đo lại giảm từ **55,00% xuống 46,67%**, đồng thời F1 ban ngày giảm mạnh. Vì đối chứng có cả gen chưa lọc và sim chưa thích nghi, báo cáo không quy lỗi cho riêng nguồn gen. Đây là một nhận định ban đầu của trợ lý đã bị số đo bác bỏ.

Hard-mining giảm khoảng cách trung bình tới biên từ **0,272726** xuống **0,137357**, đúng với mục tiêu chọn mẫu khó. Tuy vậy, Recall đêm mưa sau chọn ngưỡng chỉ đạt **98,33%**, thấp hơn chọn ngẫu nhiên 50% (**100%**). Mẫu khó không tự động đồng nghĩa với tập huấn luyện đại diện tốt; cần quan sát cả hiệu chuẩn, nhóm ban ngày và độ đa dạng.

ECE **0,060116** của ứng viên chính cao hơn baseline **0,034861** dù Recall tốt hơn. Chọn ngưỡng 0,45 chỉ sửa quyết định nhị phân, không hiệu chuẩn lại xác suất. Trước phát hành cần kiểm chứng thêm trên test độc lập thay vì kết luận model đã tốt ở mọi mặt.
