# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | _(điền)_ |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng | đạt C1), và trích kết quả nếu có run GPU. | _(điền)_ |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | _(điền)_ |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | _(điền)_ |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | _(điền)_ |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | _(điền)_ |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | _(điền)_ |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Dùng AI (Mistral Vibe, agent lập trình) cho: (1) viết code các hàm có TODO ở CP1 (`rlvr/data.py`) và CP2 (`rlvr/verifiers.py`, `rlvr/rewards.py`, `rlvr/objectives.py`); (2) chọn và mô tả exploit mới trong `student_tests/test_reward_regression.py` (`NEW_EXPLOIT`: dấu tab thay dấu cách sau nhãn `Đáp số:`); (3) giải thích tài liệu lab và lỗi khi chạy test. Chưa dùng AI cho train, đánh giá, phân tích số liệu hay viết phần còn lại của báo cáo. Cách kiểm lại: đọc lại từng hàm đã viết để hiểu từng bước và đối chiếu với docstring/pseudo-code gốc trong repo; tự chạy lại `python run.py check CP1`, `check CP2` và `python run.py test` để xác nhận kết quả; tự xác nhận 11 negative case đều làm `weak_verifier` chấm 1.0 và `verify_final_line` chấm 0.0; exploit `NEW_EXPLOIT` được kiểm tra không trùng với ca nào trong `data/hack_bank.jsonl`. Tôi chịu trách nhiệm giải thích được mọi phần đã nộp. |
