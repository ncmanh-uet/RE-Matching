# RE-Matching · Demo inference

Demo Streamlit cho paper [RE-Matching của Zhao et al.](https://aclanthology.org/2023.acl-long.369/). Luồng thao tác theo [demo NSR](https://nsrdemo.streamlit.app/), với bàn thử I/O và trình xem pipeline dùng chung kết quả. Inter và JetBrains Mono được đóng gói kèm giấy phép OFL.

## Chạy

Từ thư mục `RE-Matching` trên Windows, dùng Python 3.13 trở lên.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\demo\run.ps1 -WithModel
```

Lệnh tạo môi trường riêng trong `demo/.venv`, cài dependencies nếu thiếu và mở Streamlit ở `http://127.0.0.1:8501`. Dùng `-Port` để đổi cổng hoặc `-Python <đường dẫn python.exe>` để dùng môi trường đã cài sẵn.

- **Chạy checkpoint.** Trong tab **Thử nghiệm I/O**, sửa hoặc thêm câu, bấm hoặc kéo để đánh dấu HEAD và TAIL rồi chọn **Chạy suy luận**. Mô hình nạp `model/checkpoint/bert/best_dev.pt`, `best_dev.zip` hoặc thư mục giải nén `best_dev/`. Có thể đặt `REMATCH_CHECKPOINT` đến bản khác của đúng checkpoint đó. Lần chạy đầu cần nạp và kiểm tra trọng số. Các vector mô tả cùng tokenizer đều có sẵn trong demo.
- **Phát trace offline.** Bỏ `-WithModel` để chỉ cài Streamlit và dùng năm ca đã ghi từ checkpoint. Tua, đổi tập ứng viên, thay α và bật/tắt phép chiếu vẫn hoạt động trên cosine thực của các ca này. Chạy một câu mới cần dependencies của chế độ checkpoint. Khi dependencies đã có, hai chế độ đều chạy offline.

## Thao tác

- **Thử nghiệm I/O**. Chọn hồ sơ NYT hoặc PubMed và bật các câu cần chấm. Tìm hoặc bỏ ứng viên, thay α và bật/tắt phép chiếu ngay trên màn hình I/O. Kết quả có bảng điểm, đồ thị các bộ ba và phân tích lỗi theo nhãn chuẩn. Các câu được chấm độc lập trong cùng lô.
- **8 bước suy luận**. Mở từ thanh điều hướng, nút phát của từng câu hoặc một điểm trên bảng kết quả. Khi chọn bước, canvas chờ phát. Bấm **Phát** để lần lượt hiện dữ liệu và kết quả, hoặc kéo scrubber để xem đúng thời điểm. Dừng giữ nguyên các phần đã hiện. **Phát lại bước** hiện lại từng phần từ đầu. Inspector cho chọn quan hệ, nhánh, WordPiece hoặc tọa độ tùy bước. Khay Input cho chuyển giữa các câu đã chấm.

Hai ca đầu đến từ `model/checkpoint/bert/demo_m5.txt` và sử dụng đúng tập năm ứng viên của mỗi miền. Ba ca bổ sung đến từ `data/val_nyt.json` và `data/val_pubmed.json`. Ca phép chiếu đổi nhãn xếp `P272` đầu khi bật chiếu và `P50` đầu khi tắt, với nhãn gốc `P749`. Phụ lục trong demo giải thích các công thức, phần sai khác giữa paper và repo, cùng nguồn trace.

## Cấu trúc code

`app.py` là Streamlit host và giữ trạng thái phản hồi. `core.py` kiểm tra câu và span; `studio.py` điều phối replay hoặc checkpoint; `engines.py` lấy tensor và điểm từ mô hình. Trong `frontend/`, `studio.js` điều phối hai màn hình và đóng vai trò cầu nối Streamlit, `io.js` xử lý bàn thử, `pipeline.js` định nghĩa các cảnh, còn `motion.js` xử lý timeline. Main file path trên Streamlit Community Cloud là `demo/app.py`.

## Tái tạo dữ liệu demo

Cài `requirements-model.txt` và `sentence-transformers==6.2.0` trong môi trường dựng trace. Chạy lệnh sau từ gốc repo, truyền thư mục checkpoint Sentence-BERT cục bộ nếu muốn dựng offline.

```powershell
python demo/build_traces.py --sbert <thu-muc-stsb-bert-base>
```

`data/study.json` lưu trace, thông tin nguồn và điểm của cả 35 mô tả có thể chọn. `data/prototypes.npz` lưu toàn bộ vector Sentence-BERT float32 để chấm câu chỉnh sửa. Mã dựng trace kiểm tra các tensor suy ra từ BERT khớp đầu ra của `REMatchingModel.forward` và xác nhận hai dự đoán gốc. Tắt phép chiếu dùng `tanh(x)` tính từ cùng context thô. Các bảng vector hiện tám chiều đầu để vừa canvas, còn điểm cosine dùng toàn bộ 768 chiều.
