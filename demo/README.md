# RE-Matching · Demo inference

Demo Streamlit cho paper [RE-Matching của Zhao et al.](https://aclanthology.org/2023.acl-long.369/). Giao diện dùng component HTML/CSS/JS theo cấu trúc của `nsr_demo`, với Inter và JetBrains Mono đóng gói kèm giấy phép OFL.

## Chạy

Từ thư mục `RE-Matching` trên Windows, dùng Python 3.13 trở lên.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\demo\run.ps1 -WithModel
```

Lệnh tạo môi trường riêng trong `demo/.venv`, cài dependencies nếu thiếu và mở Streamlit ở `http://127.0.0.1:8501`. Dùng `-Port` để đổi cổng hoặc `-Python <đường dẫn python.exe>` để dùng môi trường đã cài sẵn.

- **Chạy checkpoint.** Mở **Sửa input**, sửa câu và hai span theo chỉ số token bắt đầu từ 0, rồi chọn **Chạy checkpoint**. Span dùng quy ước `[đầu, cuối)`. Mô hình nạp `model/checkpoint/bert/best_dev.pt`, `best_dev.zip` hoặc thư mục giải nén `best_dev/`. Có thể đặt `REMATCH_CHECKPOINT` đến bản khác của đúng checkpoint đó. Lần chạy đầu cần nạp và kiểm tra trọng số. Các vector mô tả cùng tokenizer đều có sẵn trong demo.
- **Phát trace offline.** Bỏ `-WithModel` để chỉ cài Streamlit và dùng năm ca đã ghi từ checkpoint. Tua, đổi tập ứng viên, thay α và bật/tắt phép chiếu vẫn hoạt động trên cosine thực của các ca này. Chạy một câu mới cần dependencies của chế độ checkpoint. Khi dependencies đã có, hai chế độ đều chạy offline.

## Thao tác

Chọn ca ở thanh trên. Chọn bước trên timeline, kéo scrubber, hoặc dùng **Phát**, **Dừng**, **Phát lại bước** và tốc độ phát. Trong các cảnh SBERT, cosine và cộng điểm, chọn quan hệ hoặc nhánh để xem số liệu tương ứng. Cảnh gom cho chọn WordPiece và tọa độ hidden state. Trên bảng xếp hạng, bấm một quan hệ để mở ba cosine của quan hệ đó.

Hai ca đầu đến từ `model/checkpoint/bert/demo_m5.txt` và sử dụng đúng tập năm ứng viên của mỗi miền. Ba ca bổ sung đến từ `data/val_nyt.json` và `data/val_pubmed.json`. Ca phép chiếu đổi nhãn xếp `P272` đầu khi bật chiếu và `P50` đầu khi tắt, với nhãn gốc `P749`. Phụ lục trong demo giải thích các công thức, phần sai khác giữa paper và repo, cùng nguồn trace.

## Tái tạo dữ liệu demo

Cài `requirements-model.txt` và `sentence-transformers==6.2.0` trong môi trường dựng trace. Chạy lệnh sau từ gốc repo, truyền thư mục checkpoint Sentence-BERT cục bộ nếu muốn dựng offline.

```powershell
python demo/build_traces.py --sbert <thu-muc-stsb-bert-base>
```

`data/study.json` lưu trace, thông tin nguồn và điểm của cả 35 mô tả có thể chọn. `data/prototypes.npz` lưu toàn bộ vector Sentence-BERT float32 để chấm câu chỉnh sửa. Mã dựng trace kiểm tra các tensor suy ra từ BERT khớp đầu ra của `REMatchingModel.forward` và xác nhận hai dự đoán gốc. Tắt phép chiếu dùng `tanh(x)` tính từ cùng context thô. Các bảng vector hiện tám chiều đầu để vừa canvas, còn điểm cosine dùng toàn bộ 768 chiều.
