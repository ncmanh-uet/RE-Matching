# RE-Matching · Visualize v2

Từ thư mục gốc RE-Matching, cài Streamlit và chạy ứng dụng.

```powershell
python -m pip install -r docs/visualize_v2/requirements.txt
python -m streamlit run docs/visualize_v2/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Mở địa chỉ localhost mà Streamlit in ra. Dùng thanh bên để chuyển các phần. Hai demo dùng các ví dụ minh họa với vector 2D. Phần Train / validation / test đọc dữ liệu chia tập đã đóng gói trong repo.

Giao diện dùng widget Streamlit. Python tính dữ liệu biểu đồ Altair và vẽ sơ đồ vector. Các ví dụ Apple và Lina, phép chiếu, cosine và xếp hạng nằm trong `examples.py`. Phần chia tập đọc trực tiếp các tệp JSON gốc trong `data/`.

Thư mục `docs/visualize_v2` chứa toàn bộ mã demo. Khi di chuyển ứng dụng, giữ `data/` ở gốc repo để dùng phần khám phá tập dữ liệu. Sau khi cài thư viện, demo chạy trên máy cục bộ mà không cần tải mô hình.
