# Vận hành IS1200 Cell 2

## Cập nhật lần đầu

1. Đợi hết chu kỳ, hoàn tất xác nhận NG và tạm dừng cấp sản phẩm. Sao lưu bản đang chạy. Cập nhật PC1 trước, sau đó PC2 và PC3 để PC1 có thể xác nhận log.
2. Tắt ứng dụng cũ. Trên từng máy, chép đúng file `IS1200_Cell2_PCn.py` và `cell2_runtime.py` cùng cấp vào thư mục ứng dụng. Nếu chạy trực tiếp từ repo, giữ file dùng chung ở thư mục cha. Tránh để hai bản khác nhau cùng tồn tại.
3. Dùng môi trường Python và thư mục làm việc cũ. Giữ nguyên model, ảnh gốc, cấu hình điểm, database, driver và các module riêng. Gói cập nhật chỉ có mã nguồn và hướng dẫn.
4. Mở PC1 rồi PC2 và PC3. Xem Terminal PC1 có thông báo kết nối của cả hai máy. PC2 và PC3 đang gửi log tới `192.168.50.10:23459` qua TCP. PC1 gửi lệnh riêng tới `10.255.129.110:23456` và `10.255.129.36:23456`. Kiểm tra định tuyến, địa chỉ thực tế và firewall của mạng nội bộ. Không mở cổng ra Internet.
5. Chạy thử khi dây chuyền dừng. Rút và cắm lại từng camera, đối chiếu số CAM trên máy con và PC1. Kiểm tra mẫu OK và NG đã biết, đủ ảnh từng vị trí và kết quả ở cả ba PC trước khi đưa vào sản xuất.

## Menu Reload

Thao tác trên máy nào chỉ tác động đến máy đó.

- **Reload model**. Sao lưu bộ cũ. Chép xong toàn bộ thư mục OpenVINO (XML, BIN, metadata) hoặc checkpoint PatchCore, giữ đúng tên và đường dẫn. Chọn Reload → Reload model. Chờ thông báo thành công. Không ghi tiếp vào thư mục model lúc đang nạp. Ứng dụng giữ kết nối camera và COM, chạy thử OpenVINO và nạp PatchCore. Bộ mới chỉ được áp dụng khi máy rảnh. Nếu lỗi, chương trình giữ bộ cũ trong bộ nhớ. Khôi phục file tốt trên đĩa trước khi khởi động lại. Cần đủ RAM và dung lượng tạm cho cả hai bộ model.
- **Reload chương trình**. Chép xong code mới, đợi hết chu kỳ, xác nhận kết quả và chọn Reload → Reload chương trình. Xác nhận để kiểm tra cú pháp hai file, đóng thiết bị và mở lại bằng Python hiện tại. Kiểm tra cú pháp không phát hiện thiếu thư viện hay lỗi phần cứng. Khi thay đổi giao thức giữa các máy, dừng dây chuyền và cập nhật đồng bộ.
- Nếu menu bị mờ, kiểm tra chu kỳ, chờ ACK của máy, trạng thái đọc barcode, xác nhận NG hoặc quá trình nạp model. Nếu PC1 không nhận đủ kết quả từ các máy, cần xử lý lỗi chu kỳ trước.

## Nhật ký và xử lý sự cố

- Xem Terminal và thư mục `logs` cạnh chương trình. Mỗi bản ghi thể hiện máy, mức độ, mã, nội dung và thời gian. Khi gửi bù, thời gian đầu là lúc PC1 nhận, thời gian trong nội dung là lúc máy con ghi nhận.
- Lỗi camera, COM và mất liên lạc được nhắc lại mỗi 20 giây khi còn tồn tại. Các lỗi sự kiện giống nhau được hạn chế lặp trong 20 giây. `RECOVERED` báo phục hồi. Sau khi ngắt camera, chỉ dùng lại hình mới hợp lệ. Ngưỡng ảnh cũ mặc định là 2 giây tính từ lần đọc thành công gần nhất, không phát hiện trường hợp driver liên tục trả lại cùng một ảnh.
- Không xóa các file SQLite trong `logs` khi còn log chờ. PC2 và PC3 giữ bản tin tới khi nhận LOG_ACK. PC1 lưu ID chống trùng trong 30 ngày. Nếu không ghi được SQLite, bản tin dự phòng trong RAM có thể mất khi đóng máy.
- Lỗi khởi động trước khi bộ giám sát được tạo, mất điện hoặc tiến trình bị dừng đột ngột có thể chỉ hiện dưới dạng mất liên lạc. Nếu PC1 chưa nhận heartbeat lần nào, sau 20 giây sẽ báo máy chưa kết nối. Khi đã kết nối, ngưỡng mất heartbeat là 2 giây.
- Cảnh báo không tự đổi kết quả sang NG hay tự dừng dây chuyền. Khi thiếu ảnh, thiếu model hoặc có lỗi xử lý, cần kiểm tra sản phẩm liên quan trước khi cho qua.

## Kiểm thử mã nguồn

Từ thư mục `JIGS/L1200_480MC_Cell_2`, chạy `python -B -m unittest discover -s tests -v`. Bộ kiểm tra dùng TCP nội bộ, dữ liệu tạm và thiết bị mô phỏng. Cần Python có Tkinter.
