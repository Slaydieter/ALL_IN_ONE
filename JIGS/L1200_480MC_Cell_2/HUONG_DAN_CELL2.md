# Vận hành IS1200 Cell 2

## Cập nhật lần đầu

1. Đợi hết chu kỳ, hoàn tất xác nhận NG và tạm dừng cấp sản phẩm. Sao lưu bản đang chạy. Tắt cả ba ứng dụng, cập nhật PC2 và PC3 trước rồi PC1. Không chạy PC1 mới với máy con cũ vì máy cũ có thể chụp lại khi nhận lệnh gửi lại.
2. Tắt ứng dụng cũ. Trên từng máy, chép đúng file `IS1200_Cell2_PCn.py` và `cell2_runtime.py` cùng cấp vào thư mục ứng dụng. Nếu chạy trực tiếp từ repo, giữ file dùng chung ở thư mục cha. Tránh để hai bản khác nhau cùng tồn tại.
3. Dùng môi trường Python và thư mục làm việc cũ. Giữ nguyên model, ảnh gốc, cấu hình điểm, database, driver và các module riêng. Gói cập nhật chỉ có mã nguồn và hướng dẫn.
4. Mở PC1 rồi PC2 và PC3. Xem Terminal PC1 có thông báo kết nối của cả hai máy. PC2 và PC3 đang gửi log tới `192.168.50.10:23459` qua TCP. PC1 gửi lệnh riêng tới `192.168.50.11:23456` và `192.168.50.12:23456`. Kiểm tra định tuyến, địa chỉ thực tế và firewall của mạng nội bộ. Không mở cổng ra Internet.
5. Chạy thử khi dây chuyền dừng. Rút và cắm lại từng camera, đối chiếu số CAM trên máy con và PC1. Kiểm tra mẫu OK và NG đã biết, đủ ảnh từng vị trí và kết quả ở cả ba PC trước khi đưa vào sản xuất.

## Kiểm tra trao đổi lệnh khi gặp St8

Địa chỉ dùng chung ở cuối `cell2_runtime.py`. PC1 dùng 192.168.50.10, PC2 dùng 192.168.50.11 và PC3 dùng 192.168.50.12. Máy con nhận lệnh TCP 23456. Trên PC1 kiểm tra khi hai ứng dụng con đang mở.

```powershell
Test-NetConnection 192.168.50.11 -Port 23456
Test-NetConnection 192.168.50.12 -Port 23456
```

- Khi thử mẫu, tìm hai dòng START_ACK và một dòng START_SYNCED cùng mã chu kỳ. ACK chỉ xác nhận máy con đã nhận và xếp việc chụp. Kiểm tra thêm tín hiệu VT1, VT2 và kết quả từng PC.
- START_RETRY nghĩa là PC1 chưa nhận đúng xác nhận. Mỗi máy có tối đa 3 lần gửi trong khoảng 3 giây, chạy song song. Máy con nhớ 128 mã chu kỳ gần nhất trong RAM. Khi ứng dụng khởi động lại, danh sách này bị xóa.
- START_FAILED có thể do mất ACK dù máy con đã nhận lệnh. Tạm dừng cấp sản phẩm, kiểm tra IP, cổng mạng, log hai bên và thị trường theo cùng mã chu kỳ. Không coi sản phẩm là OK khi thiếu kết quả. Không gửi lại thủ công trong lúc máy còn chạy.
- Nếu đã có START_SYNCED mà vẫn đứng St8, ghi lại ACK VT1 và trigger VT2 của từng máy để kiểm tra tiếp với mạch. Cơ chế này không tự reset mạch hoặc bỏ qua bước kiểm tra.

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
