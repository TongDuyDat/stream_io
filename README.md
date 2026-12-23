# stream-io

Thư viện đọc RTSP, video file và webcam. Không phụ thuộc FastAPI, model nhận diện, watchdog hay cấu hình của ứng dụng gọi.

## Cấu trúc package

- `base.py`: hợp đồng capture và phần dùng chung (`read`, metadata frame) cho FFmpeg và DeepStream.
- `capture.py`: chọn backend từ tên cấu hình và áp dụng chính sách fallback.
- `ffmpeg/`: mở và giải mã bằng PyAV (CPU hoặc NVDEC).
- `deepstream/`: pipeline GStreamer/NVDEC và truy cập buffer GPU trong `nvmm.py`.
- `opencv/`: mở webcam, RTSP và video file bằng `cv2.VideoCapture`.

## Cài vào dự án khác

Clone repository này hoặc chép `deps/stream_io` sang dự án khác. Chạy từ thư mục chứa `pyproject.toml`:

```bash
python -m pip install .
# Hoặc build wheel để phân phối:
python -m pip wheel --no-deps . -w dist
```

## Chuẩn bị runtime native

Chạy `setup_runtime.sh` riêng trước khi khởi động ứng dụng; `pip install` và `import` không tự cài gói hệ thống. `check` chỉ kiểm tra. `install` kiểm tra trước, bỏ qua nếu runtime đang dùng đã hoạt động.

```bash
# Chỉ cần cho các tool dùng CLI; capture qua PyAV không gọi hai binary này.
bash setup_runtime.sh install ffmpeg

# Cài GStreamer và bindings cho Python đang dùng, từ APT hoặc conda-forge.
bash setup_runtime.sh install gstreamer

# Ubuntu 22.04 x86_64/dGPU: tải SDK và bindings riêng nếu thiếu.
STREAM_IO_PYTHON=/usr/bin/python3.10 bash setup_runtime.sh install deepstream
```

- `ffmpeg`: kiểm tra cả `ffmpeg` và `ffprobe`; nếu thiếu, APT tải bản phù hợp distro. Để cài backend PyAV: `python -m pip install '.[ffmpeg]'`.
- `gstreamer`: kiểm tra GI `Gst`/`GstVideo` và các element trong đúng Python đang chạy. Nếu dùng conda, activate env trước; script dùng conda-forge và không trộn binding APT vào env. Có thể chọn interpreter qua `STREAM_IO_PYTHON`.
- `deepstream`: dùng runtime hiện có nếu Python thấy plugin NVIDIA và `pyds`. Nếu thiếu, tải [gói SDK 6.4 amd64 từ NVIDIA NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/resources/deepstream/6.4/files) và [wheel `pyds` 1.1.10](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/tag/v1.1.10), kiểm tra SHA-256 trước khi cài. Cài native bằng Python 3.10 của Ubuntu 22.04 có pip (hoặc venv tạo bằng Python đó với `--system-site-packages`), để dùng đúng GStreamer 1.20 của Ubuntu. Không ghép binding APT vào conda. Kiểm tra driver NVIDIA tương thích trước khi cài. Không hỗ trợ tự cài trên WSL2/Jetson.
- SDK cần quyền root/sudo và dùng kho APT có chữ ký của NVIDIA để giải phụ thuộc CUDA 12.2/TensorRT 8. Không cài NVIDIA driver, không sửa cấu hình Torch; gói NVIDIA có thể đổi symlink hệ thống `/usr/local/cuda`. Chạy trên máy/môi trường dành cho capture nếu host đang giữ một phiên bản CUDA hệ thống khác. Không cần image DeepStream.

`check deepstream` xác minh Python nhận plugin và bindings. Nếu chạy camera trong container, runtime cần có trong chính container và phải cấp GPU với `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`. Cài trên host không làm plugin xuất hiện trong container. Check plugin chưa chứng minh giải mã; thử thêm file H.264/H.265 tổng hợp.

## Sử dụng

```python
from stream_io import open_video_capture

capture, _ = open_video_capture("video.mp4", backend="auto")
if capture is None or not capture.isOpened():
    raise RuntimeError("Không mở được video")
try:
    ok, bgr = capture.read()
    if ok:
        print(bgr.shape)  # uint8 H×W×3, BGR
finally:
    capture.release()
```

- `backend="auto"` thử lần lượt `deepstream` → `ffmpeg_nvdec` (GPU) → `gstreamer` → `ffmpeg` (CPU) → `cv2` và dùng backend đầu tiên mở được; nguồn mạng không kết nối TCP được (3 giây) thì trả `None` ngay, không thử backend nào. Webcam theo chỉ số luôn dùng `cv2`.
- Chọn tên backend cụ thể thì chỉ chạy backend đó, không fallback. `deepstream` yêu cầu NVDEC; `ffmpeg_nvdec` không fallback CPU.
- `backend="ffmpeg"` giải mã trên CPU qua PyAV. `backend="ffmpeg_nvdec"` yêu cầu NVIDIA NVDEC cho H.264 hoặc H.265/HEVC, không fallback CPU. Cài hai chế độ bằng `python -m pip install '.[ffmpeg]'`; không cần binary `ffmpeg`/`ffprobe` riêng. NVDEC cần driver và PyAV/FFmpeg có CUDA/NVDEC. Hai chế độ trả BGR trong RAM, giữ timestamp nguồn cho `CAP_PROP_POS_MSEC`, hỗ trợ RTSP qua TCP và rewind video file. `gpu_frames=True` chỉ áp dụng cho DeepStream; FFmpeg NVDEC không xuất zero-copy cho motion gate.
- DeepStream cần SDK NVIDIA, các plugin `nvv4l2decoder` và `nvvideoconvert`, và `gi`/Gst/GstVideo trong đúng interpreter. Wheel không đóng gói SDK, plugin hay driver.
- Để giữ frame trên thiết bị, dùng `backend="deepstream", gpu_frames=True` trên Linux x86_64/dGPU với PyTorch CUDA và `pyds` tương thích SDK. Khi đó `read()` trả `NvmmFrame`: dùng `with frame.rgba() as pixels:` để mượn tensor CUDA RGBA trên GPU 0, không copy sang RAM. Không dùng tensor sau khi thoát `with`. Dùng `frame.to_bgr()` khi thật sự cần NumPy BGR trên host.
- Nguồn live (RTSP) không còn dồn trễ nhiều giây vào socket khi consumer hoặc decoder chậm: `ffmpeg`/`ffmpeg_nvdec` có thread riêng rút socket, `gstreamer` bỏ dữ liệu trước decoder. Khi dữ liệu chưa giải mã cũ hơn 1 giây (`GST_MAX_BACKLOG_SECS` cho gstreamer), capture nhảy tới keyframe mới nhất; đổi lại fps giảm khi decoder không theo kịp luồng. `cv2` không có cơ chế này.
- Một thread là chủ của capture (`read`/`grab`/`retrieve`/`release`). Chính sách reconnect, hàng đợi, motion gate và encode/ghi video thuộc ứng dụng gọi.
- Timeline camera: sau mỗi `read()`/`grab()`, `capture.get(CAP_PROP_NTP_MSEC)` (import từ `stream_io`) trả giờ camera của frame đó, tính bằng ms Unix từ RTCP Sender Report. Giá trị trùng với `AV_PKT_DATA_PRFT` mà FFmpeg gắn vào packet RTSP của cùng phiên. Client khác đọc cùng camera bằng FFmpeg nhận Sender Report vào lúc khác, nên cùng một frame lệch theo độ ổn định Sender Report của camera (đo trên camera IP thật: 0–20 ms); khớp theo frame gần nhất trong ±nửa chu kỳ frame. Hỗ trợ `ffmpeg`, `ffmpeg_nvdec`, `gstreamer`, `deepstream`. Giá trị là `0` trước Sender Report đầu tiên, với file/webcam, và với `cv2` (OpenCV không cho đọc side data của packet; chọn `ffmpeg` nếu cần timeline). Kiểm thử với RTSP thật: `STREAM_IO_TEST_RTSP=rtsp://… python -m pytest test_timeline.py`.

Phần decode và interop dùng các thư viện native có sẵn; package không build thêm C++.
