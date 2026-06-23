# ===============================================
# Machine Learning Course - Docker image
# Đóng gói toàn bộ môi trường để chạy đồng nhất trên mọi máy
# ===============================================

# Khớp đúng phiên bản Python đang dùng để phát triển khóa học
FROM python:3.12-slim

# Không sinh file .pyc, log in ra ngay (không buffer) cho dễ debug
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Thư viện hệ thống cần cho xgboost / lightgbm (libgomp) và một số gói khoa học
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài thư viện trước (tận dụng cache layer của Docker khi code thay đổi)
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Chép toàn bộ notebook khóa học vào image
COPY . .

# Cổng mặc định của Marimo
EXPOSE 2718

# Mở Marimo ở chế độ chỉnh sửa, cho phép truy cập từ ngoài container.
# --no-token để bỏ qua màn hình nhập token (tiện cho môi trường học local).
CMD ["marimo", "edit", "--host", "0.0.0.0", "-p", "2718", "--no-token", "."]
