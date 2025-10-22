import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2 # Thư viện OpenCV

# Tối ưu: Cache model để không phải tải lại mỗi lần người dùng tương tác
@st.cache_resource
def load_my_model():
    """Tải mô hình đã được huấn luyện."""
    model = tf.keras.models.load_model('pneumonia_model.keras')
    return model

# Tải mô hình
model = load_my_model()

# ----- Giao diện người dùng của trang web -----
st.title("Ứng dụng Chẩn đoán Viêm phổi qua Ảnh X-Quang")
st.header("Tải lên ảnh X-quang ngực của bạn")

# Widget để tải ảnh lên
uploaded_file = st.file_uploader("Chọn một ảnh...", type=["jpeg", "jpg", "png"])

if uploaded_file is not None:
    # Đọc và hiển thị ảnh người dùng đã tải lên
    image = Image.open(uploaded_file)
    st.image(image, caption='Ảnh đã tải lên.', use_column_width=True)
    st.write("")

    # Khi người dùng nhấn nút "Chẩn đoán"
    if st.button('Chẩn đoán'):
        # Hiển thị thông báo đang xử lý
        with st.spinner('Đang phân tích hình ảnh...'):
            # 1. Tiền xử lý ảnh (PHẢI GIỐNG HỆT LÚC TRAIN)
            img_array = np.array(image)
            # Chuyển ảnh xám hoặc ảnh có kênh alpha sang RGB
            if len(img_array.shape) == 2: # Ảnh xám
                img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
            elif img_array.shape[2] == 4: # Ảnh RGBA
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
                
            resized_img = cv2.resize(img_array, (150, 150)) # Resize về kích thước 150x150
            scaled_img = resized_img / 255.0               # Rescale giá trị pixel về [0, 1]
            image_batch = np.expand_dims(scaled_img, axis=0) # Thêm chiều batch (1, 150, 150, 3)

            # 2. Đưa ảnh đã xử lý vào mô hình để dự đoán
            prediction = model.predict(image_batch)
            probability = prediction[0][0]

            # 3. Hiển thị kết quả
            st.subheader("Kết quả chẩn đoán:")
            if probability > 0.5:
                st.error(f"**Kết quả: VIÊM PHỔI** (Độ chắc chắn: {probability*100:.2f}%)")
            else:
                st.success(f"**Kết quả: BÌNH THƯỜNG** (Độ chắc chắn: {(1-probability)*100:.2f}%)")