# Phát hiện URL độc hại bằng Transformer gọn nhẹ (MiniLM-CNN-LSTM)

Kho lưu trữ tài liệu và mã nguồn tái lập hoàn chỉnh cho học phần **Thực tập 1** (Cao học Khoa học Máy tính – Trường Đại học Bách Khoa TP.HCM), định hướng **Thực tập 2** và **Luận văn Thạc sĩ**.

## Cấu trúc thư mục
- `src/minilm_cnn_lstm_repro.py`: Mã nguồn PyTorch + HuggingFace hỗ trợ đầy đủ 4 chế độ thực nghiệm (`url_cv`, `domain_cv`, `ablation`, `baselines`), tự động tính `ECE`, đo tốc độ suy luận (`ms/URL`), xuất bảng CSV và lưu ảnh Confusion Matrix / ROC / Reliability Diagram.
- `notebooks/MiniLM_CNN_LSTM_Complete_Colab.ipynb`: Notebook hoàn chỉnh đồng bộ trực tiếp từ GitHub, tự lưu checkpoint và kết quả sang Google Drive.
- `notebooks/MiniLM_CNN_LSTM_Colab.ipynb`: Notebook rút gọn chạy nhanh mô hình chính.
- `latex/`: Mã nguồn LaTeX (`main.tex`), biểu đồ (`figures/`) và bản PDF báo cáo Thực tập 1 (`main.pdf`, 29 trang).
- `docs/`: Các bản Word (`.docx`) gồm Báo cáo Thực tập 1 (30 trang), Đề cương Thực tập 1 và Bản dịch tiếng Việt bài báo *MiniLM-CNN-LSTM* (*MDPI Technologies*, 2026).

## Hướng dẫn chạy trên Google Colab
1. Mở [Google Colab](https://colab.research.google.com/) → **File → Open notebook → GitHub**, nhập `phong13993-git/hcmut-malicious-url-research` và chọn `notebooks/MiniLM_CNN_LSTM_Complete_Colab.ipynb`.
2. Bật GPU: **Runtime → Change runtime type → T4 GPU** (hoặc L4 GPU).
3. Chạy lần lượt từng bước trong Notebook (mặc định `SAMPLE_LIMIT = 10000` để kiểm chứng nhanh; đổi thành `0` để chạy toàn bộ 641.125 URL).

## Tài liệu tham khảo chính
- Qazi et al. (2026), *MiniLM-CNN-LSTM: A Lightweight Hybrid Transformer Model for Malicious URL Detection*, MDPI Technologies, 14(6), 316.
- Qazi et al. (2026), *Phishing URL Detection Using Transformer-Based Architecture and Contextual Content Features*, MDPI Computers, 15(6), 335.
