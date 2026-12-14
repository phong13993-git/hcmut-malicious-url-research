# Phát hiện URL độc hại bằng Transformer gọn nhẹ (MiniLM-CNN-LSTM)

Kho lưu trữ tài liệu và mã nguồn tái lập cho học phần **Thực tập 1** (Cao học Khoa học Máy tính – Trường Đại học Bách Khoa TP.HCM), định hướng **Thực tập 2** và **Luận văn Thạc sĩ**.

## Cấu trúc thư mục
- `latex/`: Mã nguồn LaTeX (`main.tex`), thư mục ảnh biểu đồ (`figures/`) và bản PDF đã biên dịch (`main.pdf`, 29 trang).
- `docs/`: Các bản Word (`.docx`) gồm Báo cáo Thực tập 1 (30 trang), Đề cương Thực tập 1 và Bản dịch tiếng Việt bài báo *MiniLM-CNN-LSTM* (*MDPI Technologies*, 2026).
- `src/minilm_cnn_lstm_repro.py`: Mã nguồn PyTorch + HuggingFace tái lập mô hình `MiniLM-CNN-LSTM` kèm 7 đặc trưng từ vựng và 2 chế độ kiểm thử (`url_cv`, `domain_cv`).
- `notebooks/MiniLM_CNN_LSTM_Colab.ipynb`: Notebook sẵn sàng chạy trên Google Colab (GPU T4/L4).

## Biên dịch báo cáo LaTeX
Có thể upload thư mục `latex/` lên [Overleaf](https://www.overleaf.com/) (chọn Compiler: **LuaLaTeX**) hoặc chạy cục bộ:
```bash
cd latex
lualatex main.tex
lualatex main.tex
```

## Hướng dẫn chạy thực nghiệm trên Google Colab
1. Mở `notebooks/MiniLM_CNN_LSTM_Colab.ipynb` trên [Google Colab](https://colab.research.google.com/).
2. Bật GPU: **Runtime → Change runtime type → T4 GPU**.
3. Chuẩn bị `kaggle.json` (từ Kaggle → Settings → Legacy API Credentials) hoặc tải 2 tập dữ liệu Kaggle vào `./data/`:
   - `taruntiwarihp/phishing-site-urls`
   - `sid321axn/malicious-urls-dataset`
4. Chạy lần lượt các cell trong Notebook (khuyên dùng `SAMPLE_LIMIT = 10000` để test nhanh trước khi chạy toàn bộ 641.125 URL với `SAMPLE_LIMIT = 0`).

## Tài liệu tham khảo chính
- Qazi et al. (2026), *MiniLM-CNN-LSTM: A Lightweight Hybrid Transformer Model for Malicious URL Detection*, MDPI Technologies, 14(6), 316.
- Qazi et al. (2026), *Phishing URL Detection Using Transformer-Based Architecture and Contextual Content Features*, MDPI Computers, 15(6), 335.
