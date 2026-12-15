# Phát hiện URL độc hại bằng Transformer gọn nhẹ (MiniLM-CNN-LSTM)

Kho lưu trữ tài liệu và mã nguồn tái lập hoàn chỉnh cho học phần **Thực tập 1** (Cao học Khoa học Máy tính – Trường Đại học Bách Khoa TP.HCM), định hướng **Thực tập 2** và **Luận văn Thạc sĩ**.

## Cấu trúc thư mục
- `src/minilm_cnn_lstm_repro.py`: Mã nguồn PyTorch + HuggingFace hỗ trợ đầy đủ 4 chế độ thực nghiệm (`url_cv`, `domain_cv`, `ablation`, `baselines`), hỗ trợ **FP16 Mixed Precision (`torch.amp`)**, tự động tính `ECE`, đo tốc độ suy luận (`ms/URL`), xuất bảng CSV và lưu ảnh Confusion Matrix / ROC / Reliability Diagram.
- `notebooks/MiniLM_CNN_LSTM_Complete_Colab.ipynb`: Notebook hoàn chỉnh đồng bộ trực tiếp từ GitHub, tự lưu checkpoint và kết quả sang Google Drive.
- `notebooks/MiniLM_CNN_LSTM_Colab.ipynb`: Notebook rút gọn chạy nhanh mô hình chính.
- `results/`: Kết quả thực nghiệm kiểm chứng bước đầu trên phần cứng thực tế (**Intel Core i5-10400 + NVIDIA GeForce RTX 2080 Ti 11 GB**, 10.000 mẫu phân tầng trích từ 707.514 URL duy nhất, chế độ `url_cv` 3-Fold): gồm `summary_url_cv.csv` và các biểu đồ Confusion Matrix, ROC-AUC (`Fold 1–3`).
- `latex/`: Mã nguồn LaTeX (`main.tex`), biểu đồ (`figures/`) và bản PDF báo cáo Thực tập 1 (`main.pdf`, 30 trang).
- `docs/`: Các bản Word (`.docx`) gồm Báo cáo Thực tập 1 (`Bao_cao_Thuc_tap_1_HCMUT_30_trang.docx`, đã cập nhật Mục 4.2.1 & hình ảnh thực nghiệm), Đề cương Thực tập 1 và Bản dịch tiếng Việt bài báo *MiniLM-CNN-LSTM* (*MDPI Technologies*, 2026).

## Kết quả kiểm chứng bước đầu (RTX 2080 Ti – 10.000 mẫu, `url_cv`)
| Chỉ số (3-Fold CV) | Giá trị tái lập (Mean ± Std) | Bài báo gốc (641.125 URL) |
| :--- | :---: | :---: |
| Accuracy | **95,84% ± 0,68%** | 98,98% |
| Precision | **95,42% ± 1,76%** | 98,63% |
| Recall | **93,97% ± 0,98%** | 98,29% |
| F1-Score | **94,67% ± 0,82%** | 98,46% |
| False Positive Rate (FPR) | **2,95% ± 1,20%** | 0,68% |
| ROC-AUC | **0,9824 ± 0,0069** | 1,00 |
| Tốc độ suy luận (Batch 128) | **0,278 ms/URL** | 87 ms/URL (đơn lẻ) |

## Hướng dẫn chạy trên máy cá nhân (GPU NVIDIA) hoặc Google Colab
1. **Trên máy cá nhân (Windows/Linux + CUDA GPU):**
   ```bash
   python src/minilm_cnn_lstm_repro.py --data_dir ./data --save_dir ./outputs --mode url_cv --sample_limit 10000
   ```
   *(Đặt `--sample_limit 0` để chạy toàn bộ tập dữ liệu hợp nhất; mã nguồn đã tích hợp sẵn FP16 AMP để tăng tốc trên GPU RTX).*
2. **Trên Google Colab:**
   - Mở [Google Colab](https://colab.research.google.com/) → **File → Open notebook → GitHub**, nhập `phong13993-git/hcmut-malicious-url-research` và chọn `notebooks/MiniLM_CNN_LSTM_Complete_Colab.ipynb`.
   - Bật GPU: **Runtime → Change runtime type → T4 GPU** (hoặc L4 GPU).

## Tài liệu tham khảo chính
- Qazi et al. (2026), *MiniLM-CNN-LSTM: A Lightweight Hybrid Transformer Model for Malicious URL Detection*, MDPI Technologies, 14(6), 316.
- Qazi et al. (2026), *Phishing URL Detection Using Transformer-Based Architecture and Contextual Content Features*, MDPI Computers, 15(6), 335.
