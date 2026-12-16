# Phát hiện URL độc hại bằng Transformer gọn nhẹ (MiniLM-CNN-LSTM)

Kho lưu trữ tài liệu và mã nguồn tái lập hoàn chỉnh cho học phần **Thực tập 1** (Cao học Khoa học Máy tính – Trường Đại học Bách Khoa TP.HCM), định hướng **Thực tập 2** và **Luận văn Thạc sĩ**.

## Cấu trúc thư mục
- `src/minilm_cnn_lstm_repro.py`: Mã nguồn PyTorch + HuggingFace hỗ trợ đầy đủ 4 chế độ thực nghiệm (`url_cv`, `domain_cv`, `ablation`, `baselines`), hỗ trợ **FP16 Mixed Precision (`torch.amp`)**, tự động tính `ECE`, đo tốc độ suy luận (`ms/URL`), xuất bảng CSV và lưu ảnh Confusion Matrix / ROC / Reliability Diagram.
- `notebooks/MiniLM_CNN_LSTM_Complete_Colab.ipynb`: Notebook hoàn chỉnh đồng bộ trực tiếp từ GitHub, tự lưu checkpoint và kết quả sang Google Drive.
- `notebooks/MiniLM_CNN_LSTM_Colab.ipynb`: Notebook rút gọn chạy nhanh mô hình chính.
- `results/`: Toàn bộ kết quả thực nghiệm full dataset (**707.514 URL duy nhất**, **Intel Core i5-10400 + NVIDIA GeForce RTX 2080 Ti 11 GB**, FP16 AMP) cho cả hai chế độ `url_cv` và `domain_cv` (`summary_url_cv.csv`, `summary_domain_cv.csv`, các file log và 18 biểu đồ Confusion Matrix, ROC-AUC, Reliability Diagram `Fold 1–3`).
- `latex/`: Mã nguồn LaTeX (`main.tex`), biểu đồ (`figures/`) và bản PDF báo cáo Thực tập 1 (`main.pdf`).
- `docs/`: Các bản Word (`.docx`) gồm Báo cáo Thực tập 1 (`Bao_cao_Thuc_tap_1_HCMUT_30_trang.docx`, đã cập nhật Mục 4.2.1 & hình ảnh thực nghiệm full dataset), Đề cương Thực tập 1 và Bản dịch tiếng Việt bài báo *MiniLM-CNN-LSTM* (*MDPI Technologies*, 2026).

## Kết quả thực nghiệm toàn phần (RTX 2080 Ti – 707.514 URL, FP16 AMP)
| Chỉ số (3-Fold CV) | Tái lập `url_cv` (707.514 URL) | Tái lập `domain_cv` (707.514 URL) | Bài báo gốc `url_cv` (641.125 URL) |
| :--- | :---: | :---: | :---: |
| Accuracy | **99,00% ± 0,01%** | 97,19% ± 0,12% | 98,98% |
| Precision | **98,98% ± 0,18%** | 97,11% ± 0,08% | 98,63% |
| Recall | **98,48% ± 0,17%** | 95,74% ± 0,40% | 98,29% |
| F1-Score | **98,73% ± 0,01%** | 96,42% ± 0,17% | 98,46% |
| False Positive Rate (FPR) | **0,66% ± 0,12%** | **1,86% ± 0,06%** | 0,68% |
| ROC-AUC | **0,9992 ± 0,0000** | 0,9941 ± 0,0008 | 1,00 |
| ECE | **0,0036 ± 0,0011** | **0,0122 ± 0,0042** | ~0,057 (domain_cv) |
| Tốc độ suy luận (Batch 128) | **0,213 ms/URL** | 0,214 ms/URL | 87 ms/URL (đơn lẻ) |

## Hướng dẫn chạy trên máy cá nhân (GPU NVIDIA) hoặc Google Colab
1. **Trên máy cá nhân (Windows/Linux + CUDA GPU):**
   ```bash
   python src/minilm_cnn_lstm_repro.py --data_dir ./data --save_dir ./outputs --mode url_cv --sample_limit 0
   python src/minilm_cnn_lstm_repro.py --data_dir ./data --save_dir ./outputs --mode domain_cv --sample_limit 0
   ```
2. **Trên Google Colab:**
   - Mở [Google Colab](https://colab.research.google.com/) → **File → Open notebook → GitHub**, nhập `phong13993-git/hcmut-malicious-url-research` và chọn `notebooks/MiniLM_CNN_LSTM_Complete_Colab.ipynb`.
   - Bật GPU: **Runtime → Change runtime type → T4 GPU** (hoặc L4 GPU).

## Tài liệu tham khảo chính
- Qazi et al. (2026), *MiniLM-CNN-LSTM: A Lightweight Hybrid Transformer Model for Malicious URL Detection*, MDPI Technologies, 14(6), 316.
- Qazi et al. (2026), *Phishing URL Detection Using Transformer-Based Architecture and Contextual Content Features*, MDPI Computers, 15(6), 335.
