# Web Demo — Phát hiện bất thường lưu lượng mạng (Anomaly Detection)

Web demo Streamlit cho đồ án **"Ứng dụng học máy trong phát hiện bất thường"** —
phát hiện dò quét cổng / lưu lượng Botnet bằng học máy **không giám sát** trên
bộ dữ liệu **CIC-IDS2017** (`Friday-WorkingHours-Morning.pcap_ISCX.csv`).

## Kiến trúc

```
Web/
├── src/                  # Code ứng dụng
│   ├── app.py            # UI Streamlit (3 tab: Phân tích / Thực nghiệm / Phương pháp)
│   ├── core.py           # Load model, chuẩn hóa CSV, suy luận, metrics
│   └── theme.py          # Theme dark cyber-industrial (CSS, glassmorphism)
├── models/               # Artifact đã huấn luyện (KHÔNG edit tay)
│   ├── lof.joblib        # Local Outlier Factor  (k=20, contamination=0.05, novelty)
│   ├── svm.joblib        # One-Class SVM         (RBF, gamma=scale, nu=0.05)
│   ├── if.joblib         # Isolation Forest      (100 cây, contamination=0.05)
│   ├── scaler.joblib     # StandardScaler (fit trên 30k BENIGN)
│   ├── pca.joblib        # PCA 23 thành phần (95% phương sai)
│   └── bundle.json       # Metadata: features, params, metrics test, curves, medians
├── scripts/
│   └── train_models.py   # Huấn luyện + xuất artifacts (tái lập pipeline nhóm)
├── data/                 # CSV demo + test set xuất từ tập kiểm thử thật
├── demo_data/            # (trống) — dữ liệu demo nằm ở data/
├── .streamlit/config.toml
├── requirements.txt
├── run.bat               # Chạy 1-click trên Windows
└── README.md
```

## Pipeline (tái lập 1:1 từ code huấn luyện của nhóm)

1. Đọc `Friday-WorkingHours-Morning.pcap_ISCX.csv` — 191.033 luồng × 79 cột
2. Strip tên cột, nhãn `Bot` → 1 / `BENIGN` → 0
3. Thay ±inf → NaN, drop NaN → còn 190.911 dòng
4. Bỏ `Fwd Header Length.1` + 10 cột phương sai 0 → **67 đặc trưng**
5. `train_test_split(test_size=0.3, random_state=42, stratify=y)`
   → test 57.274 mẫu (56.687 BENIGN / 587 Bot) — **khớp báo cáo**
6. 30.000 mẫu BENIGN từ tập train → `StandardScaler` → `PCA(0.95)` → **23 thành phần** — **khớp báo cáo**
7. Fit 3 mô hình one-class chỉ trên BENIGN

Kết quả test (chạy thật, random_state=42):

| Mô hình | Accuracy | Recall (Bot) | Precision | F1 | TP | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| LOF | 93,83% | 2,04% | 0,40% | 0,67% | 12 | 0,5603 | 0,0109 |
| One-Class SVM | 93,88% | 3,75% | 0,74% | 1,24% | 22 | 0,3970 | 0,0100 |
| Isolation Forest | 93,94% | 2,90% | 0,58% | 0,97% | 17 | 0,5766 | 0,0132 |

> LOF & One-Class SVM tái lập **đúng từng con số** trong báo cáo (TP=12, TP=22).
> Isolation Forest trong báo cáo là số liệu *mô phỏng minh họa* (báo cáo tự đánh dấu `*`,
> TP=36*) — web hiển thị kết quả chạy thật kèm ghi chú trung thực.

## Chạy demo

```bat
run.bat
:: hoặc thủ công:
.venv\Scripts\streamlit.exe run src\app.py
:: mở http://localhost:8501
```

Lần đầu: tạo venv → cài requirements → train models (khoảng 1 phút) → mở app.

## Chức năng (nhiệm vụ thành viên 5)

- ✅ Upload CSV luồng mạng (CICIDS2017 format) + 3 kịch bản demo sẵn
- ✅ Tích hợp 3 mô hình: LOF / One-Class SVM / Isolation Forest (chọn ở sidebar)
- ✅ Hiển thị kết quả Benign/Anomaly từng luồng + tổng số bình thường/bất thường
- ✅ Biểu đồ: phân loại, phân bố anomaly score, confusion matrix, ROC, PR
- ✅ Đối chiếu nhãn gốc khi CSV có cột `Label` + xuất kết quả CSV
- ✅ Tab kết quả thực nghiệm từ `bundle.json` (số thật, không hard-code)

## Giới hạn

- Anomaly score ≠ xác suất tấn công; cần chuyên viên xác minh cảnh báo.
- Dữ liệu 2017 môi trường mô phỏng; demo ngoại tuyến, không phải giám sát realtime.
- Upload CSV cần đủ cột đặc trưng CICIDS2017 (thiếu cột được điền median tập train).
