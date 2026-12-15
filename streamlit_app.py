# -*- coding: utf-8 -*-
"""Entry point cho Streamlit Community Cloud.

Cloud mặc định trỏ vào file này ở thư mục gốc; app thật nằm ở src/app.py
(cùng models/, data/). Chỉ nạp và chạy app thật như __main__.
"""
import runpy
from pathlib import Path

_app = Path(__file__).resolve().parent / "src" / "app.py"
if not _app.is_file():
    raise FileNotFoundError(f"Không tìm thấy {_app} — repo có thiếu thư mục src/?")
runpy.run_path(str(_app), run_name="__main__")
