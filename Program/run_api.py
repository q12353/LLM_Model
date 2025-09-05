# -*- coding: utf-8 -*-
# 启动本地API服务：python run_api.py
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from service.api import app  # noqa: E402

if __name__ == "__main__":
    import uvicorn
    # 默认使用 0.0.0.0 便于外部访问；端口从环境变量读取以支持云环境
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload_flag = os.getenv("RELOAD", "false").lower() == "true"
    uvicorn.run(app, host=host, port=port, reload=reload_flag)