from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from web.schema import Product
from web.service import TitlePredictionService

app = FastAPI(title="智能商品分类系统", version="1.0.0")

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

title_service = TitlePredictionService()


@app.get("/")
def index():
    """返回前端页面"""
    from fastapi.responses import FileResponse
    return FileResponse(str(static_dir / "index.html"))


@app.get("/health")
def health():
    """健康检查"""
    return {"status": "ok"}


@app.post("/predict")
def predict(product: Product):
    label = title_service.predict(product.title)
    return {"商品标题": product.title, "品类": label}


import uvicorn


def run_web_server():
    uvicorn.run("web.web_app:app", host="0.0.0.0", port=8000)