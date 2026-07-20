from pydantic import BaseModel

# 定义商品类
class Product(BaseModel):
    title: str