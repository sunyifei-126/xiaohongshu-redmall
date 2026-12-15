# RedMall · PyTorch 电商生成式推荐

[English](README.md) · [公式与实现](docs/method.md) · [数据格式](docs/data.md) · [验证记录](docs/validation.md)

RedMall 根据交互历史逐层生成三级语义 ID（SID），再从商品目录中召回候选。这个 PyTorch 项目支持一段历史对应多个目标，用曝光未点击记录抑制负反馈前缀，并在多个商品共享同一 SID 时进行组内排序。论文见 [RedMall: Generative Recommendation for Large-Scale E-commerce](https://arxiv.org/abs/2611.08519)。

## 项目内有什么

| 环节 | 实现 |
| --- | --- |
| 构建商品目录 | [双路特征门控融合、残差量化和 EMA 码本](src/redmall/tokenizer.py)，也可直接读取已有 SID |
| 编码用户历史 | [跨层 SID 融合与双向注意力](src/redmall/model.py)，支持变长和空历史 |
| 生成候选 | 因果解码器、门控自注意力与交叉注意力、每个 token 激活两个专家 |
| 训练与偏好对齐 | [多目标训练](src/redmall/engine.py)、曝光负反馈、可选的 [离线 GRPO 与 LambdaRank](src/redmall/alignment.py) |
| 召回与评估 | [前缀树约束的束搜索](src/redmall/retrieval.py)、同码商品排序、Recall 和 NDCG，截断位置为 5 和 10 |

## 从输入到预测

在项目根目录用 Python 3.11 及以上版本安装。示例使用随项目提供的人工数据，运行产物写入 `artifacts/`。

```bash
python -m pip install -e '.[dev]'
redmall train --catalog examples/catalog.jsonl --data examples/train.jsonl --checkpoint artifacts/model.pt
redmall predict --checkpoint artifacts/model.pt --data examples/queries.jsonl --k 3 --exclude-seen
redmall evaluate --checkpoint artifacts/model.pt --data examples/test.jsonl
python -m pytest -q
```

检查点保存商品目录、模型配置和权重。下面按时间从早到晚输入三个商品。

```python
from redmall.engine import load
from redmall.retrieval import recommend

model, catalog = load("artifacts/model.pt")
print(recommend(model, catalog, ["a", "b", "c"], k=3, exclude_seen=True))
```

这次查询在[本次验证环境](docs/validation.md)中返回了三个候选。表中对数概率保留三位小数。

| 商品 item | 语义 ID sid | 路径对数概率 logp | 组内名次 within_sid |
| --- | --- | ---: | ---: |
| f | [1, 0, 1] | -1.386 | 1 |
| m | [1, 0, 0] | -1.405 | 1 |
| e | [1, 0, 0] | -1.405 | 2 |

`m` 和 `e` 共用一条生成路径，分数相同。根据历史每千次曝光的成交额和订单数，`m` 排在前面。给 `predict` 加上 `--per-sid 1` 可以为其他 SID 留出名额。每个请求输出一行 JSON，`results` 数组中的每项都含有表中四个字段。候选被过滤或束宽较小时，实际返回数量可能少于 `k`。

## 代码阅读与实验

1. 从 [data.py](src/redmall/data.py) 的 `collate` 开始。`history` 是历史商品列表，`targets` 是之后发生的交互，`unclicked` 为每个目标对应的曝光未点击窗口。各目标共享历史，分别解码。
2. 在 [model.py](src/redmall/model.py) 里依次看 `encode`、`decode` 和 `objective`。历史可以双向关注，目标只能看到已经生成的前缀。
3. [训练分词器或转换 MovieLens 1M](docs/data.md)。只用训练交互拟合分词器，验证和测试时固定目录。
4. [查看公式映射与消融命令](docs/method.md)。可分别关闭 SID 融合、门控、曝光负反馈，或用一个专家替代稀疏路由。对比时固定目录与评估请求。

默认宽度为 32，编码器和解码器各两层，每层解码器有四个专家。项目接收预计算的内容向量，也可输入已有的奖励预测。验证使用人工数据，未进行工业内容编码器训练、SIM 蒸馏、生产推理加速或全量公开基准实验。

[论文引用](CITATION.cff) · [MIT 许可](LICENSE)
