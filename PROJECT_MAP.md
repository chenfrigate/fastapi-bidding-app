# 报价决策评估系统 - 项目地图

> 本文件由 AI 代码审查代理自动生成
> 生成时间：2026-05-05
> 仓库：chenfrigate/fastapi-bidding-app

---

## 一、项目概述

**项目名称**：报价决策评估系统（fastapi-bidding-app）
**一句话说明**：帮助投标方在不清楚对手报价的情况下，通过蒙特卡洛模拟 + 贝叶斯优化获取最优报价策略，提高中标概率。
**部署地址**：https://fastapi-quotes.onrender.com/

---

## 二、技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | FastAPI |
| 语言 | Python 3 |
| 数值计算 | NumPy |
| 贝叶斯优化 | scikit-optimize (skopt.Optimizer) |
| 统计分析 | statsmodels (比例置信区间) |
| 异步支持 | nest_asyncio |
| 部署平台 | Render (render.yaml) |
| Web 服务器 | Uvicorn |

---

## 三、目录结构

```
fastapi-bidding-app/
├── main.py                  # 🚨 核心文件：API路由 + 核心算法 + 内嵌HTML/JS
├── requirements.txt         # ⚠️ 依赖文件（当前有拼写错误）
├── render.yaml              # Render 部署配置
├── .gitignore               # Git 忽略配置
│
├── user_guide.html          # 用户说明文档（独立页面）
├── maintenance_guide.md      # 维护说明文档
│
├── calculate_prices.py       # 辅助：K值计算示例脚本
├── score_example.py          # 辅助：多投标单位评分演示脚本
├── verify_k_calculation.py   # 辅助：K值计算验证脚本
└── test_score_calculation.py # 单元测试（K值 + 评分函数）
```

---

## 四、核心模块

### 4.1 API 路由（main.py）

| 路由 | 方法 | 功能 |
|------|------|------|
| `/` | GET | 返回内嵌的 HTML 交互界面 |
| `/user_guide` | GET | 返回 user_guide.html 用户说明页 |
| `/optimize` | GET | 贝叶斯优化搜索最优伙伴报价（L, M, H） |
| `/evaluate` | GET | 评估指定伙伴报价组合的胜率 |

### 4.2 核心函数

| 函数 | 行号 | 职责 |
|------|------|------|
| `calc_K` | 411 | 计算评标基准价（供 evaluate 接口使用） |
| `score` | 443 | 按分段规则计算报价得分（供 evaluate 接口使用） |
| `estimate_win_rate` | 493 | Monte Carlo 模拟估计胜率 |
| `calc_K_vectorized` | 623 | 向量化计算 K 值（供 optimize 接口使用） |
| `score_single` | 659 | 向量化计算单条报价得分（供 optimize 接口使用） |
| `optimize` (内部) | 775 | `mc_loss`：贝叶斯优化的目标函数 |

### 4.3 辅助脚本

| 文件 | 用途 |
|------|------|
| `calculate_prices.py` | 独立运行示例：演示 calc_K_vectorized 和 score_single 用法 |
| `score_example.py` | 独立演示：多投标单位的报价分计算场景 |
| `verify_k_calculation.py` | K 值计算正确性验证脚本 |
| `test_score_calculation.py` | 单元测试（覆盖 K 值和评分的多个边界用例） |

---

## 五、核心算法规则

### 5.1 评标基准价 K 计算

| 有效评标价数量 | 计算规则 |
|---------------|----------|
| ≤ 3 家 | 所有报价的均值 |
| 4 - 6 家 | 去掉最高价后取均值 |
| ≥ 7 家 | 去掉最高价和最低价后取均值 |

### 5.2 报价评分规则（满分 100 分）

| 条件 | 得分 |
|------|------|
| 评标价 P = K（基准价） | 80 分 |
| P > K（每高 1%） | 从 80 分扣 1 分，最低 60 分 |
| P < K 且差异率 ≤ 20% | 80 + 差异率，最高 100 分 |
| P < K 且 20% < 差异率 ≤ 40% | 100 - (差异率 - 20)，最低 80 分 |
| P < K 且差异率 > 40% | 80 分 |

---

## 六、关键参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_mc`（Monte Carlo 采样次数） | 500,000（前端）/ 160,000（后端） | 模拟次数，越多越精确但越慢 |
| `n_calls`（贝叶斯优化迭代次数） | 50 | 优化搜索轮数 |
| `n_init`（初始随机点） | 15/50 | 优化前随机采样次数 |
| `win_thr`（胜利阈值） | 80 分 | 判定胜利的最低得分要求 |
| `estimator`（优化器类型） | RF（随机森林）/ GP（高斯过程） | 贝叶斯优化的基础估计器 |
| `acq_func`（采集函数） | EI/PI/LCB | 贝叶斯优化中选择下一个评估点的策略 |

---

## 七、高风险模块

| 模块 | 风险描述 |
|------|----------|
| `score` / `score_single` 分段逻辑 | 5 个条件分支，边界多（-20%、-40%），易出 Bug |
| `calc_K` / `calc_K_vectorized` 多区间 | 3/4/6/7 边界容易出错 |
| `estimate_win_rate` | Monte Carlo 随机性，边界条件验证困难 |
| SSL 证书验证禁用 | main.py 第 1-2 行，存在安全风险 |
| 前后端参数不一致 | `n_mc`、`n_calls` 默认值在 HTML 和后端不匹配 |

---

## 八、测试覆盖

- ✅ `calc_K_vectorized` 边界测试（n=1/2/3/4/6/7/8）
- ✅ `score_single` 边界测试（等于/高于/低于 K，多个阈值点）
- ❌ `score` 函数无独立测试
- ❌ `estimate_win_rate` 无端到端测试
- ❌ 整体 API 接口无集成测试

---

## 九、待处理问题（来自代码审查）

### 阻塞
1. `requirements.txt`：`nest_asyncioservices` → 应为 `nest-asyncio`
2. `main.py` 第 1-2 行：SSL 证书验证禁用（安全风险）

### 待修复
3. 前端 `n_mc` 默认 500,000，后端默认 160,000，不一致
4. `user_guide.html` 写"对手数量 0-5"，实际支持 0-8
5. `score` 和 `score_single` 函数实现有差异，缺乏统一测试

---

## 十、后续维护建议

1. **拆分 HTML**：将内嵌的 HTML/JS 抽取为独立 `static/` 目录
2. **补充测试**：增加 `test_estimate_win_rate.py` 端到端集成测试
3. **统一参数默认值**：前后端使用同一套配置常量
4. **重构评分逻辑**：将 `score` 和 `score_single` 合并为统一实现，减少维护成本
5. **添加参数校验**：`estimator`、`acq_func` 等参数应做合法值校验
