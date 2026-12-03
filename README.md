# OmniBot-MCT · 衡准智测

服务机器人移动平台建模与传感器标定测试系统（**M**odeling · **C**alibration · **T**esting）。

面向高校实验室、研发团队与项目验收场景，把**底盘参数化建模、六类传感器标定向导、标准运动测试、异常诊断与验收报告**收成一条可追溯工作流。当前版本以内置**仿真底盘 + 仿真传感器**开箱演示，零硬件依赖。

> **无需登录。** 打开浏览器即可使用产品首页与标定测试工作台。

---

## 功能概览

| 能力 | 说明 |
|------|------|
| 移动平台建模 | 差速 / 阿克曼 / 麦轮全向模板；正逆运动学、可达性、敏感度分析；导出 JSON / YAML / URDF |
| 轮速里程计标定 | GT 参考 + 线性最小二乘，估计左右轮有效半径与有效轮距，含不确定度与激励充分性检查 |
| IMU 标定 | 静态零偏、Allan 方差（ARW / 零偏不稳定性）、加速度计六位置法 |
| 相机内参标定 | 棋盘格仿真 + Zhang 闭式解 + LM 精化（纯 numpy，无 OpenCV 依赖） |
| 激光 / 相机外参 | 平面手眼 AX=XB，网格搜索 + 黄金分割精化 |
| 时间同步检查 | 陀螺–里程计互相关估计时间偏移，统计抖动与丢包 |
| 标准运动测试 | 直线 / 原地旋转 / 方形 / 8 字；标定前后对比与重复性评估 |
| 诊断与报告 | 规则库给出整改建议；黑底 HTML 报告可直接打印 PDF |

---

## 系统架构

```text
平台建模层          差速 / 阿克曼 / 全向运动学 · 参数版本 · URDF 导出
仿真数据源层        隐藏真值 + 噪声 / 滑移 / 抖动 / 丢包
传感器标定层        里程计 · IMU · 相机 · 外参 · 时间同步
运动测试层          标准轨迹 · ATE/RPE · 标定前后对比
诊断与报告层        规则库 · 健康分 · HTML 验收报告
服务层              FastAPI REST + WebSocket 实时遥测
```

前端：

- `/` 产品落地页（纯黑营销页）
- `/console` 标定测试工作台（深色侧边栏布局）
- `/report/{pid}` 验收报告（可打印 PDF）

---

## 目录结构

```text
OmniBot-MCT/
├── run.py
├── requirements.txt
├── pyproject.toml
├── .env.example
├── data/
│   └── platform_presets.json      # 三款预设平台 (D1/A1/M1)
├── omnibot_mct/
│   ├── config.py
│   ├── schemas/                   # 平台 / 传感器数据契约
│   ├── modeling/                  # 运动学与导出
│   ├── sim/                       # 仿真真实机器人
│   ├── calibration/               # 六类标定算法
│   ├── testing/                   # 轨迹与评估
│   ├── diagnosis/                 # 诊断规则
│   ├── reports/                   # HTML 报告
│   └── server/                    # FastAPI + WebSocket
├── web/                           # 产品页 + 工作台
├── logs/                          # session_history.jsonl
└── tests/                         # 端到端自动化测试
```

---

## 快速开始

### 环境要求

- Python >= 3.10
- 浏览器推荐 Chrome / Edge

### 安装依赖

```powershell
cd "E:\Workspace\江苏大学合作\项目2：服务机器人移动平台建模与传感器标定测试系统开发\OmniBot-MCT"
python -m pip install -r requirements.txt
```

### 启动服务

```powershell
python run.py
```

启动后访问：

| 页面 | 地址 |
|------|------|
| 产品首页 | http://127.0.0.1:8100/ |
| 标定测试工作台 | http://127.0.0.1:8100/console |
| OpenAPI 文档 | http://127.0.0.1:8100/docs |
| 验收报告示例 | http://127.0.0.1:8100/report/MCT-D1 |

若页面样式未更新，请强制刷新（`Ctrl + F5`）。

### 运行测试

```powershell
python -m pytest -v
```

---

## 工作台使用说明

打开 http://127.0.0.1:8100/console ：

1. **场景剧本（推荐）**：侧栏按场景点播——基线漂移 → 里程计闭环 → IMU / 相机 / 外参 / 时间同步 → 验收对比 → 出报告。每个场景约 5–15 秒，适合讲解与验收。
2. **完整流水线（备用）**：侧栏底部可串播全部场景（约 40 秒），仅作通览，不建议作为主演示方式。
3. **平台建模**：编辑轮径 / 轮距等参数，做运动学分析与理想轨迹预览。
4. **传感器标定**：左侧选择标定项 →「运行标定」→ 质量合格后「应用到平台」。
5. **运动测试**：名义参数 / 标定后 / 对比测试；可开启「实时遥测」观看轨迹回放。
6. **诊断建议 / 报告导出**：查看整改建议，打开验收报告或导出 JSON / YAML / URDF。

> 含里程计与运动测试的场景请使用差速预设 **MCT-D1**。阿克曼 / 全向平台已支持建模与 IMU / 相机 / 外参 / 时间同步。

---

## 主要 API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 产品首页 |
| GET | `/console` | 标定测试工作台 |
| GET | `/report/{pid}` | HTML 验收报告 |
| GET | `/api/meta` | 标定类型 / 用例 / 默认阈值 |
| GET | `/api/platforms` | 平台列表 |
| GET/PUT | `/api/platforms/{pid}` | 读取 / 更新平台规格 |
| POST | `/api/platforms/{pid}/calibration/{kind}/run` | 运行标定 |
| POST | `/api/platforms/{pid}/calibration/{kind}/apply` | 应用标定 |
| POST | `/api/platforms/{pid}/tests/run` | 运行运动测试 |
| POST | `/api/platforms/{pid}/tests/compare` | 标定前后对比 |
| POST | `/api/platforms/{pid}/demo` | 一键演示 |
| GET | `/api/platforms/{pid}/export?fmt=json\|yaml\|urdf` | 参数导出 |
| WS | `/ws` | 实时遥测回放 |

---

## 技术栈

- 后端：Python · FastAPI · Uvicorn · Pydantic · NumPy
- 前端：原生 HTML / CSS / JS（纯黑产品页 + 深色工作台）
- 算法：纯 NumPy 实现（Zhang + LM、Allan 方差、手眼 AX=XB、互相关等），无 OpenCV / SciPy 依赖

---

## 版本

当前版本 `0.1.0`（阶段一桌面仿真闭环 Demo）。
