# DF-AMEF `modelv1.0` — 代码审计导读（纯电池级碳酸锂主干）

本代码包（`modelv1.0`）为面向期刊审稿与代码审计的净化定稿版本，**主干模型 100% 面向电池级碳酸锂（Lonzhong / Wind），对工业硅（SI）实现物理级代码隔离**。

## 文件结构与审计边界

| 文件 | 角色定位 | SI 隔离状态 |
| --- | --- | --- |
| `modelv1_0_core.py` | **碳酸锂核心位置引擎**（Stage 1 双视角满秩回归与直测树、Track 1 短轨 T+1..T+3、Track 2 长轨 Stage 2–3c） | **零 SI 引用 / 零门控耦合** |
| `modelv1_0_forecast.py` | **碳酸锂主入口与 Stage 4 分布头**（因果 KDE-高斯六档概率、方向与条件三档汇总） | **零 SI 引用 / 零门控耦合** |
| `modelv1_0_features.py` | **碳酸锂因果特征与信号管线**（17:00 CST 截点对齐、因果波动率、慢趋势 OOF、回撤与冲击信号） | **零 SI 引用 / 零外部库存死代码** |
| `modelv1_0_utils.py` | **纯数学与统计检验工具**（因果滚动中位数、Holm 校正、严格评分规则） | **纯数学通用函数** |
| `modelv1_0_si_validation.py` | **Section 5 独立泛化验证加载器**：将工业硅 SI 对齐至同构输入字典后，**无特调直接代入 `predict_from_inputs()`** | 仅 Section 5 实验调用，主干绝不 import |
| `modelv1_0_si_adapter.py` | **Section 5.4 诊断后概念验证后处理插件**：平盘门控 L1 收缩（独立封装于主干之外） | 仅 Section 5.4 实验调用，主干绝不 import |
| `modelv1_0_verify.py` | **自动化零泄漏与隔离审计脚本**：检查点逐位比对（$<10^{-11}$）、时间截断/未来扰动不变性、运行时 SI 隔离断言 | 覆盖 LZ / Wind / SI |

## 一键代码审计命令

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3.13 -B modelv1.0/modelv1_0_verify.py LZ && \
  python3.13 -B modelv1.0/modelv1_0_verify.py Wind && \
  python3.13 -B modelv1.0/modelv1_0_verify.py SI && \
  python3.13 -B modelv1.0/modelv1_0_verify.py SI --adapter
```
