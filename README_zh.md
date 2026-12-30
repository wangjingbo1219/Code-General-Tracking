# Code General Tracking

**宇树 G1 人形机器人的动作跟踪控制器，纯代码。** 没有神经网络，没有训练，控制器里没有物理引擎。只读关节、IMU 和自己上一条指令，跟踪一段人的动作。所有动作用同一套参数。代码由 AI（Claude）编写。[English](README.md)

> 只在仿真里考过，没上过真机，请不要直接上。

## 安装和使用

需要 Python 3.10 以上和 `gcc`（C 文件第一次运行时自动编译）。

```bash
pip install -e ".[sim,test]"
python scripts/example.py                                # 下蹲三次，不需要 MuJoCo，也不用下载
python scripts/get_data.py                               # 把场景和动作下载到 data/（约 120 MB）
python scripts/run_mujoco.py walk2_subject1 --start 103  # 跟踪一段动作；--view 开窗口，--save run.npz 存姿态
python scripts/evaluate.py --jobs 8                      # 考试：194 段
python -m pytest                                         # 快速检查
```

## 原理

1. **预览**：在接下来 0.86 秒的参考动作附近把机器人线性化，算出每种误差的代价。
2. **往前模拟**：每一步用自己写的物理和精确导数模拟 0.4 秒，改进一次计划（iLQR）。
3. **状态估计**：用动量守恒和踩稳的脚估计躯干的速度和高度；同时学延迟、摩擦、质量、加速度的偏差。

## 成绩

SONIC 公开的 MuJoCo 场景（带手的 G1，36.2 kg），194 段没有用来调参的 LAFAN1 片段，每段 10 秒，没有噪声和推力。

| 走完的段数 | 本代码，三次 | SONIC 公开权重，一次 |
|---|---|---|
| 全部 194 段 | 169, 163, 162 | 159 |
| 不算摔倒爬起，164 段 | 152, 149, 148 | 153 |
| 走路，30 段 | 29, 29, 29 | 30 |
| 跳跃，14 段 | 9, 10, 7 | 12 |
| 摔倒爬起，30 段 | 17, 14, 14 | 6 |

单段结果有偶然性，请多跑几次再比较。完整表格见英文版，逐段结果见 `benchmark/results.json`。

## 注意

- 传感器没有噪声；第一步假设机器人正好在参考动作的起始姿态和速度上。
- 接触参数是照着 MuJoCo 选的，考试也在 MuJoCo 里。
- 只考了一个数据集；SONIC 有没有用它训练过，不知道。
- 调参请只用 `development` 那 182 段。

## 许可

还没有选定，在此之前保留所有权利。用到的别人的东西见 [THIRD_PARTY.md](THIRD_PARTY.md)。LAFAN1 是 CC BY-NC-ND 4.0，不在本仓库里。
