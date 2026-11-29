# 传感器日志分析

读一份温湿度传感器日志，跳过脏数据，算出统计量，画成两张图。

## 看到什么

![温度曲线](figs/temp_line.png)

![温湿度双子图](figs/temp_humidity.png)

上图是 40 个采样点的温度曲线与均值线；下图是温度、湿度双子图，共用时间轴。

## 怎么跑

```
pip install -r requirements.txt
python src/plot_sensor.py
```

脚本不会读取运行目录，数据路径和输出路径都从脚本自身位置推算，因此在任何目录下运行都可以。
输出写在 `figs/temp_humidity.png`。

## 数据格式

`data/sensor_log.csv` 共 44 条数据，其中 4 条是刻意构造的脏数据，清洗后剩 40 条有效。

要处理自己的数据，把 CSV 改名为 `sensor_log.csv` 放进 `data/` 覆盖即可，但必须满足：

| 要求 | 违反后果 |
|---|---|
| 第 1 行是表头 `time,temp,humidity` | 会被当成数据行，转换失败后跳过 |
| 每个数据行恰好 3 列 | 缺列/多列 → 跳过并打印原因 |
| 第 2、3 列必须是数字 | 转 `float` 失败 → 跳过并打印原因 |

跳过的行会打印行号和原因，不会静默丢弃。

## 学习记录

`learn/` 目录是 PyTorch 上手练习（2026.11）：

| 文件 | 内容 |
|---|---|
| `day1_check_env.py` | 环境验证：CUDA 可用性 + sm_120 内核实测 |
| `day2_tensor.py` | 张量四件套：data / shape / dtype / device |
| `day3_ops.py` | 逐元素乘 vs 矩阵乘、广播 |
| `day4_index.py` | 索引切片、布尔索引 |
| `day5_autograd.py` | 自动求导，手推结果对照 |
| `day6_train.py` | 最小训练循环（y = 3x + 2 拟合） |
| `day7.py` | 回炉重写：自动求导 + 梯度累加对照 |

## 卷积实验（W6）

不调用框架，用两层 for 循环自己实现 3×3 卷积，再用六种核对同一张照片做处理：

![六种卷积核](figs/w6_kernel_grid.png)

| 核 | 作用 | 现象 |
|---|---|---|
| identity | 原样输出（对照组） | 与原图无差别 |
| blur | 邻域平均 | 网格纹理变软 |
| sobel_x | 竖直边缘 | 只留滚轮竖边、鼠标左右轮廓 |
| sobel_y | 水平边缘 | 只留桌面横向木纹 |
| sharpen | 强化边缘 | 木纹和网格纹变硬 |
| emboss | 浮雕 | 一侧亮一侧暗 |

### 手写实现 vs PyTorch

`conv2d_naive`（numpy，约 40 行）与 `F.conv2d(img, k, groups=3)` 逐元素一致：

```python
np.allclose(out_naive.transpose(2, 0, 1), out_fw[0].numpy(), atol=1e-3)   # → True
```

### 速度实测

同一张 480×270 三通道图，一次 3×3 卷积：

| 做法 | 单次耗时 | 相对手写 |
|---|---|---|
| 手写 numpy 双层循环 | ~1740 ms | 1× |
| `F.conv2d`（CPU） | ~0.13 ms | ~13000× |
| `F.conv2d`（GPU，RTX 5060） | ~0.037 ms | ~47000× |

差距不来自语言本身：PyTorch 是 C++ 实现 + 24 线程 + oneDNN 优化内核，三层叠加才有这个量级。

### 卷积 → 池化

![池化](figs/w6_pooling.png)

同一张 Sobel 特征图做三次 2×2 max pooling：
`(268, 478) → (134, 239) → (67, 119) → (33, 59)`

鼠标变成几个亮块，但**位置没变**——这就是卷积网络里"平移不变性"的来处。

### 代码

| 文件 | 内容 |
|---|---|
| `learn/vision/d1_image.py` | 读图：shape / dtype / 三通道拆解 / 0—255 与 0—1 的坑 |
| `learn/vision/d2_pixels.py` | 纯切片改像素：裁剪、翻转、灰度、提亮、二值化 |
| `learn/vision/d3_conv_manual.py` | **手写 3×3 卷积** + 恒等核验证 + Sobel |
| `learn/vision/d4_kernels.py` | 六种核对比图 |
| `learn/vision/d5_torch_conv.py` | 框架版结果验证 + 三档测速 |
| `learn/vision/d6_pool_detect.py` | 池化 + 目标检测概念 |
| `learn/vision/d7.py` | 回炉重写 `conv2d_naive`（不看资料） |

手写笔记：`figs/w6_notes.jpg`

## 目标检测实验（W7）

用 Ultralytics YOLO11n 对自己的照片做推理，结果 **suitcase 0.45**（画面里其实是一只鼠标）。

**没有用 `plot()`**，而是从原始输出 `(1, 84, 6300)` 自己解码：
6300 = 80×60 + 40×30 + 20×15（三个尺度网格相加；图是 4:3，所以不是教程里的 8400），
84 = 4（cx, cy, w, h）+ 80（COCO 类别分数）。

手写 IoU + NMS 与官方结果对齐：conf 0.445 vs 0.446，坐标差 < 0.5 px；
在 IoU = 0.1 / 0.3 / 0.5 / 0.9 四组阈值下框数 **7 / 8 / 12 / 23**，与官方完全一致。

| 阶段 | 原图 4096×3072 | 已缩到 640×480 |
| --- | --- | --- |
| 端到端 CPU | 约 90 ms | 约 25 ms |
| 端到端 GPU | 约 70 ms | 约 12 ms |
| 其中纯推理 | 29 / 11 ms | — |

结论：端到端 GPU 只比 CPU 快约 1.3 倍。因为约 2/3 时间花在读盘解码（只有 CPU 能做），
不是花在计算上——这部分开销不随设备变化。

![first box](figs/w7_first_box.jpg)

## 历史错误

- matplotlib 中文变方块 —— 需设 `font.sans-serif`，Windows 用 `Microsoft YaHei`
- `ax[0] = plt.plot(...)` 后报 AttributeError —— `plot()` 返回列表不是 Axes，赋值覆盖了 Axes 
- 绝对路径导致更换设备无法使用 —— 改用 `__file__` 推算
- `imshow` 传 4 维张量报 `Invalid shape (1,1,H,W)` —— 张量取 `[0, 0]` 变回 `(H,W)` 再画
- `vmin/vmax` 对 **RGB 图像无效** —— 只对单通道 + colormap 生效；彩色图按 dtype 判范围（float→0—1，int→0—255）
- `torch.tensor(整数列表)` 默认 **int64** —— 卷积核必须 `dtype=torch.float32`，否则报 `FloatTensor and LongTensor`
- `.to("cuda")` **不接返回值** —— 张量不动，且不报错，只是全程在 CPU 上算
- `uint8` 直接加减会**回绕** —— `234+50→28`、`96-97→255`；算之前先转 `float32` 或 `int16`

## 作者

Yixuan Tong