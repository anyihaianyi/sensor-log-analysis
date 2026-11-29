import torch
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
model = YOLO(ROOT / "weights/yolo11n.pt")
net = model.model                      # ← model 和 model.model 差在哪？ ———— model是一个完整的训练好的模块，model.model是其中的一个神经网络
print("网络类型：", type(net))
print("层数：", len(net.model))
print("类别数：", net.yaml["nc"])

print("\n--- scales（尺寸系数）---")
print(net.yaml["scales"])

print("\n--- 用 hook 抓每层的输出形状 ---")
shapes = {}
hooks = []
for i, layer in enumerate(net.model):
    hooks.append(layer.register_forward_hook(
        lambda m, inp, out, i=i: shapes.__setitem__(
            i, tuple(out[0].shape) if isinstance(out, (list, tuple)) else tuple(out.shape))
    ))

x = torch.zeros(1, 3, 640, 640)         # ← 为什么是 3 通道、640×640？ ———— 在深度学习中，图片是一个四维的张量，包含（批次，通道，高，宽），3通道分别对应RGB，YOLO系列模型在设计和训练时，默认的标准输入尺寸就是640×640
net.eval()
with torch.no_grad():
    out = net(x)
for h in hooks:
    h.remove()

for i in range(len(net.model)):
    print(f"{i:2d}  {net.model[i].type.split('.')[-1]:10s}  {shapes.get(i)}")


c0 = net.model[0]
print(c0.conv.out_channels)                  # 16  ← 它自己报的
print(c0.conv.kernel_size, c0.conv.stride)   # (3,3) (2,2) ← 和 [64,3,2] 后两位对上

print(net.model[7].conv.out_channels)