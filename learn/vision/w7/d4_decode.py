import cv2, torch
from pathlib import Path
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

ROOT = Path(__file__).resolve().parents[3]
model = YOLO(ROOT / "weights/yolo11n.pt")
net = model.model.to("cuda").eval()     # ← 为什么要 to + eval，只 to 行不行？ ———— eval() 不是让推理变快，是让“同一个输入给出同一个答案”

img = cv2.imread(str(ROOT / "data/samples/my_photo.jpg"))        # BGR，HWC
im = LetterBox(640, auto=True, stride=32)(image=img)             # → (480, 640, 3)
x = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float()[None].to("cuda") / 255

with torch.no_grad():
    out = net(x)

print("返回类型：", type(out), "长度：", len(out))
print("out[0] 形状：", tuple(out[0].shape))     # (1, 84, 6300) # 6300 = (480/8)*(640/8)+(480/16)*(640/16)+(480/32)*(640/32), 84 = 4 + 80（4是cxcywh，80是80个类别的置信度）
print("out[1] 类型：", type(out[1]))            # dict，训练时才用，今天不管

p = out[0][0].T                                 # ← 为什么要 .T？ ———— 原来想遍历6300个框需要按列取，现在按行取
print("转置后：", tuple(p.shape))               # (6300, 84)

p = out[0][0].T                    # (6300, 84)
boxes_xywh = p[:, :4]              # (6300, 4)
scores = p[:, 4:]                  # (6300, 80)
conf, cls = scores.max(dim=1)      # ← max(dim=1) 是在哪个方向取最大？ ———— 横向，从左往右
# PyTorch 的 max(dim=...) 非常贴心，它不仅告诉你最大值是多少，还告诉你最大值在哪个位置

i = conf.argmax()
print(f"最自信的格子：第 {int(i)} 个")                                       # 最自信的格子：第 6129 个
print(f"  xywh={[round(float(v),1) for v in boxes_xywh[i]]}")              #   xywh=[332.7, 202.9, 440.8, 265.2]
print(f"  分数={float(conf[i]):.3f}  类别={model.names[int(cls[i])]}")      #   分数=0.445  类别=suitcase
print(f"6300 个格子里，conf>0.001 的有 {(conf > 0.001).sum()} 个")           # 6300 个格子里，conf>0.001 的有 122 个
print(f"6300 个格子里，conf>0.25  的有 {(conf > 0.25).sum()} 个")            # 6300 个格子里，conf>0.25  的有 4 个

"""
- 为什么框是 x, y, w, h 而不是 x1, y1, x2, y2？（提示：想想"格子中心点 + 往外扩多少"这个思路） ———— YOLO将画面切成规整的小格子，得到中心坐标和宽高可以推算出左上角的和右下角的坐标，如x1 = cx - w/2
- 6300 个格子里，为什么 60×80 那个尺度最多？它负责大物体还是小物体？ ———— 60 = 480/80, 80 = 640/8，是由网络输出的特征图相对原图的下采样倍数为8分割而来的；小物体
"""