import cv2, torch, numpy as np
from pathlib import Path
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / "data/samples/my_photo.jpg"
CONF, IOU = 0.25, 0.5

model = YOLO(ROOT / "weights/yolo11n.pt")
net = model.model.to("cuda").eval()

img = cv2.imread(PATH)                                   # ← 为什么用 cv2 而不是 PIL？ ———— YOLO 训练时就是按 BGR + numpy 数组 这套流程走的，所以推理也用 cv2，保证"训练和推理的预处理完全一致"
im = LetterBox(640, auto=True, stride=32)(image=img)     # ← auto=True 是什么意思？ ———— 不强制正方形，而是让输出尺寸是 stride 的最小整数倍，且尽量接近原图比例。
"""
原图 3072×4096
    ↓ 等比例缩放
3072×4096
    ↓ auto=True，调整为 32 的倍数
480×640  ← 上下只填充 0 像素灰边
"""
print("letterbox 后：", im.shape, "原图：", img.shape)

x = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float()[None].to("cuda") / 255
#     ↑ 三个操作：(1) BGR→RGB  (2) HWC→CHW  (3) 加 batch 维 + 归一化  ← 每步都要能讲
"""
(1)::-1将BGR转变为RGB，.copy()是因为倒序后内存不连续，PyTorch要求连续
(2)torch.from_numpy()把numpy数组变成PyTorch张量，共享内存
(3).permute(2,0,1)是将(H,W,C)转变为(C,H,W)，PyTorch的卷积层要求输入是(通道, 高, 宽)格式
(4).float()是从unit8变为float32(神经网络只接受浮点数)，[None]可以在最前面加一维批次维，.to("cuda")把数据搬到显卡上，GPU算得快，/255是归一化
"""

with torch.no_grad():
    p = net(x)[0][0].T            # (N, 84)，你的图 N=6300

xywh = p[:, :4]
conf_all, cls_all = p[:, 4:].max(dim=1)

# xywh（中心点+宽高）→ xyxy（两个角点）
c, h = xywh[:, :2], xywh[:, 2:4] / 2
xyxy = torch.cat([c - h, c + h], dim=1)

keep_conf = conf_all > CONF
print(f"{len(p)} → conf>{CONF}: {int(keep_conf.sum())} 个")
boxes, scores, classes = xyxy[keep_conf], conf_all[keep_conf], cls_all[keep_conf]

def iou_one_to_many(box, boxes):
    """算 1 个框 和 N 个框 的 IoU，返回形状 (N,)"""
    # TODO: 交集的左上角 = 两者 x1 的最大值；右下角 = 两者 x2 的最小值
    inter_x1 = torch.maximum(box[0], boxes[:, 0])
    inter_y1 = torch.maximum(box[1], boxes[:, 1])
    inter_x2 = torch.minimum(box[2], boxes[:, 2])
    inter_y2 = torch.minimum(box[3], boxes[:, 3])

    # TODO: 交集面积要 clamp(0)，不能出负数
    inter_w = (inter_x2 - inter_x1).clamp(min=0)  # ← clamp(0) 防止负数
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_h * inter_w

    # TODO: IoU = 交集 / (并集)，并集 = a1 + a2 - 交集
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union_area = box_area + boxes_area - inter_area
    Iou = inter_area / (union_area + 1e-6)
    
    return Iou

def nms(boxes, scores, iou_thr):
    """返回保留下来的下标列表"""
    # TODO: 按 scores 从大到小排序
    order = scores.argsort(descending=True)  # ← 降序排列
    boxes = boxes[order]
    kept = []  # 保留的下标

    # TODO: 取出第一个（最自信的），留下它
    while len(boxes) > 0:
        kept.append(order[0].item())
        if len(boxes) == 1:
            break

    # TODO: 算它和剩下的所有框的 IoU，把 > iou_thr 的扔掉
        ious = iou_one_to_many(boxes[0], boxes[1:])
        keep_mask = ious <= iou_thr  # ← 只保留 IoU 小的

    # TODO: 对剩下的重复，直到没有框
        boxes = boxes[1:][keep_mask]
        order = order[1:][keep_mask]    

    return kept


# 按类别分组做 NMS（不同类别的框就算重叠也不能互相压）
kept = []
for c in classes.unique():
    idx = (classes == c).nonzero(as_tuple=True)[0]
    for k in nms(boxes[idx], scores[idx], IOU):
        kept.append(int(idx[k]))
kept.sort(key=lambda i: -float(scores[i]))
print(f"NMS 之后：{len(kept)} 个框")

# 换算回原图坐标
final = scale_boxes(im.shape[:2], boxes[kept], img.shape[:2])
for i, box in zip(kept, final):
    print(f"  {model.names[int(classes[i])]:12s} conf={float(scores[i]):.3f} "
          f"xyxy={[round(float(v), 1) for v in box]}")


# 官方一把梭
r = model(PATH, conf=CONF, iou=IOU, verbose=False)[0]
print(f"\n官方：{len(r.boxes)} 个框")
for b in r.boxes:
    print(f"  {r.names[int(b.cls)]} conf={float(b.conf):.3f} "
          f"xyxy={[round(float(v),1) for v in b.xyxy[0]]}")
print()

