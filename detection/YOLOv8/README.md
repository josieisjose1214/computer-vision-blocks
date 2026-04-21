# README

YOLOv8用于目标检测中的相关组件

## Structure

```
YOLOv8/
|--block.py #C2f模块，Detect Layer中的DFL模块
|--loss.py #YOLOv8的检测损失，包含cls loss+bbox loss+dfl loss
|--nms.py #用于eval时的后处理
|--ops.py #xyxy2xywh, xywh2xyxy, bbox_iou等常用算子
|--tal.py #TaskAlignedAssigner, make_anchors, bbox2dist, dist2bbox
|--yolo_head.py #Neck+Head (Neck是非官方结构)
```

