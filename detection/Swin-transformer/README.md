Swin-transformer用于目标检测中的相关组件，这里使用yolov8的neck和head
## Structure
```
Swin-transformer/
|--dataset.py #构造数据集
|--yolo_head.py #yolov8的neck和head
|--loss.py #v8损失函数
|--main.py
|--nms.py #NMS
|--swin_transformer.py #backbone代码
|--ops.py #bbox_iou,xyxy2xywh..
|--tal.py #TaskAlignedAssigner
|--block.py #C2f模块
```
