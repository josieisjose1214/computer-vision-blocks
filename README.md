# computer-vision-blocks
Reusable computer vision building blocks. 

This repository focuses on modular components that frequently appear across vision research and practice, such as detection heads, post-processing operators, and data I/O utilities.
## Requirements
- Pytorch
## Repository Structure
The repository is organized by task first, and by model second.
```
vision-blocks/
├── detection/
│ ├── YOLOv8/
│ │ ├── README.md # Model-specific notes and design choices
│ │ ├── head.py # Detection head implementation
│ │ ├── nms.py # NMS
│ │ ├── loss.py # Loss functions
│ │ ├── dataset.py # Dataset / data loading utilities
│ │ └── other operators and blocks
│ │
│ └── Swin-transformer/
│ ├── README.md
│ ├── main.py # train, eval & test
│ ├── swin_transformer.py # Swin-tansformer model
│ ├── loss.py
│ ├── nms.py #NMS
│ ├── yolo_head.py # swin-transformer as backbone and yolov8 head
│ └── others
│
├── classification/
│ ├── Swin-transformer/
│ │ ├── README.md
│ │ ├── class_loss.py # loss function
| | ├── swin_transformer.py # swin-tansformer model
│ │ └── swin_classification.py #dataset, model construction, train&eval
│ │
│ └── /
│ ├── README.md
│ └── .py
│
├── segmentation/
│ ├── Swin_transformer/
│ │ ├── README.md
│ │ ├── hrnet.py # HRNet as segmentation head
│ │ ├── loss.py
│ │ ├── dataset.py
│ │ ├── mian.py # train, eval & test
│ │ └── other operators
│ │
│ └── deeplabv3/
│ ├── README.md
│ └── head.py
│
├── counting/
│ ├── density_map/
│ │ ├── README.md
│ │ ├── head.py
│ │ ├── loss.py
│ │ └── dataset.py
│ │
│ └── detection_based/
│ ├── README.md
│ └── head.py
│
└── metrics/
├── gradCAM/
└── others
```
