Swin-transformer用于语义分割中的相关组件，这里使用hrnet作为分割头
## Structure
```
Swin-transformer/
|--dataset.py #构造数据集
|--hrnet.py #语义分割头
|--loss.py #损失函数
|--main.py
|--swin_transformer.py #backbone代码
|--transforms.py #用于数据增强的变换
|--utils.py #AverageMeter和计算混淆矩阵\mIoU
```
