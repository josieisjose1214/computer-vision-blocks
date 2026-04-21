import torch
import torch.nn as nn
import torch.nn.functional as F

class ClassificationLoss(nn.Module):
    """
    Classification loss for image classification task.
    Handles 4D output [batch_size, num_classes, H, W] from decoder and 1D labels [batch_size].
    Uses global average pooling to convert 4D output to 2D [batch_size, num_classes].
    """

    def __init__(self, ignore_index=255):
        super(ClassificationLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.ignore_index = ignore_index

    def forward(self, out, label):
        """
        Args:
            out: Model output [batch_size, num_classes, H, W] or [batch_size, num_classes]
            label: Ground truth labels [batch_size] or [batch_size, 1]
        """
        assert not label.requires_grad

        # 处理label格式：确保是1D张量
        if label.dim() > 1:
            label = label.squeeze().long()
        else:
            label = label.long()

        # 处理out格式：如果是4D，使用全局平均池化转换为2D
        if out.dim() == 4:
            # [batch_size, num_classes, H, W] -> [batch_size, num_classes]
            out = F.adaptive_avg_pool2d(out, (1, 1))
            out = out.view(out.size(0), out.size(1))  # [batch_size, num_classes]
        elif out.dim() == 3:
            # [batch_size, num_classes, L] -> [batch_size, num_classes]
            out = out.mean(dim=2)
        elif out.dim() == 2:
            # 已经是2D [batch_size, num_classes]
            pass
        else:
            raise ValueError(f"Unexpected output shape: {out.shape}")

        # 确保out是2D [batch_size, num_classes]
        assert out.dim() == 2, f"Expected 2D output after processing, got {out.dim()}D"
        assert label.dim() == 1, f"Expected 1D label, got {label.dim()}D"

        # 过滤掉ignore_index的样本
        if self.ignore_index is not None:
            valid_mask = (label != self.ignore_index)
            if valid_mask.sum() == 0:
                # 如果没有有效样本，返回零损失
                return torch.tensor(0.0, device=out.device, requires_grad=True)
            out = out[valid_mask]
            label = label[valid_mask]

        loss = self.criterion(out, label)
        return loss