import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import time
import shutil

from PIL import Image
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader

from torchvision import datasets, models, transforms
from swin_transformer import SwinTransformer
from class_loss import ClassificationLoss

# setup cuda/cpu
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

# load swin-transformer_tiny
swin=SwinTransformer(
    img_size=448,
    patch_size=4,
    in_chans=3,
    num_classes=8,          # 不需要官方分类头
    embed_dim=96,
    depths=[2, 2, 6, 2],
    num_heads=[3, 6, 12, 24],
    window_size=7,
    drop_path_rate=0.1
)
ckpt_path = "swin_weights/swin_tiny_patch4_window7_224_22k.pth"
checkpoint = torch.load(ckpt_path, map_location="cpu")
msg = swin.load_state_dict(checkpoint, strict=False)
print(msg)

# prepare datasets
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(448),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(448),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}
ROOT_PATH = './datasets/class_disease/classification_dataset'
image_datasets = {
    x: datasets.ImageFolder(os.path.join(ROOT_PATH, x), data_transforms[x])
    for x in ['train', 'val']
}

batch_size = 16
num_workers = 4

data_loaders = {x: DataLoader(image_datasets[x], shuffle=True, batch_size=batch_size, num_workers=num_workers) for x in
                ['train', 'val']}

class_names = image_datasets['train'].classes
print(class_names)

# 训练日志等输出设置
timestamp = time.strftime('%Y%m%d_%H%M%S')
out_dir = os.path.join('runs_classify', timestamp)
os.makedirs(out_dir, exist_ok=True)
best_model_path = os.path.join(out_dir, 'best_acc.pth')
last_model_path = os.path.join(out_dir, 'last.pth')
log_path = os.path.join(out_dir, 'log.txt')
log_file = open(log_path, 'a', encoding='utf-8')
log_file.write('\n========== training: {} ==========\n'.format(
    time.strftime('%Y-%m-%d %H:%M:%S')))
log_file.flush()
best_acc = 0.0


# 创建模型分类头
# class ClassificationHead(nn.Module):
#     def __init__(self, dim, num_classes):
#         super().__init__()
#         self.pool = nn.AdaptiveAvgPool2d((1, 1))
#         self.fc = nn.Linear(dim, num_classes)

#     def forward(self, feats):
#         print(feats.shape)#[16,768]
# #         x = feats[-1]      # (B, N, C)
# #         B, N, C = x.shape
# #         H = W = int(N ** 0.5)

# #         x = x.transpose(1, 2).reshape(B, C, H, W)  # (B, C, H, W)
# #         x = self.pool(x).flatten(1)               # (B, C)
#         x = self.fc(x)
#         return x


class VisionTransformerClassifier(nn.Module):
    def __init__(self):
        super(VisionTransformerClassifier, self).__init__()
        self.transformer = swin
        #self.classifier =ClassificationHead(768, 8)

    def forward(self, x):
        x = self.transformer(x,return_stages=False, flatten_ft=True)  # 拿到多stage的特征
        #x = self.classifier(x)
        return x


#model = VisionTransformerClassifier()
model=swin
model = model.to(device)

for name, param in model.named_parameters():
    if "head" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False


criterion = ClassificationLoss(ignore_index=255)
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4
)

# train
# num_epoch = 300
# for epoch in range(num_epoch):
#     model.train()
#     running_loss = 0.0
#     running_corrects = 0
#     running_total = 0

#     loop = tqdm(data_loaders['train'], desc=f"Epoch [{epoch}/{num_epoch}]")
#     for idx, (features, labels) in enumerate(loop):
#         features = features.to(device)
#         labels = labels.to(device)

#         optimizer.zero_grad()
#         outputs = model(features,return_stages=False, flatten_ft=True)
#         loss = criterion(outputs, labels)

#         _, preds = torch.max(outputs, 1)
#         running_loss += loss.item() * features.size(0)
#         running_corrects += (preds == labels).sum().item()
#         running_total += labels.size(0)

#         loss.backward()
#         optimizer.step()

#         loop.set_postfix(loss=running_loss / running_total, acc=running_corrects / running_total)
#     epoch_acc = running_corrects / running_total
#     if epoch_acc > best_acc:
#         best_acc = epoch_acc
#         torch.save(model.state_dict(), best_model_path)
#     print(f"Epoch {epoch}: acc={epoch_acc:.3f}, loss={running_loss / running_total:.4f}, best_acc={best_acc:.3f}")
#     # 把本轮结果写进 log.txt
#     log_file.write('Epoch {:03d} | loss={:.4f} | acc={:.4f} | lr={:.2e} | best_acc={:.4f}\n'
#                    .format(epoch, running_loss / running_total,
#                            epoch_acc, optimizer.param_groups[0]['lr'], best_acc))
#     log_file.flush()

# torch.save(model.state_dict(), last_model_path)

correct = 0
total = 0

test_predicted = []
test_labels = []

model.load_state_dict(torch.load("./runs_classify/20260131_111447/best_acc.pth", map_location=device))
model.to(device)
model.eval()

with torch.no_grad():
    for features, labels in data_loaders['val']:
        features = features.to(device)
        labels = labels.to(device)

        outputs = model(features,return_stages=False, flatten_ft=True)

        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        print("outputs:", outputs.shape)
        print("predicted:", predicted.shape)
        print("labels:", labels.shape)
        correct += (predicted.to(device) == labels).sum().item()
        test_labels += (labels.cpu().numpy().tolist())
        test_predicted += (predicted.cpu().numpy().tolist())

print(f'Accuracy of the network on the {len(data_loaders["val"]) * 6} test images: {100 * correct // total} %')
print(classification_report(test_labels, test_predicted, target_names=class_names))
report_str = classification_report(test_labels, test_predicted, target_names=class_names)
log_file.write('\n-------test------\n')
log_file.write('test accuracy: {:.4f} %\n'.format(100 * correct / total))
log_file.write(report_str)
log_file.close()
cm = confusion_matrix(test_labels, test_predicted)
df_cm = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
)


def show_confusion_matrix(confusion_matrix):
    hmap = sns.heatmap(confusion_matrix, annot=True, fmt="d", cmap="Blues")
    plt.ylabel("Surface Ground Truth")
    plt.xlabel("Predicted Surface")
    plt.legend()


show_confusion_matrix(df_cm)




