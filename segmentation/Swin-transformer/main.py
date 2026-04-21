import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import os
import time
from tqdm import tqdm

import transforms as T
from swin_transformer import SwinTransformer
from hrnet import HighResolutionHead,Downsampler
from loss import SoftMaxwithLoss
from dataset import SegmentWheat
from utils import AverageMeter,ConfusionMatrix

#超参数设置
num_classes=3
batch_size=16
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
epoch=300
eval_freq=10
lr=1e-4
out_dir='run_segment'
os.makedirs(out_dir, exist_ok=True)
log_path= os.path.join(out_dir, 'log.txt')
log_file = open(log_path, 'a', encoding='utf-8')
log_file.write('\n========== training: {} ==========\n'.format(
               time.strftime('%Y-%m-%d %H:%M:%S')))
log_file.flush()

#数据增强
class SegmentTrain:
    def __init__(self, base_size, crop_size, hflip_prob=0.5, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        min_size = int(0.5 * base_size)
        max_size = int(2.0 * base_size)

        trans = [T.RandomResize(min_size, max_size)]
        if hflip_prob > 0:
            trans.append(T.RandomHorizontalFlip(hflip_prob))
        trans.extend([
            T.RandomCrop(crop_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
        self.transforms = T.Compose(trans)

    def __call__(self, img, target):
        return self.transforms(img, target)

class SegmentEval:
    def __init__(self, base_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.transforms = T.Compose([
            T.RandomResize(base_size, base_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, img, target):
        return self.transforms(img, target)

def get_transform(train=True):
    base_size = 448
    crop_size = 448

    return SegmentTrain(base_size, crop_size) if train else SegmentEval(base_size)

#构造数据集
train_set=SegmentWheat(path='./datasets/segmentation_datset',split='train',transform=get_transform(True))
test_set=SegmentWheat(path='./datasets/segmentation_datset',split='test',transform=get_transform(False))
val_set=SegmentWheat(path='./datasets/segmentation_datset',split='val',transform=get_transform(False))

train_loader=DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4,collate_fn=train_set.collate_fn(batch_size))
test_loader=DataLoader(test_set, batch_size=batch_size,shuffle=False,num_workers=4,collate_fn=test_set.collate_fn(batch_size))
val_loader=DataLoader(val_set, batch_size=batch_size,shuffle=False,num_workers=4,collate_fn=val_set.collate_fn(batch_size))

#构造模型
class swin_seg(nn.Module):
    def __init__(self,num_output=3):
        super(swin_seg, self).__init__()
        self.backbone = SwinTransformer(
            img_size=448,
            patch_size=4,
            in_chans=3,
            num_classes=0,  # 不需要官方分类头
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=7,
            drop_path_rate=0.1
        )
        ckpt_path = "swin_weights/swin_tiny_patch4_window7_224_22k.pth"
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        msg = self.backbone.load_state_dict(checkpoint, strict=False)
        print(msg)

        self.downsampler=Downsampler(dims=[192, 384, 768, 768],channels=[18, 36, 72, 144],input_res=[28, 14, 7, 7])
        self.head=HighResolutionHead(backbone_channels=[18, 36, 72, 144],num_outputs=num_output)

    def forward(self,x):
        x=self.backbone(x,return_stages=True, flatten_ft=False)
        x=self.downsampler(x)
        x = self.head(x)
        # Tasks that output feature maps
        output = x.permute(0, 2, 3, 1)
        _, output = torch.max(output, dim=3)
        return output#[B,H,W]，表示每个位置是一个数值，数值表示当前像素在通道n上的值最大，也就是属于类别n；

def train_one_epoch(model,optimizer,criterion,train_loader,epoch,device):
    model.train()
    total_loss_meter = AverageMeter()

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} Training")
    for i, (imgs, targets) in enumerate(pbar):
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(imgs) #[B,H,W]
        loss = criterion(outputs,targets)
        loss.backward()
        optimizer.step()

        ltotal = loss.item()
        total_loss_meter.update(ltotal, imgs.size(0))
        # 更新 tqdm 描述
        pbar.set_postfix({
            'Total_Loss': f"{total_loss_meter.avg:.4f}",
        })
    return total_loss_meter.avg

def eval(model,test_loader,num_classes,device):
    model.eval()
    pbar = tqdm(test_loader, desc="Validating")
    confmat = ConfusionMatrix(num_classes)

    for i, (imgs, targets) in enumerate(pbar):
        imgs = imgs.to(device)
        with torch.no_grad():
            outputs = model(imgs)
            confmat.update(targets.flatten(), outputs.argmax(1).flatten())

    confmat.reduce_from_all_processes()
    return confmat

def main():
    model=swin_seg(num_output=num_classes)
    model=model.to(device)

    optimizer=torch.optim.AdamW(model.parameters(),lr=lr)
    criterion=SoftMaxwithLoss(ignore_index=255)

    best_loss = 1000
    best_mIoU = 0
    best_model_path = os.path.join(out_dir, 'best_model.pth')
    last_model_path = os.path.join(out_dir, 'last_model.pth')

    for ep in range(epoch):
        train_loss = train_one_epoch(model, optimizer, criterion, train_loader, ep, device)
        if train_loss<best_loss:
            best_loss=train_loss
        print(f'Epoch {ep} Loss: {train_loss}, Best Loss: {best_loss}')
        log_file.write('Epoch {:03d} | train loss={:.4f} | Best Loss: {:.4f}\n'
                   .format(ep, train_loss, best_loss))

        if ep%eval_freq==0:
            confmat=eval(model,val_loader,num_classes,device)
            val_info = str(confmat) #调用类内部的__str__
            print(val_info)
            _,_,iou=confmat.compute()
            mIoU = iou.mean().item() * 100
            if mIoU>best_mIoU:
                best_mIoU = mIoU
                torch.save(model.state_dict(), best_model_path)
                print(f'Best mAP: {best_mIoU}, save model.')

            log_file.write('[Validation]\n')
            log_file.write(f'{val_info}\n')
            log_file.write('[Validation] Epoch {:03d} | val mAP={:.4f} | Best mAP: {:.4f}\n'
                           .format(ep, mIoU, best_mIoU))
            log_file.flush()

    torch.save(model.state_dict(), last_model_path)

    # 测试
    log_file.write('\n-------testing-------\n')
    log_file.flush()
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    confmat = eval(model, test_loader, num_classes,device)
    test_info=str(confmat)
    log_file.write(f"\nTest\n ")
    log_file.write(f"{test_info} \n")
    log_file.close()
    print(f"Test finished!")
    print(f"{test_info}")

if __name__ == '__main__':
    main()


