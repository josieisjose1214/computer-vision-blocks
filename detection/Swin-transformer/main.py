from dataset import WheatDetectDataset
from yolo_head import YOLOHead
from swin_transformer import SwinTransformer
from loss import v8DetectionLoss
from tal import AverageMeter
from nms import non_max_suppression
from ops import xywh2xyxy, box_iou

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import time
import math

#超参数
batch_size=16
lr=1e-4
epoch=300
eval_freq=10
out_dir='run_detect'
os.makedirs(out_dir, exist_ok=True)
log_path= os.path.join(out_dir, 'log.txt')
log_file = open(log_path, 'a', encoding='utf-8')
log_file.write('\n========== training: {} ==========\n'.format(
               time.strftime('%Y-%m-%d %H:%M:%S')))
log_file.flush()


#构造、读取数据
train_set=WheatDetectDataset(root='./datasets/detect_dataset/', state="train", batch_size=batch_size,flip=True)
val_set=WheatDetectDataset(root='datasets/detect_dataset/', state="val", batch_size=1,flip=False)
test_set=WheatDetectDataset(root='datasets/detect_dataset/', state="test", batch_size=1,flip=False)

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=train_set.collate_fn)
val_loader   = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=4, collate_fn=val_set.collate_fn)
test_loader   = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=4, collate_fn=val_set.collate_fn)

#组装模型
class swin_det(nn.Module):
    def __init__(self,):
        super(swin_det,self).__init__()
        self.backbone=SwinTransformer(
            img_size=448,
            patch_size=4,
            in_chans=3,
            num_classes=0,          # 不需要官方分类头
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

        self.head=YOLOHead(num_outputs=1)

    def forward(self,x):
        x = self.backbone(x,return_stages=True, flatten_ft=False) #返回多尺度特征
        B, N0, C0 = x[0].shape
        H0 = W0 = int(math.sqrt(N0))
        x[0] = x[0].transpose(1, 2).reshape(B, C0, H0, W0)
        B, N1, C1 = x[1].shape
        H1 = W1 = int(math.sqrt(N1))
        x[1] = x[1].transpose(1, 2).reshape(B, C1, H1, W1)
        B, N2, C2 = x[2].shape
        H2 = W2 = int(math.sqrt(N2))
        x[2] = x[2].transpose(1, 2).reshape(B, C2, H2, W2)
        B, N3, C3 = x[3].shape
        H3 = W3 = int(math.sqrt(N3))
        x[3] = x[3].transpose(1, 2).reshape(B, C3, H3, W3)
        x=[x[0],x[1],x[2],x[3]]
        x = self.head(x)
        #训练时返回preds字典：boxes: [B, 64, C], scores: [B, 1, C], feats: [x_detect0,x_detect1,x_detect2]
        # 验证时返回(y,preds), y为[B, xywh+nc, C]，y还没有NMS
        return x

def train_one_epoch(model,optimizer,criterion,train_loader,epoch,device):
    model.train()
    total_loss_meter = AverageMeter()

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} Training")
    for i, (imgs, targets, paths, _, _) in enumerate(pbar):
        imgs = imgs.to(device).float() / 255.0  # 0-255 to 0.0-1.0
        # targets 为 dict: batch_idx, cls, bboxes
        targets = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in targets.items()}

        optimizer.zero_grad()
        preds = model(imgs)
        loss=criterion(preds, targets)
        loss.backward()
        optimizer.step()

        ltotal = loss.item()
        total_loss_meter.update(ltotal, imgs.size(0))
        # 更新 tqdm 描述
        pbar.set_postfix({
            'Total_Loss': f"{total_loss_meter.avg:.4f}",
        })
    return total_loss_meter.avg

def compute_ap50(pred_boxes_list, pred_scores_list, pred_labels_list, gt_boxes_list, gt_labels_list, iou_threshold=0.5):
    """
    计算 mAP@50 (单类别时即为 AP@50)
    pred_boxes/gt_boxes: xyxy 格式，像素坐标
    """
    all_pred_boxes = []
    all_pred_scores = []
    all_pred_labels = []
    pred_img_indices = []
    all_gt_boxes = []
    all_gt_labels = []
    for img_idx, (pb, ps, pl, gb, gl) in enumerate(zip(pred_boxes_list, pred_scores_list, pred_labels_list, gt_boxes_list, gt_labels_list)):
        if pb.numel() > 0:
            all_pred_boxes.append(pb)
            all_pred_scores.append(ps)
            all_pred_labels.append(pl)
            pred_img_indices.extend([img_idx] * pb.shape[0])
        all_gt_boxes.append(gb)
        all_gt_labels.append(gl)

    if not all_pred_boxes:
        return 0.0

    # 合并所有预测和GT
    pred_boxes = torch.cat(all_pred_boxes, 0)
    pred_scores = torch.cat(all_pred_scores, 0)
    pred_labels = torch.cat(all_pred_labels, 0)
    pred_img_idx = torch.tensor(pred_img_indices, device=pred_boxes.device)

    # 按置信度降序排序
    order = pred_scores.argsort(descending=True)
    pred_boxes = pred_boxes[order]
    pred_scores = pred_scores[order]
    pred_labels = pred_labels[order]
    pred_img_idx = pred_img_idx[order]

    # 收集每张图的GT
    total_gt = sum(gb.shape[0] for gb in all_gt_boxes)
    if total_gt == 0:
        return 0.0

    # 计算TP/FP
    tp = torch.zeros(pred_boxes.shape[0], device=pred_boxes.device)
    gt_matched = [torch.zeros(gb.shape[0], dtype=torch.bool, device=pred_boxes.device) for gb in all_gt_boxes]

    for i in range(pred_boxes.shape[0]):
        img_idx = pred_img_idx[i].item()
        gt_boxes = all_gt_boxes[img_idx]
        gt_labels_img = all_gt_labels[img_idx]

        if gt_boxes.shape[0] == 0:
            continue

        # 同类别GT
        cls_mask = (gt_labels_img == pred_labels[i])
        if not cls_mask.any():
            continue

        gt_boxes_cls = gt_boxes[cls_mask]
        ious = box_iou(pred_boxes[i:i+1], gt_boxes_cls).squeeze(0)
        max_iou, max_idx = ious.max(0)
        gt_orig_idx = torch.where(cls_mask)[0][max_idx]

        if max_iou >= iou_threshold and not gt_matched[img_idx][gt_orig_idx]:
            tp[i] = 1
            gt_matched[img_idx][gt_orig_idx] = True

    # 计算 Precision-Recall 曲线
    tp_cumsum = tp.cumsum(0)
    fp_cumsum = (1 - tp).cumsum(0)
    recalls = tp_cumsum / total_gt
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)

    # 11点插值法计算AP
    ap = 0.0
    for t in torch.linspace(0, 1, 11, device=pred_boxes.device):
        mask = recalls >= t
        if mask.any():
            ap += precisions[mask].max().item()
        else:
            ap += 0.0
    ap /= 11
    return ap

def validate(model,val_loader,device, img_size=448):
    model.eval()
    pbar = tqdm(val_loader, desc="Validating")
    pred_boxes_list = []
    pred_scores_list = []
    pred_labels_list = []
    gt_boxes_list = []
    gt_labels_list = []

    for i, (imgs, targets, paths, shapes, img_idx) in enumerate(pbar):
        imgs = imgs.to(device).float() / 255.0  # 0-255 to 0.0-1.0
        with torch.no_grad():
            y, preds = model(imgs)  # (y,preds),y[B,xywh+nc,C]还未经nms
            det = non_max_suppression(y, conf_thres=0.5, iou_thres=0.5, nc=1)
            # det: List of [num_boxes, 6] (x1,y1,x2,y2,confidence,class) 像素坐标

        # 处理每张图的预测
        for b in range(len(det)):
            det_b = det[b]
            if det_b.shape[0] > 0:
                pred_boxes_list.append(det_b[:, :4])
                pred_scores_list.append(det_b[:, 4])
                pred_labels_list.append(det_b[:, 5].long())
            else:
                pred_boxes_list.append(torch.zeros(0, 4, device=device))
                pred_scores_list.append(torch.zeros(0, device=device))
                pred_labels_list.append(torch.zeros(0, dtype=torch.long, device=device))

        # 处理GT: targets为dict {batch_idx, cls, bboxes}, bboxes为xywh归一化0-1
        batch_idx = targets["batch_idx"]
        cls = targets["cls"]
        bboxes = targets["bboxes"]
        for b in range(imgs.shape[0]):
            mask = batch_idx == b
            if mask.any():
                gt_bboxes = bboxes[mask].float().to(device)
                gt_cls = cls[mask].long().to(device)
                # xywh归一化 -> xyxy像素坐标 (img_size=448)
                gt_bboxes_pixel = gt_bboxes * img_size
                gt_boxes_xyxy = xywh2xyxy(gt_bboxes_pixel)
                gt_boxes_list.append(gt_boxes_xyxy)
                gt_labels_list.append(gt_cls)
            else:
                gt_boxes_list.append(torch.zeros(0, 4, device=device))
                gt_labels_list.append(torch.zeros(0, dtype=torch.long, device=device))

    map50 = compute_ap50(pred_boxes_list, pred_scores_list, pred_labels_list, gt_boxes_list, gt_labels_list)
    print(f"Validation mAP@50: {map50:.4f}")
    return map50


def main():
    model = swin_det()
    device = 'cpu'
    if torch.cuda.is_available():
        device = torch.device('cuda')
    model = model.to(device=device)

    for param in model.backbone.parameters():
        param.requires_grad = False

    # 优化器
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = v8DetectionLoss(tal_topk=10)

    best_loss=1000
    best_mAP=0
    best_model_path=os.path.join(out_dir, 'best_model.pth')
    last_model_path=os.path.join(out_dir, 'last_model.pth')

    for ep in range(epoch):
        train_loss=train_one_epoch(model, optimizer, criterion,train_loader,ep,device)
        if train_loss<best_loss:
            best_loss=train_loss
        print(f'Epoch {ep} Loss: {train_loss}, Best Loss: {best_loss}')
        log_file.write('Epoch {:03d} | train loss={:.4f} | Best Loss: {:.4f}\n'
                   .format(ep, train_loss, best_loss))

        if ep%eval_freq==0:
            mAP=validate(model, val_loader,device)
            if mAP>best_mAP:
                best_mAP=mAP
                torch.save(model.state_dict(), best_model_path)
                print(f'Best mAP: {best_mAP}, save model.')
            log_file.write('[Validation] Epoch {:03d} | val mAP={:.4f} | Best mAP: {:.4f}\n'
                   .format(ep, mAP, best_mAP))
        log_file.flush()

    torch.save(model.state_dict(),last_model_path)

    # 测试
    log_file.write('\n-------testing-------\n')
    log_file.flush()
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_ap50= validate(model, test_loader,device)
    log_file.write(f"\nTest -> "
                   f"mAP@50={test_ap50:.4f} \n")
    log_file.close()
    print(f"Test finished! mAP@0.5: {test_ap50:.4f}")

if __name__ == '__main__':
    main()