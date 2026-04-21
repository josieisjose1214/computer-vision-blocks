import torch
from torch.utils.data import Dataset
import os
import numpy as np
import tqdm
from PIL import Image
import cv2
import random

from .ops import xyxy2xywh

class WheatDetectDataset(Dataset):
    def __init__(self, root, state, batch_size, flip=True, single_cls=False):
        """
        root: datasets/detect_dataset
        state: train/val/test
        """
        self.flip = flip
        self.state = state
        self.img_size = 448

        img_root = os.path.join(os.path.join(root, "images"), state)
        label_root = os.path.join(os.path.join(root, "labels"), state)

        self.img_list = []
        self.label_list = []

        imgs = sorted(os.listdir(img_root))

        for f in imgs:
            img_path = os.path.join(img_root, f)
            label_path = os.path.join(label_root, f.replace(".png", ".txt"))

            if not os.path.exists(label_path):
                # print(f"[WARNING] Missing mask for {img_path}")
                continue

            self.img_list.append(img_path)
            self.label_list.append(label_path)
            # 保存图片和标注到列表里

        # batch index 把数据划分到batch中
        n = len(self.img_list)
        bi = np.floor(np.arange(n) / batch_size).astype(np.int_)  # 记录每个图片属于哪个batch
        nb = bi[-1] + 1  # 数据划分后，batch的数量

        self.n = n
        self.batch = bi

        # 读取文件shapes(wh)
        txt_file = state + ".txt"
        path = os.path.join(root, txt_file)  # 找train/val/test.txt文件
        sp = path.replace(".txt", ".shapes")
        parent_dir = os.path.dirname(sp)
        try:
            with open(sp, "r") as f:  # read existing shapefile
                s = [x.split() for x in f.read().splitlines()]
                # 判断现有的shape文件中的行数(图像个数)是否与当前数据集中图像个数相等
                # 如果不相等则认为是不同的数据集，故重新生成shape文件
                assert len(s) == n, "shapefile out of aync"
        except Exception as e:
            # print("read {} failed [{}], rebuild {}.".format(sp, e, sp))
            # tqdm库会显示处理的进度
            # 读取每张图片的size信息
            if parent_dir and not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)
            image_files = tqdm(self.img_list, desc="Reading image shapes")
            s = [exif_size(Image.open(f)) for f in image_files]  # 获取图像宽高
            # 将所有图片的shape信息保存在.shape文件中
            np.savetxt(sp, s, fmt="%g")  # overwrite existing (if any)

        # 转换为numpy格式
        self.shapes = np.array(s, dtype=np.float64)

        # cache labels
        self.imgs = [None] * n
        # label: [class, x, y, w, h]均为相对值
        self.labels = [np.zeros((0, 5), dtype=np.float32)] * n
        nm, nf, ne, nd = 0, 0, 0, 0  # 缺少标签的数据数目，找到标签的数据数目，空标签的数据数目，重复标签的数据数目

        # 循环载入标签文件
        pbar = tqdm(self.label_list)
        for i, file in enumerate(pbar):
            try:
                with open(file, "r") as f:
                    l = np.array([x.split() for x in f.read().splitlines()], dtype=np.float32)
            except Exception as e:
                print("an error occurred while loading the file {}:{}".format(file, e))
                nm += 1  # number of missing files
                continue

            if l.shape[0]:
                # 检查每行是否为5个值
                assert l.shape[1] == 5, "> 5 label columns: %s" % file
                assert (l >= 0).all(), "negative labels: %s" % file
                assert (l[:, 1:] <= 1).all(), "non-normalized or out of bounds coordinate labels: %s" % file

                # 检查每一行，看是否有重复信息
                if np.unique(l, axis=0).shape[0] < l.shape[0]:  # duplicate rows
                    nd += 1
                if single_cls:
                    l[:, 0] = 0  # force dataset into single-class mode

                self.labels[i] = l
                nf += 1  # 找到的files的数量

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, idx):
        # load image
        img, (h0, w0), (h, w) = load_image(self, idx)

        # letterbox
        shape = self.img_size
        img, ratio, pad = letterbox(img, shape, auto=False, scale_up=True)  # 将图片缩放到指定大小
        shapes = (h0, w0), ((h / h0, w / w0), pad)  # for COCO mAP rescaling

        # load labels
        labels = []
        x = self.labels[idx]
        if x.size > 0:
            # normalized xywh to pixel xyxy format，且由相对坐标转换为绝对坐标
            labels = x.copy()
            labels[:, 1] = ratio[0] * w * (x[:, 1] - x[:, 3] / 2) + pad[0]  # pad width
            labels[:, 2] = ratio[1] * h * (x[:, 2] - x[:, 4] / 2) + pad[1]  # pad height
            labels[:, 3] = ratio[0] * w * (x[:, 1] + x[:, 3] / 2) + pad[0]
            labels[:, 4] = ratio[1] * h * (x[:, 2] + x[:, 4] / 2) + pad[1]

        nL = len(labels)  # number of labels
        if nL:
            # convert xyxy to xywh
            labels[:, 1:5] = xyxy2xywh(labels[:, 1:5])

            # normalize coordinates 0-1
            labels[:, [2, 4]] /= img.shape[0]  # height
            labels[:, [1, 3]] /= img.shape[1]  # width

        # random horizontalflip (left-right)
        lr_flip = self.flip
        if lr_flip and random.random() < 0.5:
            img = np.fliplr(img)
            if nL:
                labels[:, 1] = 1 - labels[:, 1]  # 1-x_center

        labels_out = torch.zeros((nL, 6))  # 第0号位置用于区分属于同一张图片的框
        if nL:
            labels_out[:, 1:] = torch.from_numpy(labels)
            # 把class, x,y,w,h放进labels_out

        # convert BGR to RGB, and HWC to CHW(3*256*256)
        img = img[:, :, ::-1].transpose(2, 0, 1)
        img = np.ascontiguousarray(img)

        return torch.from_numpy(img), labels_out, self.img_list[idx], shapes, idx

    @staticmethod
    def collate_fn(batch):
        img, label, path, shapes, index = zip(*batch)
        for i, l in enumerate(label):
            l[:, 0] = i
        labels_cat = torch.cat(label, 0)  # [N, 6]: batch_idx, cls, x, y, w, h (xywh normalized)
        # 转换为 v8DetectionLoss 所需的 batch 格式: batch_idx, cls, bboxes
        batch_dict = {
            "batch_idx": labels_cat[:, 0],      # [N] 图像在batch中的索引
            "cls": labels_cat[:, 1],            # [N] 类别标签
            "bboxes": labels_cat[:, 2:6],       # [N, 4] xywh 归一化坐标
        }
        return torch.stack(img, 0), batch_dict, path, shapes, index


def load_image(self, index):
    # loads 1 image from dataset, returns img, original hw, resized hw
    img = self.imgs[index]
    if img is None:  # not cached
        path = self.img_list[index]
        img = cv2.imread(path)  # BGR
        assert img is not None, "Image Not Found " + path
        h0, w0 = img.shape[:2]  # orig hw
        # img_size 设置的是预处理后输出的图片尺寸
        r = self.img_size / max(h0, w0)  # resize image to img_size
        if r != 1:  # if sizes are not equal
            interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
            img = cv2.resize(img, (int(w0 * r), int(h0 * r)), interpolation=interp)
        return img, (h0, w0), img.shape[:2]  # img, hw_original, hw_resized
    else:
        return self.imgs[index], self.img_hw0[index], self.img_hw[index]  # img, hw_original, hw_resized

def exif_size(img):
    """
    获取图像的原始宽高
    """
    s=img.size #(width,height)
    return s

def letterbox(img: np.ndarray,
              new_shape=(416, 416),
              color=(114, 114, 114),
              auto=True,
              scale_fill=False,
              scale_up=True):
    """
    将图片缩放调整到指定大小
    :param img:
    :param new_shape:
    :param color:
    :param auto:
    :param scale_fill:
    :param scale_up:
    :return:
    """

    shape = img.shape[:2]  # [h, w]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scale_up:  # only scale down, do not scale up (for better test mAP) 对于大于指定输入大小的图片进行缩放,小于的不变
        r = min(r, 1.0)

    # compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimun rectangle 保证原图比例不变，将图像最大边缩放到指定大小
        # 这里的取余操作可以保证padding后的图片是32的整数倍
        dw, dh = np.mod(dw, 32), np.mod(dh, 32)  # wh padding
    elif scale_fill:  # stretch 简单粗暴的将图片缩放到指定尺寸
        dw, dh = 0, 0
        new_unpad = new_shape
        ratio = new_shape[0] / shape[1], new_shape[1] / shape[0]  # wh ratios

    dw /= 2  # divide padding into 2 sides 将padding分到上下，左右两侧
    dh /= 2

    # shape:[h, w]  new_unpad:[w, h]
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))  # 计算上下两侧的padding
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))  # 计算左右两侧的padding

    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return img, ratio, (dw, dh)