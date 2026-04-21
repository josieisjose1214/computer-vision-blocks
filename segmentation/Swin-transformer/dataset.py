from torch.utils.data import Dataset
import os
import numpy as np
import PIL.Image as Image

class SegmentWheat(Dataset):
    def __init__(
        self,
        path,
        split='train',
        transform=None,
    ):
        self.root=path #./datasets/class_disease/classification_dataset
        img_root=os.path.join(os.path.join(self.root,split),"images") #train/val/test
        label_root=os.path.join(os.path.join(self.root,split),"class_id")
        self.transform=transform

        self.image_list = []
        self.label_list = []

        imgs=sorted(os.listdir(img_root))
        for f in imgs:
            img_path=os.path.join(img_root,f)
            label_path=os.path.join(label_root,f)

            self.image_list.append(img_path)
            self.label_list.append(label_path)

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self,idx):
        img_path=self.image_list[idx]
        label_path=self.label_list[idx]
        img=np.array(Image.open(img_path).convert("RGB")).astype(float)
        label=self._load_semseg(label_path)

        if self.transform is not None:
            img,label=self.transform(img,label)

        return img,label

    def _load_semseg(self,label_path):
        # Note: 和其他工作一样，直接忽视背景类
        # 3类
        _semseg = np.array(Image.open(label_path)).astype(float)
        _semseg[_semseg == 0] = 256
        _semseg = _semseg - 1
        return _semseg

    def collate_fn(batch):
        #数据集打包
        images,targets=list(zip(*batch))
        batched_imgs=cat_list(images,fill_value=0)
        batched_targets = cat_list(targets, fill_value=255)
        return batched_imgs, batched_targets

def cat_list(images,fill_value=0):
    #计算batch当中，channel\h\w的最大值
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs