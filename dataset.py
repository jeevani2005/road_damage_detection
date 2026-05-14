import torch
from pycocotools.coco import COCO
import os
import cv2

class RoadDataset(torch.utils.data.Dataset):
    def __init__(self, img_folder, ann_file):
        self.root = img_folder
        self.coco = COCO(ann_file)
        self.ids = list(self.coco.imgs.keys())

    def __getitem__(self, index):
        img_id = self.ids[index]
        img_info = self.coco.loadImgs(img_id)[0]
        path = os.path.join(self.root, img_info['file_name'])

        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.tensor(img).permute(2,0,1).float()/255

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes=[]
        labels=[]

        for ann in anns:
            x,y,w,h = ann['bbox']
            boxes.append([x,y,x+w,y+h])
            labels.append(1)

        target={
            "boxes": torch.tensor(boxes,dtype=torch.float32),
            "labels": torch.tensor(labels,dtype=torch.int64)
        }

        return img,target

    def __len__(self):
        return len(self.ids)
