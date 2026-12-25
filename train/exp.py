"""YOLOX-S settings for two classes at 960 x 544, the shape of a 16:9 camera.
get_model is adapted from YOLOX (yolox/exp/yolox_base.py), Copyright (c) Megvii Inc. All rights reserved, Apache-2.0; changed for two classes."""
import torch.nn as nn
from yolox.exp import Exp as Base


class TwinExp(Base):
    def __init__(self, data_dir, epochs=12, no_aug=3, workers=8, size=(544, 960)):
        super().__init__()
        self.num_classes, self.depth, self.width = 2, 0.33, 0.50
        self.input_size = self.test_size = tuple(size)
        self.multiscale_range = 0
        self.mosaic_scale, self.mosaic_prob = (0.5, 1.5), 0.6
        self.enable_mixup, self.mixup_prob = False, 0.0
        self.degrees, self.shear = 3.0, 1.0
        self.hsv_prob, self.flip_prob = 1.0, 0.5
        self.data_dir, self.train_ann, self.val_ann = data_dir, "train.json", "val.json"
        self.max_epoch, self.no_aug_epochs, self.warmup_epochs = epochs, no_aug, 1
        self.data_num_workers = workers
        self.test_conf, self.nmsthre = 0.01, 0.65

    def get_model(self):
        from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead
        ch = [256, 512, 1024]
        model = YOLOX(YOLOPAFPN(self.depth, self.width, in_channels=ch, act="silu"),
                      YOLOXHead(self.num_classes, self.width, in_channels=ch, act="silu"))
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03
        model.head.initialize_biases(1e-2)
        return model

    def _coco(self, ann, preproc):
        from yolox.data import COCODataset
        return COCODataset(data_dir=self.data_dir, json_file=ann, name="images",
                           img_size=self.input_size, preproc=preproc)

    def get_dataset(self, cache=False, cache_type="ram"):
        from look import Look
        return self._coco(self.train_ann, Look(max_labels=60, flip_prob=self.flip_prob,
                                               hsv_prob=self.hsv_prob))

    def get_eval_dataset(self, **kwargs):
        from yolox.data import ValTransform
        return self._coco(self.val_ann, ValTransform(legacy=False))
