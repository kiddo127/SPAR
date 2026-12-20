import numpy as np
import os
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels

DATA_ROOT = os.environ.get("CIL_DATA_ROOT", "./data")


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None


def build_transform(is_train):
    input_size = 224
    if is_train:
        return [
            transforms.RandomResizedCrop(input_size, scale=(0.05, 1.0), ratio=(3. / 4., 4. / 3.)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
    return [
        transforms.Resize(int((256 / 224) * input_size), interpolation=3),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
    ]


class iCIFAR224(iData):
    use_path = False
    train_trsf = build_transform(True)
    test_trsf = build_transform(False)
    common_trsf = []
    class_order = np.arange(100).tolist()

    def __init__(self, args):
        self.args = args

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100(DATA_ROOT, train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(DATA_ROOT, train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(train_dataset.targets)
        self.test_data, self.test_targets = test_dataset.data, np.array(test_dataset.targets)


class iImageNetR(iData):
    use_path = True
    train_trsf = build_transform(True)
    test_trsf = build_transform(False)
    common_trsf = []
    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args

    def download_data(self):
        train_dir = os.path.join(DATA_ROOT, "imagenet-r/train")
        test_dir = os.path.join(DATA_ROOT, "imagenet-r/test")
        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class CUB(iData):
    use_path = True
    train_trsf = build_transform(True)
    test_trsf = build_transform(False)
    common_trsf = []
    class_order = np.arange(200).tolist()

    def download_data(self):
        train_dir = os.path.join(DATA_ROOT, "cub/train")
        test_dir = os.path.join(DATA_ROOT, "cub/test")
        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class iCARS196_224(iData):
    use_path = True
    train_trsf = [
        transforms.Resize((300, 300), interpolation=3),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256, interpolation=3),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    class_order = np.arange(196).tolist()

    def download_data(self):
        train_dir = os.path.join(DATA_ROOT, "cars196/train")
        test_dir = os.path.join(DATA_ROOT, "cars196/val")
        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)
        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)
