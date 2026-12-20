import logging
import os
import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import write_domain_img_file2txt, split_domain_txt2txt

DIL_DATA_ROOT = os.environ.get("DIL_DATA_ROOT", "./data")


class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None

    train_data = None
    train_targets = None
    test_data = None
    test_targets = None


class iDomainNet(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        self.data_path = os.path.join(DIL_DATA_ROOT, "DomainNet")
        self.class_order = np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist()
        self.nb_sessions = args["total_sessions"]
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_names = ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]
        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        def _read_data(image_list_paths):
            imgs = []
            for taskid, image_list_path in enumerate(image_list_paths):
                if taskid >= self.nb_sessions:
                    break
                with open(image_list_path) as f:
                    image_list = f.readlines()
                for entry in image_list:
                    img_label = int(entry.split()[1])
                    if img_label > self.cl_n_inc:
                        raise ValueError("img_label > cl_n_inc")
                    img_label = img_label + taskid * self.cl_n_inc
                    imgs.append((entry.split()[0], img_label))

            img_x, img_y = [], []
            for item in imgs:
                img_x.append(os.path.join(self.image_list_root, item[0]))
                img_y.append(item[1])

            return np.array(img_x), np.array(img_y)

        self.image_list_root = self.data_path

        image_list_paths = [os.path.join(self.image_list_root, d + "_train.txt") for d in self.domain_names]
        self.train_data, self.train_targets = _read_data(image_list_paths)

        image_list_paths = [os.path.join(self.image_list_root, d + "_test.txt") for d in self.domain_names]
        self.test_data, self.test_targets = _read_data(image_list_paths)


class iOfficeHome(iData):
    use_path = True
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=63 / 255)
    ]
    test_trsf = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    common_trsf = [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]

    def __init__(self, args):
        self.args = args
        self.data_path = os.path.join(DIL_DATA_ROOT, "OfficeHome")
        self.class_order = np.arange(self.args["init_cls"] * self.args["total_sessions"]).tolist()
        self.cl_n_inc = self.args["increment"]
        if "task_name" in args and args["task_name"] is not None:
            self.domain_names = args["task_name"]
        else:
            self.domain_names = ['Art', "Clipart", "Product", "Real_World"]
        logging.info("Learning sequence of domains: {}".format(self.domain_names))

    def download_data(self):
        self.image_list_root = self.data_path

        for d in self.domain_names:
            write_domain_img_file2txt(self.image_list_root, d)
            split_domain_txt2txt(self.image_list_root, d, train_ratio=0.7, seed=self.args['seed'])

        image_list_paths = [os.path.join(self.image_list_root, d + "_train.txt") for d in self.domain_names]

        imgs = []
        for taskid, image_list_path in enumerate(image_list_paths):
            image_list = open(image_list_path).readlines()
            imgs += [(val.split()[0], int(val.split()[1]) + taskid * self.cl_n_inc) for val in image_list]
        train_x, train_y = [], []
        for item in imgs:
            train_x.append(os.path.join(self.image_list_root, item[0]))
            train_y.append(item[1])
        self.train_data = np.array(train_x)
        self.train_targets = np.array(train_y)

        image_list_paths = [os.path.join(self.image_list_root, d + "_test.txt") for d in self.domain_names]
        imgs = []
        for taskid, image_list_path in enumerate(image_list_paths):
            image_list = open(image_list_path).readlines()
            imgs += [(val.split()[0], int(val.split()[1]) + taskid * self.cl_n_inc) for val in image_list]
        test_x, test_y = [], []
        for item in imgs:
            test_x.append(os.path.join(self.image_list_root, item[0]))
            test_y.append(item[1])
        self.test_data = np.array(test_x)
        self.test_targets = np.array(test_y)
