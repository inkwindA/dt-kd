import collections
import os

import cv2
import numpy as np
import torch
from torch.utils import data
import scipy
import scipy.ndimage
import scipy.io
from os import listdir
from os.path import isfile
# import torch.utils.data
import PIL
import re
import random



def add_noise(image,stength):
    noise=torch.Tensor(np.random.normal(0, stength ** 0.5, image.shape))
    # salt_mask = torch.rand(image.shape) < (stength)*2
    # pepper_mask = torch.rand(image.shape) < (stength)*2
    # image[salt_mask]=1.0
    # image[pepper_mask]=0.0
    return noise+image

def standard(X):
    '''
    Standardization
    universal
    :param X:
    :return:
    '''
    X = (X - np.min(X)) / (np.max(X) - np.min(X))
    return np.float32(X)


class Botswana4:
    def __init__(self,config):
        self.config=config
        self.augmentation = self.config.data.augmentation
        self.LR_crop_size = (self.config.data.LR_size, self.config.data.LR_size)
        self.HR_crop_size = [self.config.data.HR_size, self.config.data.HR_size]
        self.max_value=self.config.data.max_value
        self.dir=self.config.data.data_dir
        self.num_works=self.config.data.num_works
        self.batch_size=self.config.training.batch_size
        self.want_DHP_MS_HR = config.data.want_DHP_MS_HR

    def get_loaders(self,):
        train_datasets=Botswana4_datasets(dir=os.path.join(self.dir),
                                         is_train=True,augmrntation=self.augmentation,
                                         HR_size=self.HR_crop_size,LR_size=self.LR_crop_size,
                                         max_value=self.max_value,want_DHP_MS_HR=self.want_DHP_MS_HR)
        val_datasets=Botswana4_datasets(dir=os.path.join(self.dir),
                                       is_train=False,augmrntation=None,
                                       HR_size=self.HR_crop_size,LR_size=self.LR_crop_size,
                                       max_value=self.max_value,want_DHP_MS_HR=self.want_DHP_MS_HR)

        train_loader=torch.utils.data.DataLoader(train_datasets,batch_size=self.batch_size,
                                                 num_workers=self.num_works,pin_memory=True)
        val_loader=torch.utils.data.DataLoader(val_datasets,batch_size=self.batch_size,
                                                 num_workers=self.num_works,pin_memory=True)

        return train_loader,val_loader



    # def get_imgae

class Botswana4_datasets(torch.utils.data.Dataset):
    def __init__(self, dir, is_train,augmrntation, LR_size, HR_size, max_value,want_DHP_MS_HR=False):
        super().__init__()

        self.dir = dir
        self.split="train" if is_train else "val"


        # Read train/val image indexes from the text file (train.txt, val.txt, train_dhp.txt)
        if self.split == "val":
            self.file_list = os.path.join(self.dir, f"{self.split}" + ".txt")
        elif self.split == "train":
            self.file_list = os.path.join(self.dir, f"{self.split}" + ".txt")


        # list of all images
        self.images = [line.rstrip("\n") for line in open(self.file_list)]
        self.want_DHP_MS_HR=want_DHP_MS_HR

        # augmentations
        self.augmentation = augmrntation

        self.LR_crop_size = (LR_size, LR_size)
        self.HR_crop_size = [HR_size, HR_size]

        self.max_value=max_value

        # to avoid Deadloack  between CV Threads and Pytorch Threads caused in resizing
        cv2.setNumThreads(0)

        self.files = collections.defaultdict(list)
        for f in self.images:
            self.img_root = self.dir+"/" + f + "/"
            self.files[self.split].append(
                {
                    "imgs": self.img_root + f + ".mat",
                }
            )

    def _augmentaion(self, MS_image, PAN_image, reference):
        N_augs = 4
        aug_idx = torch.randint(0, N_augs, (1,))
        if aug_idx == 0:
            # Horizontal Flip
            MS_image = torch.flip(MS_image, [1])
            PAN_image = torch.flip(PAN_image, [0])
            reference = torch.flip(reference, [1])
        elif aug_idx == 1:
            # Vertical Flip
            MS_image = torch.flip(MS_image, [2])
            PAN_image = torch.flip(PAN_image, [1])
            reference = torch.flip(reference, [2])
        elif aug_idx == 2:
            # Horizontal flip
            MS_image = torch.flip(MS_image, [1])
            PAN_image = torch.flip(PAN_image, [0])
            reference = torch.flip(reference, [1])
            # Vertical Flip
            MS_image = torch.flip(MS_image, [2])
            PAN_image = torch.flip(PAN_image, [1])
            reference = torch.flip(reference, [2])

        return MS_image, PAN_image, reference

    def getHSIdata(self, index):
        image_dict = self.files[self.split][index]

        # read each image in list
        mat = scipy.io.loadmat(image_dict["imgs"])
        reference = mat["ref"]
        PAN_image = mat["pan"]

        if self.want_DHP_MS_HR:
            opt_lambda = self.config.data.optimal_lambda
            mat_dhp = scipy.io.loadmat(
                image_dict["imgs"][:-4] + "_dhp_" + "{0:0=1d}".format(int(10 * opt_lambda)) + ".mat")

            # Taking DIP up-sampled image as inputs
            MS_image = mat_dhp["dhp"]
        else:
            MS_image = mat["y"]

        # COnvert inputs into torch tensors
        MS_image = torch.from_numpy((np.array(MS_image) / 1.0).transpose(2, 0, 1))
        PAN_image = torch.from_numpy((np.array(PAN_image) / 1.0)).unsqueeze(0)
        reference = torch.from_numpy((np.array(reference) / 1.0).transpose(2, 0, 1))

        # Max Normalization
        MS_image = (MS_image / self.max_value).float()
        PAN_image = (PAN_image / self.max_value).float()
        reference = (reference / self.max_value).float()
        MS_image_N=add_noise(MS_image.clone(),0.1)
        # PAN_image=add_noise(PAN_image.clone(),0.1)


        if self.split == "train" and self.augmentation:
            MS_image,PAN_image,reference=self._augmentaion(MS_image,PAN_image,reference)

        if self.split == "train" and index == len(self.files[self.split]) - 1:
            np.random.shuffle(self.files[self.split])

        return torch.cat([PAN_image, reference],dim=0),MS_image_N,MS_image,image_dict

    def __getitem__(self, index):
        input_and_gt = self.getHSIdata(index)

        return input_and_gt

    def __len__(self):
        return len(self.files[self.split])




