import collections
import os
import h5py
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

def Strip_noise(img,min_amount,max_amount):
    C,H,W=img.shape
    img = img.clone()  # Create a copy to avoid modifying the original tensor
    one_third_channels = C

    # bands = torch.randperm(img.shape[1])[:one_third_channels]
    bands = np.random.permutation(range(one_third_channels))
    # min_amount_tensor = torch.tensor(min_amount)
    # max_amount_tensor = torch.tensor(max_amount)
    #
    # min_amount_int = int(torch.ceil(min_amount_tensor * W))
    # max_amount_int = int(torch.ceil(max_amount_tensor * W))

    num_stripe = np.random.randint(np.floor(min_amount * W), np.floor(max_amount * W), len(bands))

    for i, n in zip(bands, num_stripe):
        if n > 0:
            loc = np.random.permutation(range(W))
            loc = loc[:n]
            stripe = np.random.uniform(0, 1, size=(len(loc),)) * 0.5 - 0.25
            img[i, :, loc] -= torch.from_numpy(np.reshape(stripe, (-1, 1))).float()

    return img

def _add_noise_stripe(img,min_amount, max_amount):
    """
    Add stripe noise to the given PyTorch tensor.

    Parameters:
    - img (torch.Tensor): Input tensor of shape (C, H, W).
    - bands (list): List of indices representing bands.
    - min_amount (float): Minimum noise amount.
    - max_amount (float): Maximum noise amount.

    Returns:
    - torch.Tensor: Tensor with added stripe noise.
    """

    C, H, W = img.shape
    bands = np.random.permutation(range(C))
    num_stripe = torch.randint(int(min_amount * W), int(max_amount * W), ((C),))

    for i, n in zip(bands, num_stripe):
        loc = torch.randperm(W)[:n]
        stripe = torch.rand(n)

        img[i, :, loc] -= stripe.view(1, -1)

    return img

def add_noise_impulse(img, amounts, s_vs_p=0.5):
    """
    Add impulse noise to the given PyTorch tensor.

    Parameters:
    - img (torch.Tensor): Input tensor of shape (B, C, H, W).
    - bands (list): List of indices representing bands.
    - amounts (list): List of noise amounts for each band.
    - s_vs_p (float): Ratio of salt vs. pepper noise.

    Returns:
    - torch.Tensor: Tensor with added impulse noise.
    """

    C,H,W=img.shape
    img = img.clone()  # Create a copy to avoid modifying the original tensor
    one_third_channels = C

    # bands = (i,for i in range(one_third_channels))

    for i in range(one_third_channels):
        out = img[i, :, :].clone()  # Create a copy of the specific band
        p = amounts
        q = s_vs_p

        flipped = torch.rand_like(out) < p
        salted = torch.rand_like(out) < q
        peppered = ~salted

        out[flipped & salted] = 1
        out[flipped & peppered] = 0

        img[i, :, :] = out  # Update the specific band in the original tensor

    return img


def add_noise(image,stength):
    # noise=torch.Tensor(np.random.normal(0, stength ** 0.7, image.shape))
    noise=torch.Tensor(np.random.randn(*image.shape) * stength)
    # salt_mask = torch.rand(image.shape) < (stength)*2
    # pepper_mask = torch.rand(image.shape) < (stength)*2
    # image[salt_mask]=1.0
    # image[pepper_mask]=0.0
    return noise+image

def Deadline(image,min_amount,max_amount):
    C, H, W = image.shape

    # bands = torch.randperm(img.shape[1])[:len(bands)]  # PyTorch equivalent of np.random.permutation
    one_third_channels = C

    # bands = torch.randperm(img.shape[1])[:one_third_channels]
    bands = torch.randperm(C)[:one_third_channels] # Using the actual number of channels C
    min_amount_tensor = torch.tensor(min_amount)
    max_amount_tensor = torch.tensor(max_amount)

    min_amount_int = int(torch.ceil(min_amount_tensor * W))
    max_amount_int = int(torch.ceil(max_amount_tensor * W))

    num_deadline = torch.randint(min_amount_int, max_amount_int, (len(bands),))

    for i, n in zip(bands, num_deadline):
        loc = torch.randperm(W)[:n]
        image[i, :, loc] = 0
    return image

    # x = np.copy((X))
    # for i in range(X.shape[0]):
    #     x[i,:,:,:] = (x[i,:,:,:]-np.min(x[i,:,:,:])) / (np.max( x[i,:,:,:])-np.min(x[i,:,:,:]))
    #
    # # x= (x - np.min(x)) / (np.max(x) - np.min(x))
    # # x= x / np.max(x)
    # return np.float32(x)
def standard(x):
    '''
    Standardization
    universal
    :param X:
    :return:
    '''
    X = np.copy(x)
    for i in range(X.shape[0]):
        X[i, :, :, :] = (X[i, :, :, :] - np.min(X[i, :, :, :])) / (np.max(X[i, :, :, :]) - np.min(X[i, :, :, :]))
    # X = (X - np.min(X)) / (np.max(X) - np.min(X))
    return np.float32(X)


class HSI:
    def __init__(self,config):
        self.config=config
        self.augmentation = self.config.data.augmentation
        self.LR_crop_size = (self.config.data.LR_size, self.config.data.LR_size)
        self.HR_crop_size = [self.config.data.HR_size, self.config.data.HR_size]
        self.max_value=self.config.data.max_value
        self.dir=self.config.data.data_dir
        self.test_dir=self.config.data.test_dir
        self.num_works=self.config.data.num_works
        self.batch_size=self.config.training.batch_size
        self.sample_size=self.config.sampling.batch_size
        self.want_DHP_MS_HR = config.data.want_DHP_MS_HR

    def get_loaders(self,):
        train_datasets=HSI_datasets(dir=os.path.join(self.dir+".h5"),
                                         is_train=True,augmrntation=self.augmentation,
                                         HR_size=self.HR_crop_size,LR_size=self.LR_crop_size,
                                         max_value=self.max_value,want_DHP_MS_HR=self.want_DHP_MS_HR)
        val_datasets=HSI_datasets(dir=os.path.join(self.test_dir+".h5"),
                                       is_train=False,augmrntation=None,
                                       HR_size=self.HR_crop_size,LR_size=self.LR_crop_size,
                                       max_value=self.max_value,want_DHP_MS_HR=self.want_DHP_MS_HR)

        train_loader=torch.utils.data.DataLoader(train_datasets,batch_size=self.batch_size,shuffle=True,
                                                 num_workers=self.num_works,pin_memory=True)
        val_loader=torch.utils.data.DataLoader(val_datasets,batch_size=self.sample_size,shuffle=False,
                                                 num_workers=self.num_works,pin_memory=True)

        return train_loader,val_loader



    # def get_imgae

class HSI_datasets(torch.utils.data.Dataset):
    def __init__(self, dir, is_train,augmrntation, LR_size, HR_size, max_value,want_DHP_MS_HR=False):
        super().__init__()

        self.dir = dir
        self.split="train" if is_train else "val"
        self.is_train=is_train


        # Read train/val image indexes from the text file (train.txt, val.txt, train_dhp.txt)
        if self.split == "val":
            self.file_list = os.path.join(self.dir, f"{self.split}" + ".txt")
        elif self.split == "train":
            self.file_list = os.path.join(self.dir, f"{self.split}" + ".txt")


        # list of all images
        # self.images = [line.rstrip("\n") for line in open(self.file_list)]
        self.want_DHP_MS_HR=want_DHP_MS_HR

        # augmentations
        self.augmentation = augmrntation

        self.LR_crop_size = (LR_size, LR_size)
        self.HR_crop_size = [HR_size, HR_size]

        self.max_value=max_value
        data = h5py.File(self.dir, 'r')  # NxCxHxW = 0x1x2x3=nx191x64x64   channel height width

        # ------------------------------------------------------------------
        # Key-name compatibility.
        #
        # Two layouts exist in the wild for the same data:
        #   * GT / LMS / MS / PAN            (what the original code assumed)
        #   * GT / HSI_up / LRHSI / RGB      (e.g. the released WDC_*.h5 files)
        #
        # Both are accepted here. Note that in the second layout `RGB` holds
        # 13 multispectral bands rather than a single panchromatic band, so it
        # is reduced to a 1-channel PAN (band mean) to satisfy Encoder_PAN.
        # ------------------------------------------------------------------
        def _pick(*names):
            for n in names:
                if n in data:
                    return data[n][...]
            raise KeyError(f"none of {names} found in {self.dir}; available: {list(data.keys())}")

        gt = _pick("GT")
        lms = _pick("LMS", "LRHSI", "HSI_up")
        ms = _pick("MS", "LRHSI", "HSI_up")
        pan = _pick("PAN", "RGB")
        if pan.ndim == 4 and pan.shape[1] != 1:
            # 13-band RGB -> 1-band PAN
            pan = pan.mean(axis=1, keepdims=True)

        self.gt = standard(gt)
        self.lms = standard(lms)
        self.ms = standard(ms)
        self.pan = standard(pan)

        # to avoid Deadloack  between CV Threads and Pytorch Threads caused in resizing
        # cv2.setNumThreads(0)

        # self.files = collections.defaultdict(list)
        # for f in self.images:
        #     self.img_root = self.dir+"/" + f + "/"
        #     self.files[self.split].append(
        #         {
        #             "imgs": self.img_root + f + ".mat",
        #         }
        #     )

    def _augmentaion(self, MS_image, PAN_image, reference):
        N_augs = 3
        aug_idx = torch.randint(0, N_augs, (1,))
        if aug_idx == 0:
            # Horizontal Flip
            MS_image = torch.flip(MS_image, dims=[1])
            PAN_image = torch.flip(PAN_image, dims=[1])
            reference = torch.flip(reference, dims=[1])
        elif aug_idx == 1:
            # Vertical Flip
            MS_image = torch.flip(MS_image, dims=[2])
            PAN_image = torch.flip(PAN_image, dims=[2])
            reference = torch.flip(reference, dims=[2])
        else:
            MS_image = MS_image
            PAN_image = PAN_image
            reference = reference

        return MS_image, PAN_image, reference

    # Three_Student_Botswana_FAM_SIM_aug_1
    # def _augmentaion(self, MS_image, PAN_image, reference):
    #
    #     # 1. Random rotation (0, 90, 180, 270)
    #     k = torch.randint(0, 4, (1,)).item()
    #     MS_image = torch.rot90(MS_image, k, [1, 2])
    #     PAN_image = torch.rot90(PAN_image, k, [1, 2])
    #     reference = torch.rot90(reference, k, [1, 2])
    #
    #     # 2. Random horizontal flip
    #     if torch.rand(1) > 0.5:
    #         MS_image = torch.flip(MS_image, [1])
    #         PAN_image = torch.flip(PAN_image, [1])
    #         reference = torch.flip(reference, [1])
    #
    #     # 3. Random vertical flip
    #     if torch.rand(1) > 0.5:
    #         MS_image = torch.flip(MS_image, [2])
    #         PAN_image = torch.flip(PAN_image, [2])
    #         reference = torch.flip(reference, [2])
    #
    #     return MS_image, PAN_image, reference

    @staticmethod
    def get_params(img,output_size,r=16):
        c,h,w=img.shape
        th,tw=output_size
        if w==tw and h==th:
            return 0,0,h,w
        i_list=[i for i in range(0, h - th + 1, r)]
        j_list=[j for j in range(0, w - tw + 1, r)]

        return i_list, j_list, th, tw


    @staticmethod
    def n_ramdom_crops(img,x,y,h,w,ratio):
        crops=[]
        for i in range(len(x)):
            new_crop=img[:,x[i]//ratio:x[i]//ratio+h,y[i]//ratio:y[i]//ratio+w]
            crops.append(new_crop)
        return tuple(crops)


    def getHSIdata(self, index):
        image_dict =index

        # read each image in list
        # mat = scipy.io.loadmat(image_dict["imgs"])
        # reference = mat["ref"]
        # PAN_image = mat["pan"]



        # if self.want_DHP_MS_HR:
        #     opt_lambda = self.config.data.optimal_lambda
        #     mat_dhp = scipy.io.loadmat(
        #         image_dict["imgs"][:-4] + "_dhp_" + "{0:0=1d}".format(int(10 * opt_lambda)) + ".mat")
        #
        #     # Taking DIP up-sampled image as inputs
        #     MS_image = mat_dhp["dhp"]
        # else:
        #     MS_image = mat["y"]

        # COnvert inputs into torch tensors
        # if self.is_train==False:
            # ms=(self.ms)
            # pan=(self.pan)[index,:,:,:]
            # gt=(self.gt)[index,:,:,:]
        MS_image = torch.from_numpy(self.ms[index,:,:,:]).float()
        PAN_image = torch.from_numpy(self.pan[index,:,:,:]).float()
        reference = torch.from_numpy(self.gt[index,:,:,:]).float()
        if self.split == "train" and self.augmentation:
            MS_image,PAN_image,reference = self._augmentaion(MS_image,PAN_image,reference)

        # MS_image_N = MS_image.clone()
        # MS_image_N = add_noise(MS_image.clone(), 0)
        MS_image_N = add_noise(MS_image.clone(), 0.51)
        # MS_image_N = Deadline(MS_image_N.clone(), 0.25, 0.45)
        # MS_image_N = add_noise_impulse(MS_image_N.clone(), 0.2)
        # MS_image_N = _add_noise_stripe(MS_image_N.clone(), 0.15, 0.30)
        # MS_image_N = add_noise_impulse(MS_image_N.clone(), 0.2)

        # MS_image_N = _add_noise_stripe(MS_image.clone(), 0.15, 0.30)
        # MS_image_N = add_noise(MS_image_N.clone(), 0.3)
        # MS_image_N = Deadline(MS_image_N.clone(), 0.25, 0.45)
        # MS_image_N = add_noise_impulse(MS_image_N.clone(), 0.2)

        # MS_image_N = Deadline(MS_image.clone(), 0.25, 0.45)
        # MS_image_N = add_noise(MS_image_N.clone(), 0.3)
        # MS_image_N = add_noise_impulse(MS_image_N.clone(), 0.2)
        # MS_image_N = _add_noise_stripe(MS_image_N.clone(), 0.15, 0.30)

        # MS_image_N = add_noise_impulse(MS_image.clone(), 0.2)
        # # MS_image_N = add_noise(MS_image_N.clone(), 0.3)
        # MS_image_N = Deadline(MS_image_N.clone(), 0.25, 0.45)
        # MS_image_N = _add_noise_stripe(MS_image_N.clone(), 0.15, 0.30)
        # MS_image_N = add_noise(MS_image_N.clone(), 0.3)

        return torch.cat([PAN_image, reference], dim=0), MS_image_N, MS_image, image_dict
        # else:
        #     ms=self.ms[index, :, :, :]
        #     pan=self.pan[index, :, :, :]
        #     reference=torch.from_numpy(self.gt[index, :, :, :]).float()
        #     i_list,j_list,p_h,p_w=self.get_params(pan,(64,64))
        #     MS_images=self.n_ramdom_crops(ms,i_list,j_list,p_h//4,p_w//4,4)
        #     PAN_images=self.n_ramdom_crops(pan,i_list,j_list,p_h,p_w,1)
        #     MS_image = [(torch.from_numpy(standard(MS_images[i])).float() for i in range(len(i_list)))]
        #     MS_image_N=[(add_noise(torch.from_numpy(standard(MS_images[i])).float(),0.3) for i in range (len(i_list)))]
        #     PAN_image = [torch.from_numpy(standard(PAN_images[i])) for i in range( len(i_list))]
        #     print(reference)
        #     return PAN_image, reference, MS_image_N, MS_image, image_dict



        # if self.split == "train" and self.augmentation:
        #     MS_image,PAN_image,reference=self._augmentaion(MS_image,PAN_image,reference)

        # if self.split == "train" and index == len(self.files[self.split]) - 1:
        #     np.random.shuffle(self.files[self.split])



    def __getitem__(self, index):
        input_and_gt = self.getHSIdata(index)

        return input_and_gt

    def __len__(self):
        return self.gt.shape[0]


