import cv2
import numpy as np
import torch
import torch.nn.functional as F
# This script is adapted from the following repository: https://github.com/JingyunLiang/SwinIR


def calculate_psnr(img1, img2, test_y_channel=False):
    """Calculate PSNR (Peak Signal-to-Noise Ratio).

    Ref: https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio

    Args:
        img1 (ndarray): Images with range [0, 255].
        img2 (ndarray): Images with range [0, 255].
        test_y_channel (bool): Test on Y channel of YCbCr. Default: False.

    Returns:
        float: psnr result.
    """

    assert img1.shape == img2.shape, (f'Image shapes are differnet: {img1.shape}, {img2.shape}.')
    assert img1.shape[2] == 3
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    if test_y_channel:
        img1 = to_y_channel(img1)
        img2 = to_y_channel(img2)

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20. * np.log10(255. / np.sqrt(mse))


def _ssim(img1, img2):
    """Calculate SSIM (structural similarity) for one channel images.

    It is called by func:`calculate_ssim`.

    Args:
        img1 (ndarray): Images with range [0, 255] with order 'HWC'.
        img2 (ndarray): Images with range [0, 255] with order 'HWC'.

    Returns:
        float: ssim result.
    """

    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(img1, img2, test_y_channel=False):
    """Calculate SSIM (structural similarity).

    Ref:
    Image quality assessment: From error visibility to structural similarity

    The results are the same as that of the official released MATLAB code in
    https://ece.uwaterloo.ca/~z70wang/research/ssim/.

    For three-channel images, SSIM is calculated for each channel and then
    averaged.

    Args:
        img1 (ndarray): Images with range [0, 255].
        img2 (ndarray): Images with range [0, 255].
        test_y_channel (bool): Test on Y channel of YCbCr. Default: False.

    Returns:
        float: ssim result.
    """

    assert img1.shape == img2.shape, (f'Image shapes are differnet: {img1.shape}, {img2.shape}.')
    assert img1.shape[2] == 3
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    if test_y_channel:
        img1 = to_y_channel(img1)
        img2 = to_y_channel(img2)

    ssims = []
    for i in range(img1.shape[2]):
        ssims.append(_ssim(img1[..., i], img2[..., i]))
    return np.array(ssims).mean()


def to_y_channel(img):
    """Change to Y channel of YCbCr.

    Args:
        img (ndarray): Images with range [0, 255].

    Returns:
        (ndarray): Images with range [0, 255] (float type) without round.
    """
    img = img.astype(np.float32) / 255.
    if img.ndim == 3 and img.shape[2] == 3:
        img = bgr2ycbcr(img, y_only=True)
        img = img[..., None]
    return img * 255.


def _convert_input_type_range(img):
    """Convert the type and range of the input image.

    It converts the input image to np.float32 type and range of [0, 1].
    It is mainly used for pre-processing the input image in colorspace
    convertion functions such as rgb2ycbcr and ycbcr2rgb.

    Args:
        img (ndarray): The input image. It accepts:
            1. np.uint8 type with range [0, 255];
            2. np.float32 type with range [0, 1].

    Returns:
        (ndarray): The converted image with type of np.float32 and range of
            [0, 1].
    """
    img_type = img.dtype
    img = img.astype(np.float32)
    if img_type == np.float32:
        pass
    elif img_type == np.uint8:
        img /= 255.
    else:
        raise TypeError('The img type should be np.float32 or np.uint8, ' f'but got {img_type}')
    return img


def _convert_output_type_range(img, dst_type):
    """Convert the type and range of the image according to dst_type.

    It converts the image to desired type and range. If `dst_type` is np.uint8,
    images will be converted to np.uint8 type with range [0, 255]. If
    `dst_type` is np.float32, it converts the image to np.float32 type with
    range [0, 1].
    It is mainly used for post-processing images in colorspace convertion
    functions such as rgb2ycbcr and ycbcr2rgb.

    Args:
        img (ndarray): The image to be converted with np.float32 type and
            range [0, 255].
        dst_type (np.uint8 | np.float32): If dst_type is np.uint8, it
            converts the image to np.uint8 type with range [0, 255]. If
            dst_type is np.float32, it converts the image to np.float32 type
            with range [0, 1].

    Returns:
        (ndarray): The converted image with desired type and range.
    """
    if dst_type not in (np.uint8, np.float32):
        raise TypeError('The dst_type should be np.float32 or np.uint8, ' f'but got {dst_type}')
    if dst_type == np.uint8:
        img = img.round()
    else:
        img /= 255.
    return img.astype(dst_type)


def bgr2ycbcr(img, y_only=False):
    """Convert a BGR image to YCbCr image.

    The bgr version of rgb2ycbcr.
    It implements the ITU-R BT.601 conversion for standard-definition
    television. See more details in
    https://en.wikipedia.org/wiki/YCbCr#ITU-R_BT.601_conversion.

    It differs from a similar function in cv2.cvtColor: `BGR <-> YCrCb`.
    In OpenCV, it implements a JPEG conversion. See more details in
    https://en.wikipedia.org/wiki/YCbCr#JPEG_conversion.

    Args:
        img (ndarray): The input image. It accepts:
            1. np.uint8 type with range [0, 255];
            2. np.float32 type with range [0, 1].
        y_only (bool): Whether to only return Y channel. Default: False.

    Returns:
        ndarray: The converted YCbCr image. The output image has the same type
            and range as input image.
    """
    img_type = img.dtype
    img = _convert_input_type_range(img)
    if y_only:
        out_img = np.dot(img, [24.966, 128.553, 65.481]) + 16.0
    else:
        out_img = np.matmul(
            img, [[24.966, 112.0, -18.214], [128.553, -74.203, -93.786], [65.481, -37.797, 112.0]]) + [16, 128, 128]
    out_img = _convert_output_type_range(out_img, img_type)
    return out_img

## the metric of remote sense

eps = 1e-10


# # Cross-correlation matrix
# def cross_correlation(pred_image, gt_image):
#     mean_gt = torch.mean(gt_image, dim=(2, 3), keepdim=True)
#     mean_pred = torch.mean(pred_image, dim=(2, 3), keepdim=True)
#     centered_gt = gt_image - mean_gt
#     centered_pred = pred_image - mean_pred
#     covariance = torch.mean(centered_gt * centered_pred, dim=(2, 3))
#     std_gt = torch.std(gt_image, dim=(2, 3))
#     std_pred = torch.std(pred_image, dim=(2, 3))
#     cc = covariance / (std_gt * std_pred)
#     return torch.mean(cc)
#     # N_spectral = H_fuse.shape[1]
#     #
#     # # Rehsaping fused and reference data
#     # H_fuse_reshaped = H_fuse.contiguous().view(N_spectral, -1)
#     # H_ref_reshaped = H_ref.contiguous().view(N_spectral, -1)
#     #
#     # # Calculating mean value
#     # mean_fuse = torch.mean(H_fuse_reshaped, 1).unsqueeze(1)
#     # mean_ref = torch.mean(H_ref_reshaped, 1).unsqueeze(1)
#     #
#     # CC = torch.sum((H_fuse_reshaped - mean_fuse) * (H_ref_reshaped - mean_ref), 1) / torch.sqrt(
#     #     torch.sum((H_fuse_reshaped - mean_fuse) ** 2, 1) * torch.sum((H_ref_reshaped - mean_ref) ** 2, 1))
#     #
#     # CC = torch.mean(CC)
#     # return CC
#
#
# # Spectral-Angle-Mapper (SAM)
# def SAM(H_fuse, H_ref):
#     # Compute number of spectral bands
#     N_spectral = H_fuse.shape[1]
#
#     # Rehsaping fused and reference data
#     H_fuse_reshaped = H_fuse.contiguous().view(N_spectral, -1)
#     H_ref_reshaped = H_ref.contiguous().view(N_spectral, -1)
#     N_pixels = H_fuse_reshaped.shape[1]
#
#     # Calculating inner product
#     inner_prod = torch.nansum(H_fuse_reshaped * H_ref_reshaped, 0)
#     fuse_norm = torch.nansum(H_fuse_reshaped ** 2, dim=0).sqrt()
#     ref_norm = torch.nansum(H_ref_reshaped ** 2, dim=0).sqrt()
#
#     # Calculating SAM
#     SAM = torch.rad2deg(torch.nansum(torch.acos(inner_prod / (fuse_norm * ref_norm))) / N_pixels)
#     return SAM
#     # dot_product = torch.sum(gt_image * pred_image, dim=1)
#     # norm_gt = torch.sqrt(torch.sum(gt_image ** 2, dim=1))
#     # norm_pred = torch.sqrt(torch.sum(pred_image ** 2, dim=1))
#     # cos_theta = dot_product / (norm_gt * norm_pred)
#     # angle = torch.acos(cos_theta)
#     # sam = angle * (180.0 / 3.14159265358979323846)  # Convert radians to degrees
#     # sam_mean = torch.mean(sam)
#     # return sam_mean
#
#
# # Root-Mean-Squared Error (RMSE)
# def RMSE(H_fuse, H_ref):
#     # Rehsaping fused and reference data
#     H_fuse_reshaped = H_fuse.contiguous().view(-1)
#     H_ref_reshaped = H_ref.contiguous().view(-1)
#
#     # Calculating RMSE
#     RMSE = torch.sqrt(torch.nansum((H_ref_reshaped - H_fuse_reshaped) ** 2) / H_fuse_reshaped.shape[0])
#     return RMSE
#
#
# # Erreur Relative Globale Adimensionnelle De Synthèse (ERGAS)
# def ERGAS(H_fuse, H_ref, r):
#     # Compute number of spectral bands
#     N_spectral = H_fuse.shape[1]
#
#     # Reshaping images
#     H_fuse_reshaped = H_fuse.contiguous().view(N_spectral, -1)
#     H_ref_reshaped = H_ref.contiguous().view(N_spectral, -1)
#     N_pixels = H_fuse_reshaped.shape[1]
#
#     # Calculating RMSE of each band
#     rmse = torch.sqrt(torch.nansum((H_ref_reshaped - H_fuse_reshaped) ** 2, dim=1) / N_pixels)
#     mu_ref = torch.mean(H_ref_reshaped, dim=1)
#
#     # Calculating Erreur Relative Globale Adimensionnelle De Synthèse (ERGAS)
#     ERGAS = 100 * (1 / r ** 2) * torch.sqrt(torch.nansum(torch.div(rmse, mu_ref) ** 2) / N_spectral)
#     return ERGAS
#     # mse = F.mse_loss(gt_image, pred_image)
#     # mean_gt = torch.mean(gt_image, dim=(2, 3))
#     # relative_rmse = torch.sqrt(mse) / torch.mean(mean_gt)
#     # ergas = relative_rmse * 100.0 / r
#     # # 返回每个样本的 ERGAS
#     # ergas_mean = torch.mean(ergas)
#     # return ergas_mean
#
#
# # Peak SNR (PSNR)
# def PSNR(pred_image, gt_image):
#     # for i in range(gt_image.shape[1]):
#     #     mse = F.mse_loss(gt_image, pred_image)
#     #     psnr = 10.0 * torch.log10(1.0 / mse)
#     # # 返回每个样本的 PSNR
#     # psnr_mean = torch.mean(psnr)
#     # return psnr_mean
#     # Compute number of spectral bands
#     N_spectral = pred_image.shape[1]
#
#     # Reshaping images
#     H_fuse_reshaped = pred_image.contiguous().view(N_spectral, -1)
#     H_ref_reshaped = gt_image.contiguous().view(N_spectral, -1)
#
#     # Calculating RMSE of each band
#     rmse = torch.sqrt(torch.sum((H_ref_reshaped - H_fuse_reshaped) ** 2, dim=1) / H_fuse_reshaped.shape[1])
#
#     # Calculating max of H_ref for each band
#     max_H_ref, _ = torch.max(H_ref_reshaped, dim=1)
#
#     # Calculating PSNR
#     PSNR = torch.nansum(10 * torch.log10(torch.div(max_H_ref, rmse) ** 2)) / N_spectral
#
#     return PSNR
def cross_correlation(H_fuse, H_ref):
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.contiguous().view(N_spectral, -1)
    H_ref_reshaped = H_ref.contiguous().view(N_spectral, -1)

    # Calculating mean value
    mean_fuse = torch.mean(H_fuse_reshaped, 1).unsqueeze(1)
    mean_ref = torch.mean(H_ref_reshaped, 1).unsqueeze(1)

    CC = torch.sum((H_fuse_reshaped - mean_fuse) * (H_ref_reshaped - mean_ref), 1) / torch.sqrt(
        torch.sum((H_fuse_reshaped - mean_fuse) ** 2, 1) * torch.sum((H_ref_reshaped - mean_ref) ** 2, 1))

    CC = torch.mean(CC)
    return CC


# Spectral-Angle-Mapper (SAM)
def SAM(H_fuse, H_ref):
    # Compute number of spectral bands
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.contiguous().view(N_spectral, -1)
    H_ref_reshaped = H_ref.contiguous().view(N_spectral, -1)
    N_pixels = H_fuse_reshaped.shape[1]

    # Calculating inner product
    inner_prod = torch.nansum(H_fuse_reshaped * H_ref_reshaped, 0)
    fuse_norm = torch.nansum(H_fuse_reshaped ** 2, dim=0).sqrt()
    ref_norm = torch.nansum(H_ref_reshaped ** 2, dim=0).sqrt()

    # Calculating SAM
    SAM = torch.rad2deg(torch.nansum(torch.acos(inner_prod / (fuse_norm * ref_norm))) / N_pixels)
    return SAM


# Root-Mean-Squared Error (RMSE)
def RMSE(H_fuse, H_ref):
    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.contiguous().view(-1)
    H_ref_reshaped = H_ref.contiguous().view(-1)

    # Calculating RMSE
    RMSE = torch.sqrt(torch.nansum((H_ref_reshaped - H_fuse_reshaped) ** 2) / H_fuse_reshaped.shape[0])
    return RMSE


# Erreur Relative Globale Adimensionnelle De Synthèse (ERGAS)
def ERGAS(H_fuse, H_ref, beta):
    # Compute number of spectral bands
    N_spectral = H_fuse.shape[1]

    # Reshaping images
    H_fuse_reshaped = H_fuse.contiguous().view(N_spectral, -1)
    H_ref_reshaped = H_ref.contiguous().view(N_spectral, -1)
    N_pixels = H_fuse_reshaped.shape[1]

    # Calculating RMSE of each band
    rmse = torch.sqrt(torch.nansum((H_ref_reshaped - H_fuse_reshaped) ** 2, dim=1) / N_pixels)
    mu_ref = torch.mean(H_ref_reshaped, dim=1)

    # Calculating Erreur Relative Globale Adimensionnelle De Synthèse (ERGAS)
    ERGAS = 100 * (1 / beta ** 2) * torch.sqrt(torch.nansum(torch.div(rmse, mu_ref) ** 2) / N_spectral)
    return ERGAS


# Peak SNR (PSNR)
def PSNR(H_fuse, H_ref):
    # Compute number of spectral bands
    N_spectral = H_fuse.shape[1]

    # Reshaping images
    H_fuse_reshaped = H_fuse.contiguous().view(N_spectral, -1)
    H_ref_reshaped = H_ref.contiguous().view(N_spectral, -1)

    # Calculating RMSE of each band
    rmse = torch.sqrt(torch.sum((H_ref_reshaped - H_fuse_reshaped) ** 2, dim=1) / H_fuse_reshaped.shape[1])

    # Calculating max of H_ref for each band
    max_H_ref, _ = torch.max(H_ref_reshaped, dim=1)

    # Calculating PSNR
    PSNR = torch.nansum(10 * torch.log10(torch.div(max_H_ref, rmse) ** 2)) / N_spectral

    return PSNR