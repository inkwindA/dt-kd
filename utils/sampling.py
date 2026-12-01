import pywt
import torch
import utils.logging
import os
import torchvision
from torchvision.transforms.functional import crop
import numpy as np

# from models.ddm import hsi_idwt
def hsi_idwt(LL_tensor, LH_tensor, HL_tensor, HH_tensor):
    # 获取输入 tensor 的 shape
    batch_size, channels, height, width = LL_tensor.shape

    # 创建保存逆小波变换结果的 tensor
    output_list = []

    # 对每个 batch 进行逆小波变换
    for i in range(batch_size):
        # 获取当前图像的系数
        LL = LL_tensor[i].detach().cpu().numpy()
        LH = LH_tensor[i].detach().cpu().numpy()
        HL = HL_tensor[i].detach().cpu().numpy()
        HH = HH_tensor[i].detach().cpu().numpy()

        # 将系数拼接为一个元组
        coeffs = (LL, (LH, HL, HH))

        # 进行逆小波变换
        output = pywt.idwt2(coeffs, 'haar')

        # 将结果转换为 tensor，并添加到列表中
        output_list.append(torch.from_numpy(output).unsqueeze(0))

    # 将列表中的 tensor 拼接为一个 tensor
    output_tensor = torch.cat(output_list, dim=0)

    return output_tensor


# This script is adapted from the following repository: https://github.com/ermongroup/ddim
def standard(X):
    '''
    Standardization
    universal
    :param X:
    :return:
    '''
    X = (X - torch.min(X)) / (torch.max(X) - torch.min(X))
    return torch.tensor(X, dtype=torch.float32)

def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a


def data_transform(X):
    return 2 * X - 1.0


def add_noise(image,stength):
    noise=torch.normal(0, stength**0.5, size=image.shape,device=image.device)
    # salt_mask = torch.rand(image.shape) < (stength)*2
    # pepper_mask = torch.rand(image.shape) < (stength)*2
    # image[salt_mask]=1.0
    # image[pepper_mask]=0.0
    return noise+image

def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


# def generalized_steps(x, x_cond, y, seq, model, b, eta=0.):
#     #x is gaussian noise image while x_cond is lrhs,y is pan
#     with torch.no_grad():
#         n = x.size(0)
#         seq_next = [-1] + list(seq[:-1])
#         x0_preds = []
#         xs = [x]
#         #where xs represents the generated image at t and x0_preds represents the t-1
#         for i, j in zip(reversed(seq), reversed(seq_next)):
#             t = (torch.ones(n) * i).to(x.device)
#             next_t = (torch.ones(n) * j).to(x.device)
#             at = compute_alpha(b, t.long())
#             at_next = compute_alpha(b, next_t.long())
#             xt = xs[-1].to('cuda')
#
#             hrhs = model(x,x_cond,y,t)
#             # the reversed infer to get the noise at t step, is et
#             # x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
#             et=(xt-(at).sqrt()*hrhs)/(1-at).sqrt()
#             x0_t=hrhs
#             x0_preds.append(x0_t.to('cpu'))
#
#             c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
#             c2 = ((1 - at_next) - c1 ** 2).sqrt()
#             xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
#             xs.append(xt_next.to('cpu'))
#     return xs, x0_preds


def generalized_steps(x_H, lrhs, pan, seq, model, b, eta=0.):
    #x is gaussian noise image while x_cond is lrhs,y is pan
    with torch.no_grad():
        n = x_H.size(0)
        seq_next = [-1] + list(seq[:-1])
        # x0_L_preds = []
        # xs_L = [x_H_2]
        x0_H_preds = []
        xs_H = [x_H]
        #where xs represents the generated image at t and x0_preds represents the t-1
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x_H.device)
            next_t = (torch.ones(n) * j).to(x_H.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            # xt_L = xs_L[-1].to('cuda')
            xt_H = xs_H[-1].to('cuda')
            # model.eval()
            # if model.training:
            #     print("Dropout is enabled.")
            # else:
            #     print("Dropout is disabled.")
            # hrhs,lr_content = model(x,lrhs,pan,t)
            # with torch.no_grad():
            H_out, LL_out, output = model(xt_H, lrhs, pan, t)
            # LH_out = H_out[:, :102, :, :]
            # HL_out = H_out[:, 102:204, :, :]
            # HH_out = H_out[:, 204:306, :, :]
            # output = hsi_idwt(LL_out, LH_out, HL_out, HH_out).to('cuda').requires_grad_(True)

            # the reversed infer to get the noise at t step, is et
            # x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            # et_L=(xt_L-(at).sqrt()*H_out_2)/(1-at).sqrt()
            et_H=(xt_H-(at).sqrt()*H_out)/(1-at).sqrt()
            # x0_L_t = H_out_2
            x0_H_t = H_out
            # x0_L_preds.append(x0_L_t.to('cpu'))
            x0_H_preds.append(x0_H_t.to('cpu'))


            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            # xt_L_next = at_next.sqrt() * x0_L_t + c1 * torch.randn_like(x_H_2) + c2 * et_L
            xt_H_next = at_next.sqrt() * x0_H_t + c1 * torch.randn_like(x_H) + c2 * et_H
            # xs_L.append(xt_L_next.to('cpu'))
            xs_H.append(xt_H_next.to('cpu'))
    return xs_H[-1], LL_out, output


def generalized_steps_overlapping(x_H, lrhs, pan, seq, model, b, eta=0., corners=None, p_size=None, manual_batching=False,device=None):
    with torch.no_grad():
        n = x_H.size(0)
        seq_next = [-1] + list(seq[:-1])
        # x0_L_preds = []
        # xs_L = [x_H_2]
        x0_H_preds = []
        xs_H = [x_H]

        # lrhs_grid_mask=torch.zeros_like(lrhs,device=x.device)
        # pan_grid_mask=torch.zeros_like(pan,device=x.device)
        # for (hi, wi) in lrhs_corners:
        #     lrhs_grid_mask[:, :, hi:hi + p_size, wi:wi + p_size] += 1
        # for (hi, wi) in pan_corners:
        #     pan_grid_mask[:, :, hi:hi + p_size, wi:wi + p_size] += 1

        x_grid_mask = torch.zeros_like(x_H, device=x_H.device)
        # x_grid_mask_ = torch.zeros_like(x_H_2, device=x_H.device)
        x_grid_mask_l = torch.zeros_like(x_H[:, :102, :, :], device=x_H.device)

        for (hi, wi) in corners:
            x_grid_mask[:, :, hi//2:hi//2 + p_size//2, wi//2:wi//2 + p_size//2] += 1
            # x_grid_mask_[:, :, hi//4:hi//4 + p_size//4, wi//4:wi//4 + p_size//4] += 1
            x_grid_mask_l[:, :, hi // 2:hi // 2 + p_size // 2, wi // 2:wi // 2 + p_size // 2] += 1


        for i, j in zip(reversed(seq), reversed(seq_next)):

            t = (torch.ones(n) * i).to(x_H.device)
            next_t = (torch.ones(n) * j).to(x_H.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            # xt_L = xs_L[-1].to('cuda')
            xt_H = xs_H[-1].to('cuda')
            et_output = torch.zeros_like(x_H, device=x_H.device)
            # los_output = torch.zeros_like(x_H_2, device=x_H.device)
            low_output = torch.zeros_like(x_H[:, :102, :, :], device=x_H.device)
            
            if manual_batching:
                manual_batching_size = 64
                # xt_patch = torch.cat([crop(xt, hi, wi, p_size, p_size) for (hi, wi) in corners], dim=0)
                # x_cond_patch = torch.cat([data_transform(crop(x, hi, wi, p_size, p_size)) for (hi, wi) in corners], dim=0)
                # for i in range(0, len(corners), manual_batching_size):
                #     outputs = model(torch.cat([x_cond_patch[i:i+manual_batching_size],
                #                                xt_patch[i:i+manual_batching_size]], dim=1), t)
                #     for idx, (hi, wi) in enumerate(corners[i:i+manual_batching_size]):
                #         et_output[0, :, hi:hi + p_size, wi:wi + p_size] += outputs[idx]
            # else:
            #     for (hi, wi) in corners:
            #         xt_patch = crop(xt, hi, wi, p_size, p_size)
            #         x_cond_patch = crop(x, hi, wi, p_size, p_size)
            #         x_cond_patch = data_transform(x_cond_patch)
            #         et_output[:, :, hi:hi + p_size, wi:wi + p_size] += model(torch.cat([x_cond_patch, xt_patch], dim=1), t)
            else:
                for (hi,wi) in corners:
                    # xt_L_patch=torch.randn([2,102,32,32], device=device)
                    # xt_H_patch=torch.randn([2,306,32,32], device=device)
                    # xt_L_patch = crop(xt_L, hi // 4, wi // 4, p_size // 4, p_size // 4)
                    # xt_H_patch = torch.randn([1, 306, 32, 32], device=device)
                    xt_H_patch = crop(xt_H, hi // 2, wi // 2, p_size // 2, p_size // 2)
                    pan_patch = (crop(pan, hi, wi, p_size, p_size))
                    lrhs_patch = ((crop(lrhs,hi//4,wi//4,p_size//4,p_size//4)))
                    # LL_p_gt_patch = (crop(LL_p_gt, hi // 2, wi // 2, p_size // 2, p_size // 2))
                    # model(xt_L, xt_H, lrhs, pan, LL_p_gt, t)
                    H_out, LL_out = model(xt_H_patch, lrhs_patch, pan_patch, t)
                    et_output[:, :, hi//2:hi//2 + p_size//2, wi//2:wi//2 + p_size//2] += H_out
                    # los_output[:, :, hi//4:hi//4 + p_size//4, wi//4:wi//4 + p_size//4] += H_out_2
                    low_output[:, :, hi // 2:hi // 2 + p_size // 2, wi // 2:wi // 2 + p_size // 2] += LL_out

                    # xt_patch=torch.randn([2,102,64,64], device=device)
                    # # xt_patch=crop(xt, hi, wi, p_size, p_size)
                    # pan_patch = (crop(pan, hi, wi, p_size, p_size))
                    # lrhs_patch =((crop(lrhs,hi//4,wi//4,p_size//4,p_size//4)))
                    # hsi,los=model(xt_patch, lrhs_patch, pan_patch, t)
                    # et_output[:, :, hi:hi + p_size, wi:wi + p_size] += hsi-los
                    # los_output[:, :, hi:hi + p_size, wi:wi + p_size] += los


            h_all = torch.div(et_output, x_grid_mask)
            # los_all = torch.div(los_output, x_grid_mask_)
            low_all = torch.div(low_output, x_grid_mask_l)
            # hrhs = et_output
            # et_L = (xt_L - (at).sqrt() * los_all) / (1 - at).sqrt()
            et_H = (xt_H - (at).sqrt() * h_all) / (1 - at).sqrt()

            # x0_L_t = los_all
            x0_H_t = h_all
            # x0_L_preds.append(x0_L_t.to('cpu'))
            x0_H_preds.append(x0_H_t.to('cpu'))

            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()

            # xt_L_next = at_next.sqrt() * x0_L_t + c1 * torch.randn_like(x_H_2) + c2 * et_L
            xt_H_next = at_next.sqrt() * x0_H_t + c1 * torch.randn_like(x_H) + c2 * et_H
            # xs_L.append(xt_L_next.to('cpu'))
            xs_H.append(xt_H_next.to('cpu'))

    return xs_H[-1], low_all
