import json
import os
import time
import glob
import numpy as np
import tqdm
import torch
import torch.nn as nn
import torch.utils.data as data
from kornia.filters import MedianBlur
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import utils
from models.teacher import Teacher
from models.student import Student

import kornia
from torch.utils.tensorboard import SummaryWriter
from tensorboard import summary
import pywt
import time


def calculate_ssim(x, gt, k1=0.01, k2=0.03):
    """
    Calculate Structural Similarity Index (SSIM) for PyTorch tensors.

    Args:
    - x (torch.Tensor): Input tensor of shape (B, C, H, W).
    - reference (torch.Tensor): Reference tensor of the same shape as x.
    - k1 (float): SSIM constant.
    - k2 (float): SSIM constant.

    Returns:
    - torch.Tensor: SSIM value.
    """
    B, C, H, W = x.shape

    ssim = 0.0
    for b in range(B):
        for k in range(C):
            mean_x = torch.mean(x[b, k])
            mean_ref = torch.mean(gt[b, k])

            cov_term = 2 * torch.mean((x[b, k] - mean_x) * (gt[b, k] - mean_ref)) + k2 ** 2

            num = (2 * mean_x * mean_ref + k1 ** 2) * cov_term
            denom = (mean_x ** 2 + mean_ref ** 2 + k1 ** 2) * (
                        torch.var(x[b, k]) + torch.var(gt[b, k]) + k2 ** 2)
            ssim += num / denom

    ssim /= C * B

    return ssim

def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


def concatnate(img, channle):
    return torch.cat([img[channle[0], :, :], img[channle[2], :, :], img[channle[3], :, :]], dim=0)


class EMAHelper(object):
    def __init__(self, mu=0.999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (1. - self.mu) * param.data + self.mu * self.shadow[name].data

    def ema(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
            module_copy = type(inner_module)(inner_module.config).to(inner_module.config.device)
            module_copy.load_state_dict(inner_module.state_dict())
            module_copy = nn.DataParallel(module_copy)
        else:
            module_copy = type(module)(module.config).to(module.config.device)
            module_copy.load_state_dict(module.state_dict())
        self.ema(module_copy)
        return module_copy

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        self.shadow = state_dict

class KL_L1(nn.Module):
    def __init__(self, temperature=0.15):
        super(KL_L1, self).__init__()
        self.temperature = temperature

    def forward(self, g_s, g_t):
        '''
        g_s B 128
        g_t B 128
        '''
        loss = 0
        for i in range(len(g_s)):
            student_distance = F.log_softmax(g_s[i] / self.temperature, dim=1)
            teacher_distance = F.softmax(g_t[i].detach() / self.temperature, dim=1)
            loss_distill_dis = F.kl_div(student_distance, teacher_distance, reduction='batchmean')
            labs = nn.L1Loss()(g_s[i], g_t[i].detach())
            loss = loss + loss_distill_dis + 0.1 * labs
        return loss


class Fea_loss(nn.Module):
    def __init__(self):
        super(Fea_loss, self).__init__()
        self.criterion = nn.MSELoss(reduce=True, size_average=True)

    def forward(self, g_s, g_t):
        loss = self.criterion(g_s, g_t.detach())
        return loss

class Cos_L2(nn.Module):
    def __init__(self):
        super().__init__()
        self.cos = nn.CosineSimilarity(dim=1, eps=1e-8)
        self.criterion = nn.MSELoss(reduce=True, size_average=True)

    def forward(self, student_feat, teacher_feat):
        # 计算 cos 相似度（越大越相似）
        cos_sim = self.cos(student_feat, teacher_feat)
        # 损失 = 1 - 平均 cos 相似度
        loss = 1 - cos_sim.mean()
        l2 = self.criterion(student_feat, teacher_feat.detach())
        return loss + l2

def feature_project_align_avg(F_in, eps=1e-8):
    """
    单输入通道平均投影 (压缩到1通道)
    用于抗噪或早期训练阶段的教师特征净化。

    Args:
        F_in: 特征 [B, C, H, W]
    Returns:
        F_out: 投影后特征 [B, 1, H, W]
    """
    # 通道平均（相当于全谱能量）
    F_out = F_in.mean(dim=1, keepdim=True)

    # 数值归一化，避免尺度不一致
    F_out = F_out / (F_out.abs().mean(dim=(2, 3), keepdim=True) + eps)

    # L2 归一化，增强稳定性
    F_out = F.normalize(F_out, p=2, dim=(2, 3))
    return F_out


def feature_project_align_norm_avg(feat, eps=1e-6):
    # feat: [B, C, H, W]
    feat = feat / (feat.norm(dim=1, keepdim=True) + eps)
    return feat.mean(dim=1, keepdim=True)

def feature_project_align_ms_avg(feat):
    """
    feat: [B, C, H, W]
    return: [B, 1, H, W]
    """
    f1 = feat.mean(dim=1, keepdim=True)

    f2 = F.avg_pool2d(f1, 2, 2)
    f2 = F.interpolate(f2, size=f1.shape[-2:], mode='bilinear', align_corners=False)

    f3 = F.avg_pool2d(f1, 4, 4)
    f3 = F.interpolate(f3, size=f1.shape[-2:], mode='bilinear', align_corners=False)

    return (f1 + f2 + f3) / 3


def noise_invariant_kd_loss(feat_s, feat_t):
    """
    feat_s: student mid fusion feature [B, Cs, H, W]
    feat_t: noisy teacher mid fusion feature [B, Ct, H, W]
    """
    # F_s = feature_project_align_avg(feat_s)
    # F_t = feature_project_align_avg(feat_t).detach()

    # F_s = feature_project_align_norm_avg(feat_s)
    # F_t = feature_project_align_norm_avg(feat_t).detach()

    F_s = feature_project_align_ms_avg(feat_s)
    F_t = feature_project_align_ms_avg(feat_t).detach()

    # cosine on spatial structure
    loss = 1 - F.cosine_similarity(F_s, F_t, dim=1).mean()
    return loss

def spectral_kl_loss(hrhs_s, hrhs_tc, eps=1e-8):
    """
    KL on spectral shape, strongly normalized
    """
    # [B, C, H, W] → [B*H*W, C]
    B, C, H, W = hrhs_s.shape
    s = hrhs_s.permute(0, 2, 3, 1).reshape(-1, C)
    t = hrhs_tc.detach().permute(0, 2, 3, 1).reshape(-1, C)

    # normalize spectral vector
    s = s / (s.sum(dim=1, keepdim=True) + eps)
    t = t / (t.sum(dim=1, keepdim=True) + eps)

    s = torch.clamp(s, min=eps)
    t = torch.clamp(t, min=eps)

    kl = F.kl_div(s.log(), t, reduction='batchmean')
    kl = kl / C   # 🔥 关键：按通道数归一化

    return kl

def reconstruction_kd_loss(hrhs_s, hrhs_tc):
    return nn.L1Loss()(hrhs_s, hrhs_tc.detach())

# def reconstruction_kd_loss(hrhs_s, hrhs_tc):
#     l1 = F.l1_loss(hrhs_s, hrhs_tc.detach())
#     kl = spectral_kl_loss(hrhs_s, hrhs_tc)
#     return l1 + 0.05 * kl

class ProgressiveDistillationManager:
    def __init__(self, total_steps=500000, center_ratio=0.4, tau=12.0):
        """
        :param total_steps: 总训练步数
        :param center_ratio: 切换中心点(0-1)
        :param tau: 平滑因子，越大越陡峭
        """
        self.total_steps = total_steps
        self.center_ratio = center_ratio
        self.tau = tau

    def get_lambda(self, current_step):
        # 核心修改：确保进度不会超过 1 (即 100%)
        # 这样即使你后面延长了训练时间，权重也会稳定在 Clean Teacher 上
        x = min(current_step, self.total_steps) / self.total_steps

        # Sigmoid 公式
        exponent = -self.tau * (x - self.center_ratio)
        exponent = np.clip(exponent, -50, 50)
        lambda_tc = 1.0 / (1.0 + np.exp(exponent))

        return lambda_tc


class LinearProgressiveManager:
    def __init__(self, total_steps, base_kd_weight=0.1):
        """
        :param total_steps: 总训练步数 (e.g., 50000)
        :param base_kd_weight: KD的总权重 (基于你的经验，建议设为 0.1)
        """
        self.total_steps = float(total_steps)
        self.base_kd_weight = base_kd_weight

    def get_weights(self, current_step):
        """
        返回 (w_mid, w_dec)
        w_mid: 作用于 U-Net 中间层 (Noisy Teacher)
        w_dec: 作用于 Decoder 输出前 (Clean Teacher)
        """
        # 1. 计算归一化进度 (0.0 -> 1.0)
        progress = np.clip(current_step / self.total_steps, 0.0, 1.0)

        # 2. 线性互补调度
        # 逻辑：w_mid 从 75% 降到 25%；w_dec 从 25% 升到 75%
        # 理由：永不降为0，防止该层特征突然“放飞自我”导致模型震荡

        ratio_mid = 0.75 - 0.5 * progress  # 范围: 0.75 -> 0.25
        ratio_dec = 0.25 + 0.5 * progress  # 范围: 0.25 -> 0.75

        # 3. 映射到总权重
        w_mid = self.base_kd_weight * ratio_mid
        w_dec = self.base_kd_weight * ratio_dec

        return w_mid, w_dec


class IncrementalProgressiveManager:
    def __init__(self, total_steps):
        self.total_steps = float(total_steps)
        # 噪声权重始终固定在你验证有效的 0.05
        self.w_mid_fixed = 0.05
        # 干净权重从 0.03 增加到 0.08 (平均值约为 0.055)
        self.w_dec_start = 0.03
        self.w_dec_end = 0.08

    def get_weights(self, current_step):
        p = np.clip(current_step / self.total_steps, 0.0, 1.0)

        w_mid = self.w_mid_fixed
        # 线性增加
        w_dec = self.w_dec_start + (self.w_dec_end - self.w_dec_start) * p

        return w_mid, w_dec


class SigmoidIncrementalManager:
    def __init__(self, total_steps, w_mid=0.05, w_dec_range=(0.01, 0.09)):
        self.total_steps = float(total_steps)
        self.w_mid = w_mid  # 噪声权重锚定在最佳值
        self.w_start, self.w_end = w_dec_range

    def get_weights(self, current_step):
        # 归一化进度 t 从 -5 到 5 (Sigmoid 的标准活跃区间)
        t = (current_step / self.total_steps) * 10 - 5
        # Sigmoid 平滑因子
        sigmoid_factor = 1 / (1 + np.exp(-t))

        # 噪声权重：保持恒定监督
        w_mid = self.w_mid

        # 干净权重：S型累进增长
        w_dec = self.w_start + (self.w_end - self.w_start) * sigmoid_factor

        return w_mid, w_dec

class StudentTrain(object):
    def __init__(self, args, config, is_forward=False):
        super().__init__()
        self.args = args
        self.config = config
        self.device = config.device
        self.is_forward = is_forward

        self.model = Student(config)
        self.model.to(self.device)
        self.model = torch.nn.DataParallel(self.model)
        self.L1 = nn.L1Loss().to(self.device)
        # self.Cos_L2 = Cos_L2()
        # self.KL_L1 = KL_L1()


        # teachers may have a different channel width than the student
        # (e.g. student ch=192 while the pretrained teachers are ch=128)
        import copy as _copy
        student_ch = int(config.model.ch)
        teacher_ch = int(getattr(config.model, "teacher_ch", student_ch))
        tcfg = _copy.deepcopy(config)
        tcfg.model.ch = teacher_ch
        self.teachar = Teacher(tcfg)
        self.teachar = torch.nn.DataParallel(self.teachar)
        self.teachar_clean = Teacher(tcfg)
        self.teachar_clean = torch.nn.DataParallel(self.teachar_clean)

        # aligns the student's deepest decoder feature to the teacher width for
        # the L1 reconstruction-distillation loss (identity when widths match)
        if student_ch != teacher_ch:
            self.proj_d3 = torch.nn.Conv2d(4 * student_ch, 4 * teacher_ch, 1).to(self.device)
            self.proj_mid = torch.nn.Conv2d(student_ch, teacher_ch, 1).to(self.device)
            print(f"=> distillation adaptor: student D3 {4*student_ch} -> teacher D3 {4*teacher_ch}, "
                  f"mid {student_ch} -> {teacher_ch}")
        else:
            self.proj_d3 = torch.nn.Identity()
            self.proj_mid = torch.nn.Identity()

        self.load_ddm_ckpt_teacher(self.args.resume_teacher)
        self.load_ddm_ckpt_teacher_clean(self.args.resume_teacher_clean)


        for param in self.teachar.parameters():
            param.requires_grad = False

        for param in self.teachar_clean.parameters():
            param.requires_grad = False

        self.ema_helper = EMAHelper()
        self.ema_helper.register(self.model)

        params = list(self.model.parameters()) + list(self.proj_d3.parameters()) + list(self.proj_mid.parameters())
        self.optimizer = utils.optimize.get_optimizer(self.config, params)
        self.start_epoch, self.step = 0, 0

        self.gamma = 0.1
        self.distill_manager = ProgressiveDistillationManager(total_steps=500000)
        # self.scheduler = LinearProgressiveManager(total_steps=500000, base_kd_weight=0.1)
        # self.scheduler = IncrementalProgressiveManager(total_steps=500000)
        # the schedule must span the ACTUAL number of training steps, otherwise
        # the sigmoid stays near its lower asymptote and the clean teacher gets
        # almost no weight (this was the bug in the 50k-step run)
        student_total_steps = int(getattr(self.config.training, "student_total_steps", 50000))
        # weight schedule hyper-parameters are configurable for the sensitivity study
        _w_nr = float(getattr(config.training, "w_nr", 0.05))
        _w_start = float(getattr(config.training, "w_hr_start", 0.01))
        _w_end = float(getattr(config.training, "w_hr_end", 0.09))
        self.scheduler = SigmoidIncrementalManager(
            total_steps=student_total_steps,
            w_mid=_w_nr,
            w_dec_range=(_w_start, _w_end),
        )
        print(f"=> weight schedule: w_NR={_w_nr}, w_HR {_w_start} -> {_w_end}")
        print(f"=> distillation schedule spans {student_total_steps} steps")


    def load_ddm_ckpt_teacher(self, load_path):
        checkpoint = utils.logging.load_checkpoint(load_path, None)
        self.teachar.load_state_dict(checkpoint['state_dict'], strict=True)

    def load_ddm_ckpt_teacher_clean(self, load_path):
        checkpoint = utils.logging.load_checkpoint(load_path, None)
        self.teachar_clean.load_state_dict(checkpoint['state_dict'], strict=True)

    def load_ddm_ckpt(self, load_path, ema=False):
        checkpoint = utils.logging.load_checkpoint(load_path, None)
        self.start_epoch = checkpoint['epoch']
        self.step = checkpoint['step']
        self.model.load_state_dict(checkpoint['state_dict'], strict=True)
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.ema_helper.load_state_dict(checkpoint['ema_helper'])
        if ema:
            self.ema_helper.ema(self.model)
        print("=> loaded checkpoint '{}' (epoch {}, step {})".format(load_path, checkpoint['epoch'], self.step))


    def train(self, DATASET):
        cudnn.benchmark = True
        train_loader, val_loader = DATASET.get_loaders()

        if os.path.isfile(self.args.resume):
            self.load_ddm_ckpt(self.args.resume)

        best_psnr = 0.0
        # ---- early stopping: stop once validation PSNR stops improving ----
        patience = int(getattr(self.config.training, "early_stop_patience", 8))
        min_delta = float(getattr(self.config.training, "early_stop_min_delta", 0.005))
        warmup_steps = int(getattr(self.config.training, "early_stop_warmup", 10000))
        no_improve = 0
        early_stop = False
        writer = SummaryWriter(log_dir=os.path.join('log', self.config.model.model_name))

        # # train 课程学习
        # First = True

        reached_31 = False

        for epoch in range(self.start_epoch, self.config.training.n_epochs):
            if early_stop:
                print(f"[early-stop] stopped after epoch {epoch} (best PSNR={float(best_psnr):.4f})")
                break
            print('epoch: ', epoch)
            data_start = time.time()
            data_time = 0

            for i, (x, y, z, dic) in enumerate(train_loader):
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                # x [b,p,2*c,h,w]->[b*p,2*c,h,w] p is number of patches
                # [b*p,0:c-1,h,w] is input image, other is gt_image
                data_time += time.time() - data_start
                self.model.train()
                self.step += 1

                x = x.to(self.device)
                y = y.to(self.device)
                z = z.to(self.device)

                pan = x[:, :1, :, :]
                reference = x[:, 1:, :, :]
                lrsh_n = y
                lrhs_c = z

                hrhs_t, fea_D0_t, fea_D1_t, fea_D2_t, fea_D3_t, fuse_mid1_t, fuse_mid2_t, fuse_mid3_t, fuse_mid_t = self.teachar(lrsh_n, pan)
                hrhs_tc, fea_D0_tc, fea_D1_tc, fea_D2_tc, fea_D3_tc, fuse_mid1_tc, fuse_mid2_tc, fuse_mid3_tc, fuse_mid_tc = self.teachar_clean(lrhs_c, pan)
                hrhs_s, fea_D0_s, fea_D1_s, fea_D2_s, fea_D3_s, fuse_mid1_s, fuse_mid2_s, fuse_mid3_s, fuse_mid_s = self.model(lrsh_n, pan)

                l1_loss = self.L1(hrhs_s, reference)

                # loss_t1 = self.L1(feature_project_align_avg(fuse_mid1_s), feature_project_align_avg(fuse_mid1_t))
                # loss_t2 = self.L1(feature_project_align_avg(fuse_mid2_s), feature_project_align_avg(fuse_mid2_t))
                # loss_t3 = self.L1(feature_project_align_avg(fuse_mid3_s), feature_project_align_avg(fuse_mid3_t))
                # loss_t4 = self.L1(feature_project_align_avg(fuse_mid_s), feature_project_align_avg(fuse_mid_t))
                # kd_t_loss = (loss_t1 + loss_t2 + loss_t3 + loss_t4) / 4
                teachers = str(getattr(self.config.training, "teachers", "both"))
                injection = str(getattr(self.config.training, "injection", "paper"))
                zero = torch.zeros((), device=self.device)

                # ---- which feature layer does each teacher supervise? ----
                # paper      : noise teacher -> mid, reconstruction teacher -> D3
                # swap       : noise teacher -> D3, reconstruction teacher -> mid
                # mid_mid    : both -> mid
                # d3_d3      : both -> D3
                # single_clean / single_noisy : ONE teacher supplies both targets
                if injection == "swap":
                    nr_src, hr_src = "d3", "mid"
                elif injection == "mid_mid":
                    nr_src, hr_src = "mid", "mid"
                elif injection == "d3_d3":
                    nr_src, hr_src = "d3", "d3"
                elif injection == "single_clean":
                    nr_src, hr_src = "mid_clean", "d3_clean"
                elif injection == "single_noisy":
                    nr_src, hr_src = "mid_noisy", "d3_noisy"
                else:
                    nr_src, hr_src = "mid", "d3"

                # noise-robust distillation term
                if teachers == "clean_only" and injection not in ("single_clean",):
                    kd_t_loss = zero
                elif nr_src in ("mid", "mid_clean", "mid_noisy"):
                    t_feat = fuse_mid_tc if nr_src == "mid_clean" else fuse_mid_t
                    kd_t_loss = noise_invariant_kd_loss(self.proj_mid(fuse_mid_s), t_feat)
                else:  # d3 variants
                    t_feat = fea_D3_tc if nr_src == "d3_clean" else fea_D3_t
                    kd_t_loss = noise_invariant_kd_loss(self.proj_d3(fea_D3_s), t_feat)

                # loss_tc1 = self.L1(feature_project_align_avg(fea_D0_s), feature_project_align_avg(fea_D0_tc))
                # loss_tc2 = self.L1(feature_project_align_avg(fea_D1_s), feature_project_align_avg(fea_D1_tc))
                # loss_tc3 = self.L1(feature_project_align_avg(fea_D2_s), feature_project_align_avg(fea_D2_tc))
                # loss_tc4 = self.L1(feature_project_align_avg(fea_D3_s), feature_project_align_avg(fea_D3_tc))

                # kd_tc_loss = (loss_tc1 + loss_tc2 + loss_tc3 + loss_tc4) / 4
                if teachers == "noisy_only" and injection not in ("single_noisy",):
                    kd_tc_loss = zero
                elif hr_src in ("d3", "d3_clean", "d3_noisy"):
                    t_feat = (fea_D3_tc if hr_src in ("d3", "d3_clean") else fea_D3_t)
                    kd_tc_loss = reconstruction_kd_loss(self.proj_d3(fea_D3_s), t_feat)
                else:  # mid variants
                    t_feat = (fuse_mid_tc if hr_src in ("mid", "mid_clean") else fuse_mid_t)
                    kd_tc_loss = reconstruction_kd_loss(self.proj_mid(fuse_mid_s), t_feat)

                # lambda_tc, reached_31 = self.get_lambda_with_memory(best_psnr, reached_31)
                # loss = l1_loss + (1 - lambda_tc) * kd_t_loss + lambda_tc * kd_tc_loss

                # loss = 10 * l1_loss + 0.05 * kd_t_loss + 0.05 * kd_tc_loss

                w_mid, w_dec = self.scheduler.get_weights(current_step=self.step)
                kd_t_loss = kd_t_loss * w_mid
                kd_tc_loss = kd_tc_loss * w_dec
                loss = 10 * l1_loss + kd_t_loss + kd_tc_loss

                # eta_n = 1.0
                # eta_c = 0.5
                # kd_t_loss = eta_n * kd_t_loss
                # kd_tc_loss = eta_c * kd_tc_loss
                # current_lambda = self.distill_manager.get_lambda(self.step)
                # loss_distill = (1 - current_lambda) * kd_t_loss + current_lambda * kd_tc_loss
                # loss = 10 * l1_loss + self.gamma * loss_distill

                writer.add_scalar('Loss/total_loss', loss, epoch)
                writer.add_scalar('Loss/image_loss', l1_loss, epoch)
                writer.add_scalar('Loss/kd_tc_loss', kd_tc_loss, epoch)

                if self.step % 10 == 0:
                    loss_result = {"setp": self.step,
                                   "total_loss": loss.item(),
                                   "image_loss": l1_loss.item(),
                                   }
                    content1 = str(self.step) + ": \n"
                    for key in loss_result:
                        content1 += key + "=" + str(loss_result[key]) + ","
                    content1 += "\n"
                    with open(os.path.join(self.config.data.data_dir, self.config.model.model_name,
                                           self.config.data.dataset + "_train_log.txt"), "a") as outfile:
                        outfile.write(content1)
                    print(f"step: {self.step}, loss: {loss.item()}, data time: {data_time / (i + 1)}")

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.ema_helper.update(self.model)
                data_start = time.time()

                if self.step % self.config.training.validation_freq == 0 or self.step == 1:
                    self.model.eval()
                    result = self.sample_validation_patches(val_loader, self.step)

                if not os.path.exists(os.path.join(self.config.data.data_dir, self.config.model.model_name)):
                    os.makedirs(os.path.join(self.config.data.data_dir, self.config.model.model_name))

                if self.step % self.config.training.snapshot_freq == 0 or self.step == 1:
                    improved = np.array(result["PSNR"]) > (best_psnr + min_delta)
                    if improved:
                        no_improve = 0
                        best_psnr = np.array(result["PSNR"])
                        ckpt_dir = os.path.join(self.config.data.data_dir, self.config.model.model_name)
                        ckpt_path = os.path.join(ckpt_dir,
                                                 self.config.data.dataset + str(best_psnr))
                        utils.logging.save_checkpoint({
                            'epoch': epoch + 1,
                            'step': self.step,
                            'state_dict': self.model.state_dict(),
                            'optimizer': self.optimizer.state_dict(),
                            'ema_helper': self.ema_helper.state_dict(),
                            'params': self.args,
                            'config': self.config
                        }, filename=ckpt_path)

                        # ---- keep only the best checkpoint ------------------
                        new_ckpt = ckpt_path + '.pth.tar'
                        for old_ckpt in glob.glob(os.path.join(ckpt_dir, '*.pth.tar')):
                            if os.path.abspath(old_ckpt) != os.path.abspath(new_ckpt):
                                try:
                                    os.remove(old_ckpt)
                                    print(f"[ckpt] removed older checkpoint: {os.path.basename(old_ckpt)}")
                                except OSError as e:
                                    print(f"[ckpt] could not remove {old_ckpt}: {e}")
                        print(f"[ckpt] kept best: {os.path.basename(new_ckpt)} (PSNR={best_psnr}, step={self.step})")
                    else:
                        no_improve += 1
                        print(f"[early-stop] no improvement {no_improve}/{patience} "
                              f"(best={float(best_psnr):.4f}, step={self.step})")
                        if self.step > warmup_steps and no_improve >= patience:
                            print(f"[early-stop] converged at step {self.step} -> stopping training")
                            early_stop = True
                            break

                    content = str(self.step) + ": \n"
                    for key in result:
                        content += key + "=" + str(result[key]) + ","
                    content += "\n"

                    with open(os.path.join(self.config.data.data_dir, self.config.model.model_name, self.config.data.dataset + "_test_log.txt"), "a") as outfile:
                            outfile.write(content)


    def test(self, DATASET, validation='Noise/0.7'):
        train_loader, val_loader = DATASET.get_loaders()
        self.model.eval()

        if os.path.isfile(self.args.resume):
            self.load_ddm_ckpt(self.args.resume)
        image_folder = os.path.join(self.args.image_folder, self.config.model.model_name, self.config.data.flag, validation)
        print(image_folder)
        PSNR = 0.0
        RMSE = 0.0
        SAM = 0.0
        CC = 0.0
        ERGAS = 0.0
        SSIM = 0.0
        num = 0

        if not os.path.isdir(image_folder):
            os.makedirs(image_folder)

        with torch.no_grad():
            for i, (x, y, z, dict) in enumerate(val_loader):
                n = x.size(0)
                # if i != 2:
                reference = x[:, 1:, :, :]
                pan = x[:, :1, :, :].to(self.device)
                lrhs = y.to(self.device)

                hrhs_s, fea_D0_s, fea_D1_s, fea_D2_s, fea_D3_s, fuse_mid1_s, fuse_mid2_s, fuse_mid3_s, fuse_mid_s = self.model(lrhs, pan)
                hrhs_s = hrhs_s.to('cpu')

                for j in range(n):
                    output = hrhs_s[j]
                    lrhs_N = lrhs[j]
                    gt = reference[j]

                    utils.logging.save_image((output[(self.config.data.R, self.config.data.G, self.config.data.B), :, :]),os.path.join(image_folder, f"{i}_{j}_output.png"))
                    utils.logging.save_image(pan[j], os.path.join(image_folder, f"{i}_{j}_pan.png"))
                    utils.logging.save_image(lrhs_N[(self.config.data.R, self.config.data.G, self.config.data.B), :, :], os.path.join(image_folder, f"{i}_{j}_lrhs.png"))
                    utils.logging.save_image(gt[(self.config.data.R, self.config.data.G, self.config.data.B), :, :], os.path.join(image_folder, f"{i}_{j}_gt.png"))

                    # 保存全部波段为npy格式
                    np.save(os.path.join(image_folder, f"{i}_{j}_output.npy"), output)
                    np.save(os.path.join(image_folder, f"{i}_{j}_gt.npy"), gt)

                PSNR += utils.PSNR(hrhs_s, reference)
                RMSE += utils.RMSE(hrhs_s / torch.max(reference), reference / torch.max(reference))
                SSIM += calculate_ssim(hrhs_s, reference)
                SAM += utils.SAM(hrhs_s, reference)
                ERGAS += utils.ERGAS(hrhs_s, reference, 4)
                CC += utils.cross_correlation(hrhs_s, reference)
                num += 1

            print('Test_Metrics/PSNR', PSNR / num)
            print('Test_Metrics/RMSE', RMSE / num)
            print('Test_Metrics/SSIM', SSIM / num)
            print('Test_Metrics/SAM', SAM / num)
            print('Test_Metrics/ERGAS', ERGAS / num)
            print('Test_Metrics/CC', CC / num)

    # def test(self, DATASET, validation='Noise/0.3'):
    #     import time
    #     from fvcore.nn import FlopCountAnalysis
    #     import torch
    #
    #     train_loader, val_loader = DATASET.get_loaders()
    #     self.model.eval()
    #
    #     if os.path.isfile(self.args.resume):
    #         self.load_ddm_ckpt(self.args.resume)
    #
    #     image_folder = os.path.join(self.args.image_folder, self.config.model.model_name, self.config.data.flag,
    #                                 validation)
    #     print(image_folder)
    #
    #     PSNR = 0.0
    #     RMSE = 0.0
    #     SAM = 0.0
    #     CC = 0.0
    #     ERGAS = 0.0
    #     SSIM = 0.0
    #     num = 0
    #
    #     if not os.path.isdir(image_folder):
    #         os.makedirs(image_folder)
    #
    #     # =========================================================
    #     # 1. Params & FLOPs（fvcore，最保守，最权威）
    #     # =========================================================
    #     model_for_profile = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
    #     model_for_profile = model_for_profile.to(self.device)
    #     model_for_profile.eval()
    #
    #     dummy_lrhs = torch.randn(1, 102, 100, 100).to(self.device)
    #     dummy_pan = torch.randn(1, 1, 400, 400).to(self.device)
    #
    #     with torch.no_grad():
    #         flops = FlopCountAnalysis(model_for_profile, (dummy_lrhs, dummy_pan))
    #         total_flops = flops.total()
    #
    #     params = sum(p.numel() for p in model_for_profile.parameters() if p.requires_grad)
    #
    #     print("===================================")
    #     print(f"Model Params: {params / 1e6:.3f} M")
    #     print(f"Model FLOPs (fvcore): {total_flops / 1e9:.3f} GFLOPs")
    #     print("===================================")
    #
    #     # =========================================================
    #     # 2. Inference Time
    #     # =========================================================
    #     total_infer_time = 0.0
    #     total_images = 0
    #
    #     with torch.no_grad():
    #         for i, (x, y, z, dict) in enumerate(val_loader):
    #             n = x.size(0)
    #
    #             reference = x[:, 1:, :, :]
    #             pan = x[:, :1, :, :].to(self.device)
    #             lrhs = y.to(self.device)
    #
    #             # ----------------- 计时开始 -----------------
    #             torch.cuda.synchronize()
    #             start_time = time.time()
    #
    #             hrhs_s, fea_D0_s, fea_D1_s, fea_D2_s, fea_D3_s, \
    #                 fuse_mid1_s, fuse_mid2_s, fuse_mid3_s, fuse_mid_s = self.model(lrhs, pan)
    #
    #             torch.cuda.synchronize()
    #             end_time = time.time()
    #             # ----------------- 计时结束 -----------------
    #
    #             total_infer_time += (end_time - start_time)
    #             total_images += lrhs.size(0)
    #
    #             hrhs_s = hrhs_s.to('cpu')
    #
    #             # ================= 存图 =================
    #             for j in range(n):
    #                 output = hrhs_s[j]
    #                 lrhs_N = lrhs[j]
    #                 gt = reference[j]
    #
    #                 utils.logging.save_image(
    #                     output[(self.config.data.R, self.config.data.G, self.config.data.B), :, :],
    #                     os.path.join(image_folder, f"{i}_{j}_output.png")
    #                 )
    #
    #                 utils.logging.save_image(
    #                     pan[j],
    #                     os.path.join(image_folder, f"{i}_{j}_pan.png")
    #                 )
    #
    #                 utils.logging.save_image(
    #                     lrhs_N[(self.config.data.R, self.config.data.G, self.config.data.B), :, :],
    #                     os.path.join(image_folder, f"{i}_{j}_lrhs.png")
    #                 )
    #
    #                 utils.logging.save_image(
    #                     gt[(self.config.data.R, self.config.data.G, self.config.data.B), :, :],
    #                     os.path.join(image_folder, f"{i}_{j}_gt.png")
    #                 )
    #             # ========================================
    #
    #             # ================= 指标 =================
    #             PSNR += utils.PSNR(hrhs_s, reference)
    #             RMSE += utils.RMSE(hrhs_s / torch.max(reference), reference / torch.max(reference))
    #             SSIM += calculate_ssim(hrhs_s, reference)
    #             SAM += utils.SAM(hrhs_s, reference)
    #             ERGAS += utils.ERGAS(hrhs_s, reference, 4)
    #             CC += utils.cross_correlation(hrhs_s, reference)
    #             num += 1
    #             # ========================================
    #
    #     # ================= 打印指标 =================
    #     print('Test_Metrics/PSNR', PSNR / num)
    #     print('Test_Metrics/RMSE', RMSE / num)
    #     print('Test_Metrics/SSIM', SSIM / num)
    #     print('Test_Metrics/SAM', SAM / num)
    #     print('Test_Metrics/ERGAS', ERGAS / num)
    #     print('Test_Metrics/CC', CC / num)
    #
    #     # ================= 时间统计 =================
    #     avg_time = total_infer_time / total_images
    #     fps = 1.0 / avg_time
    #
    #     print("===================================")
    #     print(f"Average Inference Time per Image: {avg_time:.6f} s")
    #     print(f"FPS: {fps:.2f}")
    #     print("===================================")


    def sample_validation_patches(self, val_loader, step):
        PSNR_T = 0.0
        PSNR_Tc = 0.0
        PSNR = 0.0
        RMSE = 0.0
        SAM = 0.0
        CC = 0.0
        ERGAS = 0.0
        SSIM = 0.0
        num = 0
        image_folder = os.path.join(self.args.image_folder, self.config.data.dataset + str(self.config.data.HR_size)+str(step))
        # spectral_channle=self.config.data.spectral_bands
        with torch.no_grad():
            print(f"Processing a single batch of validation images at step: {step}")
            # x is [pan,hrhs],y is pan
            # for i, (x, y,z) in enumerate(val_loader):
            #     x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
            #     break
            for i, (x, y, z, dict) in enumerate(val_loader):
                n = x.size(0)
                # if i != 2:
                reference = x[:, 1:, :, :]
                pan = x[:, :1, :, :].to(self.device)
                lrhs = y.to(self.device)
                lrhs_c = z.to(self.device)

                hrhs_t, fea_D0_t, fea_D1_t, fea_D2_t, fea_D3_t, fuse_mid1_t, fuse_mid2_t, fuse_mid3_t, fuse_mid_t = self.teachar(lrhs, pan)
                hrhs_tc, fea_D0_tc, fea_D1_tc, fea_D2_tc, fea_D3_tc, fuse_mid1_tc, fuse_mid2_tc, fuse_mid3_tc, fuse_mid_tc = self.teachar_clean(lrhs_c, pan)
                x, fea_D0_s, fea_D1_s, fea_D2_s, fea_D3_s, fuse_mid1_s, fuse_mid2_s, fuse_mid3_s, fuse_mid_s = self.model(lrhs, pan)
                hrhs_t = hrhs_t.to('cpu')
                hrhs_tc = hrhs_tc.to('cpu')
                x = x.to('cpu')

                PSNR_T += utils.PSNR(hrhs_t, reference)
                PSNR_Tc += utils.PSNR(hrhs_tc, reference)
                PSNR += utils.PSNR(x, reference)
                RMSE += utils.RMSE(x / torch.max(reference), reference / torch.max(reference))
                SSIM += calculate_ssim(x, reference)
                SAM += utils.SAM(x, reference)
                ERGAS += utils.ERGAS(x, reference, 4)
                CC += utils.cross_correlation(x, reference)
                num += 1

            print('Test_Metrics/PSNR_T', PSNR_T / num, step)
            print('Test_Metrics/PSNR_Tc', PSNR_Tc / num, step)
            print('Test_Metrics/PSNR', PSNR / num, step)
            print('Test_Metrics/RMSE', RMSE / num, step)
            print('Test_Metrics/SSIM', SSIM / num)
            print('Test_Metrics/SAM', SAM / num, step)
            print('Test_Metrics/ERGAS', ERGAS / num, step)
            print('Test_Metrics/CC', CC / num, step)

            result = {'PSNR': PSNR / num,
                      'RMSE': RMSE / num,
                      'SSIM': SSIM / num,
                      'SAM': SAM / num,
                      'ERGAS': ERGAS / num,
                      'CC': CC / num}

            return result



