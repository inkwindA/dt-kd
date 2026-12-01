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
from models.teacher_backbones import build_teacher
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


class TeacherTrain(object):
    def __init__(self, args, config, is_forward=False):
        super().__init__()
        self.args = args
        self.config = config
        self.device = config.device
        self.is_forward = is_forward

        # --teacher selects the backbone (rcan / swinir / restormer)
        teacher_kind = getattr(args, "teacher", "rcan")
        self.teacher_kind = teacher_kind
        print(f"=> teacher backbone: {teacher_kind}")
        self.model = build_teacher(config, teacher_kind)
        self.model.to(self.device)
        self.model = torch.nn.DataParallel(self.model)
        self.L1 = nn.L1Loss().to(self.device)

        self.ema_helper = EMAHelper()
        self.ema_helper.register(self.model)

        self.optimizer = utils.optimize.get_optimizer(self.config, self.model.parameters())
        self.start_epoch, self.step = 0, 0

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
        # ---- optional mixed precision (2x faster on Ampere) ----
        use_amp = bool(getattr(self.config.training, "use_amp", False))
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        print(f"=> AMP (mixed precision): {use_amp}")
        # ---- optional cosine learning-rate decay ----
        lr_sched = None
        if str(getattr(self.config.training, "lr_scheduler", "none")).lower() == "cosine":
            t_max = int(getattr(self.config.training, "scheduler_total_steps", 100000))
            eta_min = float(getattr(self.config.training, "lr_min", 1e-6))
            lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=t_max, eta_min=eta_min)
            print(f"=> cosine LR decay: {self.config.optim.lr:.1e} -> {eta_min:.1e} over {t_max} steps")
        writer = SummaryWriter(log_dir=os.path.join('log', self.config.model.model_name))

        # # train 课程学习
        # First = True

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
                # clean teacher must be trained on the CLEAN low-res input so that
                # its training and distillation-time distributions match
                use_clean_input = bool(getattr(self.config.data, "use_clean_input", False))
                lrsh_n = z if use_clean_input else y

                # # 课程学习
                # if First:
                #     mask_loss = 0.1
                #     First = False
                # else:
                #     mask_loss = float(l_mask) if epoch < self.config.training.n_epochs // 15 else 0

                with torch.cuda.amp.autocast(enabled=use_amp):
                    hrhs, fea_D0, fea_D1, fea_D2, fea_D3, fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid = self.model(lrsh_n, pan)
                    l1_loss = self.L1(hrhs, reference)

                loss = l1_loss

                writer.add_scalar('Loss/total_loss', loss, epoch)
                writer.add_scalar('Loss/image_loss', l1_loss, epoch)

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
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
                if lr_sched is not None:
                    lr_sched.step()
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
                                                 self.config.data.dataset + str(best_psnr) + '_ddpm')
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
                        # The new (better) checkpoint has been written, so drop
                        # every other *_ddpm.pth.tar in this run directory.
                        new_ckpt = ckpt_path + '.pth.tar'
                        for old_ckpt in glob.glob(os.path.join(ckpt_dir, '*_ddpm.pth.tar')):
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

                    # if self.step <= 42000 and self.step >= 28000:
                    #     psnr = np.array(result["PSNR"])
                    #     utils.logging.save_checkpoint({
                    #         'epoch': epoch + 1,
                    #         'step': self.step,
                    #         'state_dict': self.model.state_dict(),
                    #         'optimizer': self.optimizer.state_dict(),
                    #         'ema_helper': self.ema_helper.state_dict(),
                    #         'params': self.args,
                    #         'config': self.config
                    #     }, filename=os.path.join(self.config.data.data_dir, self.config.model.model_name,
                    #                                 self.config.data.dataset + str(self.step) + '_' + str(psnr) + '_ddpm'))
                    #     content = str(self.step) + ": \n"
                    #     for key in result:
                    #         content += key + "=" + str(result[key]) + ","
                    #     content += "\n"
                    #
                    #     with open(os.path.join(self.config.data.data_dir, self.config.model.model_name,
                    #                             self.config.data.dataset + "_test_log.txt"), "a") as outfile:
                    #         outfile.write(content)

                    # if self.step <= 42000 and self.step >= 28000:
                    #     psnr = np.array(result["PSNR"])
                    #     utils.logging.save_checkpoint({
                    #         'epoch': epoch + 1,
                    #         'step': self.step,
                    #         'state_dict': self.model.state_dict(),
                    #         'optimizer': self.optimizer.state_dict(),
                    #         'ema_helper': self.ema_helper.state_dict(),
                    #         'params': self.args,
                    #         'config': self.config
                    #     }, filename=os.path.join(self.config.data.data_dir, self.config.model.model_name,
                    #                                 self.config.data.dataset + str(self.step) + '_' + str(psnr) + '_ddpm'))
                    # content = str(self.step) + ": \n"
                    # for key in result:
                    #     content += key + "=" + str(result[key]) + ","
                    # content += "\n"
                    #
                    # with open(os.path.join(self.config.data.data_dir, self.config.model.model_name,
                    #                         self.config.data.dataset + "_test_log.txt"), "a") as outfile:
                    #     outfile.write(content)




    def test(self, val_loader, validation='Noise/0.3', r=None):
        if os.path.isfile(self.args.resume):
            self.load_ddm_ckpt(self.args.resume)
        image_folder = os.path.join(self.args.image_folder, self.config.model.model_name, self.config.data.flag, validation)
        print(image_folder)
        PSNR = 0.0
        RMSE = 0.0
        SAM = 0.0
        CC = 0.0
        ERGAS = 0.0
        num = 0
        SSIM = 0.0
        if not os.path.isdir(image_folder):
            os.makedirs(image_folder)

        with torch.no_grad():
            for i, (x, y, z, dict) in enumerate(val_loader):
                n = x.size(0)
                # if i != 2:
                reference = x[:, 1:, :, :]
                pan = x[:, :1, :, :].to(self.device)
                lrhs = (z if getattr(self.config.data, "use_clean_input", False) else y).to(self.device)
                self.model.eval()
                x, fea_D0, fea_D1, fea_D2, fea_D3, fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid = self.model(lrhs, pan)
                x = x.to('cpu')

                for j in range(n):
                    output = x[j]
                    lrhs_N = lrhs[j]
                    gt = reference[j]

                    utils.logging.save_image(
                        (output[(self.config.data.R, self.config.data.G, self.config.data.B), :, :]),
                        os.path.join(image_folder, f"{i}_{j}_output.png"))

                    utils.logging.save_image(pan[j],
                                             os.path.join(image_folder, f"{i}_{j}_pan.png"))
                    utils.logging.save_image(lrhs_N[(self.config.data.R, self.config.data.G, self.config.data.B), :, :],
                                             os.path.join(image_folder, f"{i}_{j}_lrhs.png"))
                    utils.logging.save_image(gt[(self.config.data.R, self.config.data.G, self.config.data.B), :, :],
                                             os.path.join(image_folder, f"{i}_{j}_gt.png"))

                PSNR += utils.PSNR(x, reference)
                RMSE += utils.RMSE(x / torch.max(reference), reference / torch.max(reference))
                SAM += utils.SAM(x, reference)
                ERGAS += utils.ERGAS(x, reference, 4)
                CC += utils.cross_correlation(x, reference)
                num += 1



            # end_time=time.time()
            # print('test_time',(end_time-start_time)/num)
            print('Test_Metrics/PSNR', PSNR / num)
            print('Test_Metrics/RMSE', RMSE / num)
            print('Test_Metrics/SAM', SAM / num)
            print('Test_Metrics/ERGAS', ERGAS / num)
            print('Test_Metrics/CC', CC / num)


    def sample_image(self, x_H, lrhs, pan, last=True, patch_locs=None, patch_size=None):
        skip = self.config.diffusion.num_diffusion_timesteps // self.args.sampling_timesteps
        seq = range(0, self.config.diffusion.num_diffusion_timesteps, skip)
        if patch_locs is not None:
            xs, low = utils.sampling.generalized_steps_overlapping(x_H, lrhs, pan, seq, self.model, self.betas, eta=0.,
                                                              corners=patch_locs, p_size=patch_size, device=self.device)
        else:
            xs, low, output = utils.sampling.generalized_steps(x_H, lrhs, pan, seq, self.model, self.betas, eta=0.)
        if last:
            # xs = xs[0][-1]
            # LH_out = xs[:, :102, :, :]
            # HL_out = xs[:, 102:204, :, :]
            # HH_out = xs[:, 204:306, :, :]
            # LH_out_2 = xs_2[:, :102, :, :]
            # HL_out_2 = xs_2[:, 102:204, :, :]
            # HH_out_2 = xs_2[:, 204:306, :, :]
            # output_2 = hsi_idwt(low, LH_out_2, HL_out_2, HH_out_2)
            # output = hsi_idwt(low, LH_out, HL_out, HH_out)
            output = output
            xs = xs
            low = low
        return output, xs, low

    def sample_validation_patches(self, val_loader, step,r=None):
        PSNR = 0.0
        RMSE = 0.0
        SAM = 0.0
        CC = 0.0
        ERGAS = 0.0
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
                # if i != 2:
                reference = x[:, 1:, :, :]
                pan = x[:, :1, :, :].to(self.device)
                lrhs = (z if getattr(self.config.data, "use_clean_input", False) else y).to(self.device)

                x, fea_D0, fea_D1, fea_D2, fea_D3, fuse_mid1, fuse_mid2, fuse_mid3, fuse_mid = self.model(lrhs, pan)
                x = x.to('cpu')

                PSNR += utils.PSNR(x, reference)
                RMSE += utils.RMSE(x / torch.max(reference), reference / torch.max(reference))
                SAM += utils.SAM(x, reference)
                ERGAS += utils.ERGAS(x, reference, 4)
                CC += utils.cross_correlation(x, reference)
                num += 1


            print('Test_Metrics/PSNR', PSNR / num, step)
            print('Test_Metrics/RMSE', RMSE / num, step)
            print('Test_Metrics/SAM', SAM / num, step)
            print('Test_Metrics/ERGAS', ERGAS / num, step)
            print('Test_Metrics/CC', CC / num, step)

            result = {'PSNR': PSNR / num,
                      'RMSE': RMSE / num,
                      'SAM': SAM / num,
                      'ERGAS': ERGAS / num,
                      'CC': CC / num}

            return result



