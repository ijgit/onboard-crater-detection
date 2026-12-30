# Ultralytics YOLO 🚀, AGPL-3.0 license
# Modified for crater detection (November 2025, merged into one file in December 2026) from
# danielsyahputra/yolo-distiller a2f004c, a fork of Ultralytics 8.3.24:
# adds FGD and LD, their combinations with CWD, and a KD weight that decays during training.
"""
Train a model on a dataset.

Usage:
    $ yolo mode=train model=yolov8n.pt data=coco8.yaml imgsz=640 epochs=100 batch=16
"""

import gc
import math
import os
import subprocess
import time
import warnings
from copy import copy, deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import distributed as dist
from torch import nn, optim
import torch
import torch.nn as nn
import torch.nn.functional as F


from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.data.utils import check_cls_dataset, check_det_dataset
from ultralytics.nn.tasks import attempt_load_one_weight, attempt_load_weights
from ultralytics.utils import (
    DEFAULT_CFG,
    LOCAL_RANK,
    LOGGER,
    RANK,
    TQDM,
    __version__,
    callbacks,
    clean_url,
    colorstr,
    emojis,
    yaml_save,
)
from ultralytics.utils.autobatch import check_train_batch_size
from ultralytics.utils.checks import check_amp, check_file, check_imgsz, check_model_file_from_stem, print_args
from ultralytics.utils.dist import ddp_cleanup, generate_ddp_command
from ultralytics.utils.files import get_latest_run
from ultralytics.utils.torch_utils import (
    TORCH_2_4,
    EarlyStopping,
    ModelEMA,
    autocast,
    convert_optimizer_state_dict_to_fp16,
    init_seeds,
    one_cycle,
    select_device,
    strip_optimizer,
    torch_distributed_zero_first,
)

# ---
# LD 
# ----
class LDLoss(nn.Module):
    """
    Localization Distillation Loss (Zheng et al., CVPR 2022).
    DFL 분포에 대해 KL(T || S)를 계산 (teacher: prob, student: log-prob).
    IoU 기반 mask로 valuable region만 distillation 가능.
    """
    def __init__(self, reg_max=16, temperature=1.0):
        super().__init__()
        self.reg_max = reg_max
        self.temperature = temperature
        self.kl_loss = nn.KLDivLoss(reduction="batchmean", log_target=False)

    def forward(self, pred_s, pred_t, masks=None):
        """
        pred_s, pred_t: Detect.cv2 출력 리스트
            각 텐서 shape: [B, 4 * reg_max, H, W]
        masks: IoU 기반 valuable region mask 리스트 (또는 None)
            각 mask shape: [B, H, W] 또는 [B, 1, H, W]
        """
        if len(pred_s) == 0:
            device = pred_t[0].device if len(pred_t) > 0 else "cpu"
            return torch.tensor(0.0, device=device)

        total_loss = 0.0

        for idx, (s, t) in enumerate(zip(pred_s, pred_t)):
            B, C, H, W = s.shape

            # [B, 4, reg_max, H*W] -> [B, 4, H*W, reg_max]
            s = s.view(B, 4, self.reg_max, -1).permute(0, 1, 3, 2)
            t = t.view(B, 4, self.reg_max, -1).permute(0, 1, 3, 2)

            # [B*4*HW, reg_max]
            s = s.reshape(-1, self.reg_max)
            t = t.reshape(-1, self.reg_max)

            # ---------- IoU mask ----------
            if masks is not None and masks[idx] is not None:
                mask = masks[idx]  # [B, H, W] or [B, 1, H, W]
                if mask.dim() == 4 and mask.size(1) == 1:
                    mask = mask[:, 0]  # [B, H, W]
                # [B, H*W]
                mask = mask.view(B, -1)
                # edge(4개)에 동일하게 적용: [B, 4, H*W]
                mask = mask.unsqueeze(1).expand(B, 4, H * W)
                # [B*4*H*W]
                mask = mask.reshape(-1)

                valid = mask > 0.5  # IoU threshold 통과한 위치만 (간소화된 버전)
                if valid.sum() == 0:
                    # 이 scale에서 valuable region이 없으면 스킵
                    continue

                s = s[valid]
                t = t[valid]
            # -------------------------------------------------

            s_log_prob = F.log_softmax(s / self.temperature, dim=-1)      # student
            t_prob     = F.softmax(t.detach() / self.temperature, dim=-1) # teacher

            loss = self.kl_loss(s_log_prob, t_prob) * (self.temperature ** 2)
            total_loss += loss

        return total_loss


class LDDistiller:
    """
    Manages hooks for Localization Distillation on the Detect Head.
    Hooks into the 'cv2' (Box Regression Branch) of the Detect module.
    """
    def __init__(self, student, teacher, reg_max=16, temperature=1.0):
        self.student = student
        self.teacher = teacher
        self.reg_max = reg_max

        self.s_outputs = []
        self.t_outputs = []
        self.hooks = []

        self._register_hooks()
        self.loss_fn = LDLoss(reg_max=reg_max, temperature=temperature)

    def _find_detect_module(self, model):
        """Finds the Detect Head module in YOLOv8/v11."""
        for m in model.modules():
            if m.__class__.__name__ in ("Detect", "Segment", "Pose", "OBB"):
                return m
        return None

    def _register_hooks(self):
        s_detect = self._find_detect_module(self.student)
        t_detect = self._find_detect_module(self.teacher)

        if s_detect is None or t_detect is None:
            LOGGER.warning("LD: Detect head not found. LD will be disabled.")
            return

        # reg_max 동기화
        if hasattr(s_detect, "reg_max"):
            self.reg_max = s_detect.reg_max

        def make_hook(storage_list):
            def hook(module, input, output):
                # output: [B, 4*reg_max, H, W]
                storage_list.append(output)
            return hook

        # student hooks
        for m in s_detect.cv2:
            self.hooks.append(m.register_forward_hook(make_hook(self.s_outputs)))
        # teacher hooks
        for m in t_detect.cv2:
            self.hooks.append(m.register_forward_hook(make_hook(self.t_outputs)))

        LOGGER.info(
            f"LD: Registered hooks on {len(s_detect.cv2)} scales of Detect Head (reg_max={self.reg_max})"
        )

    def get_loss(self, masks=None):
        device = next(self.student.parameters()).device

        if not self.s_outputs or not self.t_outputs:
            return torch.tensor(0.0, device=device)

        if len(self.s_outputs) != len(self.t_outputs):
            self.clear()
            return torch.tensor(0.0, device=device)

        loss = self.loss_fn(self.s_outputs, self.t_outputs, masks=masks)
        self.clear()
        return loss

    def clear(self):
        self.s_outputs.clear()
        self.t_outputs.clear()

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


# ---------------------------
# FGD 관련 클래스
# ---------------------------

class NeckFeatureHook:
    """
    특정 모듈 이름들에서 feature map을 뽑기 위한 forward hook 헬퍼.
    예: layers=['model.15', 'model.18', 'model.21']  # 모델 구조에 맞게 조정
    """
    def __init__(self, model, layers):
        self.model = model
        self.layers = set(layers)
        self.features = []
        self.handles = []
        self._register()

    def _hook_fn(self, module, inp, out):
        # out: [N, C, H, W]
        if isinstance(out, torch.Tensor):
            # half -> float32 변환 (gradient 유지 위해 detach 제거)
            self.features.append(out.float())
        else:
            # tuple/list인 경우 첫 텐서만 사용
            for o in out:
                if isinstance(o, torch.Tensor):
                    self.features.append(o.float())
                    break

    def _register(self):
        self.features = []
        self.handles = []
        for name, m in self.model.named_modules():
            if name in self.layers:
                h = m.register_forward_hook(self._hook_fn)
                self.handles.append(h)

    def clear(self):
        self.features.clear()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.features.clear()


class FGDLoss(nn.Module):
    """
    Focal & Global KD (FGD) 구현
    - FG: GT 박스 영역 기반 가중치
    - BG: FG가 아닌 영역 정규화
    - Mask Loss: 채널/공간 주의 차이
    - Relation Loss: 전역 컨텍스트 주입 후 L2
    """

    def __init__(self,
                 student_channels,
                 teacher_channels,
                 temp=0.5,
                 alpha_fgd=0.001,
                 beta_fgd=0.0005,
                 gamma_fgd=0.001,
                 lambda_fgd=0.000005,
                 ):
        super().__init__()
        self.temp = temp
        self.alpha_fgd = alpha_fgd
        self.beta_fgd = beta_fgd
        self.gamma_fgd = gamma_fgd
        self.lambda_fgd = lambda_fgd

        if student_channels != teacher_channels:
            # bias=False로 설정해 half/float mismatch 가능성 최소화
            self.align = nn.Conv2d(student_channels, teacher_channels, 1, 1, 0, bias=False)
        else:
            self.align = None

        self.conv_mask_s = nn.Conv2d(teacher_channels, 1, 1)
        self.conv_mask_t = nn.Conv2d(teacher_channels, 1, 1)

        def make_channel_add_conv(ch):
            return nn.Sequential(
                nn.Conv2d(ch, ch // 2, 1),
                nn.LayerNorm([ch // 2, 1, 1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch // 2, ch, 1)
            )
        self.channel_add_conv_s = make_channel_add_conv(teacher_channels)
        self.channel_add_conv_t = make_channel_add_conv(teacher_channels)

        # 초기화
        for m in [self.conv_mask_s, self.conv_mask_t]:
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            if m.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(m.bias, -bound, bound)
        for m in [self.channel_add_conv_s, self.channel_add_conv_t]:
            nn.init.constant_(m[-1].weight, 0)
            if m[-1].bias is not None:
                nn.init.constant_(m[-1].bias, 0)

    def forward(self, feat_s, feat_t, gt_boxes_list, img_shape):
        """
        feat_s, feat_t: [N, C, H, W]
        gt_boxes_list: 길이 N 리스트, 각 텐서는 [num_gt, 4] (normalized xyxy or pixel)
        img_shape: (H_img, W_img)
        """
        # AMP 환경에서도 FGD는 항상 fp32로 계산
        with autocast(False):
            if RANK in {-1, 0}:
                LOGGER.debug(f"FGD forward dtypes before cast: s={feat_s.dtype}, t={feat_t.dtype}")
            feat_s = feat_s.float()
            feat_t = feat_t.float()
            if RANK in {-1, 0}:
                LOGGER.debug(f"FGD forward dtypes after cast: s={feat_s.dtype}, t={feat_t.dtype}")
            assert feat_s.shape[-2:] == feat_t.shape[-2:], "Teacher/Student feature size mismatch"
            if self.align is not None:
                feat_s = self.align(feat_s)

        N, C, H, W = feat_s.shape

        # Attention
        S_t, C_t = self._get_attention(feat_t)
        S_s, C_s = self._get_attention(feat_s)

        # FG/BG Mask 생성
        Mask_fg = torch.zeros(N, H, W, device=feat_s.device)
        Mask_bg = torch.ones(N, H, W, device=feat_s.device)

        for i in range(N):
            boxes = gt_boxes_list[i]
            if boxes.numel() == 0:
                continue
            # boxes가 normalized 라고 가정 (0~1). 아니라면 is_normalized=False로 변경 가능.
            # 안전하게 0~2 범위 확인 후 normalized 여부 추정
            is_normalized = bool(torch.all(boxes <= 1.5) and torch.all(boxes >= -0.01))
            if is_normalized:
                boxes_px = boxes.clone()
                boxes_px[:, [0, 2]] *= W
                boxes_px[:, [1, 3]] *= H
            else:
                # 픽셀 단위라고 가정
                scale_w = W / img_shape[1]
                scale_h = H / img_shape[0]
                boxes_px = boxes.clone()
                boxes_px[:, [0, 2]] *= scale_w
                boxes_px[:, [1, 3]] *= scale_h

            boxes_px[:, 0].clamp_(0, W - 1)
            boxes_px[:, 2].clamp_(0, W - 1)
            boxes_px[:, 1].clamp_(0, H - 1)
            boxes_px[:, 3].clamp_(0, H - 1)

            wmin = torch.floor(boxes_px[:, 0]).to(torch.int32)
            wmax = torch.ceil(boxes_px[:, 2]).to(torch.int32)
            hmin = torch.floor(boxes_px[:, 1]).to(torch.int32)
            hmax = torch.ceil(boxes_px[:, 3]).to(torch.int32)

            area = 1.0 / ((hmax - hmin + 1).float() * (wmax - wmin + 1).float())

            for j in range(boxes_px.shape[0]):
                y1 = hmin[j].item()
                y2 = hmax[j].item()
                x1 = wmin[j].item()
                x2 = wmax[j].item()
                if y2 < y1 or x2 < x1:
                    continue
                current = Mask_fg[i, y1:y2 + 1, x1:x2 + 1]
                Mask_fg[i, y1:y2 + 1, x1:x2 + 1] = torch.maximum(current, torch.full_like(current, area[j]))

            Mask_bg[i] = torch.where(Mask_fg[i] > 0, torch.zeros_like(Mask_bg[i]), Mask_bg[i])
            bg_sum = Mask_bg[i].sum()
            if bg_sum > 0:
                Mask_bg[i] /= bg_sum

        with autocast(False):
            fg_loss, bg_loss = self._get_fea_loss(feat_s, feat_t, Mask_fg, Mask_bg, C_s, C_t, S_s, S_t)
            mask_loss = self._get_mask_loss(C_s, C_t, S_s, S_t)
            relation_loss = self._get_relation_loss(feat_s, feat_t)

            total = (
                self.alpha_fgd * fg_loss +
                self.beta_fgd * bg_loss +
                self.gamma_fgd * mask_loss +
                self.lambda_fgd * relation_loss
            )
        return total

    def _get_attention(self, feats):
        N, C, H, W = feats.shape
        value = feats.abs()
        spatial_mean = value.mean(dim=1, keepdim=True)  # [N,1,H,W]
        S_att = (H * W * F.softmax((spatial_mean / self.temp).view(N, -1), dim=1)).view(N, H, W)
        channel_mean = value.mean(dim=(2, 3))  # [N,C]
        C_att = C * F.softmax(channel_mean / self.temp, dim=1)
        return S_att, C_att

    def _get_fea_loss(self, feat_s, feat_t, Mask_fg, Mask_bg, C_s, C_t, S_s, S_t):
        mse = nn.MSELoss(reduction='sum')
        Mask_fg = Mask_fg.unsqueeze(1)
        Mask_bg = Mask_bg.unsqueeze(1)

        C_t = C_t.unsqueeze(-1).unsqueeze(-1)  # [N,C,1,1]
        S_t = S_t.unsqueeze(1)                 # [N,1,H,W]

        t_weighted = feat_t * torch.sqrt(S_t) * torch.sqrt(C_t)
        s_weighted = feat_s * torch.sqrt(S_t) * torch.sqrt(C_t)

        fg_t = t_weighted * torch.sqrt(Mask_fg)
        bg_t = t_weighted * torch.sqrt(Mask_bg)
        fg_s = s_weighted * torch.sqrt(Mask_fg)
        bg_s = s_weighted * torch.sqrt(Mask_bg)

        fg_loss = mse(fg_s, fg_t) / max(1, Mask_fg.shape[0])
        bg_loss = mse(bg_s, bg_t) / max(1, Mask_bg.shape[0])
        return fg_loss, bg_loss

    def _get_mask_loss(self, C_s, C_t, S_s, S_t):
        loss = (torch.abs(C_s - C_t).sum() / C_s.shape[0]) + (torch.abs(S_s - S_t).sum() / S_s.shape[0])
        return loss

    def _spatial_pool(self, x, which):
        N, C, H, W = x.shape
        mask_conv = self.conv_mask_s if which == "s" else self.conv_mask_t
        context_mask = mask_conv(x).view(N, 1, H * W)
        context_mask = F.softmax(context_mask, dim=2).unsqueeze(-1)  # [N,1,H*W,1]
        x_flat = x.view(N, C, H * W).unsqueeze(1)                   # [N,1,C,H*W]
        context = torch.matmul(x_flat, context_mask).view(N, C, 1, 1)
        return context


    def _get_relation_loss(self, feat_s, feat_t):
        mse = nn.MSELoss(reduction='sum')
        context_s = self._spatial_pool(feat_s, "s")
        context_t = self._spatial_pool(feat_t, "t")

        out_s = feat_s + self.channel_add_conv_s(context_s)
        out_t = feat_t + self.channel_add_conv_t(context_t)
        rela = mse(out_s, out_t) / feat_s.shape[0]
        return rela

class FGDDistiller:
    """
    - student / teacher neck 레이어에 hook 연결
    - 채널 수 추출 후 FGDLoss 구성
    - get_loss()에서 L_fg + L_bg + L_rel 계산
    """
    def __init__(self,
                 student,
                 teacher,
                 neck_layers,
                 temp=0.5):
        self.student = student
        self.teacher = teacher
        s_layers = self._resolve_layer_names(self.student, neck_layers)
        t_layers = self._resolve_layer_names(self.teacher, neck_layers)
        self.s_hook = NeckFeatureHook(self.student, s_layers)
        self.t_hook = NeckFeatureHook(self.teacher, t_layers)

        # 채널 정보 수집
        device = next(self.student.parameters()).device
        with torch.no_grad():
            dummy = torch.randn(1, 3, 640, 640, device=device)
            _ = self.teacher(dummy)
            t_feats = list(self.t_hook.features); self.t_hook.clear()
            _ = self.student(dummy)
            s_feats = list(self.s_hook.features); self.s_hook.clear()

        if len(s_feats) == 0 or len(t_feats) == 0:
            raise RuntimeError("FGD: hooks did not capture features.")

        nl = min(len(s_feats), len(t_feats))
        s_feats = s_feats[-nl:]
        t_feats = t_feats[-nl:]
        self.channels_s = [f.shape[1] for f in s_feats]
        self.channels_t = [f.shape[1] for f in t_feats]

        # 각 scale별 fgd_v2 loss 모듈 생성
        self.loss_fn = nn.ModuleList([
            FGDLoss(
                student_channels=cs,
                teacher_channels=ct,
                temp=temp
            ) for cs, ct in zip(self.channels_s, self.channels_t)
        ])
        # 모든 loss 모듈을 student 모델과 동일 device로 이동 (CPU/GPU dtype mismatch 방지)
        for m in self.loss_fn:
            m.to(device)
            # 방어적으로 align이 존재할 경우 device 재확인
            if hasattr(m, 'align') and m.align is not None:
                m.align.to(device)
        if RANK in {-1, 0}:
            LOGGER.debug(f"FGD Distiller: moved {len(self.loss_fn)} FGDLoss modules to device {device}")
        
    @staticmethod
    def _resolve_layer_names(model, layers_spec):
        """
        layers_spec: ['model.15', 'model.18', ...] 처럼 "suffix"로 들어와도 되고
        DDP일 때는 'module.model.15' 식으로 자동 매칭되도록 suffix 매칭.
        """
        all_names = [name for name, _ in model.named_modules()]
        resolved = []
        for spec in layers_spec:
            spec = str(spec)
            # 이미 정확한 이름일 수도 있음
            if spec in all_names:
                resolved.append(spec)
                continue
            # suffix로 매칭
            match = None
            for n in all_names:
                if n.endswith(spec):
                    match = n
            if match is not None:
                resolved.append(match)
        return resolved

    def get_loss(self, batch=None):
        device = next(self.student.parameters()).device
        s_feats = list(self.s_hook.features); self.s_hook.clear()
        t_feats = list(self.t_hook.features); self.t_hook.clear()
        if len(s_feats) == 0 or len(t_feats) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        nl = min(len(s_feats), len(t_feats))
        s_feats = s_feats[-nl:]; t_feats = t_feats[-nl:]

        # fgd_v2: GT 박스 활용
        if batch is None or ("bboxes" not in batch) or ("batch_idx" not in batch):
            return torch.tensor(0.0, device=device, requires_grad=True)

        # 이미지 크기
        img_h, img_w = batch["img"].shape[-2], batch["img"].shape[-1]
        bboxes = batch["bboxes"]  # [T,4] normalized xyxy
        batch_idx = batch["batch_idx"]  # [T]

        gt_list = []
        num_imgs = s_feats[0].shape[0]
        for bi in range(num_imgs):
            mask = batch_idx == bi
            gt_list.append(bboxes[mask] if mask.any() else bboxes.new_zeros((0, 4)))

        total_loss = 0.0
        for fs, ft, loss_module in zip(s_feats, t_feats, self.loss_fn):
            # AMP 비활성화하여 dtype mismatch 방지 (Conv2d input/bias 모두 fp32 유지)
            with autocast(False):
                fs = fs.float()
                ft = ft.float()
                total_loss = total_loss + loss_module(fs, ft, gt_list, (img_h, img_w))

        return total_loss

    def remove(self):
        self.s_hook.remove()
        self.t_hook.remove()


# ---------------------------
# 기존 CWD / MGD KD (원하면 계속 사용 가능)
# ---------------------------

class CWDLoss(nn.Module):
    """PyTorch version of `Channel-wise Distillation for Semantic Segmentation.
    <https://arxiv.org/abs/2011.13256>`_.
    """

    def __init__(self, channels_s, channels_t, tau=1.0):
        super().__init__()
        self.tau = tau

    def forward(self, y_s, y_t):
        assert len(y_s) == len(y_t)
        losses = []

        for s, t in zip(y_s, y_t):
            assert s.shape == t.shape
            N, C, H, W = s.shape

            softmax_pred_T = F.softmax(t.view(-1, W * H) / self.tau, dim=1)

            logsoftmax = torch.nn.LogSoftmax(dim=1)
            cost = torch.sum(
                softmax_pred_T * logsoftmax(t.view(-1, W * H) / self.tau) -
                softmax_pred_T * logsoftmax(s.view(-1, W * H) / self.tau)
            ) * (self.tau ** 2)

            losses.append(cost / (C * N))
        loss = sum(losses)
        return loss


class MGDLoss(nn.Module):
    def __init__(self,
                 student_channels,
                 teacher_channels,
                 alpha_mgd=0.00002,
                 lambda_mgd=0.65,
                 ):
        super(MGDLoss, self).__init__()
        self.alpha_mgd = alpha_mgd
        self.lambda_mgd = lambda_mgd
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.generation = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channel, channel, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, kernel_size=3, padding=1)
            ).to(device) for channel in teacher_channels
        ])

    def forward(self, y_s, y_t, layer=None):
        losses = []
        for idx, (s, t) in enumerate(zip(y_s, y_t)):
            if layer == "outlayer":
                idx = -1
            losses.append(self.get_dis_loss(s, t, idx) * self.alpha_mgd)
        loss = sum(losses)
        return loss

    def get_dis_loss(self, preds_S, preds_T, idx):
        loss_mse = nn.MSELoss(reduction='sum')
        N, C, H, W = preds_T.shape

        device = preds_S.device
        mat = torch.rand((N, 1, H, W), device=device)
        mat = torch.where(mat > 1 - self.lambda_mgd, 0, 1)

        masked_fea = torch.mul(preds_S, mat)
        new_fea = self.generation[idx](masked_fea)

        dis_loss = loss_mse(new_fea, preds_T) / N
        return dis_loss


class FeatureLoss(nn.Module):
    def __init__(self, channels_s, channels_t, distiller='cwd', loss_weight=1.0):
        super(FeatureLoss, self).__init__()
        self.loss_weight = loss_weight
        self.distiller = distiller

        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.align_module = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.norm1 = nn.ModuleList()

        for s_chan, t_chan in zip(channels_s, channels_t):
            align = nn.Sequential(
                nn.Conv2d(s_chan, t_chan, kernel_size=1, stride=1, padding=0),
                nn.BatchNorm2d(t_chan, affine=False)
            ).to(device)
            self.align_module.append(align)

        for t_chan in channels_t:
            self.norm.append(nn.BatchNorm2d(t_chan, affine=False).to(device))

        for s_chan in channels_s:
            self.norm1.append(nn.BatchNorm2d(s_chan, affine=False).to(device))

        if distiller == 'mgd':
            self.feature_loss = MGDLoss(channels_s, channels_t)
        elif distiller == 'cwd':
            self.feature_loss = CWDLoss(channels_s, channels_t)
        else:
            raise NotImplementedError

    def forward(self, y_s, y_t):
        if len(y_s) != len(y_t):
            y_t = y_t[len(y_t) // 2:]

        tea_feats, stu_feats = [], []
        for idx, (s, t) in enumerate(zip(y_s, y_t)):
            s = s.type(next(self.align_module[idx].parameters()).dtype)
            t = t.type(next(self.align_module[idx].parameters()).dtype)

            if self.distiller == "cwd":
                s = self.align_module[idx](s)
                stu_feats.append(s)
                tea_feats.append(t.detach())
            else:
                t = self.norm1[idx](t)
                stu_feats.append(s)
                tea_feats.append(t.detach())

        loss = self.feature_loss(stu_feats, tea_feats)
        return self.loss_weight * loss


class DistillationLoss:
    def __init__(self, models, modelt, distiller="cwd", layers=None):
        self.distiller = distiller
        self.layers = layers or ["4", "6", "8", "10"]
        self.models = models
        self.modelt = modelt

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 640, 640, device=device)
            _ = self.models(dummy_input)
            _ = self.modelt(dummy_input)

        self.channels_s = []
        self.channels_t = []
        self.teacher_module_pairs = []
        self.student_module_pairs = []
        self.remove_handle = []

        self._find_layers()

        self.distill_loss_fn = FeatureLoss(
            channels_s=self.channels_s,
            channels_t=self.channels_t,
            distiller='cwd',
        )

    def _find_layers(self):
        self.channels_s = []
        self.channels_t = []
        self.teacher_module_pairs = []
        self.student_module_pairs = []

        for name, ml in self.modelt.named_modules():
            if not name:
                continue
            parts = name.split(".")
            if parts[0] != "model":
                continue
            if len(parts) >= 3 and parts[1] in self.layers and "cv2" in parts[2]:
                if hasattr(ml, 'conv'):
                    self.channels_t.append(ml.conv.out_channels)
                    self.teacher_module_pairs.append(ml)

        for name, ml in self.models.named_modules():
            if not name:
                continue
            parts = name.split(".")
            if parts[0] != "model":
                continue
            if len(parts) >= 3 and parts[1] in self.layers and "cv2" in parts[2]:
                if hasattr(ml, 'conv'):
                    self.channels_s.append(ml.conv.out_channels)
                    self.student_module_pairs.append(ml)

        nl = min(len(self.channels_s), len(self.channels_t))
        self.channels_s = self.channels_s[-nl:]
        self.channels_t = self.channels_t[-nl:]
        self.teacher_module_pairs = self.teacher_module_pairs[-nl:]
        self.student_module_pairs = self.student_module_pairs[-nl:]

    def register_hook(self):
        self.remove_handle_()
        self.teacher_outputs = []
        self.student_outputs = []

        def make_student_hook(l):
            def forward_hook(m, inp, out):
                if isinstance(out, torch.Tensor):
                    l.append(out.clone())
                else:
                    l.append([o.clone() if isinstance(o, torch.Tensor) else o for o in out])
            return forward_hook

        def make_teacher_hook(l):
            def forward_hook(m, inp, out):
                if isinstance(out, torch.Tensor):
                    l.append(out.detach().clone())
                else:
                    l.append([o.detach().clone() if isinstance(o, torch.Tensor) else o for o in out])
            return forward_hook

        for ml, ori in zip(self.teacher_module_pairs, self.student_module_pairs):
            self.remove_handle.append(ml.register_forward_hook(make_teacher_hook(self.teacher_outputs)))
            self.remove_handle.append(ori.register_forward_hook(make_student_hook(self.student_outputs)))

    def get_loss(self):
        if not self.teacher_outputs or not self.student_outputs:
            device = next(self.models.parameters()).device
            return torch.tensor(0.0, device=device, requires_grad=True)

        if len(self.teacher_outputs) != len(self.student_outputs):
            LOGGER.warning(f"KD: mismatched outputs - T:{len(self.teacher_outputs)}, S:{len(self.student_outputs)}")
            device = next(self.models.parameters()).device
            return torch.tensor(0.0, device=device, requires_grad=True)

        quant_loss = self.distill_loss_fn(y_s=self.student_outputs, y_t=self.teacher_outputs)

        if self.distiller[:3] != 'cwd':
            quant_loss *= 0.3

        self.teacher_outputs.clear()
        self.student_outputs.clear()

        return quant_loss

    def remove_handle_(self):
        for rm in self.remove_handle:
            rm.remove()
        self.remove_handle.clear()


# ---------------------------
# BaseTrainer
# ---------------------------

class BaseTrainer:
    """
    A base class for creating trainers.
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        self.args = get_cfg(cfg, overrides)
        self.check_resume(overrides)
        self.device = select_device(self.args.device, self.args.batch)
        self.validator = None
        self.metrics = None
        self.plots = {}

        if overrides:
            self.teacher = overrides.get("teacher", None)
            self.loss_type = overrides.get("distillation_loss", None)
            self.layers = overrides.get("distillation_layers", None)
            if "teacher" in overrides:
                overrides.pop("teacher")
            if "distillation_loss" in overrides:
                overrides.pop("distillation_loss")
            if "distillation_layers" in overrides:
                overrides.pop("distillation_layers")
        else:
            self.loss_type = None
            self.teacher = None
            self.layers = None

        init_seeds(self.args.seed + 1 + RANK, deterministic=self.args.deterministic)

        # Dirs
        self.save_dir = get_save_dir(self.args)
        self.args.name = self.save_dir.name  # update name for loggers
        self.wdir = self.save_dir / "weights"  # weights dir
        if RANK in {-1, 0}:
            self.wdir.mkdir(parents=True, exist_ok=True)
            self.args.save_dir = str(self.save_dir)
            yaml_save(self.save_dir / "args.yaml", vars(self.args))
        self.last, self.best = self.wdir / "last.pt", self.wdir / "best.pt"
        self.save_period = self.args.save_period

        self.batch_size = self.args.batch
        self.epochs = self.args.epochs
        self.start_epoch = 0
        if RANK == -1:
            print_args(vars(self.args))

        # Device
        if self.device.type in {"cpu", "mps"}:
            self.args.workers = 0

        # Model and Dataset
        self.model = check_model_file_from_stem(self.args.model)
        with torch_distributed_zero_first(LOCAL_RANK):
            self.trainset, self.testset = self.get_dataset()
        self.ema = None

        # Optimization utils init
        self.lf = None
        self.scheduler = None

        # Epoch level metrics
        self.best_fitness = None
        self.fitness = None
        self.loss = None
        self.tloss = None
        self.loss_names = ["Loss"]
        self.csv = self.save_dir / "results.csv"
        self.plot_idx = [0, 1, 2]

        # HUB
        self.hub_session = None

        # Callbacks
        self.callbacks = _callbacks or callbacks.get_default_callbacks()
        if RANK in {-1, 0}:
            callbacks.add_integration_callbacks(self)

    def add_callback(self, event: str, callback):
        self.callbacks[event].append(callback)

    def set_callback(self, event: str, callback):
        self.callbacks[event] = [callback]

    def run_callbacks(self, event: str):
        for callback in self.callbacks.get(event, []):
            callback(self)

    def train(self):
        """Allow device='', device=None on Multi-GPU systems to default to device=0."""
        if isinstance(self.args.device, str) and len(self.args.device):
            world_size = len(self.args.device.split(","))
        elif isinstance(self.args.device, (tuple, list)):
            world_size = len(self.args.device)
        elif self.args.device in {"cpu", "mps"}:
            world_size = 0
        elif torch.cuda.is_available():
            world_size = 1
        else:
            world_size = 0

        if world_size > 1 and "LOCAL_RANK" not in os.environ:
            if self.args.rect:
                LOGGER.warning("WARNING ⚠️ 'rect=True' is incompatible with Multi-GPU training, setting 'rect=False'")
                self.args.rect = False
            if self.args.batch < 1.0:
                LOGGER.warning(
                    "WARNING ⚠️ 'batch<1' for AutoBatch is incompatible with Multi-GPU training, setting "
                    "default 'batch=16'"
                )
                self.args.batch = 16

            cmd, file = generate_ddp_command(world_size, self)
            try:
                LOGGER.info(f'{colorstr("DDP:")} debug command {" ".join(cmd)}')
                subprocess.run(cmd, check=True)
            except Exception as e:
                raise e
            finally:
                ddp_cleanup(self, str(file))
        else:
            self._do_train(world_size)

    def _setup_scheduler(self):
        if self.args.cos_lr:
            self.lf = one_cycle(1, self.args.lrf, self.epochs)
        else:
            self.lf = lambda x: max(1 - x / self.epochs, 0) * (1.0 - self.args.lrf) + self.args.lrf
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def _setup_ddp(self, world_size):
        torch.cuda.set_device(RANK)
        self.device = torch.device("cuda", RANK)
        os.environ["TORCH_NCCL_BLOCKING_WAIT"] = "1"
        dist.init_process_group(
            backend="nccl" if dist.is_nccl_available() else "gloo",
            timeout=timedelta(seconds=10800),
            rank=RANK,
            world_size=world_size,
        )

    def _setup_train(self, world_size):
        self.run_callbacks("on_pretrain_routine_start")
        ckpt = self.setup_model()
        self.model = self.model.to(self.device)

        # Teacher: device로 올리고 freeze
        if self.teacher is not None:
            self.teacher = self.teacher.to(self.device)
            for p in self.teacher.parameters():
                p.requires_grad = False
            self.teacher.eval()

        self.set_model_attributes()

        # Freeze layers
        freeze_list = (
            self.args.freeze
            if isinstance(self.args.freeze, list)
            else range(self.args.freeze)
            if isinstance(self.args.freeze, int)
            else []
        )
        always_freeze_names = [".dfl"]
        freeze_layer_names = [f"model.{x}." for x in freeze_list] + always_freeze_names
        for k, v in self.model.named_parameters():
            if any(x in k for x in freeze_layer_names):
                LOGGER.info(f"Freezing layer '{k}'")
                v.requires_grad = False
            elif not v.requires_grad and v.dtype.is_floating_point:
                LOGGER.info(
                    f"WARNING ⚠️ setting 'requires_grad=True' for frozen layer '{k}'. "
                    "See ultralytics.engine.trainer for customization of frozen layers."
                )
                v.requires_grad = True

        # Check AMP
        self.amp = torch.tensor(self.args.amp).to(self.device)
        if self.amp and RANK in {-1, 0}:
            callbacks_backup = callbacks.default_callbacks.copy()
            self.amp = torch.tensor(check_amp(self.model), device=self.device)
            callbacks.default_callbacks = callbacks_backup
        if RANK > -1 and world_size > 1:
            dist.broadcast(self.amp, src=0)
        self.amp = bool(self.amp)
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=self.amp) if TORCH_2_4 else torch.cuda.amp.GradScaler(enabled=self.amp)
        )
        if world_size > 1:
            self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=[RANK], find_unused_parameters=True)
            if self.teacher is not None:
                self.teacher = nn.parallel.DistributedDataParallel(self.teacher, device_ids=[RANK])
                self.teacher.eval()

        # Check imgsz
        gs = max(int(self.model.stride.max() if hasattr(self.model, "stride") else 32), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
        self.stride = gs

        # Batch size
        if self.batch_size < 1 and RANK == -1:
            self.args.batch = self.batch_size = check_train_batch_size(
                model=self.model,
                imgsz=self.args.imgsz,
                amp=self.amp,
                batch=self.batch_size,
            )

        # Dataloaders
        batch_size = self.batch_size // max(world_size, 1)
        self.train_loader = self.get_dataloader(self.trainset, batch_size=batch_size, rank=LOCAL_RANK, mode="train")
        if RANK in {-1, 0}:
            self.test_loader = self.get_dataloader(
                self.testset,
                batch_size=batch_size if self.args.task == "obb" else batch_size * 2,
                rank=-1,
                mode="val",
            )
            self.validator = self.get_validator()
            metric_keys = self.validator.metrics.keys + self.label_loss_items(prefix="val")
            self.metrics = dict(zip(metric_keys, [0] * len(metric_keys)))
            self.ema = ModelEMA(self.model)
            if self.args.plots:
                self.plot_training_labels()

        # Optimizer
        self.accumulate = max(round(self.args.nbs / self.batch_size), 1)
        weight_decay = self.args.weight_decay * self.batch_size * self.accumulate / self.args.nbs
        iterations = math.ceil(len(self.train_loader.dataset) / max(self.batch_size, self.args.nbs)) * self.epochs
        self.optimizer = self.build_optimizer(
            model=self.model,
            teacher=None,  # teacher는 절대 학습하지 않음
            name=self.args.optimizer,
            lr=self.args.lr0,
            momentum=self.args.momentum,
            decay=weight_decay,
            iterations=iterations,
        )
        self._setup_scheduler()
        self.stopper, self.stop = EarlyStopping(patience=self.args.patience), False
        self.resume_training(ckpt)
        self.scheduler.last_epoch = self.start_epoch - 1
        self.run_callbacks("on_pretrain_routine_end")

    def _do_train(self, world_size=1):
        if world_size > 1:
            self._setup_ddp(world_size)
        self._setup_train(world_size)

        nb = len(self.train_loader)

        # KD 설정
        # FGD와 CWD를 함께 쓰는 실험(fgd+cwd+ld)만 설정이 다름: LD temperature 0.8, CWD는 backbone(4, 6, 8, 10)에 적용
        fgd_with_cwd = isinstance(self.loss_type, str) and all(k in self.loss_type.lower() for k in ("fgd", "cwd"))
        use_fgd = (
            self.teacher is not None
            and isinstance(self.loss_type, str)
            and ("fgd" in self.loss_type.lower())
        )
        fgd_distiller = None
        if use_fgd:
            neck_layers = []
            if self.layers:
                for l in self.layers:
                    if isinstance(l, int) or (isinstance(l, str) and l.isdigit()):
                        neck_layers.append(f"model.{int(l)}")
                    else:
                        neck_layers.append(str(l))
            if neck_layers:
                LOGGER.info(f"Using FGD Distillation with layers: {neck_layers}")
                fgd_distiller = FGDDistiller(
                    self.model,
                    self.teacher,
                    neck_layers=neck_layers,
                    temp=0.5,
                )
            else:
                LOGGER.warning("FGD requested but distillation_layers is empty. Disabling FGD.")
                use_fgd = False

        # ----- LD (Localization Distillation) -----
        use_ld = (
            self.teacher is not None
            and isinstance(self.loss_type, str)
            and ("ld" in self.loss_type.lower())
        )
        ld_distiller = None
        if use_ld:
            LOGGER.info("Using LD Loss (Localization Distillation)")
            ld_distiller = LDDistiller(
                self.model,
                self.teacher,
                reg_max=16,   # YOLO11 기본 reg_max
                temperature=0.8 if fgd_with_cwd else 1.0,
            )

        # ----- Feature KD (CWD / MGD) -----
        distillation_loss = None
        use_feature_kd = (
            self.teacher is not None
            and self.loss_type is not None
            and ("cwd" in self.loss_type.lower() or "mgd" in self.loss_type.lower())
        )
        if use_feature_kd:
            LOGGER.info(f"Using feature KD: {self.loss_type}")
            distillation_loss = DistillationLoss(
                self.model,
                self.teacher,
                distiller=str(self.loss_type),
                layers=None if fgd_with_cwd else self.layers,
            )

        nw = max(round(self.args.warmup_epochs * nb), 100) if self.args.warmup_epochs > 0 else -1
        last_opt_step = -1
        self.epoch_time = None
        self.epoch_time_start = time.time()
        self.train_time_start = time.time()
        self.run_callbacks("on_train_start")
        LOGGER.info(
            f'Image sizes {self.args.imgsz} train, {self.args.imgsz} val\n'
            f'Using {self.train_loader.num_workers * (world_size or 1)} dataloader workers\n'
            f"Logging results to {colorstr('bold', self.save_dir)}\n"
            f'Starting training for '
            + (f"{self.args.time} hours..." if self.args.time else f"{self.epochs} epochs...")
        )
        if self.args.close_mosaic:
            base_idx = (self.epochs - self.args.close_mosaic) * nb
            self.plot_idx.extend([base_idx, base_idx + 1, base_idx + 2])

        epoch = self.start_epoch
        self.optimizer.zero_grad()
        while True:
            self.epoch = epoch
            self.run_callbacks("on_train_epoch_start")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.scheduler.step()

            self.model.train()
            if RANK != -1:
                self.train_loader.sampler.set_epoch(epoch)
            pbar = enumerate(self.train_loader)
            if epoch == (self.epochs - self.args.close_mosaic):
                self._close_dataloader_mosaic()
                self.train_loader.reset()

            if RANK in {-1, 0}:
                LOGGER.info(self.progress_string())
                pbar = TQDM(enumerate(self.train_loader), total=nb)
            self.tloss = None

            if use_feature_kd and distillation_loss is not None:
                distillation_loss.register_hook()

            for i, batch in pbar:
                self.run_callbacks("on_train_batch_start")
                ni = i + nb * epoch

                # ===== KD weight: cosine decay (high -> low) =====
                total_steps = self.epochs * nb
                progress = ni / max(1, total_steps - 1)  # 0 ~ 1

                # progress 압축해서 빠른 감쇠: 전체 학습의 처음 30% 동안 lambda_max -> lambda_min
                kd_phase = 0.3
                scaled = min(progress / kd_phase, 1.0)

                lambda_max = 500.0
                lambda_min = 5.0

                distill_weight = lambda_min + 0.5 * (lambda_max - lambda_min) * (1 + math.cos(math.pi * scaled))

                if ni <= nw:
                    xi = [0, nw]
                    self.accumulate = max(1, int(np.interp(ni, xi, [1, self.args.nbs / self.batch_size]).round()))
                    for j, x in enumerate(self.optimizer.param_groups):
                        x["lr"] = np.interp(
                            ni, xi, [self.args.warmup_bias_lr if j == 0 else 0.0, x["initial_lr"] * self.lf(epoch)]
                        )
                        if "momentum" in x:
                            x["momentum"] = np.interp(
                                ni, xi, [self.args.warmup_momentum, self.args.momentum]
                            )

                with autocast(self.amp):
                    batch = self.preprocess_batch(batch)
                    self.loss, self.loss_items = self.model(batch)
                    if RANK != -1:
                        self.loss *= world_size
                    self.tloss = (
                        (self.tloss * i + self.loss_items) / (i + 1) if self.tloss is not None else self.loss_items
                    )

                    # teacher forward
                    teacher_out = None
                    if (use_fgd or use_ld or use_feature_kd):
                        with torch.no_grad():
                            _ = self.teacher(batch["img"])

                    fgd_lambda = 0.0
                    ld_lambda = 0.0
                    feature_lambda = 0.0
                    fgd_loss = torch.tensor(0.0, device=self.loss.device)
                    ld_loss = torch.tensor(0.0, device=self.loss.device)
                    feature_loss = torch.tensor(0.0, device=self.loss.device)
                    # --- FGD KD ---
                    if use_fgd and fgd_distiller is not None:
                        fgd_loss = fgd_distiller.get_loss(batch)

                    # --- LD KD ---
                    if use_ld and ld_distiller is not None:
                        # 1) teacher DFL로부터 box 디코딩 + GT와 IoU로 mask 생성
                        # iou_masks = build_ld_iou_masks_from_teacher(
                        #     ld_distiller=ld_distiller,
                        #     batch=batch,
                        #     iou_thr=0.5,
                        # )
                        # # 2) mask를 넣어서 LD loss 계산
                        # ld_loss = ld_distiller.get_loss(masks=iou_masks)
                        ld_loss = ld_distiller.get_loss()

                    if use_feature_kd and distillation_loss is not None:
                        feature_loss = distillation_loss.get_loss()

                    # # --- 기존 feature KD (MGD / CWD) ---
                    # elif use_feature_kd and distillation_loss is not None:
                    #     feature_loss = distillation_loss.get_loss()
                    #     print('feature kd loss:', feature_loss.item())

                    if use_fgd and not use_ld and not use_feature_kd:
                        fgd_lambda = 1.0
                        ld_lambda = 0.0
                        feature_lambda = 0.0
                    elif use_ld and not use_fgd and not use_feature_kd:
                        fgd_lambda = 0.0
                        ld_lambda = 1.0
                        feature_lambda = 0.0
                    elif use_feature_kd and not use_fgd and not use_ld:
                        fgd_lambda = 0.0
                        ld_lambda = 0.0
                        feature_lambda = 1.0
                    elif use_ld and use_fgd and not use_feature_kd:
                        fgd_lambda = 0.5
                        ld_lambda = 0.5
                        feature_lambda = 0.0
                    elif use_feature_kd and use_fgd and not use_ld:
                        fgd_lambda = 0.5
                        ld_lambda = 0.0
                        feature_lambda = 0.5
                    elif use_feature_kd and use_ld and not use_fgd:
                        fgd_lambda = 0.0
                        ld_lambda = 0.5
                        feature_lambda = 0.5
                    elif use_feature_kd and use_ld and use_fgd:
                        fgd_lambda = 0.35
                        ld_lambda = 0.5
                        feature_lambda = 0.15

                    self.loss = self.loss + distill_weight * (
                        (fgd_lambda * fgd_loss if use_fgd else 0.0) +
                        (ld_lambda * ld_loss if use_ld else 0.0) +
                        (feature_lambda * feature_loss if use_feature_kd else 0.0)
                    )

                self.scaler.scale(self.loss).backward()

                if ni - last_opt_step >= self.accumulate:
                    self.optimizer_step()
                    last_opt_step = ni

                    if self.args.time:
                        self.stop = (time.time() - self.train_time_start) > (self.args.time * 3600)
                        if RANK != -1:
                            broadcast_list = [self.stop if RANK == 0 else None]
                            dist.broadcast_object_list(broadcast_list, 0)
                            self.stop = broadcast_list[0]
                        if self.stop:
                            break

                if RANK in {-1, 0}:
                    loss_length = self.tloss.shape[0] if len(self.tloss.shape) else 1
                    pbar.set_description(
                        ("%11s" * 2 + "%11.4g" * (2 + loss_length))
                        % (
                            f"{epoch + 1}/{self.epochs}",
                            f"{self._get_memory():.3g}G",
                            *(self.tloss if loss_length > 1 else torch.unsqueeze(self.tloss, 0)),
                            batch["cls"].shape[0],
                            batch["img"].shape[-1],
                        )
                    )
                    self.run_callbacks("on_batch_end")
                    if self.args.plots and ni in self.plot_idx:
                        self.plot_training_samples(batch, ni)

                self.run_callbacks("on_train_batch_end")

            if use_feature_kd and distillation_loss is not None:
                distillation_loss.remove_handle_()

            self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}
            self.run_callbacks("on_train_epoch_end")
            if RANK in {-1, 0}:
                final_epoch = epoch + 1 >= self.epochs
                self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])

                if self.args.val or final_epoch or self.stopper.possible_stop or self.stop:
                    self.metrics, self.fitness = self.validate()
                self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
                self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
                if self.args.time:
                    self.stop |= (time.time() - self.train_time_start) > (self.args.time * 3600)

                if self.args.save or final_epoch:
                    self.save_model()
                    self.run_callbacks("on_model_save")

            t = time.time()
            self.epoch_time = t - self.epoch_time_start
            self.epoch_time_start = t
            if self.args.time:
                mean_epoch_time = (t - self.train_time_start) / (epoch - self.start_epoch + 1)
                self.epochs = self.args.epochs = math.ceil(self.args.time * 3600 / mean_epoch_time)
                self._setup_scheduler()
                self.scheduler.last_epoch = self.epoch
                self.stop |= epoch >= self.epochs
            self.run_callbacks("on_fit_epoch_end")
            self._clear_memory()

            if RANK != -1:
                broadcast_list = [self.stop if RANK == 0 else None]
                dist.broadcast_object_list(broadcast_list, 0)
                self.stop = broadcast_list[0]
            if self.stop:
                break
            epoch += 1

        if RANK in {-1, 0}:
            seconds = time.time() - self.train_time_start
            LOGGER.info(f"\n{epoch - self.start_epoch + 1} epochs completed in {seconds / 3600:.3f} hours.")
            self.final_eval()
            if self.args.plots:
                self.plot_metrics()
            self.run_callbacks("on_train_end")
        self._clear_memory()
        self.run_callbacks("teardown")

    def _get_memory(self):
        if self.device.type == "mps":
            memory = torch.mps.driver_allocated_memory()
        elif self.device.type == "cpu":
            memory = 0
        else:
            memory = torch.cuda.memory_reserved()
        return memory / 1e9

    def _clear_memory(self):
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cpu":
            return
        else:
            torch.cuda.empty_cache()

    def read_results_csv(self):
        import pandas as pd
        return pd.read_csv(self.csv).to_dict(orient="list")

    def save_model(self):
        import io
        buffer = io.BytesIO()
        torch.save(
            {
                "epoch": self.epoch,
                "best_fitness": self.best_fitness,
                "model": None,
                "ema": deepcopy(self.ema.ema).half(),
                "updates": self.ema.updates,
                "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
                "train_args": vars(self.args),
                "train_metrics": {**self.metrics, **{"fitness": self.fitness}},
                "train_results": self.read_results_csv(),
                "date": datetime.now().isoformat(),
                "version": __version__,
                "license": "AGPL-3.0 (https://ultralytics.com/license)",
                "docs": "https://docs.ultralytics.com",
            },
            buffer,
        )
        serialized_ckpt = buffer.getvalue()
        self.last.write_bytes(serialized_ckpt)
        if self.best_fitness == self.fitness:
            self.best.write_bytes(serialized_ckpt)
        if (self.save_period > 0) and (self.epoch % self.save_period == 0):
            (self.wdir / f"epoch{self.epoch}.pt").write_bytes(serialized_ckpt)

    def get_dataset(self):
        try:
            if self.args.task == "classify":
                data = check_cls_dataset(self.args.data)
            elif self.args.data.split(".")[-1] in {"yaml", "yml"} or self.args.task in {
                "detect",
                "segment",
                "pose",
                "obb",
            }:
                data = check_det_dataset(self.args.data)
                if "yaml_file" in data:
                    self.args.data = data["yaml_file"]
        except Exception as e:
            raise RuntimeError(emojis(f"Dataset '{clean_url(self.args.data)}' error ❌ {e}")) from e
        self.data = data
        return data["train"], data.get("val") or data.get("test")

    def setup_model(self):
        if isinstance(self.model, torch.nn.Module):
            return
        cfg, weights = self.model, None
        ckpt = None
        if str(self.model).endswith(".pt"):
            weights, ckpt = attempt_load_one_weight(self.model)
            cfg = weights.yaml
        elif isinstance(self.args.pretrained, (str, Path)):
            weights, _ = attempt_load_one_weight(self.args.pretrained)
        self.model = self.get_model(cfg=cfg, weights=weights, verbose=RANK == -1)
        return ckpt

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def preprocess_batch(self, batch):
        return batch

    def validate(self):
        metrics = self.validator(self)
        fitness = metrics.pop("fitness", -self.loss.detach().cpu().numpy())
        if not self.best_fitness or self.best_fitness < fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def get_model(self, cfg=None, weights=None, verbose=True):
        raise NotImplementedError("This task trainer doesn't support loading cfg files")

    def get_validator(self):
        raise NotImplementedError("get_validator function not implemented in trainer")

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        raise NotImplementedError("get_dataloader function not implemented in trainer")

    def build_dataset(self, img_path, mode="train", batch=None):
        raise NotImplementedError("build_dataset function not implemented in trainer")

    def label_loss_items(self, loss_items=None, prefix="train"):
        return {"loss": loss_items} if loss_items is not None else ["loss"]

    def set_model_attributes(self):
        self.model.names = self.data["names"]

    def build_targets(self, preds, targets):
        pass

    def progress_string(self):
        return ""

    def plot_training_samples(self, batch, ni):
        pass

    def plot_training_labels(self):
        pass

    def save_metrics(self, metrics):
        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 2
        s = "" if self.csv.exists() else (("%s," * n % tuple(["epoch", "time"] + keys)).rstrip(",") + "\n")
        t = time.time() - self.train_time_start
        with open(self.csv, "a") as f:
            f.write(s + ("%.6g," * n % tuple([self.epoch + 1, t] + vals)).rstrip(",") + "\n")

    def plot_metrics(self):
        pass

    def on_plot(self, name, data=None):
        path = Path(name)
        self.plots[path] = {"data": data, "timestamp": time.time()}

    def final_eval(self):
        ckpt = {}
        for f in (self.last, self.best):
            if f.exists():
                if f is self.last:
                    ckpt = strip_optimizer(f)
                elif f is self.best:
                    k = "train_results"
                    strip_optimizer(f, updates={k: ckpt[k]} if k in ckpt else None)
                    LOGGER.info(f"\nValidating {f}...")
                    self.validator.args.plots = self.args.plots
                    self.metrics = self.validator(model=f)
                    self.metrics.pop("fitness", None)
                    self.run_callbacks("on_fit_epoch_end")

    def check_resume(self, overrides):
        resume = self.args.resume
        if resume:
            try:
                exists = isinstance(resume, (str, Path)) and Path(resume).exists()
                last = Path(check_file(resume) if exists else get_latest_run())
                ckpt_args = attempt_load_weights(last).args
                if not Path(ckpt_args["data"]).exists():
                    ckpt_args["data"] = self.args.data
                resume = True
                self.args = get_cfg(ckpt_args)
                self.args.model = self.args.resume = str(last)
                for k in ("imgsz", "batch", "device", "close_mosaic"):
                    if overrides and k in overrides:
                        setattr(self.args, k, overrides[k])
            except Exception as e:
                raise FileNotFoundError(
                    "Resume checkpoint not found. Please pass a valid checkpoint to resume from, "
                    "i.e. 'yolo train resume model=path/to/last.pt'"
                ) from e
        self.resume = resume

    def resume_training(self, ckpt):
        if ckpt is None or not self.resume:
            return
        best_fitness = 0.0
        start_epoch = ckpt.get("epoch", -1) + 1
        if ckpt.get("optimizer", None) is not None:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            best_fitness = ckpt["best_fitness"]
        if self.ema and ckpt.get("ema"):
            self.ema.ema.load_state_dict(ckpt["ema"].float().state_dict())
            self.ema.updates = ckpt["updates"]
        assert start_epoch > 0, (
            f"{self.args.model} training to {self.epochs} epochs is finished, nothing to resume.\n"
            f"Start a new training without resuming, i.e. 'yolo train model={self.args.model}'"
        )
        LOGGER.info(f"Resuming training {self.args.model} from epoch {start_epoch + 1} to {self.epochs} total epochs")
        if self.epochs < start_epoch:
            LOGGER.info(
                f"{self.model} has been trained for {ckpt['epoch']} epochs. Fine-tuning for {self.epochs} more epochs."
            )
            self.epochs += ckpt["epoch"]
        self.best_fitness = best_fitness
        self.start_epoch = start_epoch
        if start_epoch > (self.epochs - self.args.close_mosaic):
            self._close_dataloader_mosaic()

    def _close_dataloader_mosaic(self):
        if hasattr(self.train_loader.dataset, "mosaic"):
            self.train_loader.dataset.mosaic = False
        if hasattr(self.train_loader.dataset, "close_mosaic"):
            LOGGER.info("Closing dataloader mosaic")
            self.train_loader.dataset.close_mosaic(hyp=copy(self.args))

    def build_optimizer(self, model, teacher=None, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """
        Constructs an optimizer for the given model.
        KD teacher는 여기서 절대 학습시키지 않는다.
        """
        g = [], [], []
        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
        if name == "auto":
            LOGGER.info(
                f"{colorstr('optimizer:')} 'optimizer=auto' found, "
                f"ignoring 'lr0={self.args.lr0}' and 'momentum={self.args.momentum}' and "
                f"determining best 'optimizer', 'lr0' and 'momentum' automatically... "
            )
            nc = getattr(model, "nc", 10)
            lr_fit = round(0.002 * 5 / (4 + nc), 6)
            name, lr, momentum = ("SGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
            self.args.warmup_bias_lr = 0.0

        for module_name, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                fullname = f"{module_name}.{param_name}" if module_name else param_name
                if not param.requires_grad:
                    continue
                if "bias" in fullname:
                    g[2].append(param)
                elif isinstance(module, bn):
                    g[1].append(param)
                else:
                    g[0].append(param)

        if name in {"Adam", "Adamax", "AdamW", "NAdam", "RAdam"}:
            optimizer = getattr(optim, name, optim.Adam)(g[2], lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
        elif name == "RMSProp":
            optimizer = optim.RMSprop(g[2], lr=lr, momentum=momentum)
        elif name == "SGD":
            optimizer = optim.SGD(g[2], lr=lr, momentum=momentum, nesterov=True)
        else:
            raise NotImplementedError(
                f"Optimizer '{name}' not found in list of available optimizers "
                f"[Adam, AdamW, NAdam, RAdam, RMSProp, SGD, auto]."
            )

        optimizer.add_param_group({"params": g[0], "weight_decay": decay})
        optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})
        LOGGER.info(
            f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups "
            f'{len(g[1])} weight(decay=0.0), {len(g[0])} weight(decay={decay}), {len(g[2])} bias(decay=0.0)'
        )
        return optimizer
