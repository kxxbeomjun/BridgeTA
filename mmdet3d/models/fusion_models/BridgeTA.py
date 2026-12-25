from typing import Any, Dict

import torch
from mmcv.runner import auto_fp16, force_fp32
from torch import nn
from torch.nn import functional as F

from mmdet3d.models.builder import (
    build_backbone,
    build_fuser,
    build_head,
    build_neck,
    build_vtransform,
)
from mmdet3d.ops import Voxelization, DynamicScatter
from mmdet3d.models import FUSIONMODELS
from mmcv.runner import  load_checkpoint, _load_checkpoint, load_state_dict, _load_checkpoint_with_prefix

from .base import Base3DFusionModel

__all__ = ["BridgeTA"]


@FUSIONMODELS.register_module()
class BridgeTA(Base3DFusionModel):
    def __init__(
        self,
        encoders: Dict[str, Any],
        fuser: Dict[str, Any],
        decoder: Dict[str, Any],
        heads: Dict[str, Any],
        encoders_student: Dict[str, Any],
        fuser_student: Dict[str, Any],
        decoder_student: Dict[str, Any],
        heads_ta: Dict[str, Any],
        heads_student: Dict[str, Any],
        teacher_ckpt_path,
        student_ckpt_path,
        lambda_fld: float = 1.0,
        lambda_dld: float = 1.0,
        lambda_lld: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__()

        # level-wise weights (lambda_1, lambda_2, lambda_3 in the paper)
        self.lambda_fld = lambda_fld
        self.lambda_dld = lambda_dld
        self.lambda_lld = lambda_lld

        # teacher
        self.encoders = nn.ModuleDict()
        if encoders.get("camera") is not None:
            self.encoders["camera"] = nn.ModuleDict(
                {
                    "backbone": build_backbone(encoders["camera"]["backbone"]),
                    "neck": build_neck(encoders["camera"]["neck"]),
                    "vtransform": build_vtransform(encoders["camera"]["vtransform"]),
                }
            )
        if encoders.get("lidar") is not None:
            if encoders["lidar"]["voxelize"].get("max_num_points", -1) > 0:
                voxelize_module = Voxelization(**encoders["lidar"]["voxelize"])
            else:
                voxelize_module = DynamicScatter(**encoders["lidar"]["voxelize"])
            self.encoders["lidar"] = nn.ModuleDict(
                {
                    "voxelize": voxelize_module,
                    "backbone": build_backbone(encoders["lidar"]["backbone"]),
                }
            )
            self.voxelize_reduce = encoders["lidar"].get("voxelize_reduce", True)
            
        # Initialize encoders of the student model
        self.encoders_student = nn.ModuleDict()
        if encoders_student.get("camera") is not None:
            self.encoders_student["camera"] = nn.ModuleDict(
                {
                    "backbone": build_backbone(encoders_student["camera"]["backbone"]),
                    "neck": build_neck(encoders_student["camera"]["neck"]),
                    "vtransform": build_vtransform(encoders_student["camera"]["vtransform"]),
                }
            )
        if fuser is not None:
            self.fuser = build_fuser(fuser)
        else:
            self.fuser = None
            
        # Initialize the fuser of the student model
        if fuser_student is not None:
            self.fuser_student = build_fuser(fuser_student)
        else:
            self.fuser_student = None
            
        self.decoder = nn.ModuleDict(
            {
                "backbone": build_backbone(decoder["backbone"]),
                "neck": build_neck(decoder["neck"]),
            }
        )
        
        # Initialize decoder of the student model
        self.decoder_student = nn.ModuleDict(
            {
                "backbone": build_backbone(decoder_student["backbone"]),
                "neck": build_neck(decoder_student["neck"]),
            }
        )
        
        self.heads = nn.ModuleDict()
        for name in heads:
            if heads[name] is not None:
                self.heads[name] = build_head(heads[name])
                
        self.heads_ta = nn.ModuleDict()
        for name in heads_ta:
            if heads_ta[name] is not None:
                self.heads_ta[name] = build_head(heads_ta[name]) 
                       
        # Initialize heads of the student model
        self.heads_student = nn.ModuleDict()
        for name in heads_student:
            if heads_student[name] is not None:
                self.heads_student[name] = build_head(heads_student[name])
                
        if "loss_scale" in kwargs:
            self.loss_scale = kwargs["loss_scale"]
        else:
            self.loss_scale = dict()
            for name in heads:
                if heads_student[name] is not None:
                    self.loss_scale[name] = 1.0

        self.init_weights()
        self.init_weights_distill(teacher_ckpt_path, student_ckpt_path)

        self.mse_loss = nn.MSELoss(reduction='mean')

    def dual_path_loss(self, r_s, r_ta, r_t, eps=1e-8):
        """Dual-path loss via Young's inequality with eps* = b / a,
        a = ||R^S - R^TA||, b = ||R^TA - R^T||.
        Returns ((1 + 1/eps*) * L_t2ta, (1 + eps*) * L_ta2s)."""
        l_ta2s = self.mse_loss(r_s, r_ta)
        l_t2ta = self.mse_loss(r_ta, r_t)

        a = torch.sqrt(l_ta2s.detach() + eps)
        b = torch.sqrt(l_t2ta.detach() + eps)
        eps_star = b / (a + eps)

        return (1.0 + 1.0 / eps_star) * l_t2ta, (1.0 + eps_star) * l_ta2s

    def init_weights(self) -> None:
        if "camera" in self.encoders:
            self.encoders["camera"]["backbone"].init_weights()

    """
    Initialize the pre-trained weights of the teacher model and freeze it
    """
    def init_weights_distill(self, teacher_ckpt_path, student_ckpt_path) -> None:
        # Initialize the teacher model and freeze it
        # encoders
        teacher_encoder_ckpt = _load_checkpoint_with_prefix(prefix='encoders',filename=teacher_ckpt_path, map_location='cpu')
        load_state_dict(self.encoders, teacher_encoder_ckpt)
        for param in self.encoders.parameters():
            param.requires_grad = False
        self.encoders.eval()
        # decoder
        teacher_decoder_ckpt = _load_checkpoint_with_prefix(prefix='decoder',filename=teacher_ckpt_path, map_location='cpu')
        load_state_dict(self.decoder, teacher_decoder_ckpt)
        for param in self.decoder.parameters():
            param.requires_grad = False
        self.decoder.eval()
        # fuser
        teacher_fuser_ckpt = _load_checkpoint_with_prefix(prefix='fuser',filename=teacher_ckpt_path, map_location='cpu')
        load_state_dict(self.fuser, teacher_fuser_ckpt)
        for param in self.fuser.parameters():
            param.requires_grad = False
        self.fuser.eval()
        # heads
        teacher_heads_ckpt = _load_checkpoint_with_prefix(prefix='heads',filename=teacher_ckpt_path, map_location='cpu')
        load_state_dict(self.heads, teacher_heads_ckpt)
        for param in self.heads.parameters():
            param.requires_grad = False
        self.heads.eval()

        ta_heads_ckpt = _load_checkpoint_with_prefix(prefix='heads',filename=teacher_ckpt_path, map_location='cpu')
        load_state_dict(self.heads_ta, ta_heads_ckpt)
        for param in self.heads_ta.parameters():
            param.requires_grad = False
        self.heads_ta.eval()
        
        # Initialize the student model
        # encoders_student
        student_encoder_ckpt = _load_checkpoint_with_prefix(prefix='encoders_student',filename=student_ckpt_path, map_location='cpu')
        load_state_dict(self.encoders_student, student_encoder_ckpt)
        # decoder_student
        student_decoder_ckpt = _load_checkpoint_with_prefix(prefix='decoder_student',filename=student_ckpt_path, map_location='cpu')
        load_state_dict(self.decoder_student, student_decoder_ckpt)
        # heads_student
        student_heads_ckpt = _load_checkpoint_with_prefix(prefix='heads_student',filename=student_ckpt_path, map_location='cpu')
        load_state_dict(self.heads_student, student_heads_ckpt)

    def extract_camera_features(
        self,
        x,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        img_metas,
    ) -> torch.Tensor:
        B, N, C, H, W = x.size()
        x = x.view(B * N, C, H, W)

        x = self.encoders["camera"]["backbone"](x)
        x = self.encoders["camera"]["neck"](x)

        if not isinstance(x, torch.Tensor):
            x = x[0]

        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        x, teacher_depth = self.encoders["camera"]["vtransform"](
            x,
            points,
            camera2ego,
            lidar2ego,
            lidar2camera,
            lidar2image,
            camera_intrinsics,
            camera2lidar,
            img_aug_matrix,
            lidar_aug_matrix,
            img_metas,
        )
        return x, teacher_depth
    
    def extract_camera_features_student(
        self,
        x,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        img_metas,
    ) -> torch.Tensor:
        B, N, C, H, W = x.size()
        x = x.view(B * N, C, H, W)

        x = self.encoders_student["camera"]["backbone"](x)
        x = self.encoders_student["camera"]["neck"](x)

        if not isinstance(x, torch.Tensor):
            x = x[0]

        BN, C, H, W = x.size()
        x = x.view(B, int(BN / B), C, H, W)

        x, student_depth = self.encoders_student["camera"]["vtransform"](
            x,
            points,
            camera2ego,
            lidar2ego,
            lidar2camera,
            lidar2image,
            camera_intrinsics,
            camera2lidar,
            img_aug_matrix,
            lidar_aug_matrix,
            metas = img_metas, 
        )
        return x, student_depth

    def extract_lidar_features(self, x) -> torch.Tensor:
        feats, coords, sizes = self.voxelize(x)
        batch_size = coords[-1, 0] + 1
        x = self.encoders["lidar"]["backbone"](feats, coords, batch_size, sizes=sizes)
        return x

    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        feats, coords, sizes = [], [], []
        for k, res in enumerate(points):
            ret = self.encoders["lidar"]["voxelize"](res)
            if len(ret) == 3:
                # hard voxelize
                f, c, n = ret
            else:
                assert len(ret) == 2
                f, c = ret
                n = None
            feats.append(f)
            coords.append(F.pad(c, (1, 0), mode="constant", value=k))
            if n is not None:
                sizes.append(n)

        feats = torch.cat(feats, dim=0)
        coords = torch.cat(coords, dim=0)
        if len(sizes) > 0:
            sizes = torch.cat(sizes, dim=0)
            if self.voxelize_reduce:
                feats = feats.sum(dim=1, keepdim=False) / sizes.type_as(feats).view(
                    -1, 1
                )
                feats = feats.contiguous()

        return feats, coords, sizes

    @auto_fp16(apply_to=("img", "points"))
    def forward(
        self,
        img,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        metas,
        gt_masks_bev=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        **kwargs,
    ):
        if isinstance(img, list):
            raise NotImplementedError
        else:
            outputs = self.forward_single(
                img,
                points,
                camera2ego,
                lidar2ego,
                lidar2camera,
                lidar2image,
                camera_intrinsics,
                camera2lidar,
                img_aug_matrix,
                lidar_aug_matrix,
                metas,
                gt_masks_bev,
                gt_bboxes_3d,
                gt_labels_3d,
                **kwargs,
            )
            return outputs

    @auto_fp16(apply_to=("img", "points"))
    def forward_single(
        self,
        img,
        points,
        camera2ego,
        lidar2ego,
        lidar2camera,
        lidar2image,
        camera_intrinsics,
        camera2lidar,
        img_aug_matrix,
        lidar_aug_matrix,
        metas,
        gt_masks_bev=None,
        gt_bboxes_3d=None,
        gt_labels_3d=None,
        **kwargs,
    ):
        # teacher
        if self.training:
            feats_t = []
            for sensor in (
                self.encoders if self.training else list(self.encoders.keys())[::-1]
            ):
                if sensor == "camera":
                    f_cam_t, depth_t = self.extract_camera_features(
                        img,
                        points,
                        camera2ego,
                        lidar2ego,
                        lidar2camera,
                        lidar2image,
                        camera_intrinsics,
                        camera2lidar,
                        img_aug_matrix,
                        lidar_aug_matrix,
                        metas,
                    )
                    feats_t.append(f_cam_t)
                elif sensor == "lidar":
                    f_lidar_t = self.extract_lidar_features(points)
                    feats_t.append(f_lidar_t)
                else:
                    raise ValueError(f"unsupported sensor: {sensor}")

            # F_fus^T
            if self.fuser is not None:
                f_fus_t = self.fuser(feats_t)
            else:
                assert len(feats_t) == 1, feats_t
                f_fus_t = feats_t[0]

            # F_dec^T
            f_dec_t = self.decoder["neck"](self.decoder["backbone"](f_fus_t))

        # student
        for sensor in (
            self.encoders_student if self.training else list(self.encoders_student.keys())[::-1]
        ):
            if sensor == "camera":
                f_cam_s, depth_s = self.extract_camera_features_student(
                    img,
                    points,
                    camera2ego,
                    lidar2ego,
                    lidar2camera,
                    lidar2image,
                    camera_intrinsics,
                    camera2lidar,
                    img_aug_matrix,
                    lidar_aug_matrix,
                    metas,
                )
        
        if self.training:
            # TA: fuse teacher LiDAR BEV feature with student Camera BEV feature
            # (same [camera, lidar] order as the teacher fuser)
            feats_ta = [f_cam_s, f_lidar_t]

            if self.fuser is not None:
                # F_fus^TA
                f_fus_ta = self.fuser(feats_ta)
                # F_dec^TA
                f_dec_ta = self.decoder["neck"](self.decoder["backbone"](f_fus_ta))

        batch_size = f_cam_s.shape[0]

        # F_dec^S
        f_dec_s = self.decoder_student["neck"](self.decoder_student["backbone"](f_cam_s))

        if self.training:
            outputs = {}

            # Feature-Level Distillation (FLD): (F_fus^T, F_fus^TA, F_cam^S)
            l_t2ta, l_ta2s = self.dual_path_loss(f_cam_s, f_fus_ta, f_fus_t)
            outputs['loss/fld_t2ta'] = self.lambda_fld * l_t2ta
            outputs['loss/fld_ta2s'] = self.lambda_fld * l_ta2s

            # Decoded-Level Distillation (DLD): (F_dec^T, F_dec^TA, F_dec^S)
            l_t2ta, l_ta2s = self.dual_path_loss(f_dec_s, f_dec_ta, f_dec_t)
            outputs['loss/dld_t2ta'] = self.lambda_dld * l_t2ta
            outputs['loss/dld_ta2s'] = self.lambda_dld * l_ta2s

            # logits L^{X_Y}: representation X passed through the head of Y
            # teacher & TA heads
            for type, head in self.heads.items():
                if type == "map":
                    _, logit_t_t = head(f_dec_t, gt_masks_bev)    # L^{T_T}
                    _, logit_s_t = head(f_dec_s, gt_masks_bev)    # L^{S_T}
                else:
                    raise ValueError(f"unsupported head: {type}")

            for type, head in self.heads_ta.items():
                if type == "map":
                    _, logit_ta_ta = head(f_dec_ta, gt_masks_bev)  # L^{TA_TA}
                    _, logit_s_ta = head(f_dec_s, gt_masks_bev)    # L^{S_TA}
                else:
                    raise ValueError(f"unsupported head: {type}")

            # student head
            for type, head in self.heads_student.items():
                if type == "map":
                    losses, logit_s_s = head(f_dec_s, gt_masks_bev)  # L^{S_S}
                else:
                    raise ValueError(f"unsupported head: {type}")

                # Logit-Level Distillation (LLD)
                # auxiliary: KL(L^{T_T} || L^{S_T}) + KL(L^{TA_TA} || L^{S_TA})
                p_t_t = F.softmax(logit_t_t.detach(), dim=1)
                logp_s_t = F.log_softmax(logit_s_t, dim=1)
                p_ta_ta = F.softmax(logit_ta_ta.detach(), dim=1)
                logp_s_ta = F.log_softmax(logit_s_ta, dim=1)

                l_aux_t2s = F.kl_div(logp_s_t, p_t_t, reduction='none').sum(1).mean()
                l_aux_ta2s = F.kl_div(logp_s_ta, p_ta_ta, reduction='none').sum(1).mean()

                # base: dual-path MSE on (L^{T_T}, L^{TA_TA}, L^{S_S})
                l_t2ta, l_ta2s = self.dual_path_loss(
                    torch.sigmoid(logit_s_s),
                    torch.sigmoid(logit_ta_ta),
                    torch.sigmoid(logit_t_t),
                )

                outputs['loss/lld_base_t2ta'] = self.lambda_lld * l_t2ta
                outputs['loss/lld_base_ta2s'] = self.lambda_lld * l_ta2s
                outputs['loss/lld_aux_t2s'] = self.lambda_lld * l_aux_t2s
                outputs['loss/lld_aux_ta2s'] = self.lambda_lld * l_aux_ta2s

                for name, val in losses.items():
                    if val.requires_grad:
                        outputs[f"loss/{type}/{name}"] = val * self.loss_scale[type]
                    else:
                        outputs[f"stats/{type}/{name}"] = val
            return outputs
        else:
            outputs = [{} for _ in range(batch_size)]
            for type, head in self.heads_student.items():
                if type == "map":
                    logits, _ = head(f_dec_s)
                    for k in range(batch_size):
                        outputs[k].update(
                            {
                                "masks_bev": logits[k].cpu(),
                                "gt_masks_bev": gt_masks_bev[k].cpu(),
                            }
                        )
                else:
                    raise ValueError(f"unsupported head: {type}")
            return outputs
