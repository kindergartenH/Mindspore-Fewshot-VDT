r""" Hypercorrelation Squeeze Network for Multi-modal 5-shot (MindSpore) """
from functools import reduce
from operator import add

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindvision.classification.models import resnet50, resnet101
# from mindvision.classification.models.vgg import vgg16 # 假设 vgg16 可用

# 假设以下模块已转换为 MindSpore
from .Sema_Trifuse import TriFusenet
from .base.feature import extract_feat_vgg, extract_feat_res
from .base.correlation import Correlation
from .learner import HPNLearner


class SEMA_5shot(nn.Cell):
    # 保持与原 PyTorch __init__ 签名兼容，但MindSpore中通常不用在init中定死shot
    def __init__(self, backbone, use_original_imgsize, shot):
        super(SEMA_5shot, self).__init__()

        # 1. Backbone network initialization
        self.backbone_type = backbone
        self.use_original_imgsize = use_original_imgsize
        self.shot = shot # 保持 shot 参数

        # MindSpore 预训练模型初始化
        if backbone == 'vgg16':
            # self.backbone = vgg16(pretrained=True) # 假设 vgg16 可用
            self.feat_ids = [17, 19, 21, 24, 26, 28, 30]
            self.extract_feats = extract_feat_vgg
            nbottlenecks = [2, 2, 3, 3, 3, 1]
        elif backbone == 'resnet50':
            self.backbone = resnet50(pretrained=True)
            self.feat_ids = list(range(4, 17))
            self.extract_feats = extract_feat_res
            nbottlenecks = [3, 4, 6, 3]
        elif backbone == 'resnet101':
            self.backbone = resnet101(pretrained=True)
            self.feat_ids = list(range(4, 34))
            self.extract_feats = extract_feat_res
            nbottlenecks = [3, 4, 23, 3]
        else:
            raise Exception('Unavailable backbone: %s' % backbone)

        self.bottleneck_ids = reduce(add, list(map(lambda x: list(range(x)), nbottlenecks)))
        self.lids = reduce(add, [[i + 1] * x for i, x in enumerate(nbottlenecks)])

        # MindSpore Tensor operations for stack_ids
        lids_tensor = ms.Tensor(self.lids, dtype=ms.int32)
        bincount = ops.bincount(lids_tensor)
        reversed_bincount = ops.flip(bincount, [0])
        cumsum = ops.cumsum(reversed_bincount, axis=0)
        self.stack_ids = cumsum[:3]

        # MindSpore Backbone 设置为 eval mode
        self.backbone.set_train(False)
        self.hpn_learner = HPNLearner(list(reversed(nbottlenecks[-3:])))
        self.cross_entropy_loss = nn.CrossEntropyLoss()

        # MindSpore Decoder SequentialCell
        self.decoder = nn.SequentialCell([
            nn.Conv2d(64, 64, kernel_size=3, padding=1, pad_mode='pad', has_bias=True),
            nn.ReLU(),
            nn.Conv2d(64, 2, kernel_size=3, padding=1, pad_mode='pad', has_bias=True)
        ])
        self.fuse = TriFusenet()

        # MindSpore Operations
        self.unsqueeze = ops.ExpandDims()
        self.interpolate_op = ops.ResizeBilinear(coordinate_transformation_mode="align_corners")
        self.argmax = ops.Argmax(axis=1)
        self.max = ops.Maximum()
        self.stack = ops.Stack(axis=0)
        self.zeros_like = ops.ZerosLike()
        self.ones_like = ops.OnesLike()
        self.cast = ops.Cast()
        self.sum = ops.ReduceSum()
        self.div = ops.Div()


    def mask_feature(self, features, support_mask):
        # support_mask is (B, H, W)
        for idx, feature in enumerate(features):
            # feature.shape is (B, C, H', W')
            # 转换为 float32 并在 channel 维度增加 1
            mask = self.interpolate_op(self.unsqueeze(self.cast(support_mask, ms.float32), 1),
                                       size=feature.shape[2:])
            features[idx] = features[idx] * mask
        return features

    # MindSpore 的前向传播方法
    def construct(self, query_img, query_img_th, query_img_d, support_imgs, support_img_ths, support_img_ds, support_masks):

        # 由于MindSpore的静态图编译，在construct中直接创建列表并append的方式
        # 通常需要特殊处理或限制循环次数。这里我们使用一个固定大小的Tensor作为累加器。
        # 如果 self.shot 是一个固定值 (例如 5)，则可以这样处理。

        # 初始化累加器 (B, 64, H, W)，H 和 W 取决于特征图大小，这里使用 None 占位
        # 实际操作中，我们需要确定特征图的尺寸来初始化，但在运行时确定。
        # 这里我们先用列表模拟，并在聚合阶段转换为Tensor操作

        logit_mask_rgb_list = []
        logit_mask_th_list = []
        logit_mask_d_list = []

        # 循环次数为 self.shot，即 5 次
        for i in range(self.shot):
            # 从第 1 维（shot维度）切片取出第 i 个样本
            support_img = support_imgs[:, i, :, :, :]
            support_img_th = support_img_ths[:, i, :, :, :]
            support_img_d = support_img_ds[:, i, :, :, :]
            support_mask = support_masks[:, i, :, :]

            # 使用 ops.stop_gradient 模拟 torch.no_grad()
            # 由于 self.backbone 已经在 __init__ 中设置为 eval，所以特征提取部分不需要 ops.stop_gradient

            # 特征提取
            query_feats = self.extract_feats(query_img, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            query_feats_th = self.extract_feats(query_img_th, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            query_feats_d = self.extract_feats(query_img_d, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)

            support_feats = self.extract_feats(support_img, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            support_feats_th = self.extract_feats(support_img_th, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)
            support_feats_d = self.extract_feats(support_img_d, self.backbone, self.feat_ids, self.bottleneck_ids, self.lids)

            # 特征掩码
            support_feats = self.mask_feature(support_feats, support_mask)
            support_feats_th = self.mask_feature(support_feats_th, support_mask)
            support_feats_d = self.mask_feature(support_feats_d, support_mask)

            # 相关性计算
            corr = Correlation.multilayer_correlation(query_feats, support_feats, self.stack_ids)
            corr_th = Correlation.multilayer_correlation(query_feats_th, support_feats_th, self.stack_ids)
            corr_d = Correlation.multilayer_correlation(query_feats_d, support_feats_d, self.stack_ids)

            # HPN Learner
            logit_mask_tmp = self.hpn_learner(corr)
            logit_mask_th_tmp = self.hpn_learner(corr_th)
            logit_mask_d_tmp = self.hpn_learner(corr_d)

            logit_mask_rgb_list.append(logit_mask_tmp)
            logit_mask_th_list.append(logit_mask_th_tmp)
            logit_mask_d_list.append(logit_mask_d_tmp)


        # N-shot 聚合 (平均)
        # 将列表转换为 Tensor (N, B, C, H, W)
        rgb_stacked = self.stack(logit_mask_rgb_list)
        th_stacked = self.stack(logit_mask_th_list)
        d_stacked = self.stack(logit_mask_d_list)

        # 计算平均值 (沿 N 维度求和后除以 N) -> (B, C, H, W)
        rgb = self.div(self.sum(rgb_stacked, axis=0), self.cast(ms.Tensor(self.shot), ms.float32))
        th = self.div(self.sum(th_stacked, axis=0), self.cast(ms.Tensor(self.shot), ms.float32))
        d = self.div(self.sum(d_stacked, axis=0), self.cast(ms.Tensor(self.shot), ms.float32))


        # 模态融合
        logit_mask = self.fuse(rgb, th, d)

        # 解码器
        logit_mask = self.decoder(logit_mask)

        # 上采样
        if not self.use_original_imgsize:
            # support_img.shape is (B, C, H, W), 取 H 和 W
            logit_mask = self.interpolate_op(logit_mask,
                                           size=support_img.shape[2:])

        return logit_mask

    # 保持 predict_mask_5shot 逻辑不变
    def predict_mask_5shot(self, logit_mask, shot):
        # 这里的 logit_mask 应该是一个包含所有 shot 结果的 Tensor (N, B, 2, H, W)，但原 PyTorch 结构不是这样。
        # 假设这里传入的 logit_mask 是已经聚合后的 (B, 2, H, W) 或来自 N 次调用 self.construct 的聚合。
        # 由于 construct 已经执行了聚合，这个函数在 MindSpore 中不常用，但我们模仿原 PyTorch 逻辑。

        # 1. 聚合 N 次预测 (这里假设传入的是一个已聚合的 Tensor)
        # 这是一个 MindSpore 下实现原 PyTorch `predict_mask_5shot` 逻辑的尝试。
        # 注意: 原 PyTorch 代码中的 `logit_mask` 是一个 List of Tensors，这里需要传入一个 Stacked Tensor (N, B, H, W)

        # MindSpore 预测函数通常不直接依赖于循环中的聚合，而是直接处理 `construct` 的输出。
        # 我们根据原 PyTorch 的意图，假设传入的是一个包含 N 个 Logit Masks 的 List 或 Stacked Tensor。

        if len(logit_mask.shape) == 5:
            # logit_mask is (N, B, 2, H, W)
            logit_mask_agg = self.sum(self.argmax(logit_mask), axis=0) # Sum argmax over N dimension -> (B, H, W)
        else:
            # logit_mask is (B, 2, H, W) (已经聚合)
            return self.argmax(logit_mask)

        # 2. 平均 & 量化
        bsz = logit_mask_agg.shape[0]
        # 展平并找到最大投票数
        flat_agg = logit_mask_agg.view(bsz, -1)
        max_vote = flat_agg.max(axis=1)[0]

        # MindSpore stack and max logic: max(max_vote, 1)
        max_vote = self.stack([max_vote, self.ones_like(max_vote)])
        max_vote = self.max(max_vote, axis=0)[0].view(bsz, 1, 1)

        # 平均
        pred_mask = self.div(self.cast(logit_mask_agg, ms.float32), self.cast(max_vote, ms.float32))

        # 量化 (>= 0.5 为 1, < 0.5 为 0)
        pred_mask = ops.where(pred_mask < 0.5,
                            self.zeros_like(pred_mask),
                            self.ones_like(pred_mask))

        return pred_mask

    # 保持 predict_mask_nshot 逻辑不变 (仅用于兼容性，实际应使用 construct)
    def predict_mask_nshot(self, batch, nshot):
        # 此函数在 MindSpore 中通常会被重写，因为 MindSpore 的 construct 应该包含一个完整的 N-shot 逻辑。
        # 我们仍旧将其转换为 MindSpore 形式，但注意这可能导致 MindSpore 静态图编译问题。

        # 由于我们已经有了 construct(N-shot)，这里可以简化为调用 construct
        if self.shot != nshot:
             raise ValueError("The model is SEMA_5shot, but predict_mask_nshot called with nshot={}".format(nshot))

        # 调用 construct 完成 N-shot 前向传播和聚合
        logit_mask = self.construct(
            batch['query_img'],
            batch['query_img_th'],
            batch['query_img_d'],
            batch['support_imgs'][:, :nshot],
            batch['support_img_ths'][:, :nshot],
            batch['support_img_ds'][:, :nshot],
            batch['support_masks'][:, :nshot])

        # 得到最终预测掩码 (使用 argmax)
        logit_mask_agg = self.argmax(logit_mask)

        if self.use_original_imgsize:
            # 获取原始图像尺寸 (MindSpore Tensor to tuple)
            org_qry_imsize_h = batch['org_query_imsize'][0].asnumpy()[0]
            org_qry_imsize_w = batch['org_query_imsize'][1].asnumpy()[0]
            org_qry_imsize = (org_qry_imsize_h, org_qry_imsize_w)

            # 使用 nearest 模式上采样 argmax 结果
            pred_mask_interp = ops.interpolate(self.unsqueeze(self.cast(logit_mask_agg, ms.float32), 1),
                                           sizes=org_qry_imsize,
                                           mode='nearest')
            pred_mask = ops.squeeze(pred_mask_interp, axis=1)

        return pred_mask


    def compute_objective(self, logit_mask, gt_mask):
        bsz = logit_mask.shape[0]
        # logit_mask: (B, 2, H, W) -> (B, 2, H*W)
        logit_mask = logit_mask.view(bsz, 2, -1)
        # gt_mask: (B, H, W) -> (B, H*W) -> ms.int32
        gt_mask = gt_mask.view(bsz, -1).astype(ms.int32)

        return self.cross_entropy_loss(logit_mask, gt_mask)

    def train_mode(self):
        self.set_train(True)
        self.backbone.set_train(False) # to prevent BN from learning data statistics with exponential averaging