""" Extracts intermediate features from given backbone network & layer ids """
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor

# 定义平均池化操作，用于 as_extract_feat_res 函数
avg_pool2d = nn.AvgPool2d(kernel_size=3, stride=2, pad_mode='SAME')

# --- VGG 保持不变 ---
def extract_feat_vgg(img: Tensor, backbone: nn.Cell, feat_ids: list, bottleneck_ids: list = None, lids: list = None) -> list:
    r""" Extract intermediate features from VGG """
    feats = []
    feat = img
    # 假设 backbone.features 是 nn.SequentialCell 或类似可迭代的 CellList
    for lid, module in enumerate(backbone.features):
        feat = module(feat)
        if lid in feat_ids:
            # 使用 ops.copy() 替代 feat.clone()
            feats.append(ops.copy(feat))
    return feats


# --- ResNet 提取函数 (Layer 0 和 Residual Block 内部调整) ---
def extract_feat_res(img: Tensor, backbone: nn.Cell, feat_ids: list, bottleneck_ids: list, lids: list) -> list:
    r""" Extract intermediate features from ResNet (Adjusted for ConvNormActivation structure)"""
    feats = []

    # Layer 0 (Stem)
    # backbone.conv1 是一个 ConvNormActivation，包含 Conv, BN, ReLU
    feat = backbone.conv1(img)
    # backbone.max_pool
    feat = backbone.max_pool(feat)

    # Layer 1-4
    for hid, (bid, lid) in enumerate(zip(bottleneck_ids, lids)):
        res = feat
        # 访问 ResidualBlock 实例
        # 假设 layerX 是 SequentialCell/CellList，ResidualBlock是其子Cell
        block = backbone.__getattr__('layer%d' % lid)[bid]
        
        # Residual Block 前向传播 (Bottleneck Block: conv1 -> conv2 -> conv3)
        # block.convX 是 ConvNormActivation，包含 Conv, BN, ReLU (对于 conv1, conv2) 或 Conv, BN (对于 conv3)
        feat = block.conv1(feat) # Conv1 (含 BN, ReLU)
        feat = block.conv2(feat) # Conv2 (含 BN, ReLU)
        feat = block.conv3(feat) # Conv3 (含 BN)

        # Downsample
        if bid == 0:
            # block.down_sample 是 ConvNormActivation，包含 Conv, BN
            res = block.down_sample(res)

        # Add Residual Connection
        feat = feat + res

        if hid + 1 in feat_ids:
            # 使用 ops.copy() 替代 feat.clone()
            feats.append(feat.copy())

        # Final ReLU after addition
        feat = block.relu(feat)

    return feats


def as_extract_feat_res(img: Tensor, backbone: nn.Cell, feat_ids: list, bottleneck_ids: list, lids: list, pool: bool = False, pool_thr: int = 50) -> list:
    r""" Extract intermediate features from ResNet with optional pooling (Adjusted for ConvNormActivation structure)"""
    feats = []

    # Layer 0 (Stem)
    feat = backbone.conv1(img)
    feat = backbone.max_pool(feat)

    # Layer 1-4
    for hid, (bid, lid) in enumerate(zip(bottleneck_ids, lids)):
        res = feat
        
        block = backbone.__getattr__('layer%d' % lid)[bid]

        feat = block.conv1(feat)
        feat = block.conv2(feat)
        feat = block.conv3(feat)

        if bid == 0:
            res = block.down_sample(res)

        feat = feat + res

        if hid + 1 in feat_ids:
            if pool and feat.shape[-1] >= pool_thr:
                # 使用预先定义的 nn.AvgPool2d 实例
                feats.append(avg_pool2d(ops.copy(feat)))
            else:
                feats.append(ops.copy(feat))

        feat = block.relu(feat)

    return feats

def extract_feat_res_layer(img: Tensor, backbone: nn.Cell, feat_ids: list, bottleneck_ids: list, lids: list, layer_id_list: list) -> tuple:
    r""" Extract intermediate features from ResNet and save features at specific layer IDs (Adjusted for ConvNormActivation structure)"""

    feats = []

    # Layer 0 (Stem)
    feat = backbone.conv1(img)
    feat = backbone.max_pool(feat)

    layer_i = 0
    layers = [feat]

    # Layer 1-4
    for hid, (bid, lid) in enumerate(zip(bottleneck_ids, lids)):
        res = feat
        
        block = backbone.__getattr__('layer%d' % lid)[bid]

        feat = block.conv1(feat)
        feat = block.conv2(feat)
        feat = block.conv3(feat)

        if bid == 0:
            res = block.down_sample(res)

        feat = feat + res

        if hid + 1 in feat_ids:
            feats.append(ops.copy(feat))

        feat = block.relu(feat)

        # 检查是否是需要记录的层
        if layer_i < len(layer_id_list) and hid + 1 == layer_id_list[layer_i]:
            layer_i += 1
            layers.append(ops.copy(feat))

    return feats, layers