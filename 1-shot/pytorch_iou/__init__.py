import mindspore as ms # 替换 torch
from mindspore import nn, ops, Tensor # 替换 torch.nn.functional as F, torch.nn, torch.autograd.Variable
import numpy as np

# 替换 _iou 函数中的所有 PyTorch 操作
def _iou(pred, target, size_average = True):

    b = pred.shape[0]
    IoU = 0.0
    reduce_sum = ops.ReduceSum() # 替换 torch.sum
    epsilon = 1e-6 # 添加小量防止除零

    for i in range(0,b):
        #compute the IoU of the foreground
        # 替换 torch.sum(target[i,:,:,:]*pred[i,:,:,:])
        Iand1 = reduce_sum(target[i,:,:,:]*pred[i,:,:,:])
        # 替换 torch.sum(target[i,:,:,:]) + torch.sum(pred[i,:,:,:])-Iand1
        Ior1 = reduce_sum(target[i,:,:,:]) + reduce_sum(pred[i,:,:,:])-Iand1
        # 替换 Iand1/Ior1，使用 epsilon
        IoU1 = Iand1/(Ior1 + epsilon)

        #IoU loss is (1-IoU1)
        IoU = IoU + (1-IoU1)

    return IoU/b

# 替换 class IOU(torch.nn.Module) 为 class IOU(nn.Cell)
class IOU(nn.Cell):
    def __init__(self, size_average = True):
        # 替换 super(IOU, self).__init__()
        super(IOU, self).__init__()
        self.size_average = size_average

    # 替换 def forward 为 MindSpore 的 construct
    def construct(self, pred, target):
        # MindSpore 中使用 construct
        return _iou(pred, target, self.size_average)