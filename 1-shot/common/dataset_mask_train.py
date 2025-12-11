import random
import os
from PIL import Image
import numpy as np

# MindSpore/NumPy 相关导入
import mindspore.dataset.vision.py_transforms as P
import mindspore.dataset.transforms.py_transforms as PP
# import mindspore.common.dtype as mstype # 未直接使用，但保留了 NumPy 类型转换

# 注意：原始代码中的 cv2 导入未被使用，故这里不引入 mindspore 对应的 vision.c_transforms，
# 而是使用 py_transforms 兼容 PIL。

class Tri_Dataset(object):  # 继承 object 即可，MindSpore 的 GeneratorDataset 会包装它

    def __init__(self, data_dir, fold, input_size=[400, 400],
                 normalize_mean=[0, 0, 0], normalize_std=[1, 1, 1],
                 normalize_mean_d=[0, 0, 0], normalize_std_d=[1, 1, 1],
                 normalize_mean_th=[0, 0, 0], normalize_std_th=[1, 1, 1],
                 prob=0.7):
        # -------------------load data list,[class,video_name]-------------------
        self.data_dir = data_dir
        self.new_exist_class_list = self.get_new_exist_class_dict(fold=fold)
        self.initiaize_transformation(normalize_mean, normalize_std, normalize_mean_d, normalize_std_d,
                                      normalize_mean_th, normalize_std_th, input_size)
        self.data_enhancement(tuple(input_size))
        self.binary_pair_list = self.get_binary_pair_list()
        self.input_size = input_size
        self.prob = prob  # probability of sampling history masks=0
        self.split = fold

        if self.split == 3:
            self.sub_list = list(range(1, 16))  # [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]
        elif self.split == 2:
            self.sub_list = list(range(1, 11)) + list(range(16, 21))  # [1,2,3,4,5,6,7,8,9,10,16,17,18,19,20]
        elif self.split == 1:
            self.sub_list = list(range(1, 6)) + list(range(11, 21))  # [1,2,3,4,5,11,12,13,14,15,16,17,18,19,20]
        elif self.split == 0:
            self.sub_list = list(range(6, 21))  # [6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]

    def get_new_exist_class_dict(self, fold):
        new_exist_class_list = []
        fold_list = [0, 1, 2, 3]
        fold_list.remove(fold)
        for fold_idx in fold_list:  # 将 fold 重命名为 fold_idx 避免冲突
            f = open(os.path.join(self.data_dir, 'Binary_map', 'split%1d.txt' % fold_idx))
            while True:
                item = f.readline()
                if item == '':
                    break
                item2 = item.split("_")
                img_name = item2[0]
                cat = int(item2[1])
                new_exist_class_list.append([img_name, cat])
        return new_exist_class_list

    def data_enhancement(self, img_size):
        # 替换 torchvision.transforms
        self.transs = PP.Compose([
            P.RandomRotation((-10, 10), resample=P.Inter.BILINEAR),
            P.RandomHorizontalFlip(0.5),  # 默认概率
            P.RandomResizedCrop(img_size),
        ])
        self.transq = PP.Compose([
            P.RandomRotation((-10, 10), resample=P.Inter.BILINEAR),
            P.RandomHorizontalFlip(0.5),
            # PyTorch scale=(0.9, 1.1) 对应 MindSpore scale=(0.9, 1.1)
            P.RandomResizedCrop(img_size, scale=(0.9, 1.1)),
        ])

    def initiaize_transformation(self, normalize_mean, normalize_std, normalize_mean_d, normalize_std_d,
                                 normalize_mean_th, normalize_std_th, input_size):
        # 替换 torchvision.transforms
        self.ToTensor = P.ToTensor()
        self.resize = P.Resize(input_size, interpolation=P.Inter.BILINEAR)  # 仅用于初始化，未在 __getitem__ 中使用
        self.normalize = P.Normalize(normalize_mean, normalize_std)
        self.normalize_d = P.Normalize(normalize_mean_d, normalize_std_d)
        self.normalize_th = P.Normalize(normalize_mean_th, normalize_std_th)

    def get_binary_pair_list(self):  # a list store all img name that contain that class
        binary_pair_list = {}
        for Class in range(1, 21):
            binary_pair_list[Class] = self.read_txt(
                os.path.join(self.data_dir, 'Binary_map', '%d.txt' % Class))
        return binary_pair_list

    def read_txt(self, dir):
        f = open(dir)
        out_list = []
        line = f.readline()
        while line:
            out_list.append(line.split()[0])
            line = f.readline()
        return out_list

    def __getitem__(self, index):

        # give an query index,sample a target class first
        query_name = self.new_exist_class_list[index][0]
        sample_class = self.new_exist_class_list[index][1]  # random sample a class in this img

        support_img_list = self.binary_pair_list[sample_class]  # all img that contain the sample_class
        while True:  # random sample a support data
            support_name = support_img_list[random.randint(0, len(support_img_list) - 1)]
            if support_name != query_name:
                break

        # print (query_name,support_name)
        support_name_rgb = support_name
        support_name_rgb = support_name_rgb.replace('.png', '_rgb.png')
        support_name_th = support_name.replace('.png', '_th.png')
        support_name_d = support_name.replace('.png', '_d.png')
        input_size = self.input_size[0]
        # random scale and crop for support
        scaled_size = int(random.uniform(1, 1.5) * input_size)
        # 替换 transforms.Resize
        # 对于掩码(mask)，通常使用最近邻插值 (NEAREST)
        scale_transform_mask = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.NEAREST)
        # 对于图像 (rgb/th/d)，通常使用双线性插值 (BILINEAR)
        scale_transform_rgb = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.BILINEAR)
        scale_transform_th = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.BILINEAR)
        scale_transform_d = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.BILINEAR)
        flip_flag = random.random()

        # image_th = cv2.imread(os.path.join(self.data_dir, 'seperated_images', support_name_th))
        # image_th = Image.fromarray(cv2.cvtColor(image_th,cv2.COLOR_BGR2RGB)) # 原始代码已注释/替换，这里直接用 PIL
        image_th = Image.open(os.path.join(self.data_dir, 'seperated_images', support_name_th)).convert('RGB') # 确保为 RGB
        image_d = Image.open(os.path.join(self.data_dir, 'seperated_images', support_name_d)).convert('RGB')
        image_rgb = Image.open(os.path.join(self.data_dir, 'seperated_images', support_name_rgb)).convert('RGB')
        support_mask_img = Image.open(os.path.join(self.data_dir, 'Binary_map', str(sample_class), support_name)).convert('L') # 掩码转换为灰度

        support_th = self.normalize_th(
            self.ToTensor(
                scale_transform_th(
                    self.flip(flip_flag, image_th))))

        support_d = self.normalize_d(
            self.ToTensor(
                scale_transform_d(
                    self.flip(flip_flag, image_d))))

        support_rgb = self.normalize(
            self.ToTensor(
                scale_transform_rgb(
                    self.flip(flip_flag, image_rgb))))

        support_mask = self.ToTensor(
            scale_transform_mask(
                self.flip(flip_flag, support_mask_img)))

        margin_h = random.randint(0, scaled_size - input_size)
        margin_w = random.randint(0, scaled_size - input_size)

        # NumPy/张量切片操作保持不变 (CHW 格式)
        support_rgb = support_rgb[:, margin_h:margin_h + input_size, margin_w:margin_w + input_size]
        # MindSpore 的 ToTensor 对于 L 模式的 PIL 图像会返回 (1, H, W) 或 (3, H, W)，这里显式取第一个通道
        support_mask = support_mask[:1, margin_h:margin_h + input_size, margin_w:margin_w + input_size]
        support_th = support_th[:, margin_h:margin_h + input_size, margin_w:margin_w + input_size]
        support_d = support_d[:, margin_h:margin_h + input_size, margin_w:margin_w + input_size]

        # random scale and crop for query
        scaled_size = input_size  # 保持原逻辑
        # 替换 transforms.Resize
        # 查询图像的缩放也应使用 BILINEAR
        scale_transform_d = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.BILINEAR)
        scale_transform_th = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.BILINEAR)
        # 查询掩码使用 NEAREST
        scale_transform_mask = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.NEAREST)
        scale_transform_rgb = P.Resize([scaled_size, scaled_size], interpolation=P.Inter.BILINEAR)
        flip_flag = 0  # 保持原逻辑 (random.random() 变为 0)
        query_name_rgb = query_name
        query_name_rgb = query_name_rgb.replace('.png', '_rgb.png')
        query_name_th = query_name.replace('.png', '_th.png')
        query_name_d = query_name.replace('.png', '_d.png')

        # image_thq = cv2.imread(os.path.join(self.data_dir, 'seperated_images', query_name_th))
        # image_thq = Image.fromarray(cv2.cvtColor(image_thq, cv2.COLOR_BGR2RGB))
        image_thq = Image.open(os.path.join(self.data_dir, 'seperated_images', query_name_th)).convert('RGB')
        image_dq = Image.open(os.path.join(self.data_dir, 'seperated_images', query_name_d)).convert('RGB')
        image_rgbq = Image.open(os.path.join(self.data_dir, 'seperated_images', query_name_rgb)).convert('RGB')
        query_mask_img = Image.open(os.path.join(self.data_dir, 'Binary_map', str(sample_class), query_name)).convert('L')

        query_th = self.normalize_th(
            self.ToTensor(
                scale_transform_th(
                    self.flip(flip_flag, image_thq))))

        query_d = self.normalize_d(
            self.ToTensor(
                scale_transform_d(
                    self.flip(flip_flag, image_dq))))

        query_rgb = self.normalize(
            self.ToTensor(
                scale_transform_rgb(
                    self.flip(flip_flag, image_rgbq))))

        query_mask = self.ToTensor(
            scale_transform_mask(
                self.flip(flip_flag, query_mask_img)))

        margin_h = random.randint(0, scaled_size - input_size)
        margin_w = random.randint(0, scaled_size - input_size)

        # NumPy/张量切片操作保持不变 (CHW 格式)
        query_rgb = query_rgb[:, margin_h:margin_h + input_size, margin_w:margin_w + input_size]
        query_mask = query_mask[:1, margin_h:margin_h + input_size, margin_w:margin_w + input_size]
        query_th = query_th[:, margin_h:margin_h + input_size, margin_w:margin_w + input_size]
        query_d = query_d[:, margin_h:margin_h + input_size, margin_w:margin_w + input_size]

        # 替换 .long() 为 NumPy 的 astype(np.int64)
        # MindSpore 的 GeneratorDataset 期望返回 NumPy 数组
        return (query_rgb, query_th, query_d, query_mask.astype(np.int64),
                support_rgb, support_th, support_d, support_mask.astype(np.int64),
                np.array(sample_class - 1).astype(np.int64))

    def flip(self, flag, img):
        # 替换为 P.RandomHorizontalFlip 的功能
        if flag > 0.5:
            # 实例化一个 RandomHorizontalFlip 并设置概率为1，确保翻转
            # 但 P.RandomHorizontalFlip 并不保证每次都翻转，这是个问题
            
            # **最直接的解决办法是使用 PIL 的方法，因为 py_transforms 不提供确定性翻转函数**
            from PIL import Image
            if img.mode in ['L', 'RGB']:
                return img.transpose(Image.FLIP_LEFT_RIGHT)
            else:
                return img # 如果不是 L/RGB 模式，保持不变
            
        else:
            return img

    def __len__(self):
        return len(self.new_exist_class_list)