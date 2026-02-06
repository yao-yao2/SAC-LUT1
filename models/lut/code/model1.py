import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import numpy as np
from typing import Tuple

def identity(input):
    return input

def round_func(x):
    return torch.round(x)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7, in_channels=1):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv_pre = nn.Conv2d(in_channels, 8, kernel_size=1, padding=0, bias=False)
        self.conv_att = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_feat = self.conv_pre(x)
        avg_out = torch.mean(x_feat, dim=1, keepdim=True)
        max_out, _ = torch.max(x_feat, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        att_map = self.sigmoid(self.conv_att(x_cat))
        return x * att_map

class ChannelInteraction(nn.Module):
    def __init__(self, in_channels):
        super(ChannelInteraction, self).__init__()
        self.conv1x2 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=(1, 2),
            padding=(0, 1),
            groups=in_channels,
            bias=False
        )
        self.norm = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        res = x
        x = self.conv1x2(x)
        x = self.norm(x)
        x = self.act(x)
        return x + res

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, sample_size, scale=None, output_quant=False, modes=['s', 'd', 'y'], nf=64):
        super(ConvBlock, self).__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.modes = modes
        self.module_dict = dict()
        self.upscale = scale
        self.output_quant = output_quant
        self.sample_size = sample_size

        scale_factor = 1 if scale is None else scale ** 2
        for c in range(in_c):
            for mode in modes:
                self.module_dict[f'DepthwiseBlock{c}_{mode}'] = MuLUTConv(
                    f'{mode.upper()}xN',
                    nf=nf, sample_size=sample_size, 
                    out_c=out_c * scale_factor,
                    stride=1
                )
        self.module_dict = nn.ModuleDict(self.module_dict)
        self.pixel_shuffle = identity if scale is None else nn.PixelShuffle(scale)

    def forward(self, x, prev_x):
        x_out = 0.0
        batch_size, _, h, w = x.shape
        
        # 计算目标尺寸
        if self.upscale is not None:
            target_h = h * self.upscale
            target_w = w * self.upscale
        else:
            target_h = h
            target_w = w
            
        for c in range(self.in_c):
            x_c = x[:, c:c + 1, :, :]
            prevx_c = prev_x[:, c:c+1, :, :] if prev_x is not None else None
            pred = 0.0
            for mode in self.modes:
                pad = self.sample_size - 1
                sub_module = self.module_dict[f'DepthwiseBlock{c}_{mode}']
                for r in [0, 1, 2, 3]:
                    # 旋转和填充
                    x_c_rot = torch.rot90(x_c, r, [2, 3])
                    x_c_padded = F.pad(x_c_rot, (0, pad, 0, pad), mode='replicate')
                    
                    if prevx_c is not None:
                        prevx_c_rot = torch.rot90(prevx_c, r, [2, 3])
                        prevx_c_padded = F.pad(prevx_c_rot, (0, pad, 0, pad), mode='replicate')
                    else:
                        prevx_c_padded = None
                    
                    # 前向传播
                    output = sub_module(x_c_padded, prevx_c_padded)
                    output_shuffled = self.pixel_shuffle(output)
                    output_rot_back = torch.rot90(output_shuffled, (4 - r) % 4, [2, 3])
                    
                    # 裁剪到目标尺寸
                    output_cropped = output_rot_back[:, :, :target_h, :target_w]
                    
                    y = round_func(torch.tanh(output_cropped) * 127)
                    pred += y
            x_out += pred
        
        if self.output_quant:
            avg_factor = len(self.modes) * 4 * self.in_c
            x = round_func(torch.clamp(x_out / avg_factor, -1, 1) * 127) / 127
        else:
            x = x_out / self.in_c
        return x

class SPF_LUT_net(nn.Module):
    def __init__(self, sample_size, nf=32, scale=4, modes=['s', 'd', 'y'], stages=2):
        super(SPF_LUT_net, self).__init__()
        self.upscale = scale
        self.modes = modes
        self.sample_size = sample_size

        self.convblock1 = ConvBlock(1, 2, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.convblock2 = ConvBlock(1, 2, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.convblock3 = ConvBlock(1, 2, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.convblock4 = ConvBlock(1, 1, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.ChannelConv = MuLUTcUnit(in_c=4, out_c=4, mode='1x1', nf=nf)
        self.upblock = ConvBlock(4, 1, scale=scale, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)

    def forward(self, x, phase='train'):
        B, C, H, W = x.size()
        x = x.reshape((B * C, 1, H, W))

        refine_list = []
        xs = []  # 保存中间结果用于upblock

        # block1
        x1 = x
        x = self.convblock1(x, None)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm

        x1_refine = x[:, 0:1, :, :]
        refine_list.append(x1_refine)
        xs.append(x1)  # 保存原始x1
        x = x[:, 1:, :, :]

        # block2
        x2 = x
        x = self.convblock2(x, x1)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm

        x2_refine = x[:, 0:1, :, :]
        refine_list.append(x2_refine)
        xs.append(x2)  # 保存x2
        x = x[:, 1:, :, :]

        # block3
        x3 = x
        x = self.convblock3(x, x2)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm

        x3_refine = x[:, 0:1, :, :]
        refine_list.append(x3_refine)
        xs.append(x3)  # 保存x3
        x = x[:, 1:, :, :]

        # block4
        x4 = x
        x = self.convblock4(x, x3)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm
        
        x4_refine = x
        refine_list.append(x4_refine)
        xs.append(x4)  # 保存x4

        # 确保所有refine张量尺寸一致
        target_size = refine_list[0].shape[2:]
        aligned_refine_list = []
        for tensor in refine_list:
            if tensor.shape[2:] != target_size:
                aligned_tensor = F.interpolate(tensor, size=target_size, mode='bilinear', align_corners=False)
                aligned_refine_list.append(aligned_tensor)
            else:
                aligned_refine_list.append(tensor)
        
        x = torch.cat(aligned_refine_list, dim=1)

        x = round_func(torch.tanh(self.ChannelConv(x)) * 127.0)
        x = round_func(torch.clamp(x + 127, 0, 255)) / 255.0

        # upblock - 确保输入尺寸匹配
        # 对齐xs中的张量尺寸
        aligned_xs = []
        for tensor in xs:
            if tensor.shape[2:] != x.shape[2:]:
                aligned_tensor = F.interpolate(tensor, size=x.shape[2:], mode='bilinear', align_corners=False)
                aligned_xs.append(aligned_tensor)
            else:
                aligned_xs.append(tensor)
        
        x_prev = torch.cat(aligned_xs, dim=1)
            
        x = self.upblock(x, x_prev)
            
        avg_factor, bias, norm = len(self.modes), 0, 1
        x = round_func((x / avg_factor) + bias)

        if phase == 'train':
            x = x / 255.0
            
        # 确保最终的reshape操作正确
        _, _, out_h, out_w = x.shape
            
        # 如果尺寸不匹配，进行插值
        if out_h != self.upscale * H or out_w != self.upscale * W:
            x = F.interpolate(x, size=(self.upscale * H, self.upscale * W), mode='bilinear', align_corners=False)
                
        x = x.reshape((B, C, self.upscale * H, self.upscale * W))

        return x

class SPF_LUT_DFC(nn.Module):
    def __init__(self, lut_folder, stages, modes, lutName, upscale, interval, compressed_dimensions, diagonal_width, sampling_interval, sample_size, phase='train'):
        super(SPF_LUT_DFC, self).__init__()
        self.interval = interval
        self.upscale = upscale
        self.modes = modes
        self.stages = stages
        self.d = diagonal_width
        L = 2 ** (8 - interval) + 1
        self.compression_type = compressed_dimensions
        self.sampling_interval = sampling_interval
        self.sample_size = sample_size
        self.round_func = round_func

        # 初始化空间注意力和通道交互模块
        self.spatial_att = nn.ModuleDict()
        self.channel_interact = nn.ModuleDict()
        for stage in [1, 2, 3, 4, 6]:
            for mode in modes:
                channels = 1
                self.spatial_att[f's{stage}_mode{mode}'] = SpatialAttention(kernel_size=7, in_channels=channels)
                self.channel_interact[f's{stage}_mode{mode}'] = ChannelInteraction(in_channels=channels)

        # 加载ref2index
        if os.path.exists(os.path.join(lut_folder, f'ref2index_{compressed_dimensions}{diagonal_width}i{sampling_interval}.npy')):
            ref2index = np.load(os.path.join(lut_folder, f'ref2index_{compressed_dimensions}{diagonal_width}i{sampling_interval}.npy'))
            self.register_buffer('ref2index', torch.tensor(ref2index, dtype=torch.int64))
        else:
            self.ref2index = None

        # 加载LUT权重
        for mode in modes:
            # conv1
            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s1c0_{mode}_compress1.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s1c0_{mode}_compress1.npy')
            key = f"s1c0_{mode}_compress1"
            if compressed_dimensions == 'xy':
                lut_arr = np.load(lut_path).reshape((-1, L * L, 2)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyz':
                lut_arr = np.load(lut_path).reshape((-1, L, 2)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyzt':
                lut_arr = np.load(lut_path).reshape((-1, 2)).astype(np.float32) / 127.0
            else:
                raise ValueError('Wrong Compressed Dimensions (should be xy, xyz, or xyzt).')
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))

            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s1c0_{mode}_compress2.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s1c0_{mode}_compress2.npy')
            key = f"s1c0_{mode}_compress2"
            lut_arr = np.load(lut_path).reshape((-1, 2)).astype(np.float32) / 127.0
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))

            # 残差权重
            res_path = os.path.join(lut_folder, f'residual_s1c0_{mode}.npy')
            self.register_parameter(f'residual_s1c0_{mode}', torch.nn.Parameter(torch.tensor(np.load(res_path))))

            # conv2
            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s2c0_{mode}_compress1.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s2c0_{mode}_compress1.npy')
            key = f"s2c0_{mode}_compress1"
            if compressed_dimensions == 'xy':
                lut_arr = np.load(lut_path).reshape((-1, L * L, 2)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyz':
                lut_arr = np.load(lut_path).reshape((-1, L, 2)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyzt':
                lut_arr = np.load(lut_path).reshape((-1, 2)).astype(np.float32) / 127.0
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))

            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s2c0_{mode}_compress2.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s2c0_{mode}_compress2.npy')
            key = f"s2c0_{mode}_compress2"
            lut_arr = np.load(lut_path).reshape((-1, 2)).astype(np.float32) / 127.0
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))
            res_path = os.path.join(lut_folder, f'residual_s2c0_{mode}.npy')
            self.register_parameter(f'residual_s2c0_{mode}', torch.nn.Parameter(torch.tensor(np.load(res_path))))

            # conv3
            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s3c0_{mode}_compress1.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s3c0_{mode}_compress1.npy')
            key = f"s3c0_{mode}_compress1"
            if compressed_dimensions == 'xy':
                lut_arr = np.load(lut_path).reshape((-1, L * L, 2)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyz':
                lut_arr = np.load(lut_path).reshape((-1, L, 2)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyzt':
                lut_arr = np.load(lut_path).reshape((-1, 2)).astype(np.float32) / 127.0
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))

            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s3c0_{mode}_compress2.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s3c0_{mode}_compress2.npy')
            key = f"s3c0_{mode}_compress2"
            lut_arr = np.load(lut_path).reshape((-1, 2)).astype(np.float32) / 127.0
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))
            res_path = os.path.join(lut_folder, f'residual_s3c0_{mode}.npy')
            self.register_parameter(f'residual_s3c0_{mode}', torch.nn.Parameter(torch.tensor(np.load(res_path))))

            # conv4
            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s4c0_{mode}_compress1.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s4c0_{mode}_compress1.npy')
            key = f"s4c0_{mode}_compress1"
            if compressed_dimensions == 'xy':
                lut_arr = np.load(lut_path).reshape((-1, L * L, 1)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyz':
                lut_arr = np.load(lut_path).reshape((-1, L, 1)).astype(np.float32) / 127.0
            elif compressed_dimensions == 'xyzt':
                lut_arr = np.load(lut_path).reshape((-1, 1)).astype(np.float32) / 127.0
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))

            lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s4c0_{mode}_compress2.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s4c0_{mode}_compress2.npy')
            key = f"s4c0_{mode}_compress2"
            lut_arr = np.load(lut_path).reshape((-1, 1)).astype(np.float32) / 127.0
            self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))
            res_path = os.path.join(lut_folder, f'residual_s4c0_{mode}.npy')
            self.register_parameter(f'residual_s4c0_{mode}', torch.nn.Parameter(torch.tensor(np.load(res_path))))

            # conv6
            for c in range(4):
                lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s6c{c}_{mode}_compress1.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s6c{c}_{mode}_compress1.npy')
                key = f"s6c{c}_{mode}_compress1"
                if compressed_dimensions == 'xy':
                    lut_arr = np.load(lut_path).reshape((-1, L * L, self.upscale * self.upscale)).astype(np.float32) / 127.0
                elif compressed_dimensions == 'xyz':
                    lut_arr = np.load(lut_path).reshape((-1, L, self.upscale * self.upscale)).astype(np.float32) / 127.0
                elif compressed_dimensions == 'xyzt':
                    lut_arr = np.load(lut_path).reshape((-1, self.upscale * self.upscale)).astype(np.float32) / 127.0
                self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))

                lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s6c{c}_{mode}_compress2.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s6c{c}_{mode}_compress2.npy')
                key = f"s6c{c}_{mode}_compress2"
                lut_arr = np.load(lut_path).reshape((-1, self.upscale * self.upscale)).astype(np.float32) / 127.0
                self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))
                res_path = os.path.join(lut_folder, f'residual_s6c{c}_{mode}.npy')
                self.register_parameter(f'residual_s6c{c}_{mode}', torch.nn.Parameter(torch.tensor(np.load(res_path))))

        # conv5
        lut_path = os.path.join(lut_folder, f'{lutName}_x{upscale}_4bit_int8_s5_channel.npy') if phase == 'train' else os.path.join(lut_folder, f'{lutName}_s5_channel.npy')
        key = "s5_channel"
        lut_arr = np.load(lut_path).reshape((-1, 4)).astype(np.float32) / 127.0
        self.register_parameter(f"weight_{key}", torch.nn.Parameter(torch.tensor(lut_arr)))

    def unfold(self, kernel_size, pad, img):
        B, C, H, W = img.shape
        img_pad = F.pad(img, (pad, pad, pad, pad), mode='replicate')
        unfolded = F.unfold(img_pad, kernel_size, stride=1)
        unfolded = unfolded.reshape(B, C, kernel_size, kernel_size, -1)
        unfolded = unfolded.permute(0, 4, 1, 2, 3).reshape(-1, C, kernel_size, kernel_size)
        return unfolded, (B, C, H, W)

    def put_back(self, pad, x, shape):
        B, C, H, W = shape
        x = x.reshape(B, -1, C, 1, 1)
        x = x.permute(0, 2, 3, 4, 1)
        x = x.reshape(B, C, 1, 1, H, W)
        x = x.squeeze(2).squeeze(2)
        return x

    def sample(self, stage, mode, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        att_module = self.spatial_att[f's{stage}_mode{mode}']
        interact_module = self.channel_interact[f's{stage}_mode{mode}']

        img_att = att_module(img)
        img_interact = interact_module(img_att)

        unfolded, shape = self.unfold(self.sample_size, self.sample_size - 1, img_interact)
        sampled = F.adaptive_avg_pool2d(unfolded, (2, 2))

        _a = sampled[:, :, 0, 0].unsqueeze(-1).unsqueeze(-1)
        _b = sampled[:, :, 0, 1].unsqueeze(-1).unsqueeze(-1)
        _c = sampled[:, :, 1, 0].unsqueeze(-1).unsqueeze(-1)
        _d = sampled[:, :, 1, 1].unsqueeze(-1).unsqueeze(-1)

        a = self.put_back(self.sample_size - 1, _a, shape)
        b = self.put_back(self.sample_size - 1, _b, shape)
        c = self.put_back(self.sample_size - 1, _c, shape)
        d = self.put_back(self.sample_size - 1, _d, shape)

        return a, b, c, d

    def InterpTorchBatch(self, weight_c1, weight_c2, res_w, scale, out_c, mode, img_in, prev_img, bd):
        _, _, h, w = img_in.shape
        h -= bd
        w -= bd

        stage = int(mode.split('_')[0][1:]) if '_' in mode else 1
        a, b, c, d = self.sample(stage, mode, img_in)

        if prev_img is not None:
            res_w = torch.clamp(res_w, 0, 1)
            oa, ob, oc, od = a, b, c, d
            pa, pb, pc, pd = self.sample(stage, mode, prev_img)

            a = res_w[0][0] * pa + (1 - res_w[0][0]) * oa
            b = res_w[0][1] * pb + (1 - res_w[0][1]) * ob
            c = res_w[1][0] * pc + (1 - res_w[1][0]) * oc
            d = res_w[1][1] * pd + (1 - res_w[1][1]) * od

        interval = self.sampling_interval
        q = 2 ** interval
        L = 2 **(8 - interval) + 1

        img_a1 = torch.floor_divide(a, q).type(torch.int64)
        img_b1 = torch.floor_divide(b, q).type(torch.int64)
        img_c1 = torch.floor_divide(c, q).type(torch.int64)
        img_d1 = torch.floor_divide(d, q).type(torch.int64)

        img_a2 = (a % q).type(torch.float32) / q
        img_b2 = (b % q).type(torch.float32) / q
        img_c2 = (c % q).type(torch.float32) / q
        img_d2 = (d % q).type(torch.float32) / q

        img_a2 = img_a2.repeat(1, out_c * scale * scale, 1, 1)
        img_b2 = img_b2.repeat(1, out_c * scale * scale, 1, 1)
        img_c2 = img_c2.repeat(1, out_c * scale * scale, 1, 1)
        img_d2 = img_d2.repeat(1, out_c * scale * scale, 1, 1)

        B, C, H, W = img_a1.shape
        img_a1 = img_a1.view(-1)
        img_b1 = img_b1.view(-1)
        img_c1 = img_c1.view(-1)
        img_d1 = img_d1.view(-1)

        if self.ref2index is not None:
            img_a1 = self.ref2index[img_a1]
            img_b1 = self.ref2index[img_b1]
            img_c1 = self.ref2index[img_c1]
            img_d1 = self.ref2index[img_d1]

        weight_c1 = weight_c1.view(-1, weight_c1.shape[-2], weight_c1.shape[-1])
        weight_c2 = weight_c2.view(-1, weight_c2.shape[-1])

        lut1 = weight_c1.index_select(0, img_a1).view(B, C, out_c * scale * scale, H, W)
        lut2 = weight_c1.index_select(0, img_b1).view(B, C, out_c * scale * scale, H, W)
        lut3 = weight_c1.index_select(0, img_c1).view(B, C, out_c * scale * scale, H, W)
        lut4 = weight_c1.index_select(0, img_d1).view(B, C, out_c * scale * scale, H, W)

        lut1_ = weight_c2.index_select(0, img_a1).view(B, C, out_c * scale * scale, H, W)
        lut2_ = weight_c2.index_select(0, img_b1).view(B, C, out_c * scale * scale, H, W)
        lut3_ = weight_c2.index_select(0, img_c1).view(B, C, out_c * scale * scale, H, W)
        lut4_ = weight_c2.index_select(0, img_d1).view(B, C, out_c * scale * scale, H, W)

        interp = (1 - img_a2) * (1 - img_b2) * lut1 + \
                 img_a2 * (1 - img_b2) * lut2 + \
                 (1 - img_a2) * img_b2 * lut3 + \
                 img_a2 * img_b2 * lut4

        interp_ = (1 - img_c2) * (1 - img_d2) * lut1_ + \
                  img_c2 * (1 - img_d2) * lut2_ + \
                  (1 - img_c2) * img_d2 * lut3_ + \
                  img_c2 * img_d2 * lut4_

        interpolated = interp + interp_
        interpolated = interpolated.squeeze(1)

        if scale > 1:
            interpolated = F.pixel_shuffle(interpolated, scale)

        return interpolated

    def InterpTorchBatch_channel(self, weight, out_c, x):
        B, C, H, W = x.shape
        x = x.view(B * C, 1, H, W)
        interval = self.sampling_interval
        q = 2** interval

        x1 = torch.floor_divide(x, q).type(torch.int64)
        x2 = (x % q).type(torch.float32) / q

        x1 = x1.view(-1)
        x2 = x2.repeat(1, out_c, 1, 1)

        weight = weight.view(-1, weight.shape[-1])
        lut1 = weight.index_select(0, x1).view(B, C, out_c, H, W)
        lut2 = weight.index_select(0, x1 + 1).view(B, C, out_c, H, W)

        interpolated = (1 - x2) * lut1 + x2 * lut2
        interpolated = interpolated.sum(1)

        return interpolated

    def forward(self, x, phase='train'):
        B, C, H, W = x.shape
        x = x.reshape((B * C, 1, H, W))
        x = torch.clamp(x, 0, 1) * 255.0
        if self.ref2index is not None:
            self.ref2index = self.ref2index.to(x.device)

        out_c_list = [2, 2, 2, 1]
        refine_list = []
        xs = []
        # conv1~4
        for s in range(4):
            stage = s + 1
            pred = 0.0
            for mode in self.modes:
                pad = self.sample_size - 1
                key = f"s{stage}c0_{mode}_compress1"
                weight_c1 = getattr(self, f"weight_{key}")
                key = f"s{stage}c0_{mode}_compress2"
                weight_c2 = getattr(self, f"weight_{key}")
                scale = 1
                res_w = getattr(self, f"residual_s{stage}c0_{mode}")

                for r in [0, 1, 2, 3]:
                    pred += torch.rot90(
                        self.InterpTorchBatch(
                            weight_c1, weight_c2, res_w,
                            scale, out_c_list[s], mode,
                            F.pad(torch.rot90(x, r, [2, 3]), (0, pad, 0, pad), mode='replicate'),
                            F.pad(torch.rot90(xs[-1], r, [2, 3]), (0, pad, 0, pad), mode='replicate') if s > 0 else None,
                            pad
                        ), (4 - r) % 4, [2, 3])
                    pred = self.round_func(pred)
            avg_factor, bias = len(self.modes) * 4, 127
            xs.append(x)
            x = self.round_func(torch.clamp((pred / avg_factor) + bias, 0, 255))
            if out_c_list[s] == 2:
                x1, x2 = torch.chunk(x, out_c_list[s], 1)
                x = x2
                refine_list.append(x1)
            else:
                refine_list.append(x)

        x = torch.cat(refine_list, dim=1)

        # conv5
        weight = getattr(self, "weight_s5_channel")
        x = self.InterpTorchBatch_channel(weight, 4, x)
        x = self.round_func(torch.clamp(x + 127, 0, 255))

        # conv6
        pred = 0.0
        for c in range(4):
            x_c = x[:, c:c + 1, :, :]
            prevx_c = xs[c]
            for mode in self.modes:
                pad = self.sample_size - 1
                key = f"s6c{c}_{mode}_compress1"
                weight_c1 = getattr(self, f"weight_{key}")
                key = f"s6c{c}_{mode}_compress2"
                weight_c2 = getattr(self, f"weight_{key}")
                scale = self.upscale
                res_w = getattr(self, f"residual_s6c{c}_{mode}")

                for r in [0, 1, 2, 3]:
                    pred += torch.rot90(
                        self.InterpTorchBatch(
                            weight_c1, weight_c2, res_w,
                            scale, 1, mode,
                            F.pad(torch.rot90(x_c, r, [2, 3]), (0, pad, 0, pad), mode='replicate'),
                            F.pad(torch.rot90(prevx_c, r, [2, 3]), (0, pad, 0, pad), mode='replicate'),
                            pad
                        ), (4 - r) % 4, [2, 3]
                    )
                    pred = self.round_func(pred)
        pred = pred / 4
        avg_factor, bias = len(self.modes), 0
        x = self.round_func((pred / avg_factor) + bias)
        x = x.reshape((B, C, H * self.upscale, W * self.upscale))
        if phase == 'train':
            x = x / 255.0
        return x

class MuLUTConv(nn.Module):
    def __init__(self, mode, nf, sample_size, out_c, stride):
        super(MuLUTConv, self).__init__()
        self.mode = mode
        self.nf = nf
        self.sample_size = sample_size
        self.out_c = out_c
        self.stride = stride
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=nf,
            kernel_size=3,
            padding=1,
            stride=stride,
            bias=True
        )
        self.final_conv = nn.Conv2d(nf, out_c, kernel_size=1, bias=True)

    def forward(self, x, prev_x=None):
        x = self.conv(x)
        x = F.relu(x)
        x = self.final_conv(x)
        return x

class MuLUTcUnit(nn.Module):
    def __init__(self, in_c, out_c, mode, nf):
        super(MuLUTcUnit, self).__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.mode = mode
        self.nf = nf
        self.conv1 = nn.Conv2d(in_c, nf, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(nf, out_c, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        return x