import os
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
#x.reshape
# Mode padding dictionary for different sampling patterns
mode_pad_dict = {"s": 1, "d": 2, "y": 2, "e": 3, "h": 3, "o": 3}

def round_func(input):
    """Backward Pass Differentiable Approximation (BPDA)
    
    This is equivalent to replacing round function (non-differentiable)
    with an identity function (differentiable) only during backward pass.
    
    Args:
        input: Input tensor to be rounded
        
    Returns:
        Tensor with rounded values in forward pass, identity in backward pass
    """
    forward_value = torch.round(input)
    out = input.clone()
    out.data = forward_value.data
    return out

def identity(input):
    """Identity function for compatibility with pixel shuffle.
    
    Args:
        input: Input tensor
        
    Returns:
        Same input tensor
    """
    return input

class ConvBlock(nn.Module):
    """Convolution block with multiple modes and depthwise processing.
    
    This block processes input channels independently using different sampling modes
    and aggregates the results.
    """
    
    def __init__(self, in_c, out_c, sample_size, scale=None, output_quant=False, modes=['s', 'd', 'y'], nf=64):
        """Initialize ConvBlock.
        
        Args:
            in_c: Number of input channels
            out_c: Number of output channels
            sample_size: Size of input patches for sampling
            scale: Upscaling factor (None for no upscaling)
            output_quant: Whether to quantize output
            modes: List of processing modes
            nf: Number of filters in intermediate layers
        """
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
                # Create depthwise blocks for each channel and mode
                self.module_dict['DepthwiseBlock{}_{}'.format(c, mode)] = MuLUTConv(
                    '{}x{}'.format(mode.upper(), 'N'),
                    nf=nf, 
                    sample_size=sample_size, 
                    out_c=out_c * scale_factor,
                    stride=1,
                    use_spatial_attention=True
                )
        self.module_dict = nn.ModuleDict(self.module_dict)
        
        # Pixel shuffle for upscaling or identity for no upscaling
        if scale is None:
            self.pixel_shuffle = identity
        else:
            self.pixel_shuffle = nn.PixelShuffle(scale)

    def forward(self, x, prev_x):
        """Forward pass of ConvBlock.
        
        Args:
            x: Current input tensor
            prev_x: Previous input tensor (for residual connections)
            
        Returns:
            Processed output tensor
        """
        modes = self.modes
        x_out = 0
        
        # Process each input channel independently
        for c in range(self.in_c):
            x_c = x[:, c:c + 1, :, :]
            prevx_c = prev_x[:, c:c+1, :, :] if prev_x is not None else None
            pred = 0
            
            # Process each sampling mode
            for mode in modes:
                pad = self.sample_size - 1
                sub_module = self.module_dict['DepthwiseBlock{}_{}'.format(c, mode)]
                
                # Apply rotation for data augmentation
                for r in [0, 1, 2, 3]:
                    y = round_func(
                        torch.tanh(
                            torch.rot90(
                                self.pixel_shuffle(
                                    sub_module(
                                        F.pad(torch.rot90(x_c, r, [2, 3]), (0, pad, 0, pad), mode='replicate'),
                                        F.pad(torch.rot90(prevx_c, r, [2, 3]), (0, pad, 0, pad), mode='replicate') if prevx_c is not None else None
                                    )
                                ),
                                (4 - r) % 4, [2, 3]
                            )
                        ) * 127
                    )
                    
                    # Safety check for shape consistency
                    assert isinstance(pred, torch.Tensor)==False or pred.shape==y.shape, f"Unexpected shape: pred={pred.shape}, y={y.shape}"
                    pred += y

            x_out += pred
        
        # Apply output quantization if enabled
        if self.output_quant:
            avg_factor = len(modes) * 4 * self.in_c
            x = round_func(torch.clamp(x_out / avg_factor, -1, 1) * 127) / 127
        else:
            x = x_out / self.in_c

        return x

class SPF_LUT_net(nn.Module):
    """SPF-LUT network for super-resolution with multiple stages and modes.
    
    This network uses multiple ConvBlocks with different configurations
    for progressive refinement of super-resolved images.
    """
    
    def __init__(self, sample_size, nf=32, scale=4, modes=['s', 'd', 'y'], stages=2):
        """Initialize SPF_LUT_net.
        
        Args:
            sample_size: Size of input patches for sampling
            nf: Number of filters in intermediate layers
            scale: Upscaling factor
            modes: List of processing modes
            stages: Number of processing stages
        """
        super(SPF_LUT_net, self).__init__()
        self.upscale = scale
        self.modes = modes

        # Create ConvBlocks with consistent architecture
        self.convblock1 = ConvBlock(1, 2, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.convblock2 = ConvBlock(1, 2, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.convblock3 = ConvBlock(1, 2, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.convblock4 = ConvBlock(1, 1, scale=None, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)
        self.ChannelConv = MuLUTcUnit(in_c=4, out_c=4, mode='1x1', nf=nf)
        self.upblock = ConvBlock(4, 1, scale=scale, output_quant=False, modes=modes, nf=nf, sample_size=sample_size)

    def forward(self, x, phase='train'):
        """Forward pass of SPF_LUT_net.
        
        Args:
            x: Input tensor
            phase: 'train' or 'test' phase
            
        Returns:
            Super-resolved output tensor
        """
        B, C, H, W = x.size()
        x = x.reshape((B * C, 1, H, W))
        refine_list = []

        # Stage 1 processing
        x1 = x
        x = self.convblock1(x, None)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm
        refine_list.append(x[:, 0:1, :, :])
        x = x[:, 1:, :, :]

        # Stage 2 processing with residual connection
        x2 = x
        x = self.convblock2(x, x1)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm
        refine_list.append(x[:, 0:1, :, :])
        x = x[:, 1:, :, :]

        # Stage 3 processing with residual connection
        x3 = x
        x = self.convblock3(x, x2)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm
        refine_list.append(x[:, 0:1, :, :])
        x = x[:, 1:, :, :]

        # Stage 4 processing with residual connection
        x4 = x
        x = self.convblock4(x, x3)
        avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
        x = round_func(torch.clamp((x / avg_factor) + bias, 0, 255)) / norm
        refine_list.append(x)

        # Concatenate refined features
        x = torch.cat(refine_list, dim=1)
        x = round_func(torch.tanh(self.ChannelConv(x)) * 127.0)
        x = round_func(torch.clamp(x + 127, 0, 255)) / 255.0

        # Final upscaling stage
        x = self.upblock(x, torch.cat([x1, x2, x3, x4], dim=1))
        avg_factor, bias, norm = len(self.modes), 0, 1
        x = round_func((x / avg_factor) + bias)

        # Normalize for training phase
        if phase == 'train':
            x = x / 255.0
        x = x.reshape((B, C, self.upscale * H, self.upscale * W))

        return x

class SPF_LUT_DFC(nn.Module):
    """PyTorch version of MuLUT for LUT-aware fine-tuning with SpatialAttentionWithChannelInteraction sampler.
    
    This model loads pre-computed LUT weights and sampler weights for efficient super-resolution.
    It uses SpatialAttentionWithChannelInteraction for adaptive sampling and supports various 
    compression dimensions (xy, xyz, xyzt) for LUT storage optimization.
    """
    
    def __init__(self, lut_folder, stages, modes, lutName, upscale, interval, compressed_dimensions, diagonal_width, sampling_interval, sample_size, phase='train'):
        """Initialize SPF_LUT_DFC model.
        
        Args:
            lut_folder: Directory containing LUT and sampler weight files
            stages: Number of processing stages
            modes: List of processing modes (e.g., ['s', 'd', 'y'])
            lutName: Base name for LUT files
            upscale: Upscaling factor
            interval: Input quantization interval (affects LUT size)
            compressed_dimensions: Compression type ('xy', 'xyz', or 'xyzt')
            diagonal_width: Window size for compression
            sampling_interval: Sampling interval for compression
            sample_size: Size of input patches for sampling
            phase: 'train' or 'test' phase
        """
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
        
        self.debug_mode = False

        # Load reference to index mapping if exists
        ref2index_path = os.path.join(lut_folder, 'ref2index_{}{}i{}.npy'.format(compressed_dimensions, diagonal_width, sampling_interval))
        if os.path.exists(ref2index_path):
            ref2index = np.load(ref2index_path)
            ref2index = torch.Tensor(ref2index).type(torch.int64)
            self.register_buffer('ref2index', ref2index)
            print(f"Loaded ref2index from: {ref2index_path}, shape: {ref2index.shape}")
        else:
            self.ref2index = None
            print(f"Warning: ref2index file not found: {ref2index_path}")

        def load_sampler_and_residual(stage, mode, channel=0):
            """Load SpatialAttentionWithChannelInteraction sampler and residual weights.
            
            Args:
                stage: Processing stage number
                mode: Processing mode
                channel: Channel index (for multi-channel stages)
            """
            from common.network import SpatialAttentionWithChannelInteraction
            
            # Create SpatialAttentionWithChannelInteraction sampler with nf=32
            sampler = SpatialAttentionWithChannelInteraction(sample_size, nf=32)
            
            # Try to load combined weights file first (new format)
            combined_sampler_path = os.path.join(lut_folder, 'sampler_s{}c{}_{}.npy'.format(stage, channel, mode))
            
            if os.path.exists(combined_sampler_path):
                print(f"Loading combined sampler weights from: {combined_sampler_path}")
                all_weights = np.load(combined_sampler_path)
                
                # Check if the combined weights file is empty or too small
                if len(all_weights) == 0:
                    print(f"Warning: Combined sampler file is empty: {combined_sampler_path}, using default initialization")
                    # Register the sampler module and continue
                    self.add_module('sampler_s{}c{}_{}'.format(stage, channel, mode), sampler)
                else:
                    # Split combined weights according to SpatialAttentionWithChannelInteraction architecture
                    # Based on network.py: SpatialAttentionWithChannelInteraction has:
                    # 1. spatial_attention: Sequential with 3 Conv2d layers
                    # 2. channel_interaction: Conv2d(4, 4, kernel_size=(1,2))
                    
                    # First Conv2d: (32, 1, 3, 3) + bias (32,)
                    conv1_weight_size = 32 * 1 * 3 * 3  # 32 filters, each 1x3x3
                    conv1_bias_size = 32
                    
                    # Second Conv2d: (16, 32, 3, 3) + bias (16,)
                    conv2_weight_size = 16 * 32 * 3 * 3  # 16 filters, each 32x3x3
                    conv2_bias_size = 16
                    
                    # Third Conv2d: (4, 16, 3, 3) + bias (4,)
                    conv3_weight_size = 4 * 16 * 3 * 3  # 4 filters, each 16x3x3
                    conv3_bias_size = 4
                    
                    # channel_interaction Conv2d: (4, 4, 1, 2) + bias (4,)
                    ci_weight_size = 4 * 4 * 1 * 2  # 4 filters, each 4x1x2
                    ci_bias_size = 4
                    
                    total_expected_size = (conv1_weight_size + conv1_bias_size +
                                          conv2_weight_size + conv2_bias_size +
                                          conv3_weight_size + conv3_bias_size +
                                          ci_weight_size + ci_bias_size)
                    
                    if len(all_weights) != total_expected_size:
                        print(f"Warning: Combined weights size mismatch. Expected {total_expected_size}, got {len(all_weights)}")
                        print("Trying to load weights with flexible approach...")
                        
                        # Try to load weights with flexible approach
                        ptr = 0
                        
                        # Load first conv layer
                        if ptr + conv1_weight_size <= len(all_weights):
                            conv1_weight = all_weights[ptr:ptr+conv1_weight_size]
                            conv1_weight = conv1_weight.reshape(32, 1, 3, 3)
                            sampler.spatial_attention[0].weight.data = torch.tensor(conv1_weight).float()
                            ptr += conv1_weight_size
                        
                        if ptr + conv1_bias_size <= len(all_weights):
                            conv1_bias = all_weights[ptr:ptr+conv1_bias_size]
                            sampler.spatial_attention[0].bias.data = torch.tensor(conv1_bias).float()
                            ptr += conv1_bias_size
                        
                        # Load second conv layer
                        if ptr + conv2_weight_size <= len(all_weights):
                            conv2_weight = all_weights[ptr:ptr+conv2_weight_size]
                            conv2_weight = conv2_weight.reshape(16, 32, 3, 3)
                            sampler.spatial_attention[2].weight.data = torch.tensor(conv2_weight).float()
                            ptr += conv2_weight_size
                        
                        if ptr + conv2_bias_size <= len(all_weights):
                            conv2_bias = all_weights[ptr:ptr+conv2_bias_size]
                            sampler.spatial_attention[2].bias.data = torch.tensor(conv2_bias).float()
                            ptr += conv2_bias_size
                        
                        # Load third conv layer
                        if ptr + conv3_weight_size <= len(all_weights):
                            conv3_weight = all_weights[ptr:ptr+conv3_weight_size]
                            conv3_weight = conv3_weight.reshape(4, 16, 3, 3)
                            sampler.spatial_attention[4].weight.data = torch.tensor(conv3_weight).float()
                            ptr += conv3_weight_size
                        
                        if ptr + conv3_bias_size <= len(all_weights):
                            conv3_bias = all_weights[ptr:ptr+conv3_bias_size]
                            sampler.spatial_attention[4].bias.data = torch.tensor(conv3_bias).float()
                            ptr += conv3_bias_size
                        
                        # Load channel_interaction
                        if ptr + ci_weight_size <= len(all_weights):
                            ci_weight = all_weights[ptr:ptr+ci_weight_size]
                            ci_weight = ci_weight.reshape(4, 4, 1, 2)
                            sampler.channel_interaction.weight.data = torch.tensor(ci_weight).float()
                            ptr += ci_weight_size
                        
                        if ptr + ci_bias_size <= len(all_weights):
                            ci_bias = all_weights[ptr:ptr+ci_bias_size]
                            sampler.channel_interaction.bias.data = torch.tensor(ci_bias).float()
                            ptr += ci_bias_size
                        
                        print(f"Loaded {ptr} parameters from combined weights file")
                    else:
                        # Split weights according to expected sizes
                        ptr = 0
                        
                        # First conv layer
                        conv1_weight = all_weights[ptr:ptr+conv1_weight_size]
                        conv1_weight = conv1_weight.reshape(32, 1, 3, 3)
                        sampler.spatial_attention[0].weight.data = torch.tensor(conv1_weight).float()
                        ptr += conv1_weight_size
                        
                        conv1_bias = all_weights[ptr:ptr+conv1_bias_size]
                        sampler.spatial_attention[0].bias.data = torch.tensor(conv1_bias).float()
                        ptr += conv1_bias_size
                        
                        # Second conv layer
                        conv2_weight = all_weights[ptr:ptr+conv2_weight_size]
                        conv2_weight = conv2_weight.reshape(16, 32, 3, 3)
                        sampler.spatial_attention[2].weight.data = torch.tensor(conv2_weight).float()
                        ptr += conv2_weight_size
                        
                        conv2_bias = all_weights[ptr:ptr+conv2_bias_size]
                        sampler.spatial_attention[2].bias.data = torch.tensor(conv2_bias).float()
                        ptr += conv2_bias_size
                        
                        # Third conv layer
                        conv3_weight = all_weights[ptr:ptr+conv3_weight_size]
                        conv3_weight = conv3_weight.reshape(4, 16, 3, 3)
                        sampler.spatial_attention[4].weight.data = torch.tensor(conv3_weight).float()
                        ptr += conv3_weight_size
                        
                        conv3_bias = all_weights[ptr:ptr+conv3_bias_size]
                        sampler.spatial_attention[4].bias.data = torch.tensor(conv3_bias).float()
                        ptr += conv3_bias_size
                        
                        # channel_interaction
                        ci_weight = all_weights[ptr:ptr+ci_weight_size]
                        ci_weight = ci_weight.reshape(4, 4, 1, 2)
                        sampler.channel_interaction.weight.data = torch.tensor(ci_weight).float()
                        ptr += ci_weight_size
                        
                        ci_bias = all_weights[ptr:ptr+ci_bias_size]
                        sampler.channel_interaction.bias.data = torch.tensor(ci_bias).float()
                        ptr += ci_bias_size
                        
                        print(f"Successfully loaded all {ptr} parameters from combined weights file")
                
                # Register the sampler module
                self.add_module('sampler_s{}c{}_{}'.format(stage, channel, mode), sampler)
                
            else:
                # Combined file not found, try separate files (old format)
                print(f"Combined sampler file not found: {combined_sampler_path}, trying separate files...")
                
                # Try to load separate weight files (old format)
                # Load spatial_attention.0 (first conv layer)
                weight_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_spatial_attention_0_weight.npy')
                bias_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_spatial_attention_0_bias.npy')
                
                if os.path.exists(weight_path):
                    weight = np.load(weight_path)
                    sampler.spatial_attention[0].weight = nn.Parameter(torch.tensor(weight).float())
                    print(f"Loaded weight from: {weight_path}")
                else:
                    print(f"Warning: Weight file not found: {weight_path}, using default initialization")
                
                if os.path.exists(bias_path):
                    bias = np.load(bias_path)
                    sampler.spatial_attention[0].bias = nn.Parameter(torch.tensor(bias).float())
                    print(f"Loaded bias from: {bias_path}")
                
                # Load spatial_attention.2 (second conv layer)
                weight_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_spatial_attention_2_weight.npy')
                bias_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_spatial_attention_2_bias.npy')
                
                if os.path.exists(weight_path):
                    weight = np.load(weight_path)
                    sampler.spatial_attention[2].weight = nn.Parameter(torch.tensor(weight).float())
                    print(f"Loaded weight from: {weight_path}")
                
                if os.path.exists(bias_path):
                    bias = np.load(bias_path)
                    sampler.spatial_attention[2].bias = nn.Parameter(torch.tensor(bias).float())
                    print(f"Loaded bias from: {bias_path}")
                
                # Load spatial_attention.4 (third conv layer)
                weight_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_spatial_attention_4_weight.npy')
                bias_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_spatial_attention_4_bias.npy')
                
                if os.path.exists(weight_path):
                    weight = np.load(weight_path)
                    sampler.spatial_attention[4].weight = nn.Parameter(torch.tensor(weight).float())
                    print(f"Loaded weight from: {weight_path}")
                
                if os.path.exists(bias_path):
                    bias = np.load(bias_path)
                    sampler.spatial_attention[4].bias = nn.Parameter(torch.tensor(bias).float())
                    print(f"Loaded bias from: {bias_path}")
                
                # Load channel_interaction weights
                weight_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_channel_interaction_weight.npy')
                bias_path = os.path.join(lut_folder, f'sampler_s{stage}c{channel}_{mode}_channel_interaction_bias.npy')
                
                if os.path.exists(weight_path):
                    weight = np.load(weight_path)
                    sampler.channel_interaction.weight = nn.Parameter(torch.tensor(weight).float())
                    print(f"Loaded channel interaction weight from: {weight_path}")
                
                if os.path.exists(bias_path):
                    bias = np.load(bias_path)
                    sampler.channel_interaction.bias = nn.Parameter(torch.tensor(bias).float())
                    print(f"Loaded channel interaction bias from: {bias_path}")
                
                # Register the sampler module
                self.add_module('sampler_s{}c{}_{}'.format(stage, channel, mode), sampler)
            
            # Load residual weights
            res_path = os.path.join(lut_folder, 'residual_s{}c{}_{}.npy'.format(stage, channel, mode))
            if os.path.exists(res_path):
                res_weights = np.load(res_path)
                res_weights = torch.tensor(res_weights).float()
                # Ensure residual weights have correct shape (2, 2)
                if res_weights.shape == (2, 2):
                    self.register_parameter('residual_s{}c{}_{}'.format(stage, channel, mode), nn.Parameter(res_weights))
                    print(f"Loaded residual weights from: {res_path}, shape: {res_weights.shape}")
                else:
                    print(f"Warning: Residual weights shape {res_weights.shape} is not (2, 2) for stage {stage}, mode {mode}, channel {channel}")
                    try:
                        res_weights = res_weights.reshape(2, 2)
                        self.register_parameter('residual_s{}c{}_{}'.format(stage, channel, mode), nn.Parameter(res_weights))
                        print(f"Reshaped residual weights to (2, 2)")
                    except:
                        print(f"Error: Cannot reshape residual weights to (2, 2)")
            else:
                print(f"Warning: Residual file not found: {res_path}")
                # Create default residual weights
                res_weights = torch.zeros(2, 2)
                self.register_parameter('residual_s{}c{}_{}'.format(stage, channel, mode), nn.Parameter(res_weights))
                print(f"Created default residual weights for stage {stage}, mode {mode}, channel {channel}")

        # Load LUT weights and samplers for each mode and stage
        print(f"\nLoading LUT weights and samplers...")
        for mode in modes:
            print(f"\n  Processing mode: {mode}")
            
            # Load weights for stages 1-4 (always load 4 stages for SPF_LUT_DFC architecture)
            for stage in [1, 2, 3, 4]:
                # Determine output channels for each stage
                if stage in [1, 2, 3]:
                    out_c_compress1 = 2
                    out_c_compress2 = 2
                elif stage == 4:
                    out_c_compress1 = 1
                    out_c_compress2 = 1
                else:
                    raise ValueError(f"Invalid stage number: {stage}")
                
                # Load compress1 LUT weights
                if phase == 'train':
                    lut_path = os.path.join(lut_folder, '{}_x{}_4bit_int8_s{}c0_{}_compress1.npy'.format(lutName, upscale, stage, mode))
                else:
                    lut_path = os.path.join(lut_folder, '{}_s{}c0_{}_compress1.npy'.format(lutName, stage, mode))
                
                if not os.path.exists(lut_path):
                    print(f"Error: LUT file not found: {lut_path}")
                    raise FileNotFoundError(f"LUT file not found: {lut_path}")
                
                key = "s{}c0_{}_compress1".format(stage, mode)
                if compressed_dimensions == 'xy':
                    lut_arr = np.load(lut_path).reshape((-1, L * L, out_c_compress1)).astype(np.float32) / 127.0
                elif compressed_dimensions == 'xyz':
                    lut_arr = np.load(lut_path).reshape((-1, L, out_c_compress1)).astype(np.float32) / 127.0
                elif compressed_dimensions == 'xyzt':
                    lut_arr = np.load(lut_path).reshape((-1, out_c_compress1)).astype(np.float32) / 127.0
                else:
                    raise ValueError('Wrong Compressed Dimensions (should be xy, xyz, or xyzt).')
                self.register_parameter(name="weight_" + key, param=torch.nn.Parameter(torch.Tensor(lut_arr)))
                print(f"    Loaded LUT weights for {key}, shape: {lut_arr.shape}")

                # Load compress2 LUT weights
                if phase == 'train':
                    lut_path = os.path.join(lut_folder, '{}_x{}_4bit_int8_s{}c0_{}_compress2.npy'.format(lutName, upscale, stage, mode))
                else:
                    lut_path = os.path.join(lut_folder, '{}_s{}c0_{}_compress2.npy'.format(lutName, stage, mode))
                
                if not os.path.exists(lut_path):
                    print(f"Error: LUT file not found: {lut_path}")
                    raise FileNotFoundError(f"LUT file not found: {lut_path}")
                
                key = "s{}c0_{}_compress2".format(stage, mode)
                lut_arr = np.load(lut_path).reshape((-1, out_c_compress2)).astype(np.float32) / 127.0
                self.register_parameter(name="weight_" + key, param=torch.nn.Parameter(torch.Tensor(lut_arr)))
                print(f"    Loaded LUT weights for {key}, shape: {lut_arr.shape}")

                # Load sampler and residual for this stage
                load_sampler_and_residual(stage, mode)

            # Load weights for stage 6 (upscaling stage, multiple channels)
            for c in range(4):
                print(f"\n    Processing stage 6, channel {c}")
                if phase == 'train':
                    lut_path = os.path.join(lut_folder, '{}_x{}_4bit_int8_s{}c{}_{}_compress1.npy'.format(lutName, upscale, 6, c, mode))
                else:
                    lut_path = os.path.join(lut_folder, '{}_s{}c{}_{}_compress1.npy'.format(lutName, 6, c, mode))
                
                if not os.path.exists(lut_path):
                    print(f"Error: LUT file not found: {lut_path}")
                    raise FileNotFoundError(f"LUT file not found: {lut_path}")
                
                key = "s{}c{}_{}_compress1".format(6, c, mode)
                if compressed_dimensions == 'xy':
                    lut_arr = np.load(lut_path).reshape((-1, L * L, self.upscale * self.upscale)).astype(np.float32) / 127.0
                elif compressed_dimensions == 'xyz':
                    lut_arr = np.load(lut_path).reshape((-1, L, self.upscale * self.upscale)).astype(np.float32) / 127.0
                elif compressed_dimensions == 'xyzt':
                    lut_arr = np.load(lut_path).reshape((-1, self.upscale * self.upscale)).astype(np.float32) / 127.0
                else:
                    raise ValueError('Wrong Compressed Dimensions (should be xy, xyz, or xyzt).')
                self.register_parameter(name="weight_" + key, param=torch.nn.Parameter(torch.Tensor(lut_arr)))
                print(f"      Loaded LUT weights for {key}, shape: {lut_arr.shape}")

                if phase == 'train':
                    lut_path = os.path.join(lut_folder, '{}_x{}_4bit_int8_s{}c{}_{}_compress2.npy'.format(lutName, upscale, 6, c, mode))
                else:
                    lut_path = os.path.join(lut_folder, '{}_s{}c{}_{}_compress2.npy'.format(lutName, 6, c, mode))
                
                if not os.path.exists(lut_path):
                    print(f"Error: LUT file not found: {lut_path}")
                    raise FileNotFoundError(f"LUT file not found: {lut_path}")
                
                key = "s{}c{}_{}_compress2".format(6, c, mode)
                lut_arr = np.load(lut_path).reshape((-1, self.upscale * self.upscale)).astype(np.float32) / 127.0
                self.register_parameter(name="weight_" + key, param=torch.nn.Parameter(torch.Tensor(lut_arr)))
                print(f"      Loaded LUT weights for {key}, shape: {lut_arr.shape}")

                load_sampler_and_residual(6, mode, channel=c)

        # Load weights for stage 5 (channel convolution)
        print(f"\n  Processing channel convolution (stage 5)")
        if phase == 'train':
            lut_path = os.path.join(lut_folder, '{}_x{}_4bit_int8_s{}_channel.npy'.format(lutName, upscale, 5))
        else:
            lut_path = os.path.join(lut_folder, '{}_s{}_channel.npy'.format(lutName, 5))
        
        if not os.path.exists(lut_path):
            print(f"Error: LUT file not found: {lut_path}")
            raise FileNotFoundError(f"LUT file not found: {lut_path}")
        
        key = "s{}_channel".format(5)
        lut_arr = np.load(lut_path).reshape((-1, 4)).astype(np.float32) / 127.0
        self.register_parameter(name="weight_" + key, param=torch.nn.Parameter(torch.Tensor(lut_arr)))
        print(f"    Loaded LUT weights for {key}, shape: {lut_arr.shape}")

        print(f"\nModel initialization completed successfully!")

    @staticmethod
    def round_func(input):
        """Backward Pass Differentiable Approximation (BPDA).
        
        This function replaces the non-differentiable round function with an identity function
        during backward pass, making it differentiable while maintaining correct forward pass.
        
        Args:
            input: Input tensor to be rounded
            
        Returns:
            Tensor with rounded values in forward pass, identity in backward pass
        """
        forward_value = torch.round(input)
        out = input.clone()
        out.data = forward_value.data
        return out

    def apply_24case_interpolation(self, q, fa, fb, fc, fd, p0000, p0001, p0010, p0011,
                                   p0100, p0101, p0110, p0111, p1000, p1001, p1010, p1011,
                                   p1100, p1101, p1110, p1111, out):
        """Apply 24-case interpolation to 4D input.
        
        This function implements all 24 possible orderings of four values (a, b, c, d)
        and computes the corresponding interpolation.
        
        Args:
            q: Quantization step size
            fa, fb, fc, fd: LSBs (least significant bits) of four inputs
            p0000-p1111: Weight values for 16 interpolation points
            out: Output tensor to store results
            
        Returns:
            Interpolated output tensor
        """
        # Determine order of four values
        fab = fa > fb
        fac = fa > fc
        fad = fa > fd
        fbc = fb > fc
        fbd = fb > fd
        fcd = fc > fd
        
        # Case 1: a > b > c > d
        i1 = i = torch.all(torch.cat([fab, fbc, fcd], dim=1), dim=1)
        out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fb[i]) * p1000[i] + (fb[i] - fc[i]) * p1100[i] + (fc[i] - fd[i]) * p1110[i] + (fd[i]) * p1111[i]
        
        # Case 2: a > b > d > c
        i2 = i = torch.all(torch.cat([~i1[:, None], fab, fbc, fbd], dim=1), dim=1)
        out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fb[i]) * p1000[i] + (fb[i] - fd[i]) * p1100[i] + (fd[i] - fc[i]) * p1101[i] + (fc[i]) * p1111[i]
        
        # Case 3: a > d > b > c
        i3 = i = torch.all(torch.cat([~i1[:, None], ~i2[:, None], fab, fbc, fad], dim=1), dim=1)
        out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fd[i]) * p1000[i] + (fd[i] - fb[i]) * p1001[i] + (fb[i] - fc[i]) * p1101[i] + (fc[i]) * p1111[i]
        
        # Case 4: d > a > b > c
        i4 = i = torch.all(torch.cat([~i1[:, None], ~i2[:, None], ~i3[:, None], fab, fbc], dim=1), dim=1)
        out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fa[i]) * p0001[i] + (fa[i] - fb[i]) * p1001[i] + (fb[i] - fc[i]) * p1101[i] + (fc[i]) * p1111[i]

        # Case 5: a > c > b > d
        i5 = i = torch.all(torch.cat([~(fbc), fab, fac, fbd], dim=1), dim=1)
        out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fc[i]) * p1000[i] + (fc[i] - fb[i]) * p1010[i] + (fb[i] - fd[i]) * p1110[i] + (fd[i]) * p1111[i]
        
        # Case 6: a > c > d > b
        i6 = i = torch.all(torch.cat([~(fbc), ~i5[:, None], fab, fac, fcd], dim=1), dim=1)
        out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fc[i]) * p1000[i] + (fc[i] - fd[i]) * p1010[i] + (fd[i] - fb[i]) * p1011[i] + (fb[i]) * p1111[i]
        
        # Case 7: a > d > c > b
        i7 = i = torch.all(torch.cat([~(fbc), ~i5[:, None], ~i6[:, None], fab, fac, fad], dim=1), dim=1)
        out[i] = (q - fa[i]) * p0000[i] + (fa[i] - fd[i]) * p1000[i] + (fd[i] - fc[i]) * p1001[i] + (fc[i] - fb[i]) * p1011[i] + (fb[i]) * p1111[i]
        
        # Case 8: d > a > c > b
        i8 = i = torch.all(torch.cat([~(fbc), ~i5[:, None], ~i6[:, None], ~i7[:, None], fab, fac], dim=1), dim=1)
        out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fa[i]) * p0001[i] + (fa[i] - fc[i]) * p1001[i] + (fc[i] - fb[i]) * p1011[i] + (fb[i]) * p1111[i]

        # Case 9: c > a > b > d
        i9 = i = torch.all(torch.cat([~(fbc), ~(fac), fab, fbd], dim=1), dim=1)
        out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fa[i]) * p0010[i] + (fa[i] - fb[i]) * p1010[i] + (fb[i] - fd[i]) * p1110[i] + (fd[i]) * p1111[i]
        
        # Case 10: c > a > d > b
        i10 = i = torch.all(torch.cat([~(fbc), ~(fac), ~i9[:, None], fab, fad], dim=1), dim=1)
        out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fa[i]) * p0010[i] + (fa[i] - fd[i]) * p1010[i] + (fd[i] - fb[i]) * p1011[i] + (fb[i]) * p1111[i]
        
        # Case 11: c > d > a > b
        i11 = i = torch.all(torch.cat([~(fbc), ~(fac), ~i9[:, None], ~i10[:, None], fab, fcd], dim=1), dim=1)
        out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fd[i]) * p0010[i] + (fd[i] - fa[i]) * p0011[i] + (fa[i] - fb[i]) * p1011[i] + (fb[i]) * p1111[i]
        
        # Case 12: d > c > a > b
        i12 = i = torch.all(torch.cat([~(fbc), ~(fac), ~i9[:, None], ~i10[:, None], ~i11[:, None], fab], dim=1), dim=1)
        out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fc[i]) * p0001[i] + (fc[i] - fa[i]) * p0011[i] + (fa[i] - fb[i]) * p1011[i] + (fb[i]) * p1111[i]

        # Case 13: b > a > c > d
        i13 = i = torch.all(torch.cat([~(fab), fac, fcd], dim=1), dim=1)
        out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fa[i]) * p0100[i] + (fa[i] - fc[i]) * p1100[i] + (fc[i] - fd[i]) * p1110[i] + (fd[i]) * p1111[i]
        
        # Case 14: b > a > d > c
        i14 = i = torch.all(torch.cat([~(fab), ~i13[:, None], fac, fad], dim=1), dim=1)
        out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fa[i]) * p0100[i] + (fa[i] - fd[i]) * p1100[i] + (fd[i] - fc[i]) * p1101[i] + (fc[i]) * p1111[i]
        
        # Case 15: b > d > a > c
        i15 = i = torch.all(torch.cat([~(fab), ~i13[:, None], ~i14[:, None], fac, fbd], dim=1), dim=1)
        out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fd[i]) * p0100[i] + (fd[i] - fa[i]) * p0101[i] + (fa[i] - fc[i]) * p1101[i] + (fc[i]) * p1111[i]
        
        # Case 16: d > b > a > c
        i16 = i = torch.all(torch.cat([~(fab), ~i13[:, None], ~i14[:, None], ~i15[:, None], fac], dim=1), dim=1)
        out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fb[i]) * p0001[i] + (fb[i] - fa[i]) * p0101[i] + (fa[i] - fc[i]) * p1101[i] + (fc[i]) * p1111[i]

        # Case 17: b > c > a > d
        i17 = i = torch.all(torch.cat([~(fab), ~(fac), fbc, fad], dim=1), dim=1)
        out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fc[i]) * p0100[i] + (fc[i] - fa[i]) * p0110[i] + (fa[i] - fd[i]) * p1110[i] + (fd[i]) * p1111[i]
        
        # Case 18: b > c > d > a
        i18 = i = torch.all(torch.cat([~(fab), ~(fac), ~i17[:, None], fbc, fcd], dim=1), dim=1)
        out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fc[i]) * p0100[i] + (fc[i] - fd[i]) * p0110[i] + (fd[i] - fa[i]) * p0111[i] + (fa[i]) * p1111[i]
        
        # Case 19: b > d > c > a
        i19 = i = torch.all(torch.cat([~(fab), ~(fac), ~i17[:, None], ~i18[:, None], fbc, fbd], dim=1), dim=1)
        out[i] = (q - fb[i]) * p0000[i] + (fb[i] - fd[i]) * p0100[i] + (fd[i] - fc[i]) * p0101[i] + (fc[i] - fa[i]) * p0111[i] + (fa[i]) * p1111[i]
        
        # Case 20: d > b > c > a
        i20 = i = torch.all(torch.cat([~(fab), ~(fac), ~i17[:, None], ~i18[:, None], ~i19[:, None], fbc], dim=1), dim=1)
        out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fb[i]) * p0001[i] + (fb[i] - fc[i]) * p0101[i] + (fc[i] - fa[i]) * p0111[i] + (fa[i]) * p1111[i]

        # Case 21: c > b > a > d
        i21 = i = torch.all(torch.cat([~(fab), ~(fac), ~(fbc), fad], dim=1), dim=1)
        out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fb[i]) * p0010[i] + (fb[i] - fa[i]) * p0110[i] + (fa[i] - fd[i]) * p1110[i] + (fd[i]) * p1111[i]
        
        # Case 22: c > b > d > a
        i22 = i = torch.all(torch.cat([~(fab), ~(fac), ~(fbc), ~i21[:, None], fbd], dim=1), dim=1)
        out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fb[i]) * p0010[i] + (fb[i] - fd[i]) * p0110[i] + (fd[i] - fa[i]) * p0111[i] + (fa[i]) * p1111[i]
        
        # Case 23: c > d > b > a
        i23 = i = torch.all(torch.cat([~(fab), ~(fac), ~(fbc), ~i21[:, None], ~i22[:, None], fcd], dim=1), dim=1)
        out[i] = (q - fc[i]) * p0000[i] + (fc[i] - fd[i]) * p0010[i] + (fd[i] - fb[i]) * p0011[i] + (fb[i] - fa[i]) * p0111[i] + (fa[i]) * p1111[i]
        
        # Case 24: d > c > b > a
        i24 = i = torch.all(torch.cat([~(fab), ~(fac), ~(fbc), ~i21[:, None], ~i22[:, None], ~i23[:, None]], dim=1), dim=1)
        out[i] = (q - fd[i]) * p0000[i] + (fd[i] - fc[i]) * p0001[i] + (fc[i] - fb[i]) * p0011[i] + (fb[i] - fa[i]) * p0111[i] + (fa[i]) * p1111[i]
        
        return out

    def InterpTorchBatch_compress1_xyzt(self, weight_c1, upscale, out_c, mode, img_abcd, bd):
        """Interpolation for xyzt compression mode.
        
        This method performs 4D interpolation using xyzt compressed LUT weights.
        
        Args:
            weight_c1: Compressed LUT weights (first compression)
            upscale: Upscaling factor
            out_c: Number of output channels
            mode: Processing mode
            img_abcd: Tuple of four input images (a, b, c, d)
            bd: Border size for padding
            
        Returns:
            Interpolated output and index flag
        """
        img_a, img_b, img_c, img_d = img_abcd
        _, _, h, w = img_a.shape

        # Quantize and clamp weights
        weight_c1 = weight_c1 * 127
        weight_c1 = self.round_func(weight_c1)
        weight_c1 = torch.clamp(weight_c1, -127, 127)

        interval = self.interval
        q = 2 ** interval  # 16

        img_x = img_a
        img_y = img_b
        img_z = img_c
        img_t = img_d
        
        # Check if indices are within compression window
        index_flag_xy = (torch.abs(img_x - img_y) <= self.d * q)
        index_flag_xz = (torch.abs(img_x - img_z) <= self.d * q)
        index_flag_xt = (torch.abs(img_x - img_t) <= self.d * q)
        index_flag = (index_flag_xy & index_flag_xz) & index_flag_xt
        
        if not index_flag.any():
            out = torch.zeros((0, 1), dtype=weight_c1.dtype).to(device=weight_c1.device)
            return out, index_flag

        # Extract MSBs (most significant bits)
        img_a1 = torch.floor_divide(img_a, q).type(torch.int64)
        img_b1 = torch.floor_divide(img_b, q).type(torch.int64)
        img_c1 = torch.floor_divide(img_c, q).type(torch.int64)
        img_d1 = torch.floor_divide(img_d, q).type(torch.int64)

        # Extract LSBs (least significant bits)
        fa = img_a % q
        fb = img_b % q
        fc = img_c % q
        fd = img_d % q

        img_a1 = img_a1[index_flag].flatten()
        img_b1 = img_b1[index_flag].flatten()
        img_c1 = img_c1[index_flag].flatten()
        img_d1 = img_d1[index_flag].flatten()

        fa = fa[index_flag].flatten()
        fb = fb[index_flag].flatten()
        fc = fc[index_flag].flatten()
        fd = fd[index_flag].flatten()

        img_a2 = img_a1 + 1
        img_b2 = img_b1 + 1
        img_c2 = img_c1 + 1
        img_d2 = img_d1 + 1

        # Reference index lookup using ref2index mapping
        k0000 = self.ref2index[img_a1, img_b1 - img_a1, img_c1 - img_a1, img_d1 - img_a1]
        k0001 = self.ref2index[img_a1, img_b1 - img_a1, img_c1 - img_a1, img_d2 - img_a1]
        k0010 = self.ref2index[img_a1, img_b1 - img_a1, img_c2 - img_a1, img_d1 - img_a1]
        k0011 = self.ref2index[img_a1, img_b1 - img_a1, img_c2 - img_a1, img_d2 - img_a1]
        k0100 = self.ref2index[img_a1, img_b2 - img_a1, img_c1 - img_a1, img_d1 - img_a1]
        k0101 = self.ref2index[img_a1, img_b2 - img_a1, img_c1 - img_a1, img_d2 - img_a1]
        k0110 = self.ref2index[img_a1, img_b2 - img_a1, img_c2 - img_a1, img_d1 - img_a1]
        k0111 = self.ref2index[img_a1, img_b2 - img_a1, img_c2 - img_a1, img_d2 - img_a1]

        k1000 = self.ref2index[img_a2, img_b1 - img_a2, img_c1 - img_a2, img_d1 - img_a2]
        k1001 = self.ref2index[img_a2, img_b1 - img_a2, img_c1 - img_a2, img_d2 - img_a2]
        k1010 = self.ref2index[img_a2, img_b1 - img_a2, img_c2 - img_a2, img_d1 - img_a2]
        k1011 = self.ref2index[img_a2, img_b1 - img_a2, img_c2 - img_a2, img_d2 - img_a2]
        k1100 = self.ref2index[img_a2, img_b2 - img_a2, img_c1 - img_a2, img_d1 - img_a2]
        k1101 = self.ref2index[img_a2, img_b2 - img_a2, img_c1 - img_a2, img_d2 - img_a2]
        k1110 = self.ref2index[img_a2, img_b2 - img_a2, img_c2 - img_a2, img_d1 - img_a2]
        k1111 = self.ref2index[img_a2, img_b2 - img_a2, img_c2 - img_a2, img_d2 - img_a2]

        # Get weight values for 16 interpolation points
        p0000 = weight_c1[k0000].reshape((-1, out_c * upscale * upscale))
        p0001 = weight_c1[k0001].reshape((-1, out_c * upscale * upscale))
        p0010 = weight_c1[k0010].reshape((-1, out_c * upscale * upscale))
        p0011 = weight_c1[k0011].reshape((-1, out_c * upscale * upscale))
        p0100 = weight_c1[k0100].reshape((-1, out_c * upscale * upscale))
        p0101 = weight_c1[k0101].reshape((-1, out_c * upscale * upscale))
        p0110 = weight_c1[k0110].reshape((-1, out_c * upscale * upscale))
        p0111 = weight_c1[k0111].reshape((-1, out_c * upscale * upscale))

        p1000 = weight_c1[k1000].reshape((-1, out_c * upscale * upscale))
        p1001 = weight_c1[k1001].reshape((-1, out_c * upscale * upscale))
        p1010 = weight_c1[k1010].reshape((-1, out_c * upscale * upscale))
        p1011 = weight_c1[k1011].reshape((-1, out_c * upscale * upscale))
        p1100 = weight_c1[k1100].reshape((-1, out_c * upscale * upscale))
        p1101 = weight_c1[k1101].reshape((-1, out_c * upscale * upscale))
        p1110 = weight_c1[k1110].reshape((-1, out_c * upscale * upscale))
        p1111 = weight_c1[k1111].reshape((-1, out_c * upscale * upscale))

        out = torch.zeros((img_a1.shape[0], out_c * upscale * upscale), dtype=weight_c1.dtype).to(device=weight_c1.device)
        sz = img_a1.shape[0]
        out = out.reshape(sz, -1)

        # Reshape tensors for computation
        p0000 = p0000.reshape(sz, -1)
        p0100 = p0100.reshape(sz, -1)
        p1000 = p1000.reshape(sz, -1)
        p1100 = p1100.reshape(sz, -1)
        fa = fa.reshape(-1, 1)

        p0001 = p0001.reshape(sz, -1)
        p0101 = p0101.reshape(sz, -1)
        p1001 = p1001.reshape(sz, -1)
        p1101 = p1101.reshape(sz, -1)
        fb = fb.reshape(-1, 1)
        fc = fc.reshape(-1, 1)

        p0010 = p0010.reshape(sz, -1)
        p0110 = p0110.reshape(sz, -1)
        p1010 = p1010.reshape(sz, -1)
        p1110 = p1110.reshape(sz, -1)
        fd = fd.reshape(-1, 1)

        p0011 = p0011.reshape(sz, -1)
        p0111 = p0111.reshape(sz, -1)
        p1011 = p1011.reshape(sz, -1)
        p1111 = p1111.reshape(sz, -1)

        # Apply 24-case interpolation
        out = self.apply_24case_interpolation(q, fa, fb, fc, fd, p0000, p0001, p0010, p0011,
                                             p0100, p0101, p0110, p0111, p1000, p1001, p1010, p1011,
                                             p1100, p1101, p1110, p1111, out)
        
        out = out.reshape((-1, out_c * upscale * upscale))
        out = out / q
        return out, index_flag

    @staticmethod
    def unfold(K, P, x):
        """Perform convolution sampling through unfolding.
        
        This method unfolds the input tensor into patches for convolution operations.
        
        Args:
            K: Kernel size
            P: Padding size (K-1)
            x: Input tensor
            
        Returns:
            Unfolded tensor and original shape information
        """
        if x is None:
            return x, None
        B, C, H, W = x.shape
        x = F.unfold(x, K)  # B, C*K*K, L
        x = x.view(B, C, K * K, (H - P) * (W - P))  # B, C, K*K, L
        x = x.permute((0, 1, 3, 2))  # B, C, L, K*K
        x = x.reshape(B * C * (H - P) * (W - P), K, K)  # B*C*L, K, K
        x = x.unsqueeze(1)  # B*C*L, 1, K, K
        return x, (B, C, H, W)

    @staticmethod
    def put_back(P, x, ori_shape):
        """Reconstruct the feature map from unfolded patches.
        
        Args:
            P: Padding size
            x: Unfolded tensor
            ori_shape: Original shape information (B, C, H, W)
            
        Returns:
            Reconstructed tensor
        """
        B, C, H, W = ori_shape
        x = x.squeeze(1)
        x = x.reshape(B, C, (H - P) * (W - P), -1)  # B, C, L, K*K
        x = x.permute((0, 1, 3, 2))  # B, C, K*K, L
        x = x.reshape(B, -1, (H - P) * (W - P))  # B, C*K*K, L
        x = F.fold(x, ((H - P), (W - P)), 1, stride=1)
        return x

    def sample(self, sampler, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample using SpatialAttentionWithChannelInteraction.
        
        This method applies the sampler to extract four sampling points from the input.
        
        Args:
            sampler: SpatialAttentionWithChannelInteraction instance
            img: Input image tensor
            
        Returns:
            Four sampled tensors (a, b, c, d)
        """
        # Unfold the input
        unfolded, shape = self.unfold(sampler.input_shape, sampler.input_shape - 1, img)
        
        # Use the sampler's forward method
        sampled = sampler(unfolded)  # [B*C*L, 1, 2, 2]
        
        # Extract four sampling points
        _a = sampled[:, :, 0, 0].unsqueeze(-1).unsqueeze(-1)
        _b = sampled[:, :, 0, 1].unsqueeze(-1).unsqueeze(-1)
        _c = sampled[:, :, 1, 0].unsqueeze(-1).unsqueeze(-1)
        _d = sampled[:, :, 1, 1].unsqueeze(-1).unsqueeze(-1)
        
        # Reconstruct to original shape
        a = self.put_back(sampler.input_shape - 1, _a, shape)
        b = self.put_back(sampler.input_shape - 1, _b, shape)
        c = self.put_back(sampler.input_shape - 1, _c, shape)
        d = self.put_back(sampler.input_shape - 1, _d, shape)
        
        return a, b, c, d

    @staticmethod
    def inrange(lo, hi, *xs):
        """Check if all tensors are within the given range.
        
        Args:
            lo: Lower bound
            hi: Upper bound
            *xs: Variable number of tensors to check
            
        Returns:
            True if all tensors are within [lo, hi], False otherwise
        """
        for x in xs:
            if not ((lo <= x).all() and (x <= hi).all()):
                return False
        return True

    def InterpTorchBatch(self, weight_c1, weight_c2, sampler, res_w, upscale, out_c, mode, img_in, prev_img, bd):
        """Interpolation batch processing with SpatialAttentionWithChannelInteraction sampler.
        
        This method performs interpolation using both compressed and uncompressed LUT weights,
        with optional residual connections from previous layers.
        
        Args:
            weight_c1: First compressed LUT weights
            weight_c2: Second compressed LUT weights
            sampler: SpatialAttentionWithChannelInteraction instance
            res_w: Residual weights
            upscale: Upscaling factor
            out_c: Number of output channels
            mode: Processing mode
            img_in: Current input image
            prev_img: Previous input image (for residual connection)
            bd: Border size for padding
            
        Returns:
            Interpolated output tensor
        """
        
        if self.debug_mode:
            print(f"\n=== InterpTorchBatch Called ===")
            print(f"  Compression Type: {self.compression_type}")
            print(f"  Mode: {mode}")
            print(f"  Output Channels: {out_c}")
            print(f"  Upscale Factor: {upscale}")
            print(f"  Input Image Size: {img_in.shape}")
            print(f"  bd: {bd}")
            print(f"  prev_img is {'not ' if prev_img is None else ''}None")
        
        _, _, h, w = img_in.shape
        h -= bd
        w -= bd

        # Sample using SpatialAttentionWithChannelInteraction
        a, b, c, d = self.sample(sampler, img_in)
        
        # Clamp sampled values to valid range
        a = torch.clamp(a, 0, 255)
        b = torch.clamp(b, 0, 255)
        c = torch.clamp(c, 0, 255)
        d = torch.clamp(d, 0, 255)
        
        if self.debug_mode:
            print(f"  Sampled values after clamp:")
            print(f"    a range: [{a.min():.2f}, {a.max():.2f}]")
            print(f"    b range: [{b.min():.2f}, {b.max():.2f}]")
            print(f"    c range: [{c.min():.2f}, {c.max():.2f}]")
            print(f"    d range: [{d.min():.2f}, {d.max():.2f}]")

        # Apply residual connection if previous image exists
        if prev_img is not None:
            res_w = torch.clamp(res_w, 0, 1)
            oa, ob, oc, od = a, b, c, d
            
            # Sample previous image
            pa, pb, pc, pd = self.sample(sampler, prev_img)
            
            # Clamp previous sampled values
            pa = torch.clamp(pa, 0, 255)
            pb = torch.clamp(pb, 0, 255)
            pc = torch.clamp(pc, 0, 255)
            pd = torch.clamp(pd, 0, 255)

            # Apply residual weights
            a = res_w[0][0] * pa + (1 - res_w[0][0]) * oa
            b = res_w[0][1] * pb + (1 - res_w[0][1]) * ob
            c = res_w[1][0] * pc + (1 - res_w[1][0]) * oc
            d = res_w[1][1] * pd + (1 - res_w[1][1]) * od

            if self.debug_mode:
                print(f"  After residual connection:")
                print(f"    a range: [{a.min():.2f}, {a.max():.2f}]")
                print(f"    b range: [{b.min():.2f}, {b.max():.2f}]")
                print(f"    c range: [{c.min():.2f}, {c.max():.2f}]")
                print(f"    d range: [{d.min():.2f}, {d.max():.2f}]")

        interval = self.sampling_interval
        q = 2 ** interval
        L = 2 ** (8 - interval) + 1
        max_index = int(255 / L)
        
        if self.debug_mode:
            print(f"  Interpolation parameters:")
            print(f"    interval: {interval}, q: {q}, L: {L}")
            print(f"    255/L: {255/L}, max_index: {max_index}")

        # Extract MSBs and LSBs
        img_a1 = torch.floor_divide(a, q).type(torch.int64)
        img_b1 = torch.floor_divide(b, q).type(torch.int64)
        img_c1 = torch.floor_divide(c, q).type(torch.int64)
        img_d1 = torch.floor_divide(d, q).type(torch.int64)

        fa = a % q
        fb = b % q
        fc = c % q
        fd = d % q

        img_a2 = img_a1 + 1
        img_b2 = img_b1 + 1
        img_c2 = img_c1 + 1
        img_d2 = img_d1 + 1
        
        # Clamp indices to valid range
        img_a1 = torch.clamp(img_a1, 0, max_index)
        img_b1 = torch.clamp(img_b1, 0, max_index)
        img_c1 = torch.clamp(img_c1, 0, max_index)
        img_d1 = torch.clamp(img_d1, 0, max_index)
        img_a2 = torch.clamp(img_a2, 0, max_index)
        img_b2 = torch.clamp(img_b2, 0, max_index)
        img_c2 = torch.clamp(img_c2, 0, max_index)
        img_d2 = torch.clamp(img_d2, 0, max_index)
        
        if self.debug_mode:
            print(f"  After clamp to [0, {max_index}]:")
            print(f"    img_a1 range: [{img_a1.min()}, {img_a1.max()}]")
            print(f"    img_b1 range: [{img_b1.min()}, {img_b1.max()}]")
            print(f"    img_c1 range: [{img_c1.min()}, {img_c1.max()}]")
            print(f"    img_d1 range: [{img_d1.min()}, {img_d1.max()}]")
        
        # Check if indices are within valid range
        if not self.inrange(0, max_index, img_a1, img_b1, img_c1, img_d1, img_a2, img_b2, img_c2, img_d2):
            warnings.warn(f"Some indices are still out of range after clamping in InterpTorchBatch")
            if self.debug_mode:
                print(f"  WARNING: Some indices are still out of range after clamping!")
        
        # Use xyzt compression (assuming this is the compression type)
        assert self.compression_type == 'xyzt'
        out_compress1, index_flag = self.InterpTorchBatch_compress1_xyzt(
            weight_c1, upscale, out_c, mode,
            (a, b, c, d),
            bd
        )

        index_flag = index_flag.flatten()

        # Process second compression weights
        weight_c2 = weight_c2 * 127
        weight_c2 = self.round_func(weight_c2)
        weight_c2 = torch.clamp(weight_c2, -127, 127)

        sz0, sz1, sz2, sz3 = img_a1.shape
        out = torch.zeros((img_a1.shape[0], img_a1.shape[1], img_a1.shape[2],
                           img_a1.shape[3], out_c * upscale * upscale), dtype=weight_c2.dtype).to(
            device=weight_c2.device)
        sz = img_a1.shape[0] * img_a1.shape[1] * img_a1.shape[2] * img_a1.shape[3]
        out_all = out.reshape(sz, -1)
        out = out_all[~index_flag]
        sz = out.size(0)
        
        # If all indices are compressed, return compressed result
        if sz == 0:
            out_all[index_flag] = out_compress1
            out_all = out_all.reshape((sz0, sz1, sz2, sz3, out_c, upscale, upscale))
            out_all = out_all.permute(0, 1, 4, 2, 5, 3, 6).reshape(
                (img_a1.shape[0], img_a1.shape[1] * out_c, img_a1.shape[2] * upscale, img_a1.shape[3] * upscale))
            return out_all
        
        # Process non-compressed indices
        img_a1_flat = img_a1.flatten()[~index_flag]
        img_b1_flat = img_b1.flatten()[~index_flag]
        img_c1_flat = img_c1.flatten()[~index_flag]
        img_d1_flat = img_d1.flatten()[~index_flag]

        img_a2_flat = img_a1_flat + 1
        img_b2_flat = img_b1_flat + 1
        img_c2_flat = img_c1_flat + 1
        img_d2_flat = img_d1_flat + 1
        
        # Clamp indices again for non-compressed case
        img_a1_flat = torch.clamp(img_a1_flat, 0, max_index)
        img_b1_flat = torch.clamp(img_b1_flat, 0, max_index)
        img_c1_flat = torch.clamp(img_c1_flat, 0, max_index)
        img_d1_flat = torch.clamp(img_d1_flat, 0, max_index)
        img_a2_flat = torch.clamp(img_a2_flat, 0, max_index)
        img_b2_flat = torch.clamp(img_b2_flat, 0, max_index)
        img_c2_flat = torch.clamp(img_c2_flat, 0, max_index)
        img_d2_flat = torch.clamp(img_d2_flat, 0, max_index)
        
        # Get weight values for interpolation
        p0000 = weight_c2[img_a1_flat * L * L * L + img_b1_flat * L * L + img_c1_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p0001 = weight_c2[img_a1_flat * L * L * L + img_b1_flat * L * L + img_c1_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))
        p0010 = weight_c2[img_a1_flat * L * L * L + img_b1_flat * L * L + img_c2_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p0011 = weight_c2[img_a1_flat * L * L * L + img_b1_flat * L * L + img_c2_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))
        p0100 = weight_c2[img_a1_flat * L * L * L + img_b2_flat * L * L + img_c1_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p0101 = weight_c2[img_a1_flat * L * L * L + img_b2_flat * L * L + img_c1_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))
        p0110 = weight_c2[img_a1_flat * L * L * L + img_b2_flat * L * L + img_c2_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p0111 = weight_c2[img_a1_flat * L * L * L + img_b2_flat * L * L + img_c2_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))

        p1000 = weight_c2[img_a2_flat * L * L * L + img_b1_flat * L * L + img_c1_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p1001 = weight_c2[img_a2_flat * L * L * L + img_b1_flat * L * L + img_c1_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))
        p1010 = weight_c2[img_a2_flat * L * L * L + img_b1_flat * L * L + img_c2_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p1011 = weight_c2[img_a2_flat * L * L * L + img_b1_flat * L * L + img_c2_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))
        p1100 = weight_c2[img_a2_flat * L * L * L + img_b2_flat * L * L + img_c1_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p1101 = weight_c2[img_a2_flat * L * L * L + img_b2_flat * L * L + img_c1_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))
        p1110 = weight_c2[img_a2_flat * L * L * L + img_b2_flat * L * L + img_c2_flat * L + img_d1_flat].reshape(
            (sz, out_c * upscale * upscale))
        p1111 = weight_c2[img_a2_flat * L * L * L + img_b2_flat * L * L + img_c2_flat * L + img_d2_flat].reshape(
            (sz, out_c * upscale * upscale))

        # Get LSBs for non-compressed indices
        fa_flat = fa.flatten()[~index_flag].reshape(-1, 1)
        fb_flat = fb.flatten()[~index_flag].reshape(-1, 1)
        fc_flat = fc.flatten()[~index_flag].reshape(-1, 1)
        fd_flat = fd.flatten()[~index_flag].reshape(-1, 1)

        # Reshape for computation
        p0000 = p0000.reshape(sz, -1)
        p0100 = p0100.reshape(sz, -1)
        p1000 = p1000.reshape(sz, -1)
        p1100 = p1100.reshape(sz, -1)

        p0001 = p0001.reshape(sz, -1)
        p0101 = p0101.reshape(sz, -1)
        p1001 = p1001.reshape(sz, -1)
        p1101 = p1101.reshape(sz, -1)

        p0010 = p0010.reshape(sz, -1)
        p0110 = p0110.reshape(sz, -1)
        p1010 = p1010.reshape(sz, -1)
        p1110 = p1110.reshape(sz, -1)

        p0011 = p0011.reshape(sz, -1)
        p0111 = p0111.reshape(sz, -1)
        p1011 = p1011.reshape(sz, -1)
        p1111 = p1111.reshape(sz, -1)

        # Apply 24-case interpolation
        out = self.apply_24case_interpolation(q, fa_flat, fb_flat, fc_flat, fd_flat,
                                             p0000, p0001, p0010, p0011,
                                             p0100, p0101, p0110, p0111,
                                             p1000, p1001, p1010, p1011,
                                             p1100, p1101, p1110, p1111, out)
        
        out = out / q
        out_all[index_flag] = out_compress1
        out_all[~index_flag] = out
        out_all = out_all.reshape((sz0, sz1, sz2, sz3, out_c, upscale, upscale))
        out_all = out_all.permute(0, 1, 4, 2, 5, 3, 6).reshape(
            (sz0, sz1 * out_c, sz2 * upscale, sz3 * upscale))
        return out_all

    def InterpTorchBatch_channel(self, weight, out_c, img_in):
        """Channel-wise interpolation.
        
        This method performs interpolation for channel convolution operations.
        
        Args:
            weight: Channel LUT weights
            out_c: Number of output channels
            img_in: Input image tensor
            
        Returns:
            Interpolated output tensor
        """
        # Quantize and clamp weights
        weight = weight * 127
        weight = self.round_func(weight)
        weight = torch.clamp(weight, -127, 127)

        interval = self.interval
        q = 2 ** interval  # 16
        L = 2 ** (8 - interval) + 1  # 17

        # Split into four channels
        img_a1, img_b1, img_c1, img_d1 = torch.chunk(
            torch.floor_divide(img_in, q).type(torch.int64),
            4, 1
        )

        # Extract LSBs
        fa, fb, fc, fd = torch.chunk(img_in % q, 4, 1)

        img_a2 = img_a1 + 1
        img_b2 = img_b1 + 1
        img_c2 = img_c1 + 1
        img_d2 = img_d1 + 1

        # Get weight values for 16 points
        p0000 = weight[
            img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p0001 = weight[
            img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p0010 = weight[
            img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p0011 = weight[
            img_a1.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p0100 = weight[
            img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p0101 = weight[
            img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p0110 = weight[
            img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p0111 = weight[
            img_a1.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))

        p1000 = weight[
            img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p1001 = weight[
            img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p1010 = weight[
            img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p1011 = weight[
            img_a2.flatten() * L * L * L + img_b1.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p1100 = weight[
            img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p1101 = weight[
            img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c1.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p1110 = weight[
            img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d1.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))
        p1111 = weight[
            img_a2.flatten() * L * L * L + img_b2.flatten() * L * L + img_c2.flatten() * L + img_d2.flatten()].reshape(
            (img_a1.shape[0], img_a1.shape[1], img_a1.shape[2], img_a1.shape[3], out_c))

        # Initialize output tensor
        out = torch.zeros((img_a1.shape[0], img_a1.shape[1], img_a1.shape[2],
                           img_a1.shape[3], out_c), dtype=weight.dtype).to(device=weight.device)
        sz = img_a1.shape[0] * img_a1.shape[1] * img_a1.shape[2] * img_a1.shape[3]
        out = out.reshape(sz, -1)

        # Reshape for computation
        p0000 = p0000.reshape(sz, -1)
        p0100 = p0100.reshape(sz, -1)
        p1000 = p1000.reshape(sz, -1)
        p1100 = p1100.reshape(sz, -1)
        fa = fa.reshape(-1, 1)

        p0001 = p0001.reshape(sz, -1)
        p0101 = p0101.reshape(sz, -1)
        p1001 = p1001.reshape(sz, -1)
        p1101 = p1101.reshape(sz, -1)
        fb = fb.reshape(-1, 1)
        fc = fc.reshape(-1, 1)

        p0010 = p0010.reshape(sz, -1)
        p0110 = p0110.reshape(sz, -1)
        p1010 = p1010.reshape(sz, -1)
        p1110 = p1110.reshape(sz, -1)
        fd = fd.reshape(-1, 1)

        p0011 = p0011.reshape(sz, -1)
        p0111 = p0111.reshape(sz, -1)
        p1011 = p1011.reshape(sz, -1)
        p1111 = p1111.reshape(sz, -1)

        # Apply 24-case interpolation
        out = self.apply_24case_interpolation(q, fa, fb, fc, fd,
                                             p0000, p0001, p0010, p0011,
                                             p0100, p0101, p0110, p0111,
                                             p1000, p1001, p1010, p1011,
                                             p1100, p1101, p1110, p1111, out)
        
        # Normalize by quantization step
        out = out / q
        out = out.reshape((img_a1.shape[0], img_a1.shape[1], img_a1.shape[2],
                                   img_a1.shape[3], out_c))
        out = out.permute(0, 1, 4, 2, 3).reshape(
            (img_a1.shape[0], img_a1.shape[1] * out_c, img_a1.shape[2], img_a1.shape[3]))
        return out

    def forward(self, x, phase='train'):
        """Forward pass of SPF_LUT_DFC.
        
        Args:
            x: Input tensor
            phase: 'train' or 'test' phase
            
        Returns:
            Super-resolved output tensor
        """
        B, C, H, W = x.shape
        x = x.reshape((B * C, 1, H, W))
        x = torch.clamp(x, 0, 1)
        x = x * 255.0
        
        if self.ref2index is not None:
            self.ref2index = self.ref2index.to(x.device)

        out_c_list = [2, 2, 2, 1]
        refine_list = []
        xs = []
        
        # Process conv1~4 stages
        for s in range(4):
            stage = s + 1
            pred = 0
            for mode in self.modes:
                pad = self.sample_size - 1
                key = "s{}c0_{}_compress1".format(str(stage), mode)
                weight_c1 = getattr(self, "weight_" + key)
                key = "s{}c0_{}_compress2".format(str(stage), mode)
                weight_c2 = getattr(self, "weight_" + key)
                scale = 1
                
                # Get SpatialAttentionWithChannelInteraction sampler
                sampler_key = 'sampler_s{}c{}_{}'.format(stage, 0, mode)
                sampler = getattr(self, sampler_key)
                
                # Get residual weights
                res_w_key = 'residual_s{}c{}_{}'.format(stage, 0, mode)
                res_w = getattr(self, res_w_key)
                
                for r in [0, 1, 2, 3]:
                    pred += torch.rot90(
                        self.InterpTorchBatch(
                            weight_c1, weight_c2, sampler, res_w,
                            scale, out_c_list[s], mode,
                            F.pad(torch.rot90(x, r, [2, 3]), (0, pad, 0, pad), mode='replicate'),
                            F.pad(torch.rot90(xs[-1], r, [2, 3]), (0, pad, 0, pad), mode='replicate') if s > 0 else None,
                            pad
                        ), (4 - r) % 4, [2, 3])
                    pred = self.round_func(pred)
            
            avg_factor, bias, norm = len(self.modes) * 4, 127, 255.0
            xs.append(x)
            x = self.round_func(torch.clamp((pred / avg_factor) + bias, 0, 255))
            
            if out_c_list[s] == 2:
                x1, x2 = torch.chunk(x, out_c_list[s], 1)
                x = x2
                refine_list.append(x1)
            else:
                refine_list.append(x)

        x = torch.cat(refine_list, dim=1)

        # conv5 (channel convolution)
        key = "s{}_channel".format(5)
        weight = getattr(self, "weight_" + key)
        x = self.InterpTorchBatch_channel(weight, 4, x)
        x = self.round_func(torch.clamp(x + 127, 0, 255))

        # conv6 (upscaling stage)
        pred = 0
        for c in range(4):
            x_c = x[:, c:c + 1, :, :]
            prevx_c = xs[c]
            for mode in self.modes:
                pad = self.sample_size - 1
                key = "s{}c{}_{}_compress1".format(6, c, mode)
                weight_c1 = getattr(self, "weight_" + key)
                key = "s{}c{}_{}_compress2".format(6, c, mode)
                weight_c2 = getattr(self, "weight_" + key)
                scale = self.upscale
                
                # Get SpatialAttentionWithChannelInteraction sampler
                sampler_key = 'sampler_s{}c{}_{}'.format(6, c, mode)
                sampler = getattr(self, sampler_key)
                
                # Get residual weights
                res_w_key = 'residual_s{}c{}_{}'.format(6, c, mode)
                res_w = getattr(self, res_w_key)
                
                for r in [0, 1, 2, 3]:
                    pred += torch.rot90(
                        self.InterpTorchBatch(
                            weight_c1, weight_c2, sampler, res_w,
                            scale, 1, mode,
                            F.pad(torch.rot90(x_c, r, [2, 3]), (0, pad, 0, pad), mode='replicate'),
                            F.pad(torch.rot90(prevx_c, r, [2, 3]), (0, pad, 0, pad), mode='replicate'),
                            pad
                        ),
                        (4 - r) % 4, [2, 3]
                    )
                    pred = self.round_func(pred)
        
        pred = pred / 4
        avg_factor, bias, norm = len(self.modes), 0, 1
        x = self.round_func((pred / avg_factor) + bias)
        x = x.reshape((B, C, H * self.upscale, W * self.upscale))
        x = torch.clamp(x, 0, 255)
        if phase == 'train':
            x = x / 255.0
        return x
    
    def enable_debug_mode(self, enable=True):
        """Enable or disable debug mode.
        
        Args:
            enable: True to enable debug mode, False to disable
        """
        self.debug_mode = enable
        print(f"SPF_LUT_DFC debug mode {'enabled' if enable else 'disabled'}")