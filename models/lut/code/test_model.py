import torch
import numpy as np
import sys
import os

sys.path.insert(0, ".")
import model as Model

modes = ['s']
stages = 2
model_G = Model.SPF_LUT_DFC(
    lut_folder="/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/chushicanshu/",
    modes=modes, stages=stages, lutName="chushicanshu", upscale=4,
    interval=4, compressed_dimensions="xyzt", diagonal_width=2,
    sampling_interval=5, sample_size=5, phase='train'
).cuda()

print("Model created successfully")


print("\n=== Test 1: Random input ===")
test_input = torch.rand(1, 3, 48, 48).cuda()  
print(f"Input shape: {test_input.shape}")
print(f"Input range: [{test_input.min():.4f}, {test_input.max():.4f}]")

with torch.no_grad():
    output = model_G(test_input, phase='train')
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"Output mean: {output.mean():.4f}")
    print(f"Output std: {output.std():.4f}")


if output.abs().max() < 1e-3:
    print("ERROR: Output is all zeros!")
else:
    
    mse = ((output - test_input) ** 2).mean()
    if mse > 0:
        psnr = 10 * torch.log10(1.0 / mse)
        print(f"PSNR (relative to input): {psnr.item():.2f} dB")


print("\n=== Test 2: Constant input ===")
test_input = torch.ones(1, 3, 48, 48).cuda() * 0.5  
with torch.no_grad():
    output = model_G(test_input, phase='train')
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"Output mean: {output.mean():.4f}")


print("\n=== Test 3: Model parameters ===")
total_params = 0
for name, param in model_G.named_parameters():
    if param.requires_grad:
        total_params += param.numel()
        print(f"{name}: shape={param.shape}, mean={param.mean():.4f}, std={param.std():.4f}")

print(f"\nTotal trainable parameters: {total_params}")


print("\n=== Test 4: Forward pass trace ===")

model_G.enable_debug_mode(True)

small_input = torch.rand(1, 1, 16, 16).cuda()  
print(f"Small input shape: {small_input.shape}")

with torch.no_grad():
    output = model_G(small_input, phase='train')
    print(f"Final output range: [{output.min():.4f}, {output.max():.4f}]")