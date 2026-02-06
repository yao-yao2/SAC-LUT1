# test_simple.py
import sys
import os


current_dir = os.path.dirname(os.path.abspath(__file__))

project_root = os.path.dirname(current_dir)

print(f"Current directory: {current_dir}")
print(f"Project root: {project_root}")


sys.path.insert(0, project_root)

sys.path.insert(0, current_dir)


import torch
import numpy as np
import model as Model

print("=== Testing with phase='valid' ===")
model = Model.SPF_LUT_DFC(
    lut_folder="/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/chushicanshu/",
    modes=['s'], stages=2, lutName="chushicanshu", upscale=4,
    interval=4, compressed_dimensions="xyzt", diagonal_width=2,
    sampling_interval=5, sample_size=5, phase='valid'
).cuda()

print("Model created successfully")


test_input = torch.rand(1, 3, 48, 48).cuda()
print(f"\nTest input shape: {test_input.shape}")
print(f"Test input range: [{test_input.min():.4f}, {test_input.max():.4f}]")

with torch.no_grad():
    output = model(test_input, phase='valid')
    print(f"\nOutput shape: {output.shape}")
    print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"Output mean: {output.mean():.4f}")
    
    if output.abs().max() < 1e-3:
        print("\nERROR: Output is all zeros!")
        print("This explains the low PSNR of 8.6dB")
        
     
        print("\n=== Testing with constant input ===")
        const_input = torch.ones(1, 3, 16, 16).cuda() * 0.5
        const_output = model(const_input, phase='valid')
        print(f"Constant input range: [{const_input.min():.4f}, {const_input.max():.4f}]")
        print(f"Constant output range: [{const_output.min():.4f}, {const_output.max():.4f}]")
    else:
  
        mse = ((output - test_input) ** 2).mean()
        if mse > 0:
            psnr = 10 * torch.log10(1.0 / mse)
            print(f"\nPSNR (relative to input): {psnr.item():.2f} dB")