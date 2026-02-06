# verify_model.py
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)

import torch
import numpy as np
import model as Model

print("=== Verifying fixed model ===")
model = Model.SPF_LUT_DFC(
    lut_folder="/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/chushicanshu/",
    modes=['s'], stages=2, lutName="chushicanshu", upscale=4,
    interval=4, compressed_dimensions="xyzt", diagonal_width=2,
    sampling_interval=5, sample_size=5, phase='valid'
).cuda()


test_cases = [
    ("Random", torch.rand(1, 3, 48, 48).cuda()),
    ("Gray (0.5)", torch.ones(1, 3, 32, 32).cuda() * 0.5),
    ("Dark (0.1)", torch.ones(1, 3, 24, 24).cuda() * 0.1),
    ("Bright (0.9)", torch.ones(1, 3, 24, 24).cuda() * 0.9),
]

print("\nTesting output ranges (should be 0-255):")
for name, input_tensor in test_cases:
    with torch.no_grad():
        output = model(input_tensor, phase='valid')
        print(f"{name:15} Input: [{input_tensor.min():.3f}, {input_tensor.max():.3f}] -> "
              f"Output: [{output.min():.2f}, {output.max():.2f}] (OK? {output.min() >= 0 and output.max() <= 255})")


print("\n=== Testing SR effect ===")
test_img = torch.rand(1, 3, 16, 16).cuda()
with torch.no_grad():
    output = model(test_img, phase='valid')
    

    bilinear = torch.nn.functional.interpolate(test_img * 255.0, scale_factor=4, mode='bilinear', align_corners=False)
    
    diff = torch.abs(output - bilinear).mean()
    print(f"Mean absolute difference from bilinear: {diff.item():.2f}")
    print(f"Difference percentage: {(diff / 255 * 100):.2f}%")
    
    if diff < 20.0:
        print("? Model is producing plausible SR results")
    else:
        print("? Model output differs significantly from bilinear baseline")

print("\n=== Model ready for retraining ===")
print("If output ranges are all 0-255, you can proceed with retraining")
print("Recommended training parameters:")
print("  batchSize = 16")
print("  lr0 = 0.0001")
print("  startIter = 0")