# quick_validation.py
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)
sys.path.insert(0, current_dir)

import torch
import numpy as np
import model as Model


model = Model.SPF_LUT_DFC(
    lut_folder="/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/chushicanshu/",
    modes=['s'], stages=2, lutName="chushicanshu", upscale=4,
    interval=4, compressed_dimensions="xyzt", diagonal_width=2,
    sampling_interval=5, sample_size=5, phase='valid'
).cuda()


from PIL import Image
import torchvision.transforms as transforms


test_image_path = "/home/ubuntu/data/SRBenchmark/Set5/LR_bicubic/X4/img_001x4.png"  
if os.path.exists(test_image_path):
    img = Image.open(test_image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    input_tensor = transform(img).unsqueeze(0).cuda()
    
    print(f"Test image shape: {input_tensor.shape}")
    print(f"Test image range: [{input_tensor.min():.4f}, {input_tensor.max():.4f}]")
    
    with torch.no_grad():
        output = model(input_tensor, phase='valid')
        print(f"Model output range: [{output.min():.2f}, {output.max():.2f}]")
        
       
        bilinear = torch.nn.functional.interpolate(input_tensor * 255.0, 
                                                   scale_factor=4, 
                                                   mode='bilinear', 
                                                   align_corners=False)
        
  
        mse = ((output - bilinear) ** 2).mean()
        psnr = 10 * torch.log10(255.0 * 255.0 / mse) if mse > 0 else float('inf')
        print(f"PSNR vs bilinear: {psnr.item():.2f} dB")
        
       
        diff = torch.abs(output - bilinear).mean()
        print(f"Mean absolute difference: {diff.item():.2f}")
else:
    print(f"Test image not found: {test_image_path}")