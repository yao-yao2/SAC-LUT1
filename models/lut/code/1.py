#import torch

# Path to your checkpoint
#model_path = "/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/chushicanshu/Model_200000.pth"
#checkpoint = torch.load(model_path, map_location='cpu')

# Handle cases where state_dict is nested
#state_dict = checkpoint.get('state_dict', checkpoint)

#print(f"{'Key Name':<60} | {'Shape':<20} | {'Total Size'}")
#print("-" * 100)

#for k, v in state_dict.items():
#    if 'sampler' in k or v.numel() == 5560:
#        shape_str = str(list(v.shape))
#        print(f"{k:<60} | {shape_str:<20} | {v.numel()}")

#print("-" * 100)

#import numpy as np
#data = np.load("/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/chushicanshu/sampler_s2c0_s.npy")
#print(data.shape)

import numpy as np
import torch

lut_folder = "/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/chushicanshu/"

files_to_check = [
    'chushicanshu_s1c0_s_compress1.npy',
    'chushicanshu_s1c0_s_compress2.npy',
    'chushicanshu_s5_channel.npy',
    'chushicanshu_s6c0_s_compress1.npy'
]

for file in files_to_check:
    path = lut_folder + file
    try:
        data = np.load(path)
        print(f"{file}: shape={data.shape}, range=[{data.min():.4f}, {data.max():.4f}], dtype={data.dtype}")
    except:
        print(f"{file}: NOT FOUND or ERROR")