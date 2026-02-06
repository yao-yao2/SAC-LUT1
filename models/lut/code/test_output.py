# test_output_range.py
import torch
import model as Model
import numpy as np

# 加载模型
model_path = '/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/samplesize3modessdycdxyz/Model_104000.pth'
model_G = Model.SPF_LUT_net(nf=64, scale=4, modes=['s','d','y'], stages=6, sample_size=3).cuda()
model_G.load_state_dict(torch.load(model_path))
model_G.eval()

# 生成多种输入
inputs = [
    torch.randn(10, 1, 2, 2).cuda(),  # 随机输入
    torch.ones(10, 1, 2, 2).cuda() * 0.5,  # 中等值
    torch.zeros(10, 1, 2, 2).cuda(),  # 零值
]

print("测试各个阶段的输出范围：")
print("-" * 60)

for stage in range(1, 7):
    for mode in ['s', 'd', 'y']:
        if stage == 5:  # 第5阶段是ChannelConv
            continue
        if stage == 6:  # 第6阶段有4个通道
            for c in range(4):
                module_name = f'DepthwiseBlock{c}_{mode}'
                if hasattr(model_G.upblock, 'module_dict') and module_name in model_G.upblock.module_dict:
                    module = model_G.upblock.module_dict[module_name]
                    with torch.no_grad():
                        outputs = []
                        for inp in inputs:
                            output = module(inp, prev_x=None)
                            outputs.append(output)
                        all_outputs = torch.cat(outputs)
                        print(f"Stage 6 Channel {c} Mode {mode}: [{all_outputs.min():.3f}, {all_outputs.max():.3f}]")
        else:
            module_name = f'DepthwiseBlock0_{mode}'
            attr_name = f'convblock{stage}'
            if hasattr(model_G, attr_name):
                block = getattr(model_G, attr_name)
                if hasattr(block, 'module_dict') and module_name in block.module_dict:
                    module = block.module_dict[module_name]
                    with torch.no_grad():
                        outputs = []
                        for inp in inputs:
                            output = module(inp, prev_x=None)
                            outputs.append(output)
                        all_outputs = torch.cat(outputs)
                        print(f"Stage {stage} Mode {mode}: [{all_outputs.min():.3f}, {all_outputs.max():.3f}]")

# 测试ChannelConv（阶段5）
if hasattr(model_G, 'ChannelConv'):
    with torch.no_grad():
        # ChannelConv需要4通道输入
        test_input_4c = torch.randn(10, 4, 1, 1).cuda()
        output = model_G.ChannelConv(test_input_4c, prev_x=None)
        print(f"Stage 5 ChannelConv: [{output.min():.3f}, {output.max():.3f}]")