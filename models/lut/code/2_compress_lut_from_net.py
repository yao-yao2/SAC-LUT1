
import os
os.environ["CUDA_VISIBLE_DEVICES"]="1"
import sys

print("Python script execution started...")
print(f"Python Version: {sys.version}")

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print(f"PyTorch Version: {torch.__version__}")
print(f"NumPy Version: {np.__version__}")

sys.path.insert(0, "../")  # run under the current directory
from common.option import TestOptions
from common.network import MuLUTConv, MuLUTConvUnit, SpatialAttentionWithChannelInteraction
import model as Model


def get_input_tensor(opt):
    print(f"Generating input tensor, interval: {opt.interval}")
    # 1D input
    base = torch.arange(0, 257, 2 ** opt.interval)  # 0-256
    base[-1] -= 1
    L = base.size(0)
    print(f"Base size L = {L}")

    # 2D input
    # 256*256   0 0 0...    |1 1 1...      |...|255 255 255...
    first = base.cuda().unsqueeze(1).repeat(1, L).reshape(-1)
    # 256*256   0 1 2 .. 255|0 1 2 ... 255|...|0 1 2 ... 255
    second = base.cuda().repeat(L)
    onebytwo = torch.stack([first, second], 1)  # [256*256, 2]

    # 3D input
    # 256*256*256   0 x65536|1 x65536|...|255 x65536
    third = base.cuda().unsqueeze(1).repeat(1, L * L).reshape(-1)
    onebytwo = onebytwo.repeat(L, 1)
    onebythree = torch.cat(
        [third.unsqueeze(1), onebytwo], 1)  # [256*256*256, 3]

    # 4D input
    fourth = base.cuda().unsqueeze(1).repeat(1, L * L * L).reshape(
        -1)  # 256*256*256*256   0 x16777216|1 x16777216|...|255 x16777216
    onebythree = onebythree.repeat(L, 1)
    # [256*256*256*256, 4]
    onebyfourth = torch.cat([fourth.unsqueeze(1), onebythree], 1)

    # Rearange input: [N, 4] -> [N, C=1, H=2, W=2]
    input_tensor = onebyfourth.unsqueeze(1).unsqueeze(
        1).reshape(-1, 1, 2, 2).float() / 255.0
    
    print(f"Input tensor shape: {input_tensor.shape}")
    print(f"Total number of samples: {input_tensor.shape[0]}")
    return input_tensor

def get_mode_input_tensor(input_tensor, mode):
    print(f"Applying input transformation for mode '{mode}'")
    if mode == "d":
        input_tensor_dil = torch.zeros(
            (input_tensor.shape[0], input_tensor.shape[1], 3, 3), dtype=input_tensor.dtype).to(input_tensor.device)
        input_tensor_dil[:, :, 0, 0] = input_tensor[:, :, 0, 0]
        input_tensor_dil[:, :, 0, 2] = input_tensor[:, :, 0, 1]
        input_tensor_dil[:, :, 2, 0] = input_tensor[:, :, 1, 0]
        input_tensor_dil[:, :, 2, 2] = input_tensor[:, :, 1, 1]
        input_tensor = input_tensor_dil
    elif mode == "y":
        input_tensor_dil = torch.zeros(
            (input_tensor.shape[0], input_tensor.shape[1], 3, 3), dtype=input_tensor.dtype).to(input_tensor.device)
        input_tensor_dil[:, :, 0, 0] = input_tensor[:, :, 0, 0]
        input_tensor_dil[:, :, 1, 1] = input_tensor[:, :, 0, 1]
        input_tensor_dil[:, :, 1, 2] = input_tensor[:, :, 1, 0]
        input_tensor_dil[:, :, 2, 1] = input_tensor[:, :, 1, 1]
        input_tensor = input_tensor_dil
    else:
        # more sampling modes can be implemented similarly
        raise ValueError("Mode {} not implemented.".format(mode))
    print(f"Shape after transformation: {input_tensor.shape}")
    return input_tensor

def compress_lut(opt, input_tensor, compression_method='pca'):
   
    print(f"Compressing LUT (2D), window size: d={opt.dw}, method: {compression_method}")
    base = torch.arange(0, 257, 2 ** opt.interval)  # 0-256
    base[-1] -= 1
    L = base.size(0)
    d = opt.dw
    diag = 2 * d + 1
    N = diag * L + (1 - diag ** 2) // 4
    print(f"Original input shape: {input_tensor.shape}")
    print(f"L={L}, d={d}, diag={diag}, N={N}")

    input_tensor = input_tensor.reshape(L * L, L, L, 1, 2, 2)
    index_i = torch.zeros((N,)).type(torch.int64)
    index_j = torch.zeros((N,)).type(torch.int64)
    cnt = 0
    ref2index = np.zeros((L, diag), dtype=np.int_) - 1
    for i in range(L):
        for j in range(L):
            if abs(i - j) <= d:
                index_i[cnt] = i
                index_j[cnt] = j
                ref2index[i, j - i] = cnt
                cnt += 1
    
    ref2index_path = os.path.join(opt.expDir, 'ref2index_{}{}i{}.npy'.format(opt.cd, opt.dw, opt.si))
    np.save(ref2index_path, ref2index)
    print(f"Saving ref2index to: {ref2index_path}")
    

    if compression_method == 'pca':
        print("Applying PCA compression to input data")

        original_shape = input_tensor.shape
        flat_data = input_tensor.reshape(-1, 4).cpu().numpy()
        

        pca = PCA(n_components=min(3, flat_data.shape[1]))
        scaler = StandardScaler()
        

        scaled_data = scaler.fit_transform(flat_data)
        

        pca_data = pca.fit_transform(scaled_data)
        reconstructed_data = pca.inverse_transform(pca_data)
        

        reconstructed_data = scaler.inverse_transform(reconstructed_data)
        

        reconstruction_error = np.mean((flat_data - reconstructed_data) ** 2)
        print(f"PCA reconstruction MSE: {reconstruction_error:.6f}")
        print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
        print(f"Total explained variance: {np.sum(pca.explained_variance_ratio_):.4f}")

        pca_model_path = os.path.join(opt.expDir, 'pca_model_2d.npz')
        np.savez(pca_model_path, 
                 components=pca.components_, 
                 mean=pca.mean_,
                 explained_variance=pca.explained_variance_,
                 explained_variance_ratio=pca.explained_variance_ratio_,
                 scaler_mean=scaler.mean_,
                 scaler_scale=scaler.scale_)
        print(f"PCA model saved to: {pca_model_path}")
        

        reconstructed_tensor = torch.from_numpy(reconstructed_data).float().to(input_tensor.device)
        reconstructed_tensor = reconstructed_tensor.reshape(original_shape)
        input_tensor = reconstructed_tensor
    
    index_compress = index_i * L + index_j
    compressed_input_tensor = input_tensor[index_compress, ...].reshape(-1, 1, 2, 2)
    print(f"Compressed shape: {compressed_input_tensor.shape}")
    print(f"Compression ratio: {input_tensor.shape[0] / compressed_input_tensor.shape[0]:.2f}x")
    return compressed_input_tensor


def compress_lut_xyz(opt, input_tensor, compression_method='pca'):
    
    print(f"Compressing LUT (3D), window size: d={opt.dw}, method: {compression_method}")
    base = torch.arange(0, 257, 2 ** opt.interval)  # 0-256
    base[-1] -= 1
    L = base.size(0)
    d = opt.dw
    diag = 2 * d + 1
    print(f"Original input shape: {input_tensor.shape}")
    print(f"L={L}, d={d}, diag={diag}")

    input_tensor = input_tensor.reshape(L * L * L, L, 1, 2, 2)
    ref_x = []
    ref_y = []
    ref_z = []
    cnt = 0
    ref2index = np.zeros((L, diag, diag), dtype=np.int_) - 1
    for x in range(L):
        for y in range(L):
            for z in range(L):
                if abs(x - y) <= d and abs(x - z) <= d:
                    ref_x.append(x)
                    ref_y.append(y)
                    ref_z.append(z)
                    ref2index[x, y - x, z - x] = cnt
                    cnt += 1
    
    print(f"3D compression: Found {cnt} valid points")
    ref2index_path = os.path.join(opt.expDir, 'ref2index_{}{}i{}.npy'.format(opt.cd, opt.dw, opt.si))
    np.save(ref2index_path, ref2index)
    print(f"Saving ref2index to: {ref2index_path}")
    
    
    if compression_method == 'pca':
        print("Applying PCA compression to input data")
        
        original_shape = input_tensor.shape
        flat_data = input_tensor.reshape(-1, 4).cpu().numpy()
        
        
        pca = PCA(n_components=min(3, flat_data.shape[1]))
        scaler = StandardScaler()
        
        
        scaled_data = scaler.fit_transform(flat_data)
        
       
        pca_data = pca.fit_transform(scaled_data)
        reconstructed_data = pca.inverse_transform(pca_data)
        
     
        reconstructed_data = scaler.inverse_transform(reconstructed_data)
        
       
        reconstruction_error = np.mean((flat_data - reconstructed_data) ** 2)
        print(f"PCA reconstruction MSE: {reconstruction_error:.6f}")
        print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
        print(f"Total explained variance: {np.sum(pca.explained_variance_ratio_):.4f}")
        
        
        pca_model_path = os.path.join(opt.expDir, 'pca_model_3d.npz')
        np.savez(pca_model_path, 
                 components=pca.components_, 
                 mean=pca.mean_,
                 explained_variance=pca.explained_variance_,
                 explained_variance_ratio=pca.explained_variance_ratio_,
                 scaler_mean=scaler.mean_,
                 scaler_scale=scaler.scale_)
        print(f"PCA model saved to: {pca_model_path}")
        
   
        reconstructed_tensor = torch.from_numpy(reconstructed_data).float().to(input_tensor.device)
        reconstructed_tensor = reconstructed_tensor.reshape(original_shape)
        input_tensor = reconstructed_tensor
    
    ref_x = torch.Tensor(ref_x).type(torch.int64)
    ref_y = torch.Tensor(ref_y).type(torch.int64)
    ref_z = torch.Tensor(ref_z).type(torch.int64)

    index_compress = ref_x * L * L + ref_y * L + ref_z
    compressed_input_tensor = input_tensor[index_compress, ...].reshape(-1, 1, 2, 2)
    print(f"Compressed shape: {compressed_input_tensor.shape}")
    print(f"Compression ratio: {input_tensor.shape[0] / compressed_input_tensor.shape[0]:.2f}x")
    return compressed_input_tensor

def compress_lut_xyzt(opt, input_tensor, compression_method='pca'):
    
    print(f"Compressing LUT (4D), window size: d={opt.dw}, method: {compression_method}")
    base = torch.arange(0, 257, 2 ** opt.interval)  # 0-256
    base[-1] -= 1
    L = base.size(0)
    d = opt.dw
    diag = 2 * d + 1
    print(f"Original input shape: {input_tensor.shape}")
    print(f"L={L}, d={d}, diag={diag}")

    input_tensor = input_tensor.reshape(L * L * L * L, 1, 2, 2)
    ref_x = []
    ref_y = []
    ref_z = []
    ref_t = []
    cnt = 0
    ref2index = np.zeros((L, diag, diag, diag), dtype=np.int_) - 1
    for x in range(L):
        for y in range(L):
            for z in range(L):
                for t in range(L):
                    if abs(x - y) <= d and abs(x - z) <= d and abs(x - t) <= d:
                        ref_x.append(x)
                        ref_y.append(y)
                        ref_z.append(z)
                        ref_t.append(t)
                        ref2index[x, y - x, z - x, t - x] = cnt
                        cnt += 1
    
    print(f"4D compression: Found {cnt} valid points")
    ref2index_path = os.path.join(opt.expDir, 'ref2index_{}{}i{}.npy'.format(opt.cd, opt.dw, opt.si))
    np.save(ref2index_path, ref2index)
    print(f"Saving ref2index to: {ref2index_path}")
    
   
    if compression_method == 'pca':
        print("Applying PCA compression to input data")
        
        original_shape = input_tensor.shape
        flat_data = input_tensor.reshape(-1, 4).cpu().numpy()
        
       
        pca = PCA(n_components=min(3, flat_data.shape[1]))
        scaler = StandardScaler()
        
        
        scaled_data = scaler.fit_transform(flat_data)
        
        
        pca_data = pca.fit_transform(scaled_data)
        reconstructed_data = pca.inverse_transform(pca_data)
        
        
        reconstructed_data = scaler.inverse_transform(reconstructed_data)
        
       
        reconstruction_error = np.mean((flat_data - reconstructed_data) ** 2)
        print(f"PCA reconstruction MSE: {reconstruction_error:.6f}")
        print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
        print(f"Total explained variance: {np.sum(pca.explained_variance_ratio_):.4f}")
        
        
        pca_model_path = os.path.join(opt.expDir, 'pca_model_4d.npz')
        np.savez(pca_model_path, 
                 components=pca.components_, 
                 mean=pca.mean_,
                 explained_variance=pca.explained_variance_,
                 explained_variance_ratio=pca.explained_variance_ratio_,
                 scaler_mean=scaler.mean_,
                 scaler_scale=scaler.scale_)
        print(f"PCA model saved to: {pca_model_path}")
        
       
        reconstructed_tensor = torch.from_numpy(reconstructed_data).float().to(input_tensor.device)
        reconstructed_tensor = reconstructed_tensor.reshape(original_shape)
        input_tensor = reconstructed_tensor
    
    ref_x = torch.Tensor(ref_x).type(torch.int64)
    ref_y = torch.Tensor(ref_y).type(torch.int64)
    ref_z = torch.Tensor(ref_z).type(torch.int64)
    ref_t = torch.Tensor(ref_t).type(torch.int64)

    index_compress = ref_x * L * L * L + ref_y * L * L + ref_z * L + ref_t
    compressed_input_tensor = input_tensor[index_compress, ...].reshape(-1, 1, 2, 2)
    print(f"Compressed shape: {compressed_input_tensor.shape}")
    print(f"Compression ratio: {input_tensor.shape[0] / compressed_input_tensor.shape[0]:.2f}x")
    return compressed_input_tensor


def compress_lut_larger_interval(opt, input_tensor):
   
    print(f"Compressing LUT with larger interval, si={opt.si}")
    base = torch.arange(0, 257, 2 ** opt.interval)  # 0-256
    base[-1] -= 1
    L = base.size(0)
    print(f"Original shape: {input_tensor.shape}")
    input_tensor = input_tensor.reshape(L, L, L, L, 1, 2, 2)

    if opt.si==5:
        k = 2
    elif opt.si==6:
        k = 4
    elif opt.si==7:
        k = 8
    else:
        raise ValueError(f"Unsupported si value: {opt.si}")
    
    print(f"Using downsampling factor k={k}")
    compressed_input_tensor = input_tensor[::k, ::k, ::k, ::k, ...].reshape(-1, 1, 2, 2)
    print(f"Compressed shape: {compressed_input_tensor.shape}")
    print(f"Compression ratio: {L**4 / compressed_input_tensor.shape[0]:.2f}x")
    return compressed_input_tensor


def save_lut(input_tensor, lut_path, s, mode, model_G):
    print(f"Starting to save LUT: {lut_path}")
    print(f"Input shape: {input_tensor.shape}, Stage: {s}, Mode: {mode}")
    
    # Split input to not over GPU memory
    B = input_tensor.size(0) // 100
    if B == 0:
        B = input_tensor.size(0)
        print(f"Small data volume, using single batch size: {B}")
    else:
        print(f"Batch processing, batch size: {B}, total 100 batches")
    
    outputs = []

    # Extract input-output pairs
    with torch.no_grad():
        model_G.eval()
        for b in range(100):
            if b == 99:
                batch_input = input_tensor[b * B:]
                if batch_input.shape[0] == 0:
                    continue
            else:
                batch_input = input_tensor[b * B:(b + 1) * B]
            
            if b % 20 == 0:
                print(f"  Processing batch {b+1}/100, shape: {batch_input.shape}")

            batch_output = getattr(model_G, "s{}_{}".format(str(s + 1), mode))(batch_input)

            results = torch.round(torch.tanh(batch_output) * 127).cpu().data.numpy().astype(np.int8)
            outputs += [results]

    results = np.concatenate(outputs, 0)
    results = results.reshape(input_tensor.size(0), -1)
    np.save(lut_path, results)
    print(f"? LUT saved successfully: {lut_path}")
    print(f"  LUT shape: {results.shape}, Data type: {results.dtype}")
    print(f"  Value range: [{results.min()}, {results.max()}]")


def compress_SPFLUT(opt):
    def save_SPFLUT_DFC(x, lut_path, module):
        print(f"  SPF-LUT DFC saving: {lut_path}")
        print(f"    Input shape: {x.shape}")
        
        # Split input to not over GPU memory
        B = x.size(0) // 100
        if B == 0:
            B = x.size(0)
            print(f"    Small data volume, using single batch size: {B}")
        else:
            print(f"    Batch processing, batch size: {B}, total 100 batches")
        
        outputs = []

        if isinstance(module, MuLUTConv):
            module=module.model

        # Extract input-output pairs
        with torch.no_grad():
            model_G.eval()
            for b in range(100):
                if b == 99:
                    batch_input = x[b * B:]
                    if batch_input.shape[0] == 0:
                        continue
                else:
                    batch_input = x[b * B:(b + 1) * B]
                
                if b % 20 == 0:
                    print(f"    Processing batch {b+1}/100, shape: {batch_input.shape}")

                batch_output = module(batch_input, prev_x=None)

                results = torch.round(torch.tanh(batch_output) * 127).cpu().data.numpy().astype(np.int8)
                outputs += [results]

        results = np.concatenate(outputs, 0)
        results = results.reshape(x.size(0), -1)
        np.save(lut_path, results)
        print(f"    ? LUT saved successfully: {lut_path}")
        print(f"      LUT shape: {results.shape}, Data type: {results.dtype}")

    def save_sampler_and_res(module, stage, mode, channel=0):
        print(f"  Saving Sampler and Residual - Stage {stage}, Channel {channel}, Mode {mode}")
        
        # Assuming the module to process is module.sampler. If module is the attention module itself, change the next line to sampler_module = module
        if hasattr(module, 'sampler'):
            sampler_module = module.sampler 
        else:
            sampler_module = module  # Try using module itself
        
        # Initialize weights variable
        weights = None

        if isinstance(sampler_module, SpatialAttentionWithChannelInteraction):
            # Use logger.info or print to output information
            print(f"Custom saving sampler weights for Attention Module: {sampler_module.__class__.__name__}")
            all_weights = []

            # 1. Collect all Conv2d weights and biases from the self.spatial_attention sequence
            for name, sub_module in sampler_module.spatial_attention.named_children():
                if isinstance(sub_module, nn.Conv2d):
                    # Collect weight
                    all_weights.append(sub_module.weight.detach().cpu().numpy().flatten())
                    # Collect bias
                    if sub_module.bias is not None:
                        all_weights.append(sub_module.bias.detach().cpu().numpy().flatten())
                    print(f"    Collected weights/bias from spatial_attention sub-module: {name}")

            # 2. Collect weights and biases of the self.channel_interaction convolution layer
            ci_module = sampler_module.channel_interaction
            all_weights.append(ci_module.weight.detach().cpu().numpy().flatten())
            if ci_module.bias is not None:
                all_weights.append(ci_module.bias.detach().cpu().numpy().flatten())
            print(f"    Collected weights/bias from channel_interaction")
            
            # Concatenate all collected weights into one large array
            if all_weights:
                weights = np.concatenate(all_weights)
                print(f"Combined attention sampler weights shape: {weights.shape}")
            else:
                raise ValueError("Error: No weights found in SpatialAttentionWithChannelInteraction for saving!")

      
        elif hasattr(sampler_module, 'sampler') and hasattr(sampler_module.sampler, 'weight'):
            # This is the original AutoSample logic, e.g.: weights = AutoSample_instance.sampler.weight...
            weights = sampler_module.sampler.weight.detach().cpu().numpy()
            print(f"Collected traditional sampler weights shape: {weights.shape}")
            
        else:
            # Raise error if module type is unknown or does not contain a Sampler
            raise AttributeError(f"Module {sampler_module.__class__.__name__} has no expected sampler attribute for saving!")

        # Save Sampler Weights
        sampler_path = os.path.join(opt.expDir, 'sampler_s{}c{}_{}.npy'.format(stage, channel, mode))
        np.save(sampler_path, weights)
        print(f"    ? Sampler weights saved to: {sampler_path}")
        print(f"      Weights shape: {weights.shape}")

        # Save residual - Check for existence of residual module
        try:
            if hasattr(module, 'model'):
                convunit = module.model
                if hasattr(convunit, 'residual'):
                    if hasattr(convunit.residual, 'weights'):
                        res = convunit.residual.weights.data.cpu().numpy()
                        res_path = os.path.join(opt.expDir, 'residual_s{}c{}_{}.npy'.format(stage, channel, mode))
                        np.save(res_path, res)
                        print(f"    ? Residual weights saved to: {res_path}")
                        print(f"      Residual shape: {res.shape}")
                    else:
                        print(f"    ? Residual module has no weights attribute")
                else:
                    print(f"    ? No residual module found")
            else:
                print(f"    ? Module has no 'model' attribute, cannot save residual")
        except Exception as e:
            print(f"    ? Error saving residual weights: {str(e)}")

    print("=" * 70)
    print("Starting to compress SPF-LUT Network")
    print("=" * 70)
    
    modes = [i for i in opt.modes]
    stages = opt.stages
    print(f"Modes: {modes}, Number of stages: {stages}")

    model = getattr(Model, 'SPF_LUT_net')
    print(f"Loading model class: {model.__name__}")

    model_G = model(nf=opt.nf, scale=opt.scale, modes=modes, stages=stages, sample_size=opt.sample_size).cuda()
    print(f"Model instance creation complete, number of parameters: {sum(p.numel() for p in model_G.parameters())}")

    model_path = os.path.join(opt.expDir, 'Model_{:06d}.pth'.format(opt.loadIter))
    print(f"Loading model weights: {model_path}")
    lm = torch.load(model_path)
    model_G.load_state_dict(lm, strict=True)
    print("? Model weights loaded successfully")

    input_tensor = get_input_tensor(opt)
    print(f"Total input tensor size: {input_tensor.shape}")
    
    compression_method = getattr(opt, 'compression_method', 'pca')
    print(f"Using compression method: {compression_method}")
    
    for mode in modes:
        print(f"\nProcessing mode: {mode}")
        print("-" * 50)
        
        if opt.cd == 'xyzt':
            print("Using 4D compression (xyzt)")
            input_tensor_c1 = compress_lut_xyzt(opt, input_tensor, compression_method)
        elif opt.cd == 'xyz':
            print("Using 3D compression (xyz)")
            input_tensor_c1 = compress_lut_xyz(opt, input_tensor, compression_method)
        elif opt.cd == 'xy':
            print("Using 2D compression (xy)")
            input_tensor_c1 = compress_lut(opt, input_tensor, compression_method)
        else:
            raise ValueError(f"Unsupported compression dimension: {opt.cd}")
        
        print(f"Compression method 1 complete, shape: {input_tensor_c1.shape}")
        
        input_tensor_c2 = compress_lut_larger_interval(opt, input_tensor)
        print(f"Compression method 2 complete, shape: {input_tensor_c2.shape}")

        print(f"\nProcessing conv1")
        module = model_G.convblock1.module_dict['DepthwiseBlock{}_{}'.format(0, mode)]
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress1.npy'.format(opt.lutName, 1, mode))
        save_SPFLUT_DFC(input_tensor_c1, lut_path, module)
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress2.npy'.format(opt.lutName, 1, mode))
        save_SPFLUT_DFC(input_tensor_c2, lut_path, module)
        save_sampler_and_res(module, 1, mode)

        print(f"\nProcessing conv2")
        module = model_G.convblock2.module_dict['DepthwiseBlock{}_{}'.format(0, mode)]
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress1.npy'.format(opt.lutName, 2, mode))
        save_SPFLUT_DFC(input_tensor_c1, lut_path, module)
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress2.npy'.format(opt.lutName, 2, mode))
        save_SPFLUT_DFC(input_tensor_c2, lut_path, module)
        save_sampler_and_res(module, 2, mode)

        print(f"\nProcessing conv3")
        module = model_G.convblock3.module_dict['DepthwiseBlock{}_{}'.format(0, mode)]
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress1.npy'.format(opt.lutName, 3, mode))
        save_SPFLUT_DFC(input_tensor_c1, lut_path, module)
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress2.npy'.format(opt.lutName, 3, mode))
        save_SPFLUT_DFC(input_tensor_c2, lut_path, module)
        save_sampler_and_res(module, 3, mode)

        print(f"\nProcessing conv4")
        module = model_G.convblock4.module_dict['DepthwiseBlock{}_{}'.format(0, mode)]
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress1.npy'.format(opt.lutName, 4, mode))
        save_SPFLUT_DFC(input_tensor_c1, lut_path, module)
        lut_path = os.path.join(opt.expDir, '{}_s{}c0_{}_compress2.npy'.format(opt.lutName, 4, mode))
        save_SPFLUT_DFC(input_tensor_c2, lut_path, module)
        save_sampler_and_res(module, 4, mode)

        print(f"\nProcessing conv6")
        for c in range(4):
            print(f"  Channel {c}")
            module = model_G.upblock.module_dict['DepthwiseBlock{}_{}'.format(c, mode)]
            lut_path = os.path.join(opt.expDir, '{}_s{}c{}_{}_compress1.npy'.format(opt.lutName, 6,c, mode))
            save_SPFLUT_DFC(input_tensor_c1, lut_path, module)
            lut_path = os.path.join(opt.expDir, '{}_s{}c{}_{}_compress2.npy'.format(opt.lutName, 6,c, mode))
            save_SPFLUT_DFC(input_tensor_c2, lut_path, module)
            save_sampler_and_res(module, 6, mode, c)

    print(f"\nProcessing conv5 (Channel Convolution)")
    input_tensor = input_tensor.reshape((-1,4,1,1))
    print(f"Reshaped input shape: {input_tensor.shape}")
    module = model_G.ChannelConv
    lut_path = os.path.join(opt.expDir, '{}_s{}_channel.npy'.format(opt.lutName, 5))
    save_SPFLUT_DFC(input_tensor, lut_path, module)
    
    print("\n" + "=" * 70)
    print("SPF-LUT Network Compression Complete!")
    print("=" * 70)


def compress_MuLUT(opt):
    print("=" * 70)
    print("Starting to compress MuLUT Network")
    print("=" * 70)
    
    modes = [i for i in opt.modes]
    stages = opt.stages
    print(f"Modes: {modes}, Number of stages: {stages}")

    model = getattr(Model, 'BaseSRNets')
    print(f"Loading model class: {model.__name__}")

    model_G = model(nf=opt.nf, modes=modes, stages=stages, scale=opt.scale).cuda()
    print(f"Model instance creation complete, number of parameters: {sum(p.numel() for p in model_G.parameters())}")

    model_path = os.path.join(opt.expDir, 'Model_{:06d}.pth'.format(opt.loadIter))
    print(f"Loading model weights: {model_path}")
    lm = torch.load(model_path)
    model_G.load_state_dict(lm, strict=True)
    print("? Model weights loaded successfully")

    compression_method = getattr(opt, 'compression_method', 'pca')
    print(f"Using compression method: {compression_method}")

    for s in range(stages):
        stage = s + 1
        print(f"\nProcessing stage {stage}/{stages}")
        print("-" * 40)

        for mode in modes:
            print(f"  Mode: {mode}")
            input_tensor = get_input_tensor(opt)
            
            if opt.cd == 'xyzt':
                print("    Using 4D compression (xyzt)")
                input_tensor_c1 = compress_lut_xyzt(opt, input_tensor, compression_method)
            elif opt.cd == 'xyz':
                print("    Using 3D compression (xyz)")
                input_tensor_c1 = compress_lut_xyz(opt, input_tensor, compression_method)
            elif opt.cd == 'xy':
                print("    Using 2D compression (xy)")
                input_tensor_c1 = compress_lut(opt, input_tensor, compression_method)
            else:
                raise ValueError(f"Unsupported compression dimension: {opt.cd}")

            input_tensor_c2 = compress_lut_larger_interval(opt, input_tensor)

            if mode != 's':
                print(f"    Applying mode transformation: {mode}")
                input_tensor_c1 = get_mode_input_tensor(input_tensor_c1, mode)
                input_tensor_c2 = get_mode_input_tensor(input_tensor_c2, mode)

            lut_path = os.path.join(opt.expDir, '{}_s{}_{}_compress1.npy'.format(opt.lutName, str(stage), mode))
            print(f"    Saving compressed 1 LUT: {lut_path}")
            save_lut(input_tensor_c1, lut_path, s, mode, model_G)

            lut_path = os.path.join(opt.expDir, '{}_s{}_{}_compress2.npy'.format(opt.lutName, str(stage), mode))
            print(f"    Saving compressed 2 LUT: {lut_path}")
            save_lut(input_tensor_c2, lut_path, s, mode, model_G)

    print("\n" + "=" * 70)
    print("MuLUT Network Compression Complete!")
    print("=" * 70)


if __name__ == "__main__":
    try:
        print("=" * 80)
        print("LUT Compression Script Started")
        print("=" * 80)
        
        opt_inst = TestOptions()
        opt = opt_inst.parse()
        
        if not hasattr(opt, 'compression_method'):
            opt.compression_method = 'pca' 
        
        print(f"\nConfiguration Parameters:")
        print(f"  Model Type: {opt.model}")
        print(f"  Experiment Directory: {opt.expDir}")
        print(f"  Load Iteration: {opt.loadIter}")
        print(f"  Scale Factor: {opt.scale}")
        print(f"  Number of Filters: {opt.nf}")
        print(f"  Compression Dim: {opt.cd}")
        print(f"  Window Size: {opt.dw}")
        print(f"  Interval: {opt.interval}")
        print(f"  si: {opt.si}")
        print(f"  Modes: {opt.modes}")
        print(f"  Number of stages: {opt.stages}")
        print(f"  Sample Size: {opt.sample_size}")
        print(f"  LUT Name: {opt.lutName}")
        print(f"  Compression Method: {opt.compression_method}")
        
        # CUDA Information
        print(f"\nCUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU Count: {torch.cuda.device_count()}")
            print(f"Current GPU: {torch.cuda.current_device()}")
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
            print(f"CUDA Version: {torch.version.cuda}")
        
        # Checking model file existence
        model_path = os.path.join(opt.expDir, 'Model_{:06d}.pth'.format(opt.loadIter))
        print(f"\nChecking model file: {model_path}")
        if os.path.exists(model_path):
            print("? Model file exists")
            file_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
            print(f"  File size: {file_size:.2f} MB")
        else:
            print("? Model file does not exist!")
            print("  Please check the following path:")
            print(f"    Experiment Directory: {opt.expDir}")
            print(f"    File Name: Model_{opt.loadIter:06d}.pth")
            exit(1)
        
        # Checking output directory existence
        if not os.path.exists(opt.expDir):
            print(f"? Output directory does not exist: {opt.expDir}")
            print("  Creating directory...")
            os.makedirs(opt.expDir, exist_ok=True)
            print(f"  ? Directory created successfully: {opt.expDir}")
        else:
            print(f"? Output directory exists: {opt.expDir}")
        
        print("\n" + "=" * 80)
        print("Starting compression process...")
        print("=" * 80)
        
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        
        if torch.cuda.is_available():
            start_time.record()
        
        if opt.model == 'SPF_LUT_net':
            compress_SPFLUT(opt)
        elif opt.model == 'BaseSRNets':
            compress_MuLUT(opt)
        else:
            raise ValueError(f"Unsupported model type: {opt.model}")
        
        if torch.cuda.is_available():
            end_time.record()
            torch.cuda.synchronize()
            elapsed_time = start_time.elapsed_time(end_time) / 1000.0  # convert to seconds
            print(f"\nTotal running time: {elapsed_time:.2f} seconds")
        
        print("\n" + "=" * 80)
        print("LUT Compression Script Execution Complete!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n? An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\n" + "=" * 80)
        print("Script execution failed!")
        print("=" * 80)