import torch
import numpy as np
from PIL import Image
import sys
import os

# --- Import your dependency files (ensure the path is set correctly) ---
# ?? Ensure '../' points to the project root directory to find common/option.py and model.py
sys.path.insert(0, "../") 
try:
    import model as Model  # Your network structure file
    from common.option import TrainOptions # Your configuration parameters file
except ImportError as e:
    print(f"Fatal Error: Unable to import dependency files. Please check if sys.path and model.py/common/option.py exist.")
    print(e)
    sys.exit(1)
# --------------------------------------------

# --- User-provided parameters ---
MODEL_PATH = '/home/ubuntu/zhouxinyu/LUT/AutoLUT/models/spf_lut_autolut_full_attn_new/Model_200000.pth'
LR_IMAGE_PATH = '/home/ubuntu/data/SRBenchmark/Set5/LR_bicubic/X4/img_001x4.png'

# --- Default test coordinates (please modify according to the pixel point you think is problematic) ---
TEST_LR_X = 10  # Selected LR pixel X coordinate
TEST_LR_Y = 10  # Selected LR pixel Y coordinate
# --------------------

def load_image_to_tensor(image_path):
    """Load and preprocess LR image to PyTorch Tensor (HWC -> BCHW)."""
    try:
        img_lr = Image.open(image_path).convert('RGB')
        img_lr_np = np.array(img_lr).astype(np.float32) / 255.0
        # HWC -> CHW -> BCHW (1, C, H, W)
        img_lr_tensor = torch.from_numpy(img_lr_np).permute(2, 0, 1).unsqueeze(0)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        img_lr_tensor = img_lr_tensor.to(device)
            
        print(f"Loaded LR Image: {img_lr_tensor.shape} on {device}")
        return img_lr_tensor
    except Exception as e:
        print(f"Error loading image: {e}")
        sys.exit(1)

def get_ground_truth_vhr():
    # 1. Load training configuration parameters
    try:
        opt = TrainOptions().parse() 
        scale = opt.scale
    except Exception:
        # If TrainOptions is not available, infer scale=4 from filename
        print("Warning: Failed to load TrainOptions. Assuming scale=4 from filename.")
        class MockOpt:
            scale = 4
        opt = MockOpt()
        scale = 4

    test_hr_x, test_hr_y = TEST_LR_X * scale, TEST_LR_Y * scale
    
    print(f"Scale: {scale}. LR Point ({TEST_LR_X}, {TEST_LR_Y}) -> HR Point ({test_hr_x}, {test_hr_y})")

    # 2. Load complete network model (Model_G)
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        return

    # ?? Must ensure that the parameters of Model.Generator are consistent with those during training in 1_train_model.py
    model_G = Model.Generator(opt) 
    model_G.load_state_dict(torch.load(MODEL_PATH, map_location='cpu')) # Use map_location to ensure loading compatibility
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_G.to(device)
    model_G.eval()

    # 3. Prepare input data
    I_LR = load_image_to_tensor(LR_IMAGE_PATH)
    
    # 4. Run inference
    with torch.no_grad():
        # 'test' mode for inference
        V_HR_full_output = model_G(I_LR, 'test') 

    # 5. Extract ground truth (V_HR)
    # Extract all channel values at HR coordinates (test_hr_y, test_hr_x)
    # PyTorch index order is (B, C, Y, X)
    V_HR_tensor = V_HR_full_output[0, :, test_hr_y, test_hr_x]
    
    # Convert to NumPy array (normalized to [0, 1])
    V_HR = V_HR_tensor.cpu().numpy()
    
    print("\n" + "=" * 60)
    print("? Ground Truth (V_HR) successfully obtained!")
    print(f"   HR coordinates: ({test_hr_x}, {test_hr_y})")
    print(f"   V_HR (Target Value - RGB): {V_HR}")
    print("=" * 60)
    
    # Ensure V_HR is a floating-point array
    return V_HR

if __name__ == '__main__':
    V_HR_TARGET = get_ground_truth_vhr()
    print(f"\nPlease use this NumPy array (V_HR_TARGET) as a reference value and proceed with the next step of LUT debugging.")