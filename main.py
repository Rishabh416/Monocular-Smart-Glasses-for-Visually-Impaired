from PIL import Image
import torch
import depth_pro
import cv2  
import numpy as np  
from audio import DepthSonifier

# Load model
print("load model")
model, transform = depth_pro.create_model_and_transforms()
model.eval()

# Move model to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f"using device: {device}")

# Initialize camera
cap = cv2.VideoCapture(0)

sonifier = DepthSonifier(sweep_duration=3.0, grid_size=(20, 25))

print("starting loop - press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Preprocess (OpenCV uses BGR, model expects RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)
    image_tensor = transform(image)
    
    if isinstance(image_tensor, np.ndarray):
        image_tensor = torch.from_numpy(image_tensor)
    
    # Move to GPU and run inference
    image_tensor = torch.as_tensor(image_tensor).to(device)
    
    with torch.no_grad():  # Recommended for inference
        prediction = model.infer(image_tensor, f_px=None)
        depth = prediction["depth"]
    
    # Move back to CPU and convert to numpy
    depth_map = depth.squeeze().detach().cpu().numpy()

    sonifier.sonify_depth_map(depth_map, max_depth=5.0)
    
    # Normalize for visualization (actual depth values in meters -> 0-255)
    depth_min, depth_max = depth_map.min(), depth_map.max()
    depth_norm = ((depth_map - depth_min) / (depth_max - depth_min) * 255).astype(np.uint8)
    
    # Apply colormap (COLORMAP_JET or COLORMAP_INFERNO etc.)
    depth_colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
    
    # Resize depth to match frame for side-by-side view
    depth_colored = cv2.resize(depth_colored, (frame.shape[1], frame.shape[0]))
    
    # Combine original and depth side by side
    combined = np.hstack((frame, depth_colored))
    
    # Show with OpenCV (no matplotlib threading issues)
    cv2.imshow('Left: Camera | Right: Depth (press q to quit)', combined)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()