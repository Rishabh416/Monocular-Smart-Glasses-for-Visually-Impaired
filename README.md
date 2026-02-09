# Smart Glasses for the Visually Impaired - Monocular

**Transform monocular camera input into real-time spatial audio guidance for visually impaired users.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 Overview

This project leverages Apple's open-source **Depth Pro** model to estimate monocular metric depth from a single camera feed in real-time. The depth information is then converted into **sweeping spatial audio** (sonification) that provides intuitive distance cues to guide visually impaired users as they navigate their environment.

### Key Insight
Instead of relying solely on visual displays, depth information is encoded into spatial audio using:
- **Horizontal panning** for left-right positioning
- **Frequency modulation** for distance perception
- **Amplitude variation** for depth intensity
- **Continuous sweeping** for a coherent auditory representation

---

## ✨ Features

- **Real-time Depth Estimation**: Uses Apple's Depth Pro model for accurate monocular depth prediction
- **Spatial Audio Sonification**: Converts depth maps into intuitive audio cues for navigation
- **GPU Optimized**: CUDA support for fast inference on NVIDIA GPUs
- **Live Camera Integration**: Direct webcam input processing
- **Configurable Audio Parameters**: Adjustable sweep duration, grid resolution, and frequency mapping
- **Envelope Smoothing**: Low-pass filtering and fade in/out to reduce audio artifacts

---

## 🚀 Getting Started

### Prerequisites

- **Python**: 3.9 or higher
- **GPU** (recommended): NVIDIA GPU with CUDA support for real-time performance
- **Camera**: USB webcam or integrated camera
- **Audio Output**: Speaker or headphones for spatial audio feedback

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Smart\ Glasses\ for\ Visually\ Impaired\ -\ Monocular
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   Install via the project's pyproject.toml:
   ```bash
   pip install -e .
   ```

4. **Download the Depth Pro model** (if not already present)
   ```bash
   bash get_pretrained_models.sh
   ```
   This will download the pre-trained `depth_pro.pt` model to the `checkpoints/` directory.

---

## 📖 Usage

### Basic Setup

The main entry point is [main.py](main.py), which demonstrates the full pipeline:

```python
from PIL import Image
import torch
import depth_pro
from audio import DepthSonifier

# Load the Depth Pro model
model, transform = depth_pro.create_model_and_transforms()
model.eval()

# Move to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Initialize the audio sonifier
sonifier = DepthSonifier(sweep_duration=3.0, grid_size=(20, 25))
```

### Real-Time Camera Processing

Run the real-time depth estimation and audio processing pipeline:

```bash
python main.py
```

This will:
1. Capture frames from your default camera (webcam)
2. Estimate depth using the Depth Pro model
3. Sonify the depth map into spatial audio
4. Display the depth map visualization
5. Play audio through your speakers/headphones

**Controls**:
- Press **`q`** to quit the application

### Adjusting Audio Parameters

Customize the audio experience in [audio.py](audio.py):

```python
sonifier = DepthSonifier(
    sweep_duration=3.0,      # Duration of sweep in seconds (default: 1.0)
    grid_size=(20, 25),      # (rows, cols) for depth grid sampling
    sample_rate=44100,       # Audio sample rate in Hz
)
```

#### Key Audio Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `sweep_duration` | 1.0 | Duration of one complete audio sweep in seconds |
| `grid_rows` | 15 | Number of vertical segments for depth sampling |
| `grid_cols` | 20 | Number of horizontal segments (affects panning) |
| `base_freq` | 220 Hz | Base frequency for lowest depth values |
| `max_freq` | 880 Hz | Maximum frequency for closest depth values |

---


## 🔧 How It Works

### Depth Estimation Pipeline
1. **Input**: Camera frame (RGB image)
2. **Preprocessing**: Resize and normalize for model input
3. **Model Inference**: Pass through Depth Pro networks (ViT encoders + decoder)
4. **Output**: Metric depth map (depth values in meters)

### Audio Sonification Pipeline
1. **Depth Grid Sampling**: Divide depth map into configurable grid cells
2. **Frequency Mapping**: Map depth values to audio frequencies (closer = higher frequency)
3. **Spatial Panning**: Map horizontal position to left-right stereo channels
4. **Amplitude Modulation**: Inverse depth relationship for loudness perception
5. **Envelope Processing**: Apply smoothing and low-pass filtering to reduce artifacts
6. **Continuous Sweep**: Temporally sweep through columns to create flowing audio

---

## 📊 Model Details

**Depth Pro** is Apple's state-of-the-art monocular depth estimation model:
- **Architecture**: Vision Transformer (ViT) based encoder-decoder
- **Training**: Trained on diverse indoor and outdoor scenes
- **Output Resolution**: Up to 4K monocular depth maps
- **Inference Speed**: <1 second per frame on modern GPUs

For more details, see the [official Depth Pro repository](https://github.com/apple/ml-depth-pro).

---

## 🤝 Contributing

Contributions are welcome! To contribute:

### Areas for Contribution
- Ray-traced audio for more perceptive understanding of environment and materials
- Allow for better passthrough audio to prevent blocking out sounds from natural environment (honking car, road works, conversations and people)
- Testing and validation in open environments
- Hardware integration (smart glasses, AR devices)
---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

**Note**: The Depth Pro model weights from Apple may have their own licensing terms. Please refer to the [official Depth Pro repository](https://github.com/apple/ml-depth-pro) for details.

---

## 👤 Acknowledgments

- **Apple ML Research**: For open-sourcing the Depth Pro model

---

## 📞 Support

For issues, questions, or suggestions:
- **Open an Issue**: Use the GitHub issue tracker
- **Discussions**: Join community discussions for feature requests
- **Documentation**: Refer to inline code comments for implementation details

---