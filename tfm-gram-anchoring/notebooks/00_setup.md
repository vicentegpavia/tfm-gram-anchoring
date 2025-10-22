# 00_setup (Colab)

```python
# --- Comprobación GPU
import torch, platform, subprocess, sys
print("Python:", sys.version)
print("CUDA disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# --- Instalar dependencias clave
!pip -q install -U "torch==2.1.*" "torchvision==0.16.*" --extra-index-url https://download.pytorch.org/whl/cu118
!pip -q install -U fvcore iopath timm==0.9.12 einops matplotlib tqdm opencv-python pycocotools

# Detectron2 (git)
!pip -q install 'git+https://github.com/facebookresearch/detectron2.git'

# Mask2Former
!git clone -q https://github.com/facebookresearch/Mask2Former.git
%cd Mask2Former
!pip -q install -r requirements.txt
!python setup.py -q build develop
%cd /

# --- Montar Google Drive
from google.colab import drive
drive.mount('/content/drive')

# --- Clonar tu repo
!git clone https://github.com/<tu_usuario>/tfm-gram-anchoring.git
%cd tfm-gram-anchoring
```