# 01_data_ade20k (Colab)

```python
import os
from google.colab import drive
drive.mount('/content/drive')

ADE_ROOT = "/content/drive/MyDrive/datasets/ADE20K"

from src.datasets.register_ade20k import register_ade20k
register_ade20k(ADE_ROOT, mode="native")  # o "manual"
```

Comprueba que hay imágenes y máscaras emparejadas antes de entrenar.