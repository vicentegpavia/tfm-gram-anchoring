# 03_train_E2 (GA-lite)

```python
from src.losses.gram_lite import GramLite

# Dentro del bucle de entrenamiento o del hook:
# 1) Obtén tokens student/teacher (p.ej., del decoder y un buffer del backbone).
# 2) L_total = L_mask2former + wG * GramLite()(student_tokens, teacher_tokens)
# 3) Aplica warm-up de wG (0→0.1 en ~5 épocas).
```