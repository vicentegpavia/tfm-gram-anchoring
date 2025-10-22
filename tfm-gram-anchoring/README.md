# tfm-gram-anchoring

Flujo reproducible para el TFM: **DINOv3 (congelado) + Mask2Former + GA-lite** sobre ADE20K.

## Estructura
```
tfm-gram-anchoring/
├─ README.md
├─ .gitignore
├─ env/
│  └─ colab_requirements.txt
├─ src/
│  ├─ datasets/
│  │  └─ register_ade20k.py
│  ├─ losses/
│  │  └─ gram_lite.py
│  └─ __init__.py
├─ notebooks/           # crea aquí 00_setup, 01_data, 02_train_E1, 03_train_E2, 04_eval (en Colab)
├─ data/                # (se gestiona desde Drive)
├─ models/checkpoints/  # (se guarda en Drive)
├─ logs/tensorboard/    # (se guarda en Drive)
└─ figures/             # cualitativos para la memoria
```

## Orden de ejecución (Colab)
1. **00_setup**: instala dependencias, monta Drive, clona este repo.
2. **01_data_ade20k**: descarga/coloca ADE20K y registra el dataset.
3. **02_train_E1**: baseline Mask2Former con backbone congelado.
4. **03_train_E2**: igual que E1 + pérdida **GA-lite**.
5. **04_eval**: mIoU, PA y figuras cualitativas (E1 vs E2).

## Rutas esperadas
- `ADE_ROOT = /content/drive/MyDrive/datasets/ADE20K` con subcarpetas `images/{training,validation}` y `annotations/{training,validation}`.
- *Checkpoints* y *logs* en `/content/drive/MyDrive/tfm_runs/`.

## Licencias / créditos
- Detectron2 y Mask2Former (Facebook Research).
- ADE20K (MIT / Bolei Zhou et al.).