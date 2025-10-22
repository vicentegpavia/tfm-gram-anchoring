"""Registro de ADE20K para Detectron2: nativo o manual.

Uso (Colab):
    from src.datasets.register_ade20k import register_ade20k
    register_ade20k(ADE_ROOT, mode="native")  # o mode="manual"
"""
import os, glob
from typing import List, Dict
from detectron2.data import DatasetCatalog, MetadataCatalog

def _get_sem_seg_dicts(img_dir: str, ann_dir: str) -> List[Dict]:
    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg"))) +                 sorted(glob.glob(os.path.join(img_dir, "*.png")))
    dataset_dicts = []
    for img_p in img_paths:
        file = os.path.basename(img_p).rsplit('.', 1)[0]
        ann_p = os.path.join(ann_dir, file + ".png")
        if not os.path.exists(ann_p):
            continue
        record = {
            "file_name": img_p,
            "sem_seg_file_name": ann_p,
            "height": None,
            "width": None,
        }
        dataset_dicts.append(record)
    return dataset_dicts

def _register_manual(name: str, img_root: str, ann_root: str):
    DatasetCatalog.register(name, lambda: _get_sem_seg_dicts(img_root, ann_root))
    MetadataCatalog.get(name).stuff_classes = [str(i) for i in range(150)]

def register_ade20k(ADE_ROOT: str, mode: str = "native"):
    train_img = os.path.join(ADE_ROOT, "images", "training")
    train_ann = os.path.join(ADE_ROOT, "annotations", "training")
    val_img   = os.path.join(ADE_ROOT, "images", "validation")
    val_ann   = os.path.join(ADE_ROOT, "annotations", "validation")

    if mode == "native":
        try:
            from detectron2.data.datasets import register_ade20k_sem_seg
            register_ade20k_sem_seg("ade20k_sem_seg_train", train_img, train_ann, None)
            register_ade20k_sem_seg("ade20k_sem_seg_val",   val_img,   val_ann,   None)
        except Exception as e:
            print("[WARN] Registro nativo falló, usando modo manual. Error:", e)
            _register_manual("ade20k_sem_seg_train", train_img, train_ann)
            _register_manual("ade20k_sem_seg_val",   val_img,   val_ann)
    else:
        _register_manual("ade20k_sem_seg_train", train_img, train_ann)
        _register_manual("ade20k_sem_seg_val",   val_img,   val_ann)
    print("[OK] ADE20K registrado.")