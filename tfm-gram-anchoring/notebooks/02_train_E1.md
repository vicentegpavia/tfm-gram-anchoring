# 02_train_E1 (Baseline)

```python
import os
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import SemSegEvaluator
from mask2former import add_maskformer2_config

OUTPUT_DIR = "/content/drive/MyDrive/tfm_runs/E1_baseline"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_cfg():
    cfg = get_cfg(); add_maskformer2_config(cfg)
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.DATASETS.TRAIN = ("ade20k_sem_seg_train",)
    cfg.DATASETS.TEST  = ("ade20k_sem_seg_val",)
    cfg.DATALOADER.NUM_WORKERS = 2

    cfg.MODEL.BACKBONE.NAME = "build_vit_backbone"
    cfg.MODEL.WEIGHTS = ""   # pesos si los tienes
    cfg.MODEL.SEM_SEG_HEAD.NAME = "Mask2FormerHead"
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 150

    cfg.SOLVER.IMS_PER_BATCH = 8
    cfg.SOLVER.BASE_LR = 1e-4
    cfg.SOLVER.MAX_ITER = 30000
    cfg.SOLVER.STEPS = []
    cfg.OUTPUT_DIR = OUTPUT_DIR
    cfg.SEED = 42
    return cfg

class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name):
        return SemSegEvaluator(dataset_name, output_dir=cfg.OUTPUT_DIR)

cfg = build_cfg()
trainer = Trainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()
```