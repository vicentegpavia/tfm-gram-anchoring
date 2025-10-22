# 04_eval (mIoU, PA y cualitativos)

```python
from detectron2.evaluation import SemSegEvaluator, inference_on_dataset
from detectron2.data import build_sem_seg_test_loader

evaluator = SemSegEvaluator("ade20k_sem_seg_val", output_dir="/content/drive/MyDrive/tfm_runs/E1_baseline")
val_loader = build_sem_seg_test_loader(cfg, "ade20k_sem_seg_val")
print(inference_on_dataset(trainer.model, val_loader, evaluator))
```