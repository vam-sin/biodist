import lightning as L
import numpy as np
import torch.nn as nn
import torchmetrics
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from biod.models import model_getter

from .kd_losses import eucosine, fitnet, logits


class BaselineModule(L.LightningModule):
    def __init__(
        self, 
        model: nn.Module, 
        task_name: str, 
        lr: float = 1e-3, 
        num_classes: int = None,
        kd_loss_name: str = None,
        kd_projector: (int, int) = None,
        kd_loss_agg: str = "sum",
        kd_loss_alpha: int = None,
        kd_feats_postprocess: str = None
    ):
        super().__init__()

        self.model = model

        self.lr = lr

        # Task components
        self.task_name = task_name
        self.task_loss = self._loss_getter(task_name=task_name)

        # Knowledge Distillation components
        self.kd_loss_name = kd_loss_name
        if kd_loss_name:
            self.kd_loss_fn, self.kd_loss_type = self._kd_loss_getter(kd_loss_name)
            self.kd_projector = kd_projector
            self.kd_loss_agg = kd_loss_agg
            self.kd_feats_postprocess = kd_feats_postprocess

            if self.kd_projector:
                self.projector = nn.Linear(kd_projector[0], kd_projector[1])
            
            if self.kd_loss_agg == "convex":
                self.kd_loss_alpha = kd_loss_alpha

        # Initialize metrics
        self.train_metrics = torchmetrics.MetricCollection(
            self._metric_collection_getter(task_name=task_name, num_classes=num_classes),
            prefix="train_",
        )
        self.val_metrics = self.train_metrics.clone(prefix="val_")
        self.test_metrics = self.train_metrics.clone(prefix="test_")

    def forward(self, x):
        y_hat, y_logits, feats_stu = self.model(x) # applying activation fn on y_logits -> y_preds (for regression these are same but y_preds is squeezed)

        if hasattr(self, "projector"):
            feats_stu = self.projector(feats_stu)

        return y_hat, y_logits, feats_stu

    def training_step(self, batch, batch_idx):
        x, y = batch['seq'], batch['label']
        y_hat, y_logits, feats_stu = self(x)

        loss_dict = self._compute_loss(batch, y_hat, y_logits, feats_stu, stage='train')
        
        # Metric logging
        batch_values = self.train_metrics(y_hat, y)
        batch_values.update(loss_dict)
        self.log_dict(batch_values, on_step=True, on_epoch=False, sync_dist=True)

        return loss_dict['train_loss']
    
    def validation_step(self, batch, batch_idx):
        x, y = batch['seq'], batch['label']
        y_hat, y_logits, feats_stu = self(x)

        loss_dict = self._compute_loss(batch, y_hat, y_logits, feats_stu, stage='val')

        batch_values = self.val_metrics(y_hat, y)
        batch_values.update(loss_dict)
        self.log_dict(batch_values, on_step=False, on_epoch=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        x, y = batch['seq'], batch['label']
        y_hat, y_logits, feats_stu = self(x)

        loss_dict = self._compute_loss(batch, y_hat, y_logits, feats_stu, stage='test')
        
        batch_values = self.test_metrics(y_hat, y)
        batch_values.update(loss_dict)

        if self.task_name == "multiclass":
            y_hat = y_hat.argmax(1)

        # Return y label to log them with CollectTestPredictions
        return dict(
            loss=loss_dict['test_loss'],
            y_true=y,
            y_pred=y_hat
        )

    def on_train_epoch_end(self):
        self.train_metrics.reset()
    
    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute(), sync_dist=True)
        self.val_metrics.reset()

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute(), sync_dist=True)
        self.test_metrics.reset()
    
    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.lr)
        scheduler = ReduceLROnPlateau(optimizer, patience=5, factor=0.1)
    
        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val_loss"}

    def _compute_loss(self, batch, y_hat, y_logits, feats_stu, stage: str) -> dict[str, float]:
        loss_dict = {}
        if self.kd_loss_name:
            x, y = batch['seq'], batch['label']

            task_loss = self.task_loss(y_hat, y)

            if self.kd_loss_type == "repr":
                kd_loss = self.kd_loss_fn(feats_stu, batch['repr'])
            elif self.kd_loss_type == "logits":
                kd_loss = self.kd_loss_fn(y_logits, batch['logits'])
            else:
                raise ValueError(f'Distillation type {kd_loss} not supported.')
            
            if self.kd_loss_agg == "sum":
                agg_loss = task_loss + kd_loss
            elif self.kd_loss_agg == "convex":
                agg_loss = self.kd_loss_alpha*task_loss + (1-self.kd_loss_alpha)*kd_loss
            else:
                raise ValueError(f'Distillation aggregation type {kd_loss} not supported.')

            loss_dict[f'{stage}_task_loss'] = task_loss
            loss_dict[f'{stage}_kd_loss'] = kd_loss
            loss_dict[f'{stage}_loss'] = agg_loss
        else:
            x, y = batch['seq'], batch['label']

            loss_dict[f'{stage}_loss'] = self.task_loss(y_hat, y)

        return loss_dict
    
    def _loss_getter(self, task_name: str):
        if task_name == "multiclass":
            return nn.functional.cross_entropy
        elif task_name == "binary":
            binary_cross_entropy_with_logits
        elif task_name == "regression":
            return nn.functional.mse_loss
        else:
            raise ValueError("Task Unsupported")

    def _kd_loss_getter(self, loss_name: str):
        if loss_name == "fitnet":
            return fitnet, "repr"
        elif loss_name == "eucosine":
            return eucosine, "repr"
        elif loss_name == "logits":
            return logits, "logits"

    def _metric_collection_getter(self, task_name: str, num_classes: int = None):
        if task_name == "multiclass":
            return {
                "BAS": torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, average='weighted'),
                "WF1": torchmetrics.F1Score(task="multiclass", num_classes=num_classes, average='weighted'),
                "MCC": torchmetrics.MatthewsCorrCoef(task="multiclass", num_classes=num_classes)
            }
        elif task_name == "binary":
            return {
                "AS": torchmetrics.Accuracy(task='binary'),
                "F1": torchmetrics.F1Score(task='binary'),
                "MCC": torchmetrics.MatthewsCorrCoef(task='binary')
            }
        elif task_name == "regression":
            return {
                "R2": torchmetrics.R2Score(),
                "MSE": torchmetrics.MeanSquaredError(),
                "PCC": torchmetrics.PearsonCorrCoef(),
            }
        else:
            raise ValueError("Task Unsupported")