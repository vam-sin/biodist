from lightning.pytorch.callbacks import Callback
import numpy as np 
import pandas as pd

class CollectTestPredictions(Callback):
    def __init__(self, fpath: str):
        super().__init__()
        self.fpath = fpath

    def on_test_start(self, trainer, pl_module):
        self.agg_test = dict(y_pred=[], y_true=[])
    
    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.agg_test['y_pred'].append(outputs['y_pred'].cpu().numpy())
        self.agg_test['y_true'].append(outputs['y_true'].cpu().numpy())

    def on_test_end(self, trainer, pl_module):
        y_preds = np.concatenate(self.agg_test['y_pred'])
        y_trues = np.concatenate(self.agg_test['y_true'])

        df = pd.DataFrame.from_dict(dict(y_pred=y_preds, y_true=y_trues))
        df.to_csv(self.fpath)