# %%
import argparse
import warnings
from collections import namedtuple

import lightning as L
import numpy as np
import pandas as pd
import torch
from multimolecule import (RnaFmForSequencePrediction,
                           RnaMsmForSequencePrediction, RnaTokenizer,
                           UtrLmForSequencePrediction)
from torch.utils.data import Dataset
from torchmetrics import (Accuracy, F1Score, MatthewsCorrCoef,
                          MeanSquaredError, PearsonCorrCoef, R2Score)

warnings.filterwarnings("ignore")

# %%
L.seed_everything(42)

# %%

parser = argparse.ArgumentParser(description='RNA FM Predictions')
parser.add_argument('--finetuned', type=int, default=1, help='0 = no finetuned, 1 = finetuned')
parser.add_argument('--fm', type=str, default='rnafm', help='rnafm, utrlmteel, utrlmmrl, rnamsm')
parser.add_argument('--task', type=str, default='ncRNA', help='MRL, APA, PRS_ON, PRS_OFF, PRS_ON_OFF, ncRNA, Modif')
parser.add_argument('--ds_set', type=str, default='test', help='train, test, val')
args = parser.parse_args()

finetuned = args.finetuned  # 0 = no finetuned, 1 = finetuned
fm = args.fm  # rnafm, utrlmteel
task = args.task  # MRL, APA, PRS_ON, PRS_OFF, PRS_ON_OFF, ncRNA, Modif
ds_set = args.ds_set  # train, test, val

# %%
model_lr = 1e-4
model_max_epochs = 100
model_bs = 1
nt_onehot = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
task_type = {'MRL': 'regression', 'APA': 'regression', 'PRS_ON': 'regression', 'PRS_OFF': 'regression', 'PRS_ON_OFF': 'regression', 'ncRNA': 'multiclass'}
task_labels = {'MRL': 1, 'APA': 1, 'PRS_ON': 1, 'PRS_OFF': 1, 'PRS_ON_OFF': 1, 'ncRNA': 13}
data_folder = 'data/'
output_file_name = 'fm_results/PREDS_' + str(task) + '_' + str(fm) + '_' + str(ds_set) + '_' + str(finetuned) + '.txt'
output_file = open(output_file_name, 'w')

# %%
def trim_to_multiple_of_3(seq):
    length = len(seq)
    trim_length = length - (length % 3)
    return seq[:trim_length]

class DatasetFromPandas(Dataset):
    def __init__(self, df, y_col):
        self.df = df
        self.counts = list(self.df[y_col])
        self.sequences = list(self.df['seq'])
        self.modif_clas_dict = {}

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        X = str(self.sequences[idx])
        
        y = float(self.counts[idx])
        y = np.array([y])
        y = torch.from_numpy(y)

        return X, y

Output = namedtuple("Output", ["logits", "loss"])

class DummySequenceHead(torch.nn.Module):
    def forward(self, x, y):
        logits = x
        loss = y
        return Output(logits, loss)

outputs = []

class OGFM(L.LightningModule):
    def __init__(self, lr, num_epochs, log_repr):
        super().__init__()

        self.device_attr = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if fm == 'rnafm':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/rnafm")
            self.model = RnaFmForSequencePrediction.from_pretrained("multimolecule/rnafm", problem_type=task_type[task], num_labels=task_labels[task])
        elif fm == 'rnamsm':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/rnamsm")
            self.model = RnaMsmForSequencePrediction.from_pretrained("multimolecule/rnamsm", problem_type=task_type[task], num_labels=task_labels[task])
        elif fm == 'utrlmteel':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/utrlm-te_el")
            self.model = UtrLmForSequencePrediction.from_pretrained("multimolecule/utrlm-te_el", problem_type=task_type[task], num_labels=task_labels[task])
        elif fm == 'utrlmmrl':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/utrlm-mrl")
            self.model = UtrLmForSequencePrediction.from_pretrained("multimolecule/utrlm-mrl", problem_type=task_type[task], num_labels=task_labels[task])
        
        self.model.to(self.device_attr)
        # retraining the model
        self.model.train()
        
        self.lr = lr
        self.num_epochs = num_epochs
        
        self.validation_y_true = []
        self.validation_y_pred = []
        self.test_y_true = []
        self.test_y_pred = []
        self.relu_act = torch.nn.ReLU()
        self.log_repr = log_repr

    def forward(self, input, label):
        output = self.model(**input, labels=label)
        return output

    def _get_loss(self, batch):
        # get features and labels
        x, y = batch
        y = y.to(self.device_attr).float()

        input = self.tokenizer(x, return_tensors="pt", padding=True).to(self.device_attr)

        # pass through model
        output = self.forward(input, y)

        return output.loss, output.logits, y

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        # cosine annealing scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.num_epochs, eta_min=1e-6)
        
        return [optimizer], [scheduler]
    
class NewFM(L.LightningModule):
    def __init__(self, lr, num_epochs, kd_model_logits, kd_model_repr):
        super().__init__()

        self.device_attr = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if fm == 'rnafm':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/rnafm")
        elif fm == 'rnamsm':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/rnamsm")
        elif fm == 'utrlmteel':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/utrlm-te_el")
        elif fm == 'utrlmmrl':
            self.tokenizer = RnaTokenizer.from_pretrained("multimolecule/utrlm-mrl")

        self.kd_model_logits = kd_model_logits
        self.kd_model_repr = kd_model_repr

        self.kd_model_logits.to(self.device_attr)
        self.kd_model_repr.to(self.device_attr)

        self.kd_model_repr.model.sequence_head = DummySequenceHead()
        
        self.lr = lr
        self.num_epochs = num_epochs
        
        self.validation_y_true = []
        self.validation_y_pred = []
        self.test_y_true = []
        self.test_y_pred = []
        self.relu_act = torch.nn.ReLU()
        self.out_repr = []
        self.out_logits = []

        # metrics 
        if task in ['ncRNA', 'Modif']:
            self.accuracy_metric = Accuracy(task='multiclass', num_classes=task_labels[task], average='weighted').to(self.device_attr)
            self.f1_metric = F1Score(task='multiclass', num_classes=task_labels[task], average='weighted').to(self.device_attr)
            self.mcc_metric = MatthewsCorrCoef(num_classes=task_labels[task], task='multiclass').to(self.device_attr)
        else:
            self.r2_metric = R2Score().to(self.device_attr)
            self.mse_metric = MeanSquaredError().to(self.device_attr)
            self.pcc_metric = PearsonCorrCoef().to(self.device_attr)

    def forward(self, input, label):
        output_l = self.kd_model_logits(input, label)
        output_r = self.kd_model_repr(input, label)
        return output_l, output_r

    def _get_loss(self, batch):
        # get features and labels
        x, y = batch
        y = y.to(self.device_attr).float()

        input = self.tokenizer(x, return_tensors="pt").to(self.device_attr)

        # pass through model
        output_l, output_r = self.forward(input, y)

        return output_l.loss, output_l.logits, output_r['logits']['last_hidden_state'][:, 0, :], y

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
        monitor = 'val/loss'
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': monitor,
                'interval': 'epoch',
                'frequency': 1,
            },
        }
    
    def test_step(self, batch):
        loss, y_pred_test, y_pred_repr, y_true_test = self._get_loss(batch)
        
        if task_type[task] == 'regression':
            for x in y_pred_test:
                self.test_y_pred.append(x.item())
                self.out_logits.append(x.item())
            for x in y_true_test:
                self.test_y_true.append(x.item())
        else:
            for x in y_pred_test:
                self.test_y_pred.append(x.cpu().numpy())
                self.out_logits.append(x.cpu().numpy())
            for x in y_true_test:
                self.test_y_true.append(x.cpu().numpy())

        for x in y_pred_repr:
            self.out_repr.append(x.cpu().numpy())

        self.log('test/loss', loss, batch_size=1)

        return loss
    
    def on_test_epoch_end(self):
        # Save the predictions to a file
        out_logits = np.array(self.out_logits)
        out_repr = np.array(self.out_repr)

        print("Saving predictions to file...")
        print("shape of out_logits: ", out_logits.shape)
        print("shape of out_repr: ", out_repr.shape)

        np.savez_compressed(f'fm_preds/{task}/{str(fm)}_{ds_set}_{str(finetuned)}.npz', out_logits=out_logits, out_repr=out_repr)

        if task_type[task] == 'regression':
            self.test_y_true = np.array(self.test_y_true)
            self.test_y_pred = np.array(self.test_y_pred)
            r2_perf = self.r2_metric(torch.from_numpy(self.test_y_true).to(self.device_attr), torch.from_numpy(self.test_y_pred).to(self.device_attr))
            pcc_2 = self.pcc_metric(torch.from_numpy(self.test_y_true).to(self.device_attr), torch.from_numpy(self.test_y_pred).to(self.device_attr))
            mse_val = self.mse_metric(torch.from_numpy(self.test_y_true).to(self.device_attr), torch.from_numpy(self.test_y_pred).to(self.device_attr))
            self.test_y_true = []
            self.test_y_pred = []

            output_file.write("Test r2: " + str(r2_perf) + "\n")
            output_file.flush()
            output_file.write("Test PCC: " + str(pcc_2) + "\n")
            output_file.flush()
            output_file.write("Test MSE: " + str(mse_val) + "\n")
            output_file.flush()

            self.log('test/r2', r2_perf, batch_size=1)
            self.log('test/pcc', pcc_2, batch_size=1)
            self.log('test/mse', mse_val, batch_size=1)
            print("Testing R2: ", r2_perf)
            print("Test PCC: ", pcc_2)
            print("Test MSE: ", mse_val)

            return r2_perf
        else:
            self.test_y_true = np.array(self.test_y_true)
            self.test_y_pred = np.array(self.test_y_pred)
            self.test_y_pred = np.reshape(self.test_y_pred, (len(self.test_y_true), task_labels[task]))

            self.test_y_pred = np.argmax(np.array(self.test_y_pred), axis=1)

            f1_perf = self.f1_metric(torch.from_numpy(self.test_y_true).to(self.device_attr), torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test WF1: " + str(f1_perf) + "\n")
            output_file.flush()
            test_acc = self.accuracy_metric(torch.from_numpy(self.test_y_true).to(self.device_attr), torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test BAS: " + str(test_acc) + "\n")
            output_file.flush()
            mcc_test = self.mcc_metric(torch.from_numpy(self.test_y_true).to(self.device_attr), torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test MCC: " + str(mcc_test))
            output_file.flush()

            self.log('test/f1', f1_perf, batch_size=1)
            self.log('test/acc', test_acc)
            self.log('test/mcc', mcc_test)
            print("Test WF1: ", f1_perf)
            print("Test BAS: ", test_acc)
            print("Test MCC: ", mcc_test)

            # reset the lists for the next epoch
            self.test_y_true = []
            self.test_y_pred = []

            return f1_perf
    
def trainFM(num_epochs, lr, save_loc, train_loader, test_loader, val_loader):
    # Create a PyTorch Lightning trainer with the generation callback
    trainer = L.Trainer(
        default_root_dir=save_loc,
        accelerator="auto",
        devices=1,
        max_epochs=num_epochs,
        accumulate_grad_batches=1,
        callbacks=[
            L.pytorch.callbacks.ModelCheckpoint(dirpath=save_loc,
                monitor='val/loss',
                save_top_k=2),
            L.pytorch.callbacks.LearningRateMonitor("epoch"),
            L.pytorch.callbacks.EarlyStopping(monitor="val/loss", patience=20),
        ],
    )
    trainer.logger._log_graph = False  # If True, we plot the computation graph in tensorboard
    trainer.logger._default_hp_metric = None  # Optional logging argument that we don't need

    # Check whether pretrained model exists. If yes, load it and skip training
    if finetuned == 1:
        kd_model_logits = OGFM.load_from_checkpoint(f'best_models/{task}/{fm}_best.ckpt', lr=1e-4, num_epochs=20, log_repr='log')
        kd_model_repr = OGFM.load_from_checkpoint(f'best_models/{task}/{fm}_best.ckpt', lr=1e-4, num_epochs=20, log_repr='repr')
    else:
        kd_model_logits = OGFM(lr=1e-4, num_epochs=20, log_repr='log')
        kd_model_repr = OGFM(lr=1e-4, num_epochs=20, log_repr='repr')

    model = NewFM(lr, num_epochs, kd_model_logits, kd_model_repr)
    pytorch_total_params = sum(p.numel() for p in model.parameters())
    print("Total FM Model parameters: ", pytorch_total_params)
    # fit trainer
    # trainer.fit(model, train_dataloaders = train_loader, val_dataloaders = val_loader)
    # Test best model on test set
    test_result = trainer.test(model, dataloaders=test_loader, verbose=False)
    result = {"test": test_result}

    return model, result

# %%
def collate_fn(batch):
    sequences, targets = zip(*batch)
    targets = torch.tensor(targets)
    return sequences, targets

if task == 'MRL':
    task_folder = data_folder + 'MeanRibosomeLoading/'
    y_col = 'label'
elif task == 'CRIOn':
    task_folder = data_folder + 'CRISPROnTarget/'
    y_col = 'label'
elif task == 'APA':
    task_folder = data_folder + 'Isoform/'
    y_col = 'label'
elif task == 'PRS_ON':
    task_folder = data_folder + 'ProgrammableRNASwitches/'
    y_col = 'ON'
elif task == 'PRS_OFF':
    task_folder = data_folder + 'ProgrammableRNASwitches/'
    y_col = 'OFF'
elif task == 'PRS_ON_OFF':
    task_folder = data_folder + 'ProgrammableRNASwitches/'
    y_col = 'ON_OFF'
elif task == 'ncRNA':
    task_folder = data_folder + 'NoncodingRNAFamily/'
    y_col = 'label'

train_ds = pd.read_csv(task_folder + 'train.csv')
val_ds = pd.read_csv(task_folder + 'val.csv')
test_ds = pd.read_csv(task_folder + 'test.csv')

# set everything to have sequences less than 1024 in length (max length of the rnamsm model)
train_ds = train_ds[train_ds['seq'].str.len() <= 1024]
val_ds = val_ds[val_ds['seq'].str.len() <= 1024]
test_ds = test_ds[test_ds['seq'].str.len() <= 1024]

train_loader = DatasetFromPandas(train_ds, y_col)
test_loader = DatasetFromPandas(test_ds, y_col)
val_loader = DatasetFromPandas(val_ds, y_col)

train_loader = torch.utils.data.DataLoader(train_loader, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
val_loader = torch.utils.data.DataLoader(val_loader, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
test_loader = torch.utils.data.DataLoader(test_loader, batch_size=model_bs, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)

print("Train set size: ", len(train_loader))
print("Validation set size: ", len(val_loader))
print("Test set size: ", len(test_loader))

# %%
save_path = 'saved_models/PREDS_' +  str(task) + '_' + str(fm) + '_FT_' + str(finetuned) 
if ds_set == 'train':
    model, result = trainFM(
        num_epochs = model_max_epochs,
        lr = model_lr,
        save_loc = save_path,
        train_loader = train_loader,
        test_loader = train_loader, ## TRAIN
        val_loader = val_loader
    )
elif ds_set == 'val':
    model, result = trainFM(
        num_epochs = model_max_epochs,
        lr = model_lr,
        save_loc = save_path,
        train_loader = train_loader,
        test_loader = val_loader, ## VAL
        val_loader = val_loader
    )
elif ds_set == 'test':
    model, result = trainFM(
        num_epochs = model_max_epochs,
        lr = model_lr,
        save_loc = save_path,
        train_loader = train_loader,
        test_loader = test_loader, ## TEST
        val_loader = val_loader
    )

# %%
print(result)


