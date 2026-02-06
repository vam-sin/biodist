# %%
from transformers.models.bert.configuration_bert import BertConfig
import pandas as pd 
from torch.utils.data import Dataset
import torch
import lightning as L
from torchmetrics import Accuracy, F1Score, MatthewsCorrCoef, R2Score, MeanSquaredError, PearsonCorrCoef
import warnings
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification
import numpy as np
import argparse
warnings.filterwarnings("ignore")

# %%
L.seed_everything(42)

parser = argparse.ArgumentParser(description='FM training script')
parser.add_argument('--fm', type=str, default='hyenadnatiny1k', help='FM model to use - options: dnabert2, nt500m1000g, hyenadnatiny1k, hyenadnasmall32k, hyenadnamed160k, hyenadnalarge1m')
parser.add_argument('--task', type=str, default='ncRNA', help='Task to perform - options: MRL, APA, PRS_ON, PRS_OFF, PRS_ON_OFF, ncRNA, Modif')
parser.add_argument('--ds_set', type=str, default='test', help='Dataset set to use - options: train, val, test')
parser.add_argument('--finetuned', type=int, default=1, help='Whether to use a finetuned model or not')
args = parser.parse_args()

# %%
model_lr = 1e-4
model_max_epochs = 100
model_bs = 128
fm = args.fm
task = args.task
ds_set = args.ds_set
finetuned = args.finetuned
task_type = {'MRL': 'regression', 'APA': 'regression', 'PRS_ON': 'regression', 'PRS_OFF': 'regression', 'PRS_ON_OFF': 'regression', 'ncRNA': 'multiclass'}
task_labels = {'MRL': 1, 'APA': 1, 'PRS_ON': 1, 'PRS_OFF': 1, 'PRS_ON_OFF': 1, 'ncRNA': 13}
data_folder = f'data/'

# %%
output_file_name = 'fm_results/' + str(task) + '_' + str(fm) + '_' + str(model_lr) + '_' + str(model_max_epochs) + '_' + str(model_bs) + '_.txt'
output_file = open(output_file_name, 'w')
num_labels = task_labels[task]

# %%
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

class DummySequenceHead(torch.nn.Module):
    def forward(self, x):
        return x

class OGFM(L.LightningModule):
    def __init__(self, lr, num_epochs):
        super().__init__()

        self.device_attr = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if fm == 'dnabert2':
            self.tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
            self.config = BertConfig.from_pretrained("zhihan1996/DNABERT-2-117M")
            self.model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True, config=self.config)
            self.final_linear = torch.nn.Linear(self.config.hidden_size, num_labels)
        elif fm == 'nt500m1000g':
            self.tokenizer = AutoTokenizer.from_pretrained("InstaDeepAI/nucleotide-transformer-500m-1000g")
            self.model = AutoModelForMaskedLM.from_pretrained("InstaDeepAI/nucleotide-transformer-500m-1000g")
            self.final_linear = torch.nn.Linear(1280, num_labels)
            self.max_length = self.tokenizer.model_max_length
        elif fm == 'hyenadnatiny1k':
            checkpoint = 'LongSafari/hyenadna-tiny-1k-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True, num_labels=num_labels)
            self.max_length = self.tokenizer.model_max_length
        elif fm == 'hyenadnasmall32k':
            checkpoint = 'LongSafari/hyenadna-small-32k-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True, num_labels=num_labels)
            self.max_length = self.tokenizer.model_max_length
        elif fm == 'hyenadnamed160k':
            checkpoint = 'LongSafari/hyenadna-medium-160k-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True, num_labels=num_labels)
            self.max_length = self.tokenizer.model_max_length
        elif fm == 'hyenadnalarge1m':
            checkpoint = 'LongSafari/hyenadna-large-1m-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True, num_labels=num_labels)
            self.max_length = self.tokenizer.model_max_length
        
        self.model.to(self.device_attr)
        self.model.train()
        
        self.lr = lr
        self.num_epochs = num_epochs
        
        self.validation_y_true = []
        self.validation_y_pred = []
        self.test_y_true = []
        self.test_y_pred = []
        self.relu_act = torch.nn.ReLU()
        self.softmax_act = torch.nn.Softmax()

        # metrics 
        if task in ['ncRNA', 'Modif']:
            self.accuracy_metric = Accuracy(task='multiclass', num_classes=task_labels[task], average='weighted').to(self.device_attr)
            self.f1_metric = F1Score(task='multiclass', num_classes=task_labels[task], average='weighted').to(self.device_attr)
            self.mcc_metric = MatthewsCorrCoef(num_classes=task_labels[task], task='multiclass').to(self.device_attr)
            self.loss_fn = torch.nn.CrossEntropyLoss()
        else:
            self.r2_metric = R2Score().to(self.device_attr)
            self.mse_metric = MeanSquaredError().to(self.device_attr)
            self.pcc_metric = PearsonCorrCoef().to(self.device_attr)
            self.loss_fn = torch.nn.MSELoss()

    def forward(self, input, attention_mask=None):
        if fm == 'dnabert2':
            output = self.model(input)
            output = self.final_linear(output[1])
        elif 'nt' in fm:
            torch_outs = self.model(
                input,
                attention_mask=attention_mask,
                encoder_attention_mask=attention_mask,
                output_hidden_states=True
            )
            # Compute sequences embeddings
            embeddings = torch_outs['hidden_states'][-1]
            # Add embed dimension axis
            attention_mask = torch.unsqueeze(attention_mask, dim=-1)
            # Compute mean embeddings per sequence
            mean_sequence_embeddings = torch.sum(attention_mask*embeddings, axis=-2)/torch.sum(attention_mask, axis=1)

            output = self.final_linear(mean_sequence_embeddings)
        elif 'hyena' in fm:
            output = self.model(input)

        return output

    def _get_loss(self, batch):
        # get features and labels
        x, y = batch
        y = y.to(self.device_attr).to(torch.float32)

        if fm == 'dnabert2':
            inputs = self.tokenizer(x, return_tensors="pt", padding=True)['input_ids'].to(self.device_attr)
            # pass through model
            output = self.forward(input=inputs)
        elif 'nt' in fm:
            inputs = self.tokenizer.batch_encode_plus(x, return_tensors="pt", padding="max_length", max_length = self.max_length)["input_ids"].to(self.device_attr)
            # Compute the embeddings
            attention_mask = inputs != self.tokenizer.pad_token_id
            output = self.forward(input=inputs, attention_mask=attention_mask)
        elif 'hyena' in fm:
            tok_seq = self.tokenizer.batch_encode_plus(x, return_tensors="pt", padding="max_length", max_length = self.max_length)["input_ids"].to(self.device_attr).long()
            attention_mask = tok_seq != self.tokenizer.pad_token_id
            output = self.forward(input=tok_seq, attention_mask=attention_mask)
            output = output.squeeze(1)  # remove the sequence dimension

        if task in ['ncRNA', 'Modif']:
            y = y.to(self.device_attr).long()

        loss = self.loss_fn(output, y)

        return loss, output, y

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        # cosine annealing scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.num_epochs, eta_min=1e-6)
        
        return [optimizer], [scheduler]
    
    def training_step(self, batch):
        loss, y_pred_train, y_true_train = self._get_loss(batch)
        self.log('train/loss', loss, batch_size=1)

        return loss
    
    def validation_step(self, batch):
        loss, y_pred_val, y_true_val = self._get_loss(batch)
        if task_type[task] == 'regression':
            for x in y_pred_val:
                self.validation_y_pred.append(x.item())
            for x in y_true_val:
                self.validation_y_true.append(x.item())
        else:
            for x in y_pred_val:
                self.validation_y_pred.append(x.cpu().numpy())
            for x in y_true_val:
                self.validation_y_true.append(x.cpu().numpy())

        self.log('val/loss', loss, batch_size=1)

        return loss
    
    def on_validation_epoch_end(self):
        if task_type[task] == 'regression':
            self.validation_y_pred = np.array(self.validation_y_pred)
            self.validation_y_true = np.array(self.validation_y_true)
            r2_perf = self.r2_metric(preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr), target = torch.from_numpy(self.validation_y_true).to(self.device_attr))
            pcc_2 = self.pcc_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            mse_val = self.mse_metric(preds = torch.from_numpy(self.validation_y_true).to(self.device_attr), target = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            self.validation_y_true = []
            self.validation_y_pred = []

            output_file.write("Validation R2: " + str(r2_perf) + "\n")
            output_file.flush()
            output_file.write("Validation PCC: " + str(pcc_2) + "\n")
            output_file.flush()
            output_file.write("Validation MSE: " + str(mse_val) + "\n")
            output_file.flush()

            self.log('val/r2', r2_perf, batch_size=1)
            self.log('val/pcc', pcc_2, batch_size=1)
            self.log('val/mse', mse_val, batch_size=1)
            print("Validation R2: ", r2_perf)
            print("Validation PCC: ", pcc_2)
            print("Validation MSE: ", mse_val)

            return r2_perf
        else:
            self.validation_y_true = np.array(self.validation_y_true)
            self.validation_y_pred = np.array(self.validation_y_pred)
            self.validation_y_pred = np.reshape(self.validation_y_pred, (len(self.validation_y_true), task_labels[task]))
            self.validation_y_pred = np.argmax(np.array(self.validation_y_pred), axis=1)

            f1_perf = self.f1_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            output_file.write("Validation WF1: " + str(f1_perf) + "\n")
            output_file.flush()
            validation_acc = self.accuracy_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            output_file.write("Validation BAS: " + str(validation_acc) + "\n")
            output_file.flush()
            mcc_validation = self.mcc_metric(target = torch.from_numpy(self.validation_y_true).to(self.device_attr), preds = torch.from_numpy(self.validation_y_pred).to(self.device_attr))
            output_file.write("Validation MCC: " + str(mcc_validation))
            output_file.flush()

            self.log('val/f1', f1_perf, batch_size=1)
            self.log('val/acc', validation_acc)
            self.log('val/mcc', mcc_validation)
            print("Validation BAS: ", validation_acc)
            print("Validation WF1: ", f1_perf)
            print("Validation MCC: ", mcc_validation)

            # reset the lists for the next epoch
            self.validation_y_true = []
            self.validation_y_pred = []

            return f1_perf
    
    def test_step(self, batch):
        loss, y_pred_test, y_true_test = self._get_loss(batch)
        if task_type[task] == 'regression':
            for x in y_pred_test:
                self.test_y_pred.append(x.item())
            for x in y_true_test:
                self.test_y_true.append(x.item())
        else:
            for x in y_pred_test:
                self.test_y_pred.append(x.cpu().numpy())
            for x in y_true_test:
                self.test_y_true.append(x.cpu().numpy())

        self.log('test/loss', loss, batch_size=1)

        return loss
    
    def on_test_epoch_end(self):
        if task_type[task] == 'regression':
            self.test_y_pred = np.array(self.test_y_pred)
            self.test_y_true = np.array(self.test_y_true)
            r2_perf = self.r2_metric(preds = torch.from_numpy(self.test_y_pred).to(self.device_attr), target = torch.from_numpy(self.test_y_true).to(self.device_attr))
            pcc_2 = self.pcc_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            mse_test = self.mse_metric(preds = torch.from_numpy(self.test_y_pred).to(self.device_attr), target = torch.from_numpy(self.test_y_true).to(self.device_attr))
            self.test_y_true = []
            self.test_y_pred = []

            output_file.write("Test R2: " + str(r2_perf) + "\n")
            output_file.flush()
            output_file.write("Test PCC: " + str(pcc_2) + "\n")
            output_file.flush()
            output_file.write("Test MSE: " + str(mse_test) + "\n")
            output_file.flush()

            self.log('test/r2', r2_perf, batch_size=1)
            self.log('test/pcc', pcc_2, batch_size=1)
            self.log('test/mse', mse_test, batch_size=1)
            print("Test R2: ", r2_perf)
            print("Test PCC: ", pcc_2)
            print("Test MSE: ", mse_test)

            return r2_perf
        else:
            self.test_y_true = np.array(self.test_y_true)
            self.test_y_pred = np.array(self.test_y_pred)
            self.test_y_pred = np.reshape(self.test_y_pred, (len(self.test_y_true), task_labels[task]))
            self.test_y_pred = np.argmax(np.array(self.test_y_pred), axis=1)

            f1_perf = self.f1_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test WF1: " + str(f1_perf) + "\n")
            output_file.flush()
            test_acc = self.accuracy_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test BAS: " + str(test_acc) + "\n")
            output_file.flush()
            mcc_test = self.mcc_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test MCC: " + str(mcc_test))
            output_file.flush()

            self.log('test/f1', f1_perf, batch_size=1)
            self.log('test/acc', test_acc)
            self.log('test/mcc', mcc_test)
            print("Test BAS: ", test_acc)
            print("Test WF1: ", f1_perf)
            print("Test MCC: ", mcc_test)

            # reset the lists for the next epoch
            self.test_y_true = []
            self.test_y_pred = []

            return f1_perf

class NewFM(L.LightningModule):
    def __init__(self, lr, num_epochs, kd_model_logits, kd_model_repr):
        super().__init__()

        self.device_attr = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.kd_model_logits = kd_model_logits
        self.kd_model_repr = kd_model_repr

        self.kd_model_logits.to(self.device_attr)
        self.kd_model_repr.to(self.device_attr)

        if fm == 'dnabert2':
            self.tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
            self.config = BertConfig.from_pretrained("zhihan1996/DNABERT-2-117M")
        elif fm == 'nt500m1000g':
            self.tokenizer = AutoTokenizer.from_pretrained("InstaDeepAI/nucleotide-transformer-500m-1000g")
        elif fm == 'hyenadnatiny1k':
            checkpoint = 'LongSafari/hyenadna-tiny-1k-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.max_length = self.tokenizer.model_max_length
        elif fm == 'hyenadnasmall32k':
            checkpoint = 'LongSafari/hyenadna-small-32k-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.max_length = self.tokenizer.model_max_length
        elif fm == 'hyenadnamed160k':
            checkpoint = 'LongSafari/hyenadna-medium-160k-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.max_length = self.tokenizer.model_max_length
        elif fm == 'hyenadnalarge1m':
            checkpoint = 'LongSafari/hyenadna-large-1m-seqlen-hf'
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
            self.max_length = self.tokenizer.model_max_length

        self.kd_model_repr.model.score = DummySequenceHead().to(self.device_attr)
        
        self.lr = lr
        self.num_epochs = num_epochs
        
        self.validation_y_true = []
        self.validation_y_pred = []
        self.test_y_true = []
        self.test_y_pred = []
        self.out_repr = []
        self.relu_act = torch.nn.ReLU()
        self.softmax_act = torch.nn.Softmax()

        # metrics 
        if task in ['ncRNA', 'Modif']:
            self.accuracy_metric = Accuracy(task='multiclass', num_classes=task_labels[task], average='weighted').to(self.device_attr)
            self.f1_metric = F1Score(task='multiclass', num_classes=task_labels[task], average='weighted').to(self.device_attr)
            self.mcc_metric = MatthewsCorrCoef(num_classes=task_labels[task], task='multiclass').to(self.device_attr)
            self.loss_fn = torch.nn.CrossEntropyLoss()
        else:
            self.r2_metric = R2Score().to(self.device_attr)
            self.mse_metric = MeanSquaredError().to(self.device_attr)
            self.pcc_metric = PearsonCorrCoef().to(self.device_attr)
            self.loss_fn = torch.nn.MSELoss()

    def forward(self, input, attention_mask=None):
        if fm == 'dnabert2':
            output = self.model(input)
            output = self.final_linear(output[1])
        elif 'nt' in fm:
            torch_outs = self.model(
                input,
                attention_mask=attention_mask,
                encoder_attention_mask=attention_mask,
                output_hidden_states=True
            )
            # Compute sequences embeddings
            embeddings = torch_outs['hidden_states'][-1]
            # Add embed dimension axis
            attention_mask = torch.unsqueeze(attention_mask, dim=-1)
            # Compute mean embeddings per sequence
            mean_sequence_embeddings = torch.sum(attention_mask*embeddings, axis=-2)/torch.sum(attention_mask, axis=1)

            output = self.final_linear(mean_sequence_embeddings)
        elif 'hyena' in fm:
            output_l = self.kd_model_logits(input).logits.float()
            output_r = self.kd_model_repr(input).logits.float()

        return output_l, output_r

    def _get_loss(self, batch):
        # get features and labels
        x, y = batch
        y = y.to(self.device_attr).to(torch.float32)

        if fm == 'dnabert2':
            inputs = self.tokenizer(x, return_tensors="pt", padding=True)['input_ids'].to(self.device_attr)
            # pass through model
            output = self.forward(input=inputs)
        elif 'nt' in fm:
            inputs = self.tokenizer.batch_encode_plus(x, return_tensors="pt", padding="max_length", max_length = self.max_length)["input_ids"].to(self.device_attr)
            # Compute the embeddings
            attention_mask = inputs != self.tokenizer.pad_token_id
            output = self.forward(input=inputs, attention_mask=attention_mask)
        elif 'hyena' in fm:
            tok_seq = self.tokenizer.batch_encode_plus(x, return_tensors="pt", padding="max_length", max_length = self.max_length)["input_ids"].to(self.device_attr).long()
            attention_mask = tok_seq != self.tokenizer.pad_token_id
            output_l, output_r = self.forward(input=tok_seq, attention_mask=attention_mask)
            output_l = output_l.squeeze(1)  # remove the sequence dimension

        if task in ['ncRNA', 'Modif']:
            y = y.to(self.device_attr).long()

        loss = self.loss_fn(output_l, y)

        return loss, output_l, output_r, y

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        # cosine annealing scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.num_epochs, eta_min=1e-6)
        
        return [optimizer], [scheduler]
    
    def training_step(self, batch):
        loss, y_pred_train, y_true_train = self._get_loss(batch)
        self.log('train/loss', loss, batch_size=1)

        return loss
    
    def test_step(self, batch):
        loss, y_pred_test, y_pred_repr, y_true_test = self._get_loss(batch)
        if task_type[task] == 'regression':
            for x in y_pred_test:
                self.test_y_pred.append(x.item())
            for x in y_true_test:
                self.test_y_true.append(x.item())
        else:
            for x in y_pred_test:
                self.test_y_pred.append(x.cpu().numpy())
            for x in y_true_test:
                self.test_y_true.append(x.cpu().numpy())

        for x in y_pred_repr:
            self.out_repr.append(x.cpu().numpy())

        self.log('test/loss', loss, batch_size=1)

        return loss
    
    def on_test_epoch_end(self):
        out_logits = np.array(self.test_y_pred)
        out_repr = np.array(self.out_repr)

        print("Saving predictions to file...")
        print("shape of out_logits: ", out_logits.shape)
        print("shape of out_repr: ", out_repr.shape)

        np.savez_compressed(f'fm_preds/{task}/{str(fm)}_{ds_set}_{str(finetuned)}.npz', out_logits=out_logits, out_repr=out_repr)

        if task_type[task] == 'regression':
            self.test_y_pred = np.array(self.test_y_pred)
            self.test_y_true = np.array(self.test_y_true)
            r2_perf = self.r2_metric(preds = torch.from_numpy(self.test_y_pred).to(self.device_attr), target = torch.from_numpy(self.test_y_true).to(self.device_attr))
            pcc_2 = self.pcc_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            mse_test = self.mse_metric(preds = torch.from_numpy(self.test_y_pred).to(self.device_attr), target = torch.from_numpy(self.test_y_true).to(self.device_attr))
            self.test_y_true = []
            self.test_y_pred = []

            output_file.write("Test R2: " + str(r2_perf) + "\n")
            output_file.flush()
            output_file.write("Test PCC: " + str(pcc_2) + "\n")
            output_file.flush()
            output_file.write("Test MSE: " + str(mse_test) + "\n")
            output_file.flush()

            self.log('test/r2', r2_perf, batch_size=1)
            self.log('test/pcc', pcc_2, batch_size=1)
            self.log('test/mse', mse_test, batch_size=1)
            print("Test R2: ", r2_perf)
            print("Test PCC: ", pcc_2)
            print("Test MSE: ", mse_test)

            return r2_perf
        else:
            self.test_y_true = np.array(self.test_y_true)
            self.test_y_pred = np.array(self.test_y_pred)
            self.test_y_pred = np.reshape(self.test_y_pred, (len(self.test_y_true), task_labels[task]))
            self.test_y_pred = np.argmax(np.array(self.test_y_pred), axis=1)

            f1_perf = self.f1_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test WF1: " + str(f1_perf) + "\n")
            output_file.flush()
            test_acc = self.accuracy_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test BAS: " + str(test_acc) + "\n")
            output_file.flush()
            mcc_test = self.mcc_metric(target = torch.from_numpy(self.test_y_true).to(self.device_attr), preds = torch.from_numpy(self.test_y_pred).to(self.device_attr))
            output_file.write("Test MCC: " + str(mcc_test))
            output_file.flush()

            self.log('test/f1', f1_perf, batch_size=1)
            self.log('test/acc', test_acc)
            self.log('test/mcc', mcc_test)
            print("Test BAS: ", test_acc)
            print("Test WF1: ", f1_perf)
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
        kd_model_logits = OGFM.load_from_checkpoint(f'best.ckpt', lr=1e-4, num_epochs=20)
        kd_model_repr = OGFM.load_from_checkpoint(f'best.ckpt', lr=1e-4, num_epochs=20)
    else:
        kd_model_logits = OGFM(lr=1e-4, num_epochs=20)
        kd_model_repr = OGFM(lr=1e-4, num_epochs=20)
    
    model = NewFM(lr, num_epochs, kd_model_logits, kd_model_repr)
    pytorch_total_params = sum(p.numel() for p in model.parameters())
    print("Total FM Model parameters: ", pytorch_total_params)
    # # fit trainer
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
    task_folder = data_folder + 'MeanRibosomeLoading/dna/'
    y_col = 'label'
elif task == 'APA':
    task_folder = data_folder + 'Isoform/dna/'
    y_col = 'label'
elif task == 'PRS_ON':
    task_folder = data_folder + 'ProgrammableRNASwitches/dna/'
    y_col = 'ON'
elif task == 'PRS_OFF':
    task_folder = data_folder + 'ProgrammableRNASwitches/dna/'
    y_col = 'OFF'
elif task == 'PRS_ON_OFF':
    task_folder = data_folder + 'ProgrammableRNASwitches/dna/'
    y_col = 'ON_OFF'
elif task == 'ncRNA':
    task_folder = data_folder + 'NoncodingRNAFamily/dna/'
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

print("Samples in train set: ", len(train_loader))
print("Samples in val set: ", len(val_loader))
print("Samples in test set: ", len(test_loader))

# %%
save_path = 'saved_models/' + str(task) + '_' + str(fm) + '_' + str(model_lr) + '_' + str(model_max_epochs) + '_' + str(model_bs)

if args.ds_set == "test":
    model, result = trainFM(
        num_epochs = model_max_epochs,
        lr = model_lr,
        save_loc = save_path,
        train_loader = train_loader,
        test_loader = test_loader,
        val_loader = val_loader
    )
elif args.ds_set == "train":
    model, result = trainFM(
        num_epochs = model_max_epochs,
        lr = model_lr,
        save_loc = save_path,
        train_loader = train_loader,
        test_loader = train_loader,
        val_loader = val_loader
    )
elif args.ds_set == "val":
    model, result = trainFM(
        num_epochs = model_max_epochs,
        lr = model_lr,
        save_loc = save_path,
        train_loader = train_loader,
        test_loader = val_loader,
        val_loader = val_loader
    )


# %%



