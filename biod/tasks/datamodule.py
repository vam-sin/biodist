import os
import numpy as np
import torch
import lightning as L
from datasets import load_dataset, Value
from torch.nn import ConstantPad1d
from torch.utils.data import DataLoader, Dataset, random_split, WeightedRandomSampler
from .tokenizer import NucleotideTokenizer
from torch.nn.utils.rnn import pad_sequence

class HFDataset(Dataset):
    def __init__(
        self, 
        hfds,
        add_item_values: dict = {},
        sequence_key: str = 'seq',
        label_key: str = 'label'
    ):
        self.hfds = hfds
        self.sequence_key = sequence_key
        self.label_key = label_key
        self.add_item_values = add_item_values

    def __len__(self):
        return len(self.hfds)

    def __getitem__(self, idx):
        sample = self.hfds[idx]
        item_dict = dict(
            seq=sample[self.sequence_key], 
            label=sample[self.label_key],
        )
        additional_items = {
            k: v[idx] for k, v in self.add_item_values.items()
        }
        item_dict.update(additional_items)
        return item_dict

def get_dataset_splits(
    dataset_name: str, 
    x_name: str = "seq", 
    label_name: str = "label",
):
    train_ds, val_ds, test_ds = None, None, None
    if dataset_name.startswith('gbench'):
        _dataset_name = dataset_name.split('_',1)[1]
        train_ds = get_dataset(dataset_name=_dataset_name, split='train')
        test_ds = get_dataset(dataset_name=_dataset_name, split='test')
    elif dataset_name.startswith('beacon'):
        _dataset_name = dataset_name.split('_',1)[1]
        ds_path = os.path.join(os.environ['DATASETS_DIR'], _dataset_name)
        ds_splits = (
            load_dataset(ds_path, data_files={"train": "train.csv", "test": "test.csv", "validation": "val.csv"})
            .select_columns([x_name, label_name])
            .rename_columns({x_name:"seq", label_name:"label"})
            .filter(lambda example: len(example['seq']) <= 1024)) 
        #train_ds = HFDataset(train_ds)
        #val_ds = HFDataset(val_ds)
        #est_ds = HFDataset(test_ds)
    else:
        raise ValueError(f'{dataset_name} dataset not available.')
    
    return ds_splits

def coll_factory(vocab, tokenizer, label_transform=None):
    """Same as genomic_bencmarks, without device
    """
    def coll(batch):
        
        batch_dict = {key: [] for key, _ in batch[0].items()}

        for sample in batch:
            label = sample.pop('label')
            if label_transform:
                label = label_transform(label)
            batch_dict['label'].append(label)
            
            text = sample.pop('seq')
            x = torch.tensor([vocab[token] for token in tokenizer(text)], dtype=torch.long)
            batch_dict['seq'].append(x)

            for k, v in sample.items():
                batch_dict[k].append(v)

        batch_dict = {k: torch.stack(v) for k, v in batch_dict.items()}

        # Pad batch
        batch_dict['seq'] = pad_sequence(batch_dict['seq'], batch_first = True, padding_value=vocab["<pad>"])
        
        return batch_dict

    return coll

class GenomicDataModule(L.LightningDataModule):

    def __init__(
            self, 
            dataset_name: str,
            dataset_sname: str,
            task_name: str,
            label_name: str = 'label',
            fm_name: str = None,
            fm_is_ft: bool = None,
            kd_type: str = None,
            train_val_split: list[float] = [.9, .1], 
            seed: int = 42,
            tokens: str = "nucleotides",
            use_weighted_sampler: bool = False,
            num_classes: int = None,
            batch_size: int = 32,
        ):
        super().__init__()

        self.dataset_name = dataset_name
        self.dataset_sname = dataset_sname
        self.task_name = task_name
        self.label_name = label_name
        self.train_val_split = train_val_split
        self.seed = seed
        self.tokens = tokens
        self.use_weighted_sampler = use_weighted_sampler
        self.num_classes = num_classes
        self.batch_size = batch_size

        # Distillation
        self.kd_type = kd_type
        self.fm_name = fm_name
        self.fm_is_ft = fm_is_ft

        self.setup_done = False

    def setup(self, stage: str = None):
        if self.setup_done:
            return self
        
        ds_splits = get_dataset_splits(
            self.dataset_name, 
            label_name=self.label_name)
        
        if self.kd_type:
            for split in ['train', 'test', 'val']:
                if self.kd_type == "repr":
                    feats_fnames_list = [f"{fm}_{split}_{int(self.fm_is_ft)}.npz" for fm in self.fm_name]
                    feats = np.concatenate([np.load(os.path.join(os.environ['FMODELS_DIR'], self.dataset_sname, feats_fname))[f'out_{self.kd_type}'].squeeze() for feats_fname in feats_fnames_list], axis=1)
                elif self.kd_type == "logits":
                    feats_fnames_list = [f"{fm}_{split}_{int(self.fm_is_ft)}.npz" for fm in self.fm_name]
                    feats = np.average([np.load(os.path.join(os.environ['FMODELS_DIR'], self.dataset_sname, feats_fname))[f'out_{self.kd_type}'] for feats_fname in feats_fnames_list], axis=0).squeeze()

                split = "validation" if split == "val" else split
                ds_splits[split] = ds_splits[split].add_column(self.kd_type, [row for row in feats])
                if self.kd_type == "repr":
                    self.feats_tea_size = feats.shape[1]

        if 'validation' not in ds_splits.keys():
            generator = torch.Generator().manual_seed(self.seed)
            train_ds, val_ds = random_split(train_ds, self.train_val_split, generator=generator)

        if self.tokens == "nucleotides":
            #tokenizer = get_tokenizer(LetterTokenizer())
            #_train_ds = [(x['seq'],) for x in train_ds]
            #vocabulary = build_vocab(_train_ds, tokenizer, use_padding=False)
            self.tokenizer = NucleotideTokenizer()
            self.vocab_size = len(self.tokenizer)
        else:
            raise ValueError(f"Tokens type {self.tokens} not recognized.")
        
        # Tokenize
        ds_splits = ds_splits.map(lambda x: {"input_ids": self.tokenizer(x["seq"])})

        if self.task_name in ["multiclass", "binary"]:

            # Encode labels
            # ds_splits = ds_splits.cast(dict(label=Value("int64")))

            # Define sampler if needed
            if self.use_weighted_sampler:
                targets = ds_splits['train']['label']
                unique_labels, class_counts = np.unique(targets, return_counts=True)
                class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)

                # Map class weights to sample weights
                sample_weights = class_weights[targets]

                generator = torch.Generator().manual_seed(self.seed)
                self.sampler = WeightedRandomSampler(
                    weights=sample_weights,
                    num_samples=len(sample_weights),
                    replacement=True,
                    generator=generator
                )

        collate_columns = ['input_ids', 'label']
        if self.kd_type:
            collate_columns += [self.kd_type]

        def collate_fn(batch, columns=collate_columns, min_length=100):

            out_dict = {k: torch.tensor([d[k] for d in batch]) for k in columns if k != "input_ids"}

            # Pad input ids
            input_ids = [torch.tensor(item["input_ids"]) for item in batch]
            padded_input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer._convert_token_to_id(self.tokenizer.pad_token))

            current_length = padded_input_ids.size(1)

            if current_length < min_length:
                # Number of padding elements to add
                pad_size = min_length - current_length

                pad_shape = list(padded_input_ids.shape)
                pad_shape[1] = pad_size
                pad_tensor = torch.full(pad_shape, fill_value=self.tokenizer._convert_token_to_id(self.tokenizer.pad_token), dtype=padded_input_ids.dtype, device=padded_input_ids.device)

                # Concatenate along the sequence length dimension (dim=1)
                padded_input_ids = torch.cat([padded_input_ids, pad_tensor], dim=1)

            out_dict['seq'] = padded_input_ids

            return out_dict

        self.collate_fn = collate_fn

        self.ds_splits = ds_splits
        
        # No need to repeat setup
        self.setup_done = True

        return self

    def train_dataloader(self):
        dataloader_kwargs = {}
        if self.use_weighted_sampler: 
            dataloader_kwargs['sampler'] = self.sampler
        else:
            dataloader_kwargs['shuffle'] = True
        return DataLoader(self.ds_splits['train'], batch_size=self.batch_size, collate_fn=self.collate_fn, **dataloader_kwargs)

    def val_dataloader(self):
        return DataLoader(self.ds_splits['validation'], batch_size=128, shuffle=False, collate_fn=self.collate_fn)

    def test_dataloader(self):
        return DataLoader(self.ds_splits['test'], batch_size=128, shuffle=False, collate_fn=self.collate_fn)