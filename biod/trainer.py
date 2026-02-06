import ast
import importlib
import json
import os

from ray.tune import CLIReporter
from ray.tune.experiment.trial import Trial

import lightning as L
import pandas as pd
import ray
import wandb
from omegaconf import OmegaConf
from ray import train, tune
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.train import CheckpointConfig, ScalingConfig
from ray.train.lightning import (RayDDPStrategy, RayLightningEnvironment,
                                 RayTrainReportCallback, prepare_trainer)
from ray.train.torch import TorchTrainer
from ray.tune import RunConfig
from ray.tune.integration.ray_train import TuneReportCallback
from ray.tune.logger import CSVLoggerCallback
from ray.tune.schedulers import ASHAScheduler

from biod.models import model_getter
from biod.modules import module_getter
from biod.modules.callbacks import CollectTestPredictions
from biod.tasks.datamodule import GenomicDataModule

from collections import defaultdict
from ray.tune import Callback

from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import LearningRateMonitor



def _map_parameters(
    cfg,
    task_mapping = defaultdict(list),
    model_mapping = defaultdict(list),
    module_mapping = defaultdict(list, {'task': ['task_name']}),
):
    """
    Map parameters in the cfg files to the model and module ones
    """
    task_name = cfg['task']['task_name']

    task_cfg = cfg['task'].copy()
    model_cfg = cfg['model']['kwargs'].copy()
    module_cfg = cfg['module']['kwargs'].copy()

    if task_name == "multiclass":
        model_mapping['task'].append("num_classes")
        model_cfg['output_activation'] = 'softmax'
        module_mapping['task'].append("num_classes")
    
    if "distill" in cfg:
        task_mapping['distill'].extend(['fm_name', 'kd_type', 'fm_is_ft'])
        module_mapping['distill'].extend(['kd_loss_name', 'kd_loss_agg', 'kd_loss_alpha'])

    for k, ms in task_mapping.items():
        for m in ms:
            task_cfg[m] = cfg[k][m]

    for k, ms in model_mapping.items():
        for m in ms:
            model_cfg[m] = cfg[k][m]
    
    for k, ms in module_mapping.items():
        for m in ms:
            module_cfg[m] = cfg[k][m]
    
    return task_cfg, model_cfg, module_cfg

class TrialTerminationReporter(CLIReporter):
    def __init__(self):
        super(TrialTerminationReporter, self).__init__()
        self.num_terminated = 0

    def should_report(self, trials, done=False):
        """Reports only on trial termination events."""
        old_num_terminated = self.num_terminated
        self.num_terminated = len([t for t in trials if t.status == Trial.TERMINATED])
        return self.num_terminated > old_num_terminated

def train_module(cfg):
    # set seed
    L.seed_everything(42)

    task_kwargs, model_kwargs, module_kwargs = _map_parameters(cfg)

    datamodule = GenomicDataModule(**task_kwargs).setup()
    model = model_getter(model_name=cfg['model']['name'])(**model_kwargs, vocab_size=datamodule.vocab_size)
    
    metric, mode = _get_metric_mode(cfg['task']['task_name'])

    if 'distill' in cfg and cfg['distill']['kd_type'] in ['repr']:
        module_kwargs['kd_projector'] = (model.hidden_features_size, datamodule.feats_tea_size)
    module = module_getter(module_name=cfg['module']['name'])(model=model, **module_kwargs)

    # Callbacks
    lrm_cb = LearningRateMonitor(logging_interval='epoch')
    es_cb = EarlyStopping(monitor=metric, mode=mode, patience=10)

    trainer = L.Trainer(
        devices="auto",
        accelerator="auto",
        plugins=[RayLightningEnvironment()],
        strategy=RayDDPStrategy(),
        callbacks=[RayTrainReportCallback(), lrm_cb, es_cb],
        enable_progress_bar=False
    )
    #print("Post trainer def")
    trainer = prepare_trainer(trainer)
    trainer.fit(module, datamodule=datamodule)

def run_model(cfg):
    module_cfg = {}
    module_cfg['task'] = {
        f"{key}": value
        for key, value in cfg.task.items()
        if key != "tune"
    }
    module_cfg['model'] = {
        f"{key}": value
        for key, value in cfg.model.items()
        if key != "tune"
    }
    train_module(module_cfg)

def run_hyperopt(cfg):

    #ray.init(ignore_reinit_error=True)

    cfg = _map_nested(cfg)

    scaling_config = ScalingConfig(
        use_gpu=True,
    )

    ray_trainer = TorchTrainer(
        train_module,
        scaling_config=scaling_config,
    )

    scheduler = ASHAScheduler(
        max_t=cfg['tune']['max_t'], 
        grace_period=cfg['tune']['grace_period'], 
        reduction_factor=cfg['tune']['reduction_factor'])
    
    metric, mode = _get_metric_mode(cfg['task']['task_name'])

    storage_path = os.environ['TUNE_STORAGE_PATH']
    exp_name = f"{cfg['task']['dataset_name']}_{cfg['run_id']}"
    path = os.path.join(storage_path, exp_name)

    label_name = cfg['task'].get('label_name')
    dataset_name_label = cfg['task']['dataset_name'] + ("cl_" + label_name if label_name else "")

    run_test_callback = RunTestOnExperimentEnd(
        storage_path=path, 
        run_id=cfg['run_id'], 
        dataset_name=dataset_name_label, 
        metric=metric, 
        mode=mode)

    # https://docs.ray.io/en/latest/tune/tutorials/tune-fault-tolerance.html#restore-a-tune-experiment
    if tune.Tuner.can_restore(path):
        print(f"RESTORING {path}")
        tuner = tune.Tuner.restore(path, trainable=ray_trainer, resume_errored=True)
    else:
        tuner = tune.Tuner(
            ray_trainer,
            param_space={"train_loop_config": cfg},
            tune_config=tune.TuneConfig(
                metric=metric,
                mode=mode,
                num_samples=cfg['tune']['num_samples'],
                scheduler=scheduler,
            ),
            run_config=RunConfig(
                storage_path=storage_path,
                name=exp_name, 
                progress_reporter=TrialTerminationReporter(),
                verbose=0,
                checkpoint_config=CheckpointConfig(
                    num_to_keep=1,
                    checkpoint_score_attribute=metric,
                    checkpoint_score_order=mode,
                ),
                callbacks=[CSVLoggerCallback(), run_test_callback]))
    result = tuner.fit()

class RunTestOnExperimentEnd(Callback):
    def __init__(self, storage_path, run_id, dataset_name, metric, mode):
        super().__init__()
        self.storage_path = storage_path
        self.run_id = run_id
        self.metric = metric
        self.mode = mode
        self.dataset_name = dataset_name

    def on_experiment_end(self, trials, **info):
        results = tune.ResultGrid(tune.ExperimentAnalysis(
            self.storage_path,
            trials=trials,
            default_metric=self.metric,
            default_mode=self.mode
        ))
        best_trial = results.get_best_result(scope="all")
        best_checkpoint = best_trial.get_best_checkpoint(metric = self.metric, mode = self.mode)

        ckpt_dir_path = best_checkpoint.path
        checkpoint_trial_dir = os.path.dirname(ckpt_dir_path)
        experiment_dir = os.path.dirname(checkpoint_trial_dir)
        ckpt_path = os.path.join(ckpt_dir_path, 'checkpoint.ckpt')

        best_config = best_trial.config['train_loop_config']
        
        test_preds_fpath = os.path.join(experiment_dir, "test_predictions.csv")

        trainer = L.Trainer(
                devices="auto",
                accelerator="auto",
                #plugins=[RayLightningEnvironment()],
                #strategy=RayDDPStrategy(),
                enable_progress_bar=False,
                callbacks=[CollectTestPredictions(fpath=test_preds_fpath)]
        )

        task_kwargs, model_kwargs, module_kwargs = _map_parameters(best_config)

        datamodule = GenomicDataModule(**task_kwargs).setup()
        model = model_getter(model_name=best_config['model']['name'])(**model_kwargs, vocab_size=datamodule.vocab_size)
        if 'distill' in best_config and best_config['distill']['kd_type'] == 'repr':
            module_kwargs['kd_projector'] = (model.hidden_features_size, datamodule.feats_tea_size)
        module = module_getter(module_name=best_config['module']['name']).load_from_checkpoint(ckpt_path, model=model, **module_kwargs)

        test_metrics = trainer.test(model=module, datamodule=datamodule)[0]

        ### Save to json
        output_dict = {}
        output_dict['ckpt_path'] = ckpt_path
        output_dict['trial_propertiers'] = best_trial.metrics
        output_dict['test_metrics'] = test_metrics
        if 'distill' in best_config and best_config['distill']['kd_loss_name'] != 'logits':
            output_dict['trial_propertiers']['config']['train_loop_config']['distill']['fm_name'] = str(list(output_dict['trial_propertiers']['config']['train_loop_config']['distill']['fm_name']))
        with open(os.path.join(experiment_dir, 'best_trial_results.json'), 'w') as f:
            json.dump(output_dict, f, indent=4)
        
        ### Save to wandb
        if "WANDB_API_KEY" in os.environ:
            import wandb
            self.wandb = wandb.init(
                project=f"tune_{self.dataset_name}",
                id=str(self.run_id),
                resume="allow"
            )

            wandb_config = {}
            wandb_config.update({k:v for k, v in best_trial.metrics.items() if not k.startswith(('val_','train_'))})
            self.wandb.config.update(wandb_config)

            wandb_metrics = test_metrics
            wandb_metrics.update({k:v for k, v in best_trial.metrics.items() if k.startswith(('val_','train_'))})
            self.wandb.log(wandb_metrics)

            self.wandb.finish()

def _get_metric_mode(task_name):
    if task_name == "regression":
        return "val_R2", "max"
    elif task_name == "multiclass":
        return "val_MCC", "max"
    else:
        raise ValueError(f"{task_name} not supported")
        
def _parse_tune_call(expr: str):
    func_str, args_str = expr.split(",", 1)
    func = _resolve_func(func_str.strip())
    args = ast.literal_eval(args_str.strip())
    return func(*args)

def _resolve_func(path: str):
    module_name, func_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)

def _map_nested(d, func=_parse_tune_call):
    from collections.abc import Mapping
    if isinstance(d, Mapping):
        return {k: _map_nested(v, func) for k, v in d.items()}
    elif isinstance(d, str):
        return func(d) if d.startswith("ray.tune") else d
    else:
        return d