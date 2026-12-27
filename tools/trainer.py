#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from clfcn.fusion_net import FusionNet
from utils.metrics import find_overlap
from utils.metrics import EpochMetrics
from clft.clft import CLFT
from utils.helpers import EarlyStopping
from utils.helpers import save_model_dict
from utils.helpers import adjust_learning_rate_clft
from utils.helpers import adjust_learning_rate_clfcn
from utils.device import resolve_device


class Trainer(object):
    def __init__(self, config, args):
        super().__init__()
        self.config = config
        self.args = args
        self.finished_epochs = 0
        self.early_stopping = EarlyStopping(config)
        print(f'Early stopping metric: validation {self.early_stopping.monitor}')
        self.epoch_metrics = None
        self.device = resolve_device(self.config['General'].get('device', 'auto'))
        print("device: %s" % self.device)

        if args.backbone == 'clfcn':
            self.model = FusionNet(pretrained=(config['General'].get('pretrained', True)
                                               and not config['General']['resume_training']))
            print(f'Using backbone {args.backbone}')

        elif args.backbone == 'clft':
            resize = config['Dataset']['transforms']['resize']
            self.model = CLFT(RGB_tensor_size=(3, resize, resize),
                              XYZ_tensor_size=(3, resize, resize),
                              patch_size=config['CLFT']['patch_size'],
                              emb_dim=config['CLFT']['emb_dim'],
                              resample_dim=config['CLFT']['resample_dim'],
                              read=config['CLFT']['read'],
                              hooks=config['CLFT']['hooks'],
                              reassemble_s=config['CLFT']['reassembles'],
                              nclasses=len(config['Dataset']['classes']),
                              type=config['CLFT']['type'],
                              model_timm=config['CLFT']['model_timm'],
                              pretrained=(config['General'].get('pretrained', True)
                                          and not config['General']['resume_training']))
            print(f'Using backbone {args.backbone}')

        else:
            sys.exit("A backbone must be specified! (clft or clfcn)")

        self.model.to(self.device)
        # Build the optimizer after moving parameters to their training device.
        lr = config['CLFT']['clft_lr'] if args.backbone == 'clft' else config['CLFCN']['clfcn_lr']
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        if args.backbone == 'clft':
            self.optimizer_clft = self.optimizer
        else:
            self.optimizer_clfcn = self.optimizer

        self.nclasses = len(config['Dataset']['classes'])
        weight_loss = torch.Tensor(self.nclasses).fill_(0)
        # define weight of different classes, 0-background, 1-car, 2-people.
        # weight_loss[3] = 10
        weight_loss[0] = 1
        weight_loss[1] = 4
        weight_loss[2] = 10
        self.criterion = nn.CrossEntropyLoss(weight=weight_loss).to(self.device)

        if self.config['General']['resume_training'] is True:
            print('Resume training...')
            model_path = self.config['General']['resume_training_model_path']
            # Stage on CPU before copying the state to the selected device.
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)

            if self.config['General']['reset_lr'] is True:
                print('Reset the epoch to 0')
                self.finished_epochs = 0
            else:
                self.finished_epochs = checkpoint['epoch'] + 1
                print(f"Finished epochs in previous training: {self.finished_epochs}")
                self.early_stopping.load_state_dict(
                    checkpoint.get('early_stopping_state_dict', {}),
                    checkpoint.get('epoch_metrics', {}).get('valid'))

            if self.config['General']['epochs'] <= self.finished_epochs:
                print('Current epochs amount is smaller than finished epochs!!!')
                print(f"Please setting the epochs bigger than {self.finished_epochs}")
                sys.exit()
            else:
                print('Loading trained model weights...')
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print('Loading trained optimizer...')
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        else:
            print('Training from the beginning')

        self.writer = SummaryWriter(log_dir=config['General'].get('tensorboard_logdir'))

    def _training_epochs(self, validate, valid_dataloader, modality):
        stopping = self.early_stopping
        general = self.config['General']
        if self.finished_epochs:
            if stopping.best is None:
                if stopping.legacy_baseline is not None:
                    stopping.load_state_dict({
                        'best_vehicle_iou': stopping.legacy_baseline,
                        'count': general.get('resume_early_stop_count', 0),
                    })
                else:
                    print(f'No saved {stopping.monitor}. Validating the resumed model '
                          'once to establish a baseline.')
                    stopping.update(validate(valid_dataloader, modality))
            print(f'Resumed best validation {stopping.monitor}: {stopping.best:.8g}, '
                  f'early stopping counter: {stopping.count}/{stopping.patience}')
            if stopping.should_stop:
                print('Early stopping patience already reached in the checkpoint.')
                return range(0)
        return range(self.finished_epochs, general['epochs'])

    def _finish_epoch(self, epoch, modality, train, valid):
        self.epoch_metrics = {'train': train, 'valid': valid}
        for tag, key in [('Loss', 'loss'), ('Vehicle_IoU', 'vehicle_iou'), ('Human_IoU', 'human_iou')]:
            self.writer.add_scalars(tag, {'train': train[key], 'valid': valid[key]}, epoch)
        self.writer.flush()

        stopping = self.early_stopping
        improved = stopping.update(valid)
        if improved:
            print(f'New best validation {stopping.monitor}: {stopping.best:.8g}')
            save_model_dict(self.config, epoch, self.model, modality, self.optimizer,
                            early_stopping=stopping, epoch_metrics=self.epoch_metrics)
        else:
            print(f'Early Stopping Counter: {stopping.count} of {stopping.patience}')

        if stopping.should_stop or (epoch + 1) % self.config['General']['save_epoch'] == 0:
            save_model_dict(self.config, epoch, self.model, modality, self.optimizer,
                            save_check=True, early_stopping=stopping, epoch_metrics=self.epoch_metrics)
        if stopping.should_stop:
            print('Early Stopping Triggered!')
        return stopping.should_stop

    def train_clft(self, train_dataloader, valid_dataloader, modal):
        self._train(train_dataloader, valid_dataloader, modal, self.validate_clft,
                    adjust_learning_rate_clft)

    def validate_clft(self, valid_dataloader, modal):
        return self._run_epoch(valid_dataloader, modal, training=False)

    def train_clfcn(self, train_dataloader, valid_dataloader, modal):
        self._train(train_dataloader, valid_dataloader, modal, self.validate_clfcn,
                    adjust_learning_rate_clfcn)

    def validate_clfcn(self, valid_dataloader, modal):
        return self._run_epoch(valid_dataloader, modal, training=False)

    def _train(self, train_dataloader, valid_dataloader, modality, validate, adjust_lr):
        for epoch in self._training_epochs(validate, valid_dataloader, modality):
            lr = adjust_lr(self.config, self.optimizer, epoch)
            print(f'Epoch: {epoch}, LR: {lr:.6f}')
            train = self._run_epoch(train_dataloader, modality, training=True)
            valid = validate(valid_dataloader, modality)
            if self._finish_epoch(epoch, modality, train, valid):
                break
        print('Training Complete')

    def _run_epoch(self, dataloader, modality, training):
        phase = 'Training' if training else 'Validation'
        print(f'{phase}...')
        self.model.train(training)
        metrics = EpochMetrics()
        progress_bar = tqdm(dataloader)
        with torch.set_grad_enabled(training):
            for batch in progress_bar:
                rgb = batch['rgb'].to(self.device, non_blocking=True)
                lidar = batch['lidar'].to(self.device, non_blocking=True)
                anno = batch['anno'].to(self.device, non_blocking=True)

                if training:
                    self.optimizer.zero_grad()
                outputs = self.model(rgb, lidar, modality)
                if self.args.backbone == 'clft':
                    prediction = outputs[1].squeeze(1)
                    heads = (prediction,)
                else:
                    prediction = outputs[modality]
                    # CLFCN fusion optimizes all three heads, but scores the fused prediction.
                    heads = ((outputs['rgb'], outputs['lidar'], prediction)
                             if modality == 'cross_fusion' else (prediction,))

                loss = sum(self.criterion(head, anno) for head in heads)
                overlap, _, labels, union = find_overlap(self.nclasses, prediction, anno)
                metrics.update(loss, heads, anno, overlap, labels, union)
                if training:
                    loss.backward()
                    self.optimizer.step()
                progress_bar.set_description(f'{phase} {modality} loss: {loss:.4f}')

        result = metrics.compute()
        print(f"{phase} vehicles IoU for Epoch: {result['vehicle_iou']:.4f}")
        print(f"{phase} human IoU for Epoch: {result['human_iou']:.4f}")
        print(f"Average {phase} Loss for Epoch: {result['loss']:.4f}")
        return result
