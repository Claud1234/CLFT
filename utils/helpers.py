#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
from pathlib import Path

import cv2
import torch
import numpy as np


label_colors_list = [
        (0, 0, 0),        # B
        (0, 255, 0),            # G
        (0, 0, 255),            # R
        (100, 100, 100)]

# all the classes that are present in the dataset
ALL_CLASSES = ['background', 'vehicle', 'human', 'ignore']

"""
This (`class_values`) assigns a specific class label to each of the classes.
For example, `vehicle=0`, `human=1`, and so on.
"""
class_values = [ALL_CLASSES.index(cls.lower()) for cls in ALL_CLASSES]


def waymo_anno_class_relabel(annotation):
    """
    Reassign the indices of the objects in annotation(PointCloud);
    :parameter annotation: 0->ignore, 1->vehicle, 2->pedestrian, 3->sign,
                            4->cyclist, 5->background
    :return annotation: 0->background+sign, 1->vehicle
                            2->pedestrian+cyclist, 3->ignore
    """
    annotation = np.array(annotation)

    mask_ignore = annotation == 0
    mask_sign = annotation == 3
    mask_cyclist = annotation == 4
    mask_background = annotation == 5

    annotation[mask_sign] = 0
    annotation[mask_background] = 0
    annotation[mask_cyclist] = 2
    annotation[mask_ignore] = 3

    return torch.from_numpy(annotation).unsqueeze(0).long() # [H,W]->[1,H,W]


def waymo_anno_class_relabel_1(annotation):
    """
    Reassign the indices of the objects in annotation(PointCloud);
    :parameter annotation: 0->ignore, 1->vehicle, 2->pedestrian, 3->sign,
                            4->cyclist, 5->background
    :return annotation: 0->background, 1-> cyclist 2->pedestrain, 3->sign,
                            4->ignore+vehicle
    """
    annotation = np.array(annotation)

    mask_ignore = annotation == 0
    mask_vehicle = annotation == 1
    mask_cyclist = annotation == 4
    mask_background = annotation == 5

    annotation[mask_background] = 0
    annotation[mask_cyclist] = 1
    annotation[mask_ignore] = 4
    annotation[mask_vehicle] = 4

    return torch.from_numpy(annotation).unsqueeze(0).long() # [H,W]->[1,H,W]


def draw_test_segmentation_map(outputs):
    labels = torch.argmax(outputs.squeeze(), dim=0).detach().cpu().numpy()
    # labels = outputs.squeeze().detach().cpu().numpy()
    red_map = np.zeros_like(labels).astype(np.uint8)
    green_map = np.zeros_like(labels).astype(np.uint8)
    black_map = np.zeros_like(labels).astype(np.uint8)

    for label_num in range(0, len(label_colors_list)):
        if label_num in class_values:
            idx = labels == label_num
            red_map[idx] = np.array(label_colors_list)[label_num, 0]
            green_map[idx] = np.array(label_colors_list)[label_num, 1]
            black_map[idx] = np.array(label_colors_list)[label_num, 2]

    segmented_image = np.stack([red_map, green_map, black_map], axis=2)
    return segmented_image


def image_overlay(image, segmented_image):
    alpha = 0.4  # how much transparency to apply
    beta = 1 - alpha  # alpha + beta should equal 1
    gamma = 0  # scalar added to each sum
    cv2.addWeighted(segmented_image, alpha, image, beta, gamma, image)
    return image


def save_model_dict(config, epoch, model, modality, optimizer, save_check=False, *,
                    early_stopping, epoch_metrics):
    """Save model, optimizer and stopping history from the same validation epoch."""
    log_key = 'logdir_fusion' if modality == 'cross_fusion' else f'logdir_{modality}'
    directory = Path(config['Log'][log_key])
    if save_check:
        directory /= 'progress_save'
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({
        'epoch': epoch,
        'epoch_metrics': epoch_metrics,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'early_stopping_state_dict': early_stopping.state_dict(),
    }, directory / f'checkpoint_{epoch}.pth')


def adjust_learning_rate_clft(config, optimizer, epoch):
    """Decay the learning rate based on schedule"""
    epoch_max = config['General']['epochs']
    momentum = config['CLFT']['lr_momentum']
    # lr = config['General']['dpt_lr'] * (1-epoch/epoch_max)**0.9
    lr = config['CLFT']['clft_lr'] * (momentum ** epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


def adjust_learning_rate_clfcn(config, optimizer, epoch):
    """Decay the learning rate based on schedule"""
    epoch_max = config['General']['epochs']
    coefficient = config['CLFCN']['lr_coefficient']
    lr = config['CLFCN']['clfcn_lr'] * (1 - epoch/epoch_max) ** coefficient
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr

# def adjust_learning_rate_semi(config, model, optimizer, epoch, epoch_max):
#     mid_epoch = epoch_max/2
#     if epoch <= mid_epoch:
#         if model == 'rgb':
#             lr = np.exp(-(1-epoch/mid_epoch)**2)*config['General']['fcn'][
#                 'lr_rgb_semi']
#         elif model == 'lidar':
#             lr = np.exp(-(1-epoch/mid_epoch)**2)*config['General']['fcn'][
#                 'lr_lidar_semi']
#         elif model == 'fusion':
#             lr = np.exp(-(1-epoch/mid_epoch)**2)*config['General']['fcn'][
#                 'lr_fusion_semi']
#     else:
#         if model == 'rgb':
#             lr = config['General']['fcn'][
#                 'lr_rgb_semi'] * (1 - epoch/epoch_max)**0.9
#         elif model == 'lidar':
#             lr = config['General']['fcn'][
#                 'lr_lidar_semi'] * (1 - epoch/epoch_max)**0.9
#         elif model == 'fusion':
#             lr = config['General']['fcn'][
#                 'lr_fusion_semi'] * (1 - epoch/epoch_max)**0.9
#
#     for param_group in optimizer.param_groups:
#         param_group['lr'] = lr
#
#     return lr


class EarlyStopping:
    """Track validation records for all metrics, with patience for the selected one."""

    # Checkpoint field -> validation metric. Config switches use the resume_ prefix.
    metrics = {'best_vehicle_iou': 'vehicle_iou',
               'best_human_iou': 'human_iou',
               'lowest_overall_loss': 'loss'}

    def __init__(self, config):
        general = config['General']
        self.patience = general['early_stop_patience']
        self.count = 0
        self.records = dict.fromkeys(self.metrics.values())
        options = {key: general.get('resume_' + key, False) for key in self.metrics}
        self.legacy_baseline = None
        # Older configs had only a nullable numeric vehicle IoU baseline.
        if ('resume_best_human_iou' not in general and 'resume_lowest_overall_loss' not in general
                and not isinstance(general.get('resume_best_vehicle_iou'), bool)):
            self.legacy_baseline = general.get('resume_best_vehicle_iou')
            self.monitor = 'vehicle_iou'
        else:
            if not all(isinstance(value, bool) for value in options.values()) or sum(options.values()) != 1:
                raise ValueError('Set exactly one of resume_best_vehicle_iou, resume_best_human_iou, '
                                 'resume_lowest_overall_loss to true and the others to false.')
            self.monitor = next(self.metrics[key] for key, enabled in options.items() if enabled)

    @property
    def best(self):
        return self.records[self.monitor]

    @property
    def should_stop(self):
        return self.count > 0 and self.count >= self.patience

    def state_dict(self):
        return {'monitor': self.monitor, 'count': self.count,
                **{key: self.records[metric] for key, metric in self.metrics.items()}}

    def load_state_dict(self, state, valid=None):
        """Old checkpoints tracked only vehicle IoU, sometimes with epoch metrics."""
        valid = valid or {}
        for key, metric in self.metrics.items():
            value = state.get(key)
            if value is None:
                value = valid.get(metric)
            if value is not None and math.isfinite(value):
                self.records[metric] = self._score(metric, value)

        previous = state.get('monitor', 'vehicle_iou')
        self.count = 0
        if previous == self.monitor and self.best is not None:
            count = state.get('count', 0)
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise ValueError('Early stopping count must be a nonnegative integer')
            self.count = count

    @staticmethod
    def _score(metric, value):
        if not math.isfinite(value) or value < 0 or (metric != 'loss' and value > 1):
            raise ValueError(f'Invalid validation {metric}: {value}')
        return value if metric == 'loss' else round(value, 4)

    def update(self, valid):
        """Update all records before saving. Only the chosen metric controls patience."""
        improved = False
        for metric in self.metrics.values():
            value = valid[metric]
            # An absent class may have undefined IoU while another metric is monitored.
            if metric != self.monitor and not math.isfinite(value):
                continue
            score = self._score(metric, value)
            best = self.records[metric]
            if best is None or (score < best if metric == 'loss' else score > best):
                self.records[metric] = score
                if metric == self.monitor:
                    improved = True
        self.count = 0 if improved else self.count + 1
        return improved
