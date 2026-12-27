#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Model evaluation metrics Python scripts

Created on June 18th, 2021
'''
import torch
import torch.nn.functional as F
import numpy as np

'''
                         annotation
           |-----------|------------|------------
           |           | vehicle(1) | human(2)
prediction |vehicle(1) |     a      |     b
           |human(2)   |     c      |     d

IoU(1) = a / (a + b + c)
IoU(2) = d / (b + c + d)

precision(1) = a / (a + b)
precision(2) = d / (c + d)

recall(1) = a / (a + c)
recall(2) = d / (b + d)
'''


class EpochMetrics:
    """Accumulate vehicle and human metrics without retaining any training graphs."""

    def __init__(self):
        self.batches = 0
        self.loss = 0.0
        self.overlap = self.labels = self.union = self.class_loss = 0

    @torch.no_grad()
    def update(self, loss, heads, anno, overlap, labels, union):
        self.batches += 1
        self.loss += loss.item()
        self.overlap += overlap
        self.labels += labels
        self.union += union
        # Per-class means exclude the class weights used by the training objective.
        # Sum over the same heads as the total loss, then count each pixel once.
        pixel_loss = sum(F.cross_entropy(head, anno, reduction='none') for head in heads)
        self.class_loss += torch.stack([
            (pixel_loss * (anno == cls)).sum() for cls in (1, 2)
        ])

    def compute(self):
        result = {'loss': self.loss / self.batches}
        iou = (self.overlap / self.union).tolist()
        class_loss = (self.class_loss / self.labels.clamp_min(1)).tolist()
        counts = self.labels.tolist()
        for index, name in enumerate(('vehicle', 'human')):
            result[f'{name}_iou'] = iou[index]
            result[f'{name}_loss'] = class_loss[index] if counts[index] else None
        return result


def _class_counts(values, num_classes):
    # Integer class labels only: reductions avoid histogram backend limitations.
    return torch.stack([(values == cls).sum(dtype=torch.float32)
                        for cls in range(1, num_classes + 1)])


def find_overlap(n_classes, output, anno):
    '''
    This is the function for the IEEE-TIV jounrnal paper, which only consider the Vehicle and Human(pedestrian+cyclist)
    :param n_classes: Number of classes
    :param output: 'fusion' output batch (8, 4, 160, 480)
    :param anno: annotation batch (8, 160, 480)
    :return: histogram statistic of overlap, prediction and annotation, union
    '''
    # 0 -> background, 1-> vehicle,  2-> human (ped+cyclist), 3 -> ignore,
    # 4 -> cyclist.
    n_classes = n_classes - 1
    # Return each pixel value as either 0 or 1 or 2 or 3, which
    # represent different classes.
    _, pred_indices = torch.max(output, dim=1)  # (8, 160, 480)

    pred_indices[anno == 3] = 0

    # If pixel value in anno is 4(ignore), then it is False;
    # if pixel value in anno is 2 or 3, then it is True.
#    labeled = (anno > 1) * (anno <= n_classes)  # (8, 160, 480)
    # For 'label.long()', True will be 1, False will be 0.
    # In prediction, if value is 2 or 3, then no change;
    #                if value is 4, then change to 0
#    pred_indices = pred_indices * labeled.long()
    # If pixel value in prediction is same as anno, then keep it same;
    # if pixel value in prediction is not same as anno, then change to 0
    overlap = pred_indices * (pred_indices == anno).long()  # (8, 160, 480)

    # (a, d)
    area_overlap = _class_counts(overlap, n_classes - 1)
    # ((a + b), (c + d)
    area_pred = _class_counts(pred_indices, n_classes - 1)
    # ((a + c), (b + d)
    area_label = _class_counts(anno, n_classes - 1)
    # ((a + b + c), (b + c + d)
    area_union = area_pred + area_label - area_overlap

#     area_overlap = overlap.float().sum((1, 2))
#     area_pred = pred_indices.float().sum((1,2))
#     area_label = anno.float().sum((1,2))
#     area_union = (anno | pred_indices).float().sum((1,2))
    assert (area_overlap <= area_label).all(),\
        "Intersection area should be smaller than Union area"

    return area_overlap, area_pred, area_label, area_union


def find_overlap_1(n_classes, output, anno):
    '''
    This is the function for the conference summary paper, ignore the car, consider pedestrian, cyclist and sign.
    :param n_classes: Number of classes
    :param output: 'fusion' output batch (8, 4, 160, 480)
    :param anno: annotation batch (8, 160, 480)
    :return: histogram statistic of overlap, prediction and annotation, union
    '''
    # 0->background, 1-> cyclist 2->pedestrain, 3->sign, 4->ignore+vehicle.
    n_classes = n_classes - 1
    # Return each pixel value as either 0 or 1 or 2 or 3 or 4, which
    # represent different classes.
    _, pred_indices = torch.max(output, dim=1)  # (8, 160, 480)

    pred_indices[anno == 4] = 0

    # If pixel value in anno is 4(ignore), then it is False;
    # if pixel value in anno is 2 or 3, then it is True.
#    labeled = (anno > 1) * (anno <= n_classes)  # (8, 160, 480)
    # For 'label.long()', True will be 1, False will be 0.
    # In prediction, if value is 2 or 3, then no change;
    #                if value is 4, then change to 0
#    pred_indices = pred_indices * labeled.long()
    # If pixel value in prediction is same as anno, then keep it same;
    # if pixel value in prediction is not same as anno, then change to 0
    overlap = pred_indices * (pred_indices == anno).long()  # (8, 160, 480)

    # (a, d)
    area_overlap = _class_counts(overlap, n_classes - 1)
    # ((a + b), (c + d)
    area_pred = _class_counts(pred_indices, n_classes - 1)
    # ((a + c), (b + d)
    area_label = _class_counts(anno, n_classes - 1)
    # ((a + b + c), (b + c + d)
    area_union = area_pred + area_label - area_overlap

#     area_overlap = overlap.float().sum((1, 2))
#     area_pred = pred_indices.float().sum((1,2))
#     area_label = anno.float().sum((1,2))
#     area_union = (anno | pred_indices).float().sum((1,2))
    assert (area_overlap <= area_label).all(), "Intersection area should be smaller than Union area"

    return area_overlap, area_pred, area_label, area_union


def auc_ap(precision, recall):
    '''
    Calculating AUC AP as defined in PASCAL VOC 2010
    :param precision: The tensor of precision of each batch for one class.
    :param recall: The tensor of recall of each batch for one class.
    :return auc_ap: Area-Under-Curve Average Precision
    '''
    # Reorganize precision-recall as the ascending order of recall values
    precision_list = precision.cpu().numpy()
    recall_list = recall.cpu().numpy()
    reordering_indices = np.argsort(recall_list)
    recall_ordered = recall_list[reordering_indices]
    precision_ordered = precision_list[reordering_indices]

    # Concatenate the point (0,0) and (1,0) to PR-curve, in case the minimum
    # (recall, precision) is far from (0,0). For example, if minimum point is
    # (0.9, 0.9), auc_ap should include area (0-0.9, 0-0.9).
    recall_concat = np.concatenate([[0.0], recall_ordered, [1.0]])
    prec_concat = np.concatenate([[0.0], precision_ordered, [0.0]])

    # Refer to VOC 2010 devkit_doc 3.4.1 "setting the precision for recall r
    # to the maximum precision obtained for any recall r′ ≥ r.
    
    for i in range(len(prec_concat)-1, 0, -1):
        prec_concat[i-1] = np.maximum(prec_concat[i-1], prec_concat[i])

    diff_idx = np.where(recall_concat[1:] != recall_concat[:-1])[0]

    auc_ap = np.sum((recall_concat[diff_idx + 1] - recall_concat[diff_idx]) *
                    prec_concat[diff_idx + 1])

    return auc_ap
