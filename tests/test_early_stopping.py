"""Exercise checkpoint/resume with real CPU Adam updates and controlled validation IoUs."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from tools.trainer import Trainer


class TinySegmenter(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Conv2d(3, 4, 1)

    def forward(self, rgb, lidar, modality):
        output = self.head(rgb + lidar)
        if self.backbone == 'clft':
            return None, output
        return {key: output for key in ('rgb', 'lidar', 'cross_fusion')}


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = json.loads((Path(__file__).resolve().parents[1] / 'config.json').read_text())
        self.config['General'].update(device='cpu', early_stop_patience=2, save_epoch=2)
        self.config['Log']['logdir_fusion'] = str(self.root)
        self.batch = {'rgb': torch.randn(1, 3, 2, 2), 'lidar': torch.randn(1, 3, 2, 2),
                      'anno': torch.tensor([[[1, 2], [0, 0]]])}

    def make_trainer(self, epochs, checkpoint=None, backbone='clft'):
        self.config['General'].update(epochs=epochs, resume_training=checkpoint is not None,
                                      resume_training_model_path=checkpoint)
        factory = 'CLFT' if backbone == 'clft' else 'FusionNet'
        with patch('tools.trainer.' + factory, return_value=TinySegmenter(backbone)), \
                patch('tools.trainer.SummaryWriter'):
            return Trainer(self.config, SimpleNamespace(backbone=backbone))

    def train(self, epochs, scores, checkpoint=None, backbone='clft'):
        trainer = self.make_trainer(epochs, checkpoint, backbone)
        validate = Mock(side_effect=[
            dict(vehicle_loss=0.2, human_loss=0.3,
                 **(score if isinstance(score, dict) else
                    dict(loss=0.1, vehicle_iou=score, human_iou=0.5)))
            for score in scores
        ])
        setattr(trainer, 'validate_' + backbone, validate)
        getattr(trainer, 'train_' + backbone)([self.batch], [], 'cross_fusion')
        self.assertEqual(validate.call_count, len(scores))
        return trainer

    def legacy_checkpoint(self):
        self.train(1, [0.85])
        checkpoint = torch.load(self.root / 'checkpoint_0.pth', weights_only=True)
        del checkpoint['early_stopping_state_dict']
        del checkpoint['epoch_metrics']
        path = self.root / 'legacy.pth'
        torch.save(checkpoint, path)
        return path

    def test_all_three_records_survive_save_and_reload(self):
        # Each record comes from a different epoch. None is set in the last epoch.
        scores = [
            dict(vehicle_iou=0.70, human_iou=0.65, loss=0.40),
            dict(vehicle_iou=0.75, human_iou=0.50, loss=0.25),
            dict(vehicle_iou=0.90, human_iou=0.55, loss=0.30),
            dict(vehicle_iou=0.85, human_iou=0.52, loss=0.35),
            dict(vehicle_iou=0.80, human_iou=0.54, loss=0.32),
        ]
        expected = {'best_vehicle_iou': 0.90, 'best_human_iou': 0.65,
                    'lowest_overall_loss': 0.25}
        general = self.config['General']
        for backbone in ('clft', 'clfcn'):
            general.update(resume_best_vehicle_iou=True, resume_best_human_iou=False,
                           resume_lowest_overall_loss=False)
            self.train(5, scores, backbone=backbone)
            for filename in ('checkpoint_2.pth', 'progress_save/checkpoint_3.pth',
                             'progress_save/checkpoint_4.pth'):
                path = self.root / filename
                with self.subTest(backbone=backbone, file=filename):
                    saved = torch.load(path, map_location='cpu', weights_only=True)
                    state = saved['early_stopping_state_dict']
                    self.assertEqual({key: state[key] for key in expected}, expected)
                    for selected, value in expected.items():
                        general.update({'resume_' + key: key == selected for key in expected})
                        restored = self.make_trainer(6, path, backbone).early_stopping
                        self.assertEqual(restored.best, value)
                        self.assertEqual({key: restored.state_dict()[key] for key in expected}, expected)

    def test_progress_resume_stops_at_same_epoch_as_uninterrupted_run(self):
        for backbone in ('clft', 'clfcn'):
            with self.subTest(backbone=backbone):
                self.train(2, [0.85, 0.8], backbone=backbone)
                progress = self.root / 'progress_save'
                # The rounded tie must consume the last remaining patience epoch.
                resumed = self.train(6, [0.85001], progress / 'checkpoint_1.pth', backbone)
                self.assertEqual(resumed.early_stopping.count, 2)
                self.assertFalse((self.root / 'checkpoint_2.pth').exists())
                last = progress / 'checkpoint_2.pth'
                saved = torch.load(last, weights_only=True)
                self.assertEqual(saved['epoch_metrics']['valid']['vehicle_iou'], 0.85001)
                self.assertEqual(saved['early_stopping_state_dict']['best_vehicle_iou'], 0.85)
                stopped = self.train(6, [], last, backbone)
                self.assertTrue(stopped.early_stopping.should_stop)
                self.assertEqual(stopped.early_stopping.best, 0.85)
                self.assertEqual(next(iter(stopped.optimizer.state.values()))['step'].item(), 3)

    def test_human_iou_controls_saving_and_patience(self):
        self.config['General'].update(resume_best_vehicle_iou=False, resume_best_human_iou=True)
        self.train(3, [
            dict(vehicle_iou=0.85, human_iou=0.4, loss=0.5),
            dict(vehicle_iou=0.82, human_iou=0.6, loss=0.7),
            dict(vehicle_iou=0.91, human_iou=0.5, loss=0.3),
        ])
        self.assertTrue((self.root / 'checkpoint_1.pth').exists())
        self.assertFalse((self.root / 'checkpoint_2.pth').exists())

    def test_loss_can_exceed_one_and_small_decreases_count(self):
        self.config['General'].update(resume_best_vehicle_iou=False, resume_lowest_overall_loss=True)
        scores = [dict(vehicle_iou=0.8, human_iou=0.5, loss=value)
                  for value in (1.45, 1.44999, 1.44999, 1.5)]
        self.train(2, scores[:2], backbone='clfcn')
        best = self.root / 'checkpoint_1.pth'
        self.assertTrue(best.exists())
        resumed = self.train(6, scores[2:], best, 'clfcn')
        self.assertTrue(resumed.early_stopping.should_stop)
        self.assertFalse((self.root / 'checkpoint_2.pth').exists())

    def test_switch_uses_historical_human_best_and_resets_patience(self):
        self.train(2, [dict(vehicle_iou=0.85, human_iou=0.7, loss=0.5),
                       dict(vehicle_iou=0.8, human_iou=0.5, loss=0.3)])
        checkpoint = self.root / 'progress_save/checkpoint_1.pth'
        self.config['General'].update(resume_best_vehicle_iou=False, resume_best_human_iou=True)
        resumed = self.train(3, [dict(vehicle_iou=0.95, human_iou=0.6, loss=0.4)], checkpoint)
        self.assertEqual(resumed.early_stopping.best, 0.7)
        self.assertEqual(resumed.early_stopping.count, 1)
        self.assertFalse((self.root / 'checkpoint_2.pth').exists())
        self.assertEqual(resumed.early_stopping.state_dict()['lowest_overall_loss'], 0.3)

    def test_switch_from_vehicle_only_checkpoint_uses_saved_epoch_loss(self):
        self.train(1, [0.85])
        path = self.root / 'checkpoint_0.pth'
        checkpoint = torch.load(path, weights_only=True)
        checkpoint['early_stopping_state_dict'] = {'best_vehicle_iou': 0.85, 'count': 2}
        torch.save(checkpoint, path)
        self.config['General'].update(resume_best_vehicle_iou=False, resume_lowest_overall_loss=True)
        resumed = self.train(2, [dict(vehicle_iou=0.9, human_iou=0.6, loss=0.25)], path)
        self.assertEqual(resumed.early_stopping.best, 0.1)
        self.assertEqual(resumed.early_stopping.count, 1)
        self.assertFalse((self.root / 'checkpoint_1.pth').exists())

    def test_old_checkpoint_without_selected_metric_is_validated_once(self):
        self.train(1, [0.85])
        path = self.root / 'checkpoint_0.pth'
        checkpoint = torch.load(path, weights_only=True)
        checkpoint['early_stopping_state_dict'] = {'best_vehicle_iou': 0.85, 'count': 2}
        del checkpoint['epoch_metrics']
        torch.save(checkpoint, path)
        self.config['General'].update(resume_best_vehicle_iou=False, resume_best_human_iou=True)
        resumed = self.train(2, [dict(vehicle_iou=0.8, human_iou=0.65, loss=0.4),
                                 dict(vehicle_iou=0.82, human_iou=0.6, loss=0.3)], path)
        self.assertEqual(resumed.early_stopping.best, 0.65)
        self.assertEqual(resumed.early_stopping.count, 1)
        self.assertEqual(resumed.early_stopping.state_dict()['best_vehicle_iou'], 0.85)

    def test_invalid_selection_fails_before_constructing_model(self):
        for vehicle, human in [(False, False), (True, True), (0.8, False)]:
            with self.subTest(vehicle=vehicle, human=human):
                self.config['General'].update(resume_best_vehicle_iou=vehicle, resume_best_human_iou=human)
                with self.assertRaisesRegex(ValueError, 'exactly one'):
                    Trainer(self.config, SimpleNamespace(backbone='clft'))

    def test_epoch_metrics_in_best_and_progress_files(self):
        # A fixed classifier lets us check the class means across uneven batches.
        self.config['General'].update(epochs=1, save_epoch=1)
        self.config['CLFT']['clft_lr'] = self.config['CLFCN']['clfcn_lr'] = 0.
        extra = dict(self.batch, anno=torch.tensor([[[1, 1], [1, 3]]]))
        for backbone, scale in [('clft', 1), ('clfcn', 3)]:
            with self.subTest(backbone=backbone):
                model = TinySegmenter(backbone)
                with torch.no_grad():
                    model.head.weight.zero_()
                    model.head.bias.copy_(torch.tensor([0., 2., 1., 0.]))
                factory = 'CLFT' if backbone == 'clft' else 'FusionNet'
                with patch('tools.trainer.' + factory, return_value=model), patch('tools.trainer.SummaryWriter'):
                    trainer = Trainer(self.config, SimpleNamespace(backbone=backbone))
                getattr(trainer, 'train_' + backbone)([self.batch], [self.batch, extra], 'cross_fusion')
                best = torch.load(self.root / 'checkpoint_0.pth', weights_only=True)
                periodic = torch.load(self.root / 'progress_save/checkpoint_0.pth', weights_only=True)
                metrics = best['epoch_metrics']
                self.assertEqual(metrics, periodic['epoch_metrics'])
                self.assertAlmostEqual(metrics['train']['vehicle_iou'], 1/4)
                self.assertAlmostEqual(metrics['valid']['vehicle_iou'], 4/7)
                nll = -model.head.bias.detach().log_softmax(0).tolist()[1]
                for split in ('train', 'valid'):
                    self.assertEqual(metrics[split]['human_iou'], 0.)
                    self.assertAlmostEqual(metrics[split]['vehicle_loss'], scale * nll, places=5)
                    self.assertAlmostEqual(metrics[split]['human_loss'], scale * (nll + 1), places=5)
                # The weighted training loss also includes two background pixels.
                self.assertAlmostEqual(metrics['train']['loss'], scale * (nll + 14/16), places=5)
                self.assertAlmostEqual(metrics['valid']['loss'], scale * (nll + 7/16), places=5)

    def test_improvement_resets_count_before_saving_best(self):
        self.train(3, [0.8, 0.75, 0.85])
        best = self.root / 'checkpoint_2.pth'
        resumed = self.train(4, [0.84], best)
        self.assertEqual(resumed.early_stopping.count, 1)
        self.assertEqual(resumed.early_stopping.best, 0.85)
        self.assertFalse((self.root / 'checkpoint_3.pth').exists())

    def test_absent_class_has_no_loss(self):
        self.batch['anno'] = torch.tensor([[[1, 1], [0, 3]]])
        self.train(1, [0.85])
        saved = torch.load(self.root / 'checkpoint_0.pth', weights_only=True)
        metrics = saved['epoch_metrics']['train']
        self.assertIsNone(metrics['human_loss'])
        self.assertGreater(metrics['vehicle_loss'], 0)

    def test_legacy_best_is_validated_once_before_training(self):
        resumed = self.train(2, [0.85, 0.8], self.legacy_checkpoint())
        self.assertEqual(resumed.early_stopping.best, 0.85)
        self.assertEqual(resumed.early_stopping.count, 1)
        self.assertFalse((self.root / 'checkpoint_1.pth').exists())
        self.assertEqual(next(iter(resumed.optimizer.state.values()))['step'].item(), 2)

    def test_legacy_config_skips_extra_validation(self):
        old = self.legacy_checkpoint()
        del self.config['General']['resume_best_human_iou']
        del self.config['General']['resume_lowest_overall_loss']
        self.config['General'].update(resume_best_vehicle_iou=0.9, resume_early_stop_count=1)
        resumed = self.train(5, [0.87], old)
        self.assertTrue(resumed.early_stopping.should_stop)
        self.assertEqual(resumed.early_stopping.best, 0.9)

    def test_reset_lr_restarts_epoch_and_stopping_history(self):
        self.train(2, [0.85, 0.8])
        self.config['General']['reset_lr'] = True
        restarted = self.train(1, [0.6], self.root / 'progress_save' / 'checkpoint_1.pth')
        self.assertEqual(restarted.early_stopping.best, 0.6)
        self.assertEqual(restarted.early_stopping.count, 0)
