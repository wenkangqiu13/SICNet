auto_scale_lr = {'base_batch_size': 16, 'enable': False}

backend_args = None

base_lr = 0.004

checkpoint = None

custom_hooks = [{'ema_type': 'ExpMomentumEMA',
  'momentum': 0.0002,
  'priority': 49,
  'type': 'EMAHook',
  'update_buffers': True},
 {'switch_epoch': 280,
  'switch_pipeline': [{'backend_args': None, 'type': 'LoadImageFromFile'},
                      {'type': 'LoadAnnotations', 'with_bbox': True},
                      {'keep_ratio': True,
                       'ratio_range': (0.5, 2.0),
                       'scale': (1280, 1280),
                       'type': 'RandomResize'},
                      {'crop_size': (1280, 1280), 'type': 'RandomCrop'},
                      {'type': 'YOLOXHSVRandomAug'},
                      {'prob': 0.5, 'type': 'RandomFlip'},
                      {'pad_val': {'img': (114, 114, 114)},
                       'size': (1280, 1280),
                       'type': 'Pad'},
                      {'type': 'PackDetInputs'}],
  'type': 'PipelineSwitchHook'}]

dataset_type = 'visdroneDataset'

default_hooks = {'checkpoint': {'interval': 1,
                'max_keep_ckpts': 1,
                'rule': 'greater',
                'save_best': 'coco/bbox_mAP_50',
                'save_last': True,
                'type': 'CheckpointHook'},
 'logger': {'interval': 50, 'type': 'LoggerHook'},
 'param_scheduler': {'type': 'ParamSchedulerHook'},
 'sampler_seed': {'type': 'DistSamplerSeedHook'},
 'timer': {'type': 'IterTimerHook'},
 'visualization': {'type': 'DetVisualizationHook'}}

default_scope = 'mmdet'

env_cfg = {'cudnn_benchmark': False,
 'dist_cfg': {'backend': 'nccl'},
 'mp_cfg': {'mp_start_method': 'spawn', 'opencv_num_threads': 0}}

img_scales = [(1280, 1280), (320, 320), (960, 960)]

interval = 10

launcher = 'none'

load_from = None

log_level = 'INFO'

log_processor = {'by_epoch': True, 'type': 'LogProcessor', 'window_size': 50}

max_epochs = 400

model = {'backbone': {'act_cfg': {'inplace': True, 'type': 'SiLU'},
              'arch': 'P5',
              'channel_attention': True,
              'deepen_factor': 0.167,
              'expand_ratio': 0.375,
              'init_cfg': None,
              'norm_cfg': {'type': 'SyncBN'},
              'type': 'SCM',
              'widen_factor': 0.375},
 'bbox_head': {'act_cfg': {'inplace': True, 'type': 'SiLU'},
               'anchor_generator': {'offset': 0,
                                    'strides': [8, 16, 32],
                                    'type': 'MlvlPointGenerator'},
               'bbox_coder': {'type': 'DistancePointBBoxCoder'},
               'exp_on_reg': False,
               'feat_channels': 96,
               'in_channels': 96,
               'loss_bbox': {'loss_weight': 2.0, 'type': 'GIoULoss'},
               'loss_cls': {'beta': 2.0,
                            'loss_weight': 1.0,
                            'type': 'QualityFocalLoss',
                            'use_sigmoid': True},
               'norm_cfg': {'type': 'SyncBN'},
               'num_classes': 4,
               'pred_kernel_size': 1,
               'share_conv': True,
               'stacked_convs': 2,
               'type': 'RTMDetSepBNHead',
               'with_objectness': False},
 'data_preprocessor': {'batch_augments': None,
                       'bgr_to_rgb': False,
                       'mean': [103.53, 116.28, 123.675],
                       'std': [57.375, 57.12, 58.395],
                       'type': 'DetDataPreprocessor'},
 'neck': {'act_cfg': {'inplace': True, 'type': 'SiLU'},
          'expand_ratio': 0.5,
          'in_channels': [96, 192, 384],
          'norm_cfg': {'type': 'SyncBN'},
          'num_csp_blocks': 1,
          'out_channels': 96,
          'type': 'SIMBA'},
 'test_cfg': {'max_per_img': 300,
              'min_bbox_size': 0,
              'nms': {'iou_threshold': 0.65, 'type': 'nms'},
              'nms_pre': 30000,
              'score_thr': 0.001},
 'train_cfg': {'allowed_border': -1,
               'assigner': {'topk': 13, 'type': 'DynamicSoftLabelAssigner'},
               'debug': False,
               'pos_weight': -1},
 'type': 'RTMDet'}

optim_wrapper = {'optimizer': {'lr': 0.004, 'type': 'AdamW', 'weight_decay': 0.05},
 'paramwise_cfg': {'bias_decay_mult': 0, 'bypass_duplicate': True, 'norm_decay_mult': 0},
 'type': 'OptimWrapper'}

param_scheduler = [{'begin': 0, 'by_epoch': False, 'end': 1000, 'start_factor': 1e-05, 'type': 'LinearLR'},
 {'T_max': 150,
  'begin': 150,
  'by_epoch': True,
  'convert_to_iter_based': True,
  'end': 300,
  'eta_min': 0.0002,
  'type': 'CosineAnnealingLR'}]

resume = False

stage2_num_epochs = 20

test_cfg = {'type': 'TestLoop'}

test_dataloader = {'batch_size': 1,
 'dataset': {'ann_file': 'data/coco/annotations/instances_test2017.json',
             'data_prefix': {'img': 'data/coco/test2017/'},
             'pipeline': [{'backend_args': None, 'type': 'LoadImageFromFile'},
                          {'keep_ratio': True, 'scale': (1280, 1280), 'type': 'Resize'},
                          {'pad_val': {'img': (114, 114, 114)},
                           'size': (1280, 1280),
                           'type': 'Pad'},
                          {'type': 'LoadAnnotations', 'with_bbox': True},
                          {'meta_keys': ('img_id',
                                         'img_path',
                                         'ori_shape',
                                         'img_shape',
                                         'scale_factor'),
                           'type': 'PackDetInputs'}],
             'test_mode': True,
             'type': 'CocoDataset',
             'metainfo': {'classes': ('car', 'van', 'truck', 'bus')}},
 'drop_last': False,
 'num_workers': 2,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}

test_evaluator = {'ann_file': 'data/coco/annotations/instances_test2017.json',
 'metric': 'bbox',
 'proposal_nums': (100, 1, 10),
 'type': 'CocoMetric'}

train_cfg = {'dynamic_intervals': [(280, 1)],
 'max_epochs': 400,
 'type': 'EpochBasedTrainLoop',
 'val_interval': 1}

train_dataloader = {'batch_size': 16,
 'dataset': {'ann_file': 'data/coco/annotations/instances_train2017.json',
             'data_prefix': {'img': 'data/coco/train2017/'},
             'filter_cfg': {'filter_empty_gt': True, 'min_size': 32},
             'pipeline': [{'backend_args': None, 'type': 'LoadImageFromFile'},
                          {'type': 'LoadAnnotations', 'with_bbox': True},
                          {'img_scale': (1280, 1280),
                           'pad_val': 114.0,
                           'type': 'CachedMosaic'},
                          {'keep_ratio': True,
                           'ratio_range': (0.5, 2.0),
                           'scale': (1280, 1280),
                           'type': 'RandomResize'},
                          {'crop_size': (1280, 1280), 'type': 'RandomCrop'},
                          {'type': 'YOLOXHSVRandomAug'},
                          {'prob': 0.5, 'type': 'RandomFlip'},
                          {'pad_val': {'img': (114, 114, 114)},
                           'size': (1280, 1280),
                           'type': 'Pad'},
                          {'img_scale': (1280, 1280),
                           'max_cached_images': 20,
                           'pad_val': (114, 114, 114),
                           'ratio_range': (1.0, 1.0),
                           'type': 'CachedMixUp'},
                          {'type': 'PackDetInputs'}],
             'type': 'CocoDataset',
             'metainfo': {'classes': ('car', 'van', 'truck', 'bus')}},
 'num_workers': 2,
 'persistent_workers': True,
 'pin_memory': True,
 'sampler': {'shuffle': True, 'type': 'DefaultSampler'}}

tta_model = {'tta_cfg': {'max_per_img': 100, 'nms': {'iou_threshold': 0.6, 'type': 'nms'}},
 'type': 'DetTTAModel'}

tta_pipeline = [{'backend_args': None, 'type': 'LoadImageFromFile'},
 {'transforms': [[{'keep_ratio': True, 'scale': (1280, 1280), 'type': 'Resize'}],
                 [{'prob': 1.0, 'type': 'RandomFlip'}, {'prob': 0.0, 'type': 'RandomFlip'}],
                 [{'pad_val': {'img': (114, 114, 114)}, 'size': (1280, 1280), 'type': 'Pad'}],
                 [{'type': 'LoadAnnotations', 'with_bbox': True}],
                 [{'meta_keys': ('img_id',
                                 'img_path',
                                 'ori_shape',
                                 'img_shape',
                                 'scale_factor',
                                 'flip',
                                 'flip_direction'),
                   'type': 'PackDetInputs'}]],
  'type': 'TestTimeAug'}]

val_cfg = {'type': 'ValLoop'}

val_dataloader = {'batch_size': 1,
 'dataset': {'ann_file': 'data/coco/annotations/instances_val2017.json',
             'data_prefix': {'img': 'data/coco/val2017/'},
             'pipeline': [{'backend_args': None, 'type': 'LoadImageFromFile'},
                          {'keep_ratio': True, 'scale': (1280, 1280), 'type': 'Resize'},
                          {'pad_val': {'img': (114, 114, 114)},
                           'size': (1280, 1280),
                           'type': 'Pad'},
                          {'type': 'LoadAnnotations', 'with_bbox': True},
                          {'meta_keys': ('img_id',
                                         'img_path',
                                         'ori_shape',
                                         'img_shape',
                                         'scale_factor'),
                           'type': 'PackDetInputs'}],
             'test_mode': True,
             'type': 'CocoDataset',
             'metainfo': {'classes': ('car', 'van', 'truck', 'bus')}},
 'num_workers': 2,
 'persistent_workers': True,
 'sampler': {'shuffle': False, 'type': 'DefaultSampler'}}

val_evaluator = {'ann_file': 'data/coco/annotations/instances_val2017.json',
 'metric': 'bbox',
 'proposal_nums': (100, 1, 10),
 'type': 'CocoMetric'}

vis_backends = [{'type': 'LocalVisBackend'}]

visualizer = {'name': 'visualizer',
 'type': 'DetLocalVisualizer',
 'vis_backends': [{'type': 'LocalVisBackend'}]}

work_dir = 'work_dirs/sicnet'

