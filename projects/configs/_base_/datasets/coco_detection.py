# dataset settings
dataset_type = 'CocoDataset'
data_root = 'data/dave'

file_client_args = dict(backend='disk')
classes = ('Animal', 'Bicycle', 'MotorBike', 'MotorizedTricycle', 'MultiWheeler', 'Pedestrian', 'Scooter', 'TriCycle')

train_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=file_client_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', file_client_args=file_client_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs',
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor'))
]
train_dataloader = dict(batch_size=2,
                        num_workers=2,
                        persistent_workers=True,
                        sampler=dict(type='DefaultSampler', shuffle=True),
                        batch_sampler=dict(type='AspectRatioBatchSampler'),
                        dataset=dict(
                            type=dataset_type,
                            data_root=data_root,
                            ann_file='annotations/dave_detection_annotations_train.json',
                            data_prefix=dict(img='frames/'),
                            metainfo=dict(classes=classes),
                            filter_cfg=dict(filter_empty_gt=True, min_size=32),
                            pipeline=train_pipeline))
val_dataloader = dict(batch_size=1,
                      num_workers=2,
                      persistent_workers=True,
                      drop_last=False,
                      sampler=dict(type='DefaultSampler', shuffle=False),
                      dataset=dict(
                          type=dataset_type,
                          data_root=data_root,
                          ann_file='annotations/dave_detection_annotations_val.json',
                          data_prefix=dict(img='frames/'),

                          metainfo=dict(classes=classes),
                          test_mode=True,
                          pipeline=test_pipeline))
                    
# test_dataloader = dict(batch_size=1,
#                       num_workers=2,
#                       persistent_workers=True,
#                       drop_last=False,
#                       sampler=dict(type='DefaultSampler', shuffle=False),
#                       dataset=dict(
#                           type=dataset_type,
#                           data_root=data_root,
#                           ann_file='annotations/dave_test.json',
#                           data_prefix=dict(img='frames/'),
#                           # classes=classes,
#                           # pin_memory=False,
#                           metainfo=dict(classes=classes),
#                           test_mode=True,
#                           pipeline=test_pipeline))
test_dataloader = val_dataloader



test_evaluator = dict(type='CocoMetric',
                     ann_file=data_root + 'annotations/dave_vru_detection_annotations_val.json',
                     metric='bbox',
                     format_only=False,
                     )
