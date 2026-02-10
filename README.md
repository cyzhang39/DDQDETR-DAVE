# DDQ-DETR Baseline (with DAVE Dataset)

We use the official DDQ-DETR implementation and run it on the DAVE
dataset in COCO format.

Official repo:
https://github.com/jshilong/DDQ/tree/ddq_detr

DAVE dataset (COCO format):\
https://huggingface.co/datasets/XijunWang/DAVE


## 1. Prepare the DAVE dataset

DDQ will load images as:

    DDQ
    ├── data
    │   ├── dave
    │   │   ├── annotations
    │   │   │      ├──dave_detection_annotations_train.json
    │   │   │      ├──dave_detection_annotations_val.json
    │   │   │      ├──dave_vru_detection_annotations_train.json
    │   │   │      ├──dave_vru_detection_annotations_val.json
    │   │   ├── frames

So just make sure:

-   filenames match the JSON exactly (.jpg/.JPG)



## 2. Using DAVE Instead of COCO

DAVE already follows COCO format, so **no conversion is needed**.

You only need to point DDQ to DAVE's annotation and image folders.



## 3. Files to Modify

Modify the dataset paths inside the DDQ config file you use.

### (1) data_root
DDQ/projects/configs/_base_/datasets/coco_detection.py
``` python
data_root = '/path/to/DAVE/'
```



### (2) Annotation files
DDQ/projects/configs/base/datasets/coco_detection.py


train/val/test_dataloader should have:

``` python
ann_file='annotations/dave_train/val/test.json',
data_prefix=dict(img='frames/'),
```




### (3) Image folder

``` python
data_prefix=dict(img='frames/')
```




## 4. Install & Basic Running

Follow the official DDQ instructions for:

-   environment setup
-   dependency installation
-   training commands

Example for Pytorch distributed(from DDQ):
Train

``` bash
sh tools/train.sh projects/configs/ddq_fcn/ddq_fcn_r50_1x.py 8 ./exp/ddq_fcn
```
Test

``` bash
sh tools/test.sh  projects/configs/ddq_fcn/ddq_fcn_r50_1x.py  path_to_checkpoint 8 --eval bbox
```

Refer to the DDQ repo for full details.











