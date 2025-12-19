# Skeleton Integrity

If vast amounts of video data are available, but only a small subset of frames can be labelled and used for model training, the selection of frames for this subset really matters. Skeleton integrity is a metric for **selecting the highest utility frames for fine-tuning of a pose estimation model**. As such it presupposes the existence of a pre-trained model. It works by estimating the benefit of single frames for fine-tuning by analyzing the model's predictions.

This code was built around the **MMPose** framework in python.

## Workflow
 The general workflow is sketched below:

<img src="imgs/skeleton_integrity_workflow.png" width="795" height="593"/>

The workflow is ment to be run by executing **skeleton_integrity_workflow.py**, which one-by-one runs scripts from utils/. However, **each of these scripts can be used on its own** as well (see skeleton_integrity_workflow.py for hints about the presupposed order).


## Setup
tested with Python 3.8

### clone repo and install dependencies
```
$ git clone https://github.com/db-fh/skeleton_integrity.git
$ cd skeleton_integrity
$ python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117
$ python -m pip install -r requirements.txt
```
**Note:** you may need to **adjust torch version according to your CUDA needs**.

### install mmlab suite
```
$ python -m pip install -U openmim
$ mim install mmcv==2.0.1
$ mim install mmdeploy==1.3.1
$ mim install mmdet==3.2.0
$ mim install mmengine==0.10.3
$ mim install mmpretrain==1.2.0
$ mim install mmyolo==0.6.0
```

### install mmpose
```
$ git clone https://github.com/open-mmlab/mmpose.git
$ cd mmpose
$ pip install -r requirements.txt
$ pip install -v -e .
```

## Preparations

### 1. prepare videos (optional)

Some optional preparatory steps are:

1. If your camera is wide-angle, it makes sense to first **undistort** the video.

2. If you have a lot of video data, I recommend an initial **subsampling** step (e.g. using only every 5th frame and discarding the rest).

### 2. calibrate skeleton integrity

The skeleton integrity metric requires the ground truth distances (in pixels) between certain keypoints. These are obtained by labelling some images (at least one) and calculating the average for the chosen distances. These values then need to be put into the **IDEAL_SKELETON_RATIOS** structure in the **analyze_skeleton_integrity.py** script. The solid lines in the image below show my selection, the dashed lines an alternative.

<img src="imgs/skeleton_integrity.png" width="476" height="342"/>

The function **utils.get_skeleton_integrity_metrics** can be used for extracting these metrics from a COCO annotation file.

### 3. adjust configs

1. **skeleton_integrity_config.py**: Adjust all marked settings.

2. **cluster_config.py**: Set an experiment name and add the paths to all videos.

3. **train_val_config.py**: Specify output dir (same as save_root in skeleton_integrity_config.py) and decide on the sample distribution across easy/medium/hard for train and val. **This will decide the size of the final dataset**.

## Usage

```
python skeleton_integrity_workflow.py
```

## Outputs

All outputs will be saved to <save_root> in skeleton_integrity_config.py The final dataset will be saved to:

> * final_data/<exp_dir_name>/**train**/
> * final_data/<exp_dir_name>/**val**/

 Below other important outputs are listed.

### configs
* <exp_dir_name>/frame_selection/**cluster.json**: the global cluster IDs for all frames (across all videos) and the local frame IDs of the most dissimilar frames relative to each video 
* <exp_dir_name>/mmpose/visualizations/**coco<...>.json**: the predictions of the model converted to the COCO format
* <exp_dir_name>/frame_selection/**skeleton_integrity_<...>.json**: the frame IDs of the selected frames per category
* <exp_dir_name>/frame_selection/**train_val_descriptor.json**: the paths to the selected frames of the created training and validation set

### data
* <exp_dir_name>/frame_selection/**easy**/
* <exp_dir_name>/frame_selection/**medium**/
* <exp_dir_name>/frame_selection/**hard**/

here all <top_n_frames> frames will be saved per category from which the final dataset is sampled

### full list of outputs
```
outputs/
    <exp_dir_name>/
        frame_selection/
            "cluster.json"
            "cluster_keyframes_<videoname>.mp4"
            ...
            "cluster_keyframes_merged.mp4"
            "median_skeleton_divergences.png"
            "skeleton_integrity_coco_vitpose_cluster_keyframes_merged.json"
            "train_val_descriptor.json"
            easy/
                "easy_cluster_keyframes_merged_<frame_id>.png"
                ...
            medium/
                "medium_cluster_keyframes_merged_<frame_id>.png"
                ...
            hard/
                "hard_cluster_keyframes_merged_<frame_id>.png"
                ...
        mmpose/
            visualizations/
                "<frame_id>.json"
                ...
            "vitpose_cluster_keyframes_merged.mp4"
            "coco_vitpose_cluster_keyframes_merged.json"
            predictions/
                "<frane_id>.json"
                ...
        "exp_cfg.json"

    final_data/
        <exp_dir_name>/
            train/
                "easy_cluster_keyframes_merged_<frame_id>.png"
                ...
            val/
                "easy_cluster_keyframes_merged_<frame_id>.png"
                ...
```