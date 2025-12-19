import json


save_root = "outputs/"                                                                  # (adjust)
path_to_cluster_cfg = "configs/cluster_config.json"
with open(path_to_cluster_cfg, "r") as cluster_cfg_f:
    cluster_cfg = json.load(cluster_cfg_f)

exp_name = cluster_cfg["exp_name"]
exp_dir_name = f"{exp_name}"

cfg = {
    "seed": 0,                                                                          # (adjust)
    "exp_name": exp_name,
    "exp_dir_name": exp_dir_name,
    "save_root": save_root,

    "path_to_cluster_cfg": path_to_cluster_cfg,
    "num_clusters": 2000,                                                               # (adjust)
    "num_pca_components": 100,                                                          # (adjust)
    "cluster_save_path": f"{save_root}/{exp_dir_name}/frame_selection/",

    "cluster_keyframes_save_prefix": "cluster_keyframes",

    "path_to_model_cfg": "path/to/pose_model_config.py",            # adjust; e.g. td-hm_ViTPose-huge-simple_8xb64-210e_coco-256x192.py
    "path_to_model_weights": "path/to/pretrained_pose_model.pth",   # adjust; e.g. best_coco_AP_epoch_500.pth
    "path_to_detector_cfg": "path/to/detector_config.py",           # adjust; e.g. yolov8_x_syncbn_fast_8xb16-500e_coco.py"
    "path_to_detector_weights": "path/to/detector_model.pth",       # adjust; e.g. best_coco_bbox_mAP_epoch_200.pth"
    "inference_save_path": f"{save_root}/{exp_dir_name}/mmpose",

    "path_to_coco_template": "configs/coco_template.json",

    "top_n_frames": 100,                                                                # (adjust)

    "skeleton_integrity_save_path": f"{save_root}/{exp_dir_name}/frame_selection/",
    
    "path_to_train_val_cfg": "configs/train_val_config.json",

    "path_to_dataset": f"{save_root}/final_data/{exp_dir_name}"                         # (adjust)
}