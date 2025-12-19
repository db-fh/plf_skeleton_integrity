import os
import torch
import shutil
import random
import numpy as np

from utils import utils
from configs.skeleton_integrity_config import cfg
from utils.mmpose_inference import mmpose_inference
from utils.inferencer_output_to_coco import inferencer_output_to_coco
from utils.analyze_skeleton_integrity import analyze_skeleton_integrity
from utils.frame_similarity_clustering import frame_similarity_clustering


def ensure_reproducability(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def main():
    ensure_reproducability(seed=cfg["seed"])

    print("--- STARTING SKELETON INTEGRITY WORKFLOW ---")
    
    print("[*] Clustering frames by similarity...")
    cluster_dict = frame_similarity_clustering(
        # paths_to_videos=cfg["paths_to_videos"],
        path_to_cluster_cfg=cfg["path_to_cluster_cfg"],
        num_clusters=cfg["num_clusters"],
        num_pca_components=cfg["num_pca_components"],
        save_path=cfg["cluster_save_path"],
        seed=cfg["seed"]
    )  # output: outputs/workflows/exp_dir_name/frame_selection/cluster.json

    # execute per video in cluster_dict
    print("[*] Extracting most dissimilar frames...")
    cluster_keyframe_video_names = []
    for path_to_video, keyframe_idxs in cluster_dict["most_dissimilar_frame_indices"].items():
        out_video_name = utils.extract_keyframes(
            path_to_video=path_to_video,
            keyframe_idxs=keyframe_idxs,
            save_path=cfg["cluster_save_path"],
            save_prefix=cfg["cluster_keyframes_save_prefix"],
            save_as_video=True
        )  # output: outputs/workflows/exp_dir_name/frame_selection/cluster_keyframes_videoname.mp4
        cluster_keyframe_video_names.append(out_video_name)
    path_to_clustered_video = f"{cfg['cluster_save_path']}/{cfg['cluster_keyframes_save_prefix']}_merged.mp4"
    video_name = os.path.basename(path_to_clustered_video)
    utils.concatenate_videos(path_to_clustered_video, cluster_keyframe_video_names)

    print("[*] Generating ViTPose predictions...")
    mmpose_inference(
        path_to_video=path_to_clustered_video,
        path_to_model_cfg=cfg["path_to_model_cfg"],
        path_to_model_weights=cfg["path_to_model_weights"],
        path_to_detector_cfg=cfg["path_to_detector_cfg"],
        path_to_detector_weights=cfg["path_to_detector_weights"],
        save_path=cfg["inference_save_path"]
    )  # output: outputs/workflows/exp_dir_name/mmpose/visualizaton/vitpose_cluster_keyframes_videoname.mp4 (+ outputs/workflows/mmpose/predictions/)

    print("[*] Transforming ViTPose output to COCO format...")
    # path_to_anno_dir = os.path.join(cfg["inference_save_path"], "..", "predictions")
    path_to_anno_dir = os.path.join(cfg["inference_save_path"], "predictions")
    path_to_predicted_video = os.path.join(cfg["inference_save_path"], f"vitpose_{os.path.basename(path_to_clustered_video)}")
    inferencer_output_to_coco(
        path_to_video=path_to_predicted_video,
        path_to_anno_dir=path_to_anno_dir,
        path_to_coco_template=cfg["path_to_coco_template"],
        save_path=cfg["inference_save_path"]
    )  # output: outputs/workflows/exp_dir_name/mmpose/visualizations/coco_vitpose_cluster_keyframes_videoname.json

    print("[*] Analyzing skeleton integrity...")
    path_to_coco = os.path.join(cfg["inference_save_path"], f"coco_vitpose_{video_name.replace('.mp4', '.json')}")
    integrity_dict = analyze_skeleton_integrity(
        anno_file=path_to_coco,
        top_n_frames=cfg["top_n_frames"],
        save_path=cfg["skeleton_integrity_save_path"]
    )  # output: outputs/workflows/exp_dir_name/frame_selection/skeleton_integrity_coco_vitpose_cluster_keyframes_videoname.json

    for difficulty in ["easy", "medium", "hard"]:
        print(f"[*] Extracting {difficulty} frames...")
        utils.extract_keyframes(
            path_to_video=path_to_clustered_video,
            keyframe_idxs=integrity_dict[difficulty],
            save_path=os.path.join(cfg["skeleton_integrity_save_path"], difficulty),
            save_prefix=difficulty,
            save_as_video=False
        )  # output: outputs/workflows/exp_dir_name/frame_selection/[easy|medium|hard]/[easy|medium|hard]_cluster_keyframes_videoname_89.png

    print("[*] Building train-val descriptor...")
    utils.build_descriptor_for_train_val(
        path_to_train_val_cfg=cfg["path_to_train_val_cfg"],
        save_path=cfg["cluster_save_path"],
        seed=cfg["seed"]
    )  # output: outputs/workflows/exp_dir_name/frame_selection/train_val_descriptor.json

    print("[*] Building dataset from descriptor...")
    utils.build_train_val_from_descriptor(
        path_to_descriptor=os.path.join(cfg["cluster_save_path"], "train_val_descriptor.json"),
        save_path=cfg["path_to_dataset"]
    )

    # save experiment config for reproducability
    print("[*] Finishing up...")
    shutil.copy(
        src=cfg["path_to_cluster_cfg"], 
        dst=os.path.join(
            cfg["save_root"], 
            cfg["exp_dir_name"], 
            # os.path.basename(cfg["path_to_cluster_cfg"])
            "exp_cfg.json"
        )
    )


if __name__ == "__main__":
    main()
    print("done")
