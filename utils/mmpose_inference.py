import os
import cv2
import math
import torch
import random
import argparse
import numpy as np

import mmcv
from mmpose.apis import MMPoseInferencer


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_to_video", help="path/to/video.mp4")
    parser.add_argument("--path_to_model_cfg", help="e.g. path/to/td-hm_ViTPose-huge-simple_8xb64-210e_coco-256x192.py")
    parser.add_argument("--path_to_model_weights", help="e.g. path/to/best_coco_AP_epoch_500.pth")
    parser.add_argument("--path_to_detector_cfg", default="e.g. path/to/yolov8_x_syncbn_fast_8xb16-500e_coco.py")
    parser.add_argument("--path_to_detector_weights", default="e.g. path/to/best_coco_bbox_mAP_epoch_200.pth")
    parser.add_argument("--save_path", default="outputs/mmpose/visualizations/")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    return args


def ensure_reproducability(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def mmpose_inference(path_to_video, path_to_model_cfg, path_to_model_weights, path_to_detector_cfg, path_to_detector_weights, save_path):
    os.makedirs(save_path, exist_ok=True)
    
    inferencer = MMPoseInferencer(
        pose2d=path_to_model_cfg,
        pose2d_weights=path_to_model_weights,
        det_model=path_to_detector_cfg,
        det_weights=path_to_detector_weights,
        det_cat_ids=[0],  # very important! If not set the bboxes will be discarded
    )

    if os.path.isfile(path_to_video) and path_to_video.endswith(".mp4"):

        video_cap = cv2.VideoCapture(path_to_video)
        max_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = math.ceil(video_cap.get(cv2.CAP_PROP_FPS))
        width = int(video_cap.get(3))
        height = int(video_cap.get(4))

        out = cv2.VideoWriter(f"{save_path}/vitpose_{os.path.basename(path_to_video)}",
                            cv2.VideoWriter_fourcc('X','V','I','D'), fps, (width, height))

        for frame_count in range(max_frames):
            ret, frame = video_cap.read()
            in_frame_path = f"{save_path}/{frame_count}.png"
            cv2.imwrite(in_frame_path, frame)
            # result_generator = inferencer(save_path, out_dir=os.path.dirname(save_path.rstrip(os.sep)))
            result_generator = inferencer(save_path, out_dir=save_path, kpt_thr=0.3, draw_bbox=True)
            next(result_generator)
            out_frame_path = os.path.join(save_path, "visualizations", f"{frame_count}.png")
            out_frame = mmcv.imread(out_frame_path)
            out.write(out_frame)
            os.remove(in_frame_path) 

        video_cap.release()
        out.release()
    
    elif os.path.isdir(path_to_video):
        result_generator = inferencer(path_to_video, out_dir=save_path, kpt_thr=0.3, draw_bbox=True)
        for img_name in os.listdir(path_to_video):
            next(result_generator)


def main(args):
    mmpose_inference(
        path_to_video=args.path_to_video,
        path_to_model_cfg=args.path_to_model_cfg,
        path_to_model_weights=args.path_to_model_weights,
        path_to_detector_cfg=args.path_to_detector_cfg,
        path_to_detector_weights=args.path_to_detector_weights,
        save_path=args.save_path
    )


if __name__ == "__main__":
    args = get_args()
    ensure_reproducability(seed=args.seed)
    main(args)
    print("done")
