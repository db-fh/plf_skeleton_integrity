import os
import re
import cv2
import math
import glob
import copy
import json
import shutil
import random
import numpy as np
from tqdm import tqdm


def natural_sort(l):
    convert = lambda text: int(text) if text.isdigit() else text.lower()
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)]
    return sorted(l, key=alphanum_key)


def eucl_dist(pt1, pt2):
    return np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)


def get_skeleton_integrity_metrics(path_to_coco):
    connections = [
        ["Snout", "Neck", []],
        ["Neck", "Left shoulder", []], 
        ["Neck", "Right shoulder", []],
        ["Left shoulder", "Left flank", []],
        ["Right shoulder", "Right flank", []],
        ["Left flank", "Base tail", []],
        ["Right flank", "Base tail", []],
        # ["Left flank", "Left hip", []],
        # ["Right flank", "Right hip", []],
        # ["Left hip", "Base tail", []],
        # ["Right hip", "Base tail", []]
    ]
    
    with open(path_to_coco, "r") as coco_f:
        coco = json.load(coco_f)

    kp_names = coco["categories"][0]["keypoints"]

    for i in range(len(coco["annotations"])):
        keypoints = np.array(coco["annotations"][i]["keypoints"])
        keypoints = [keypoints[i:i+2] for i in range(0, len(keypoints), 3)]

        neck_idx = kp_names.index("Neck")
        base_tail_idx = kp_names.index("Base tail")
        pig_length = eucl_dist(keypoints[neck_idx], keypoints[base_tail_idx])

        for j, connection in enumerate(connections):
            kp1_idx = kp_names.index(connection[0])
            kp2_idx = kp_names.index(connection[1])
            kp_dist = eucl_dist(keypoints[kp1_idx], keypoints[kp2_idx])
            ratio = kp_dist / pig_length
            connections[j][2].append(ratio)

    for connection in connections:
        conn_mean = np.array(connection[2]).mean()
        conn_std = np.array(connection[2]).std()
        print(f"{connection[:2]}: {conn_mean}+-{conn_std}")


def extract_keyframes(path_to_video, keyframe_idxs, save_path, save_prefix, save_as_video=True):
    os.makedirs(save_path, exist_ok=True)
    
    video_cap = cv2.VideoCapture(path_to_video)
    max_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = math.ceil(video_cap.get(cv2.CAP_PROP_FPS))
    width = int(video_cap.get(3))
    height = int(video_cap.get(4))

    video_name = os.path.splitext(os.path.basename(path_to_video))[0]
    save_name = f"{save_path}/{save_prefix}_{video_name}"

    if save_as_video:
        out = cv2.VideoWriter(f"{save_name}.mp4", cv2.VideoWriter_fourcc('X','V','I','D'), fps, (width, height))

    if keyframe_idxs is None:
        print("No keyframes provided, performing random sampling...")
        keyframe_idxs = np.random.choice(range(max_frames), 100)

    for frame_count in tqdm(range(max_frames), desc="Frames"):
        ret, frame = video_cap.read()

        if frame_count in keyframe_idxs:
            if save_as_video:
                out.write(frame)
            else:
                cv2.imwrite(f"{save_name}_{frame_count}.png", frame)

    video_cap.release()
    if save_as_video:
        out.release()
    
    return f"{save_name}.mp4"


def concatenate_videos(new_video_path, *videos):
    tmp_cap = cv2.VideoCapture(videos[0][0])
    fps = math.ceil(tmp_cap.get(cv2.CAP_PROP_FPS))
    width = int(tmp_cap.get(3))
    height = int(tmp_cap.get(4))
    tmp_cap.release()

    video = cv2.VideoWriter(new_video_path, cv2.VideoWriter_fourcc(*"MPEG"), fps, (width, height))

    for v in videos[0]:
        curr_v = cv2.VideoCapture(v)
        while curr_v.isOpened():
            r, frame = curr_v.read()
            if not r:
                break
            video.write(frame)
    video.release()


def build_descriptor_for_train_val(path_to_train_val_cfg, save_path, seed=0):
    random.seed(seed)
    with open(path_to_train_val_cfg, "r") as tv_cfg_f:
        train_val_cfg = json.load(tv_cfg_f)

    train_val_descriptor = copy.deepcopy(train_val_cfg)
    train_val_descriptor["seed"] = seed

    for diff in train_val_cfg["train"].keys():
        num_train = train_val_cfg["train"][diff]
        num_val = train_val_cfg["val"][diff]
        num_total = num_train + num_val

        all_diff_files = glob.glob(train_val_cfg["path_to_dirs"] + f"**/frame_selection/{diff}/**")
        if len(all_diff_files) > 0:
            samples_train_val = random.sample(all_diff_files, num_total)
            samples_train = samples_train_val[:num_train]
            samples_val = samples_train_val[num_train:num_total]
            train_val_descriptor["train"][diff] = samples_train
            train_val_descriptor["val"][diff] = samples_val
    
    with open(os.path.join(save_path, "train_val_descriptor.json"), "w") as tv_desc_f:
        json.dump(train_val_descriptor, tv_desc_f)


# copy images to train-val folder structure from a json descriptor
def build_train_val_from_descriptor(path_to_descriptor, save_path):
    os.makedirs(os.path.join(save_path, "train"), exist_ok=True)
    os.makedirs(os.path.join(save_path, "val"), exist_ok=True)

    with open(path_to_descriptor, "r") as desc_f:
        desc = json.load(desc_f)

    for mode in ["train", "val"]:    
        for diff in desc[mode].keys():
            if isinstance(desc[mode][diff], list):
                for i, pth in enumerate(desc[mode][diff]):
                    shutil.copy(pth, os.path.join(save_path, mode, os.path.basename(pth)))
    shutil.copy(path_to_descriptor, os.path.join(save_path, os.path.basename(path_to_descriptor)))
