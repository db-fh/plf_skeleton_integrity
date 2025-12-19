import os
import cv2
import copy
import json
import argparse
import numpy as np
from tqdm import tqdm

from utils.utils import natural_sort


def get_args():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--path_to_video", type=str)
    argparser.add_argument("--path_to_anno_dir", type=str, default="")
    argparser.add_argument("--path_to_coco_template", type=str)
    argparser.add_argument("--save_path", type=str, default="")
    args = argparser.parse_args()
    return args


def adjust_bbox(bbox):
    return np.uint32(np.array(bbox)).squeeze().tolist()


def calculate_bbox_area(bbox):
    bbox = adjust_bbox(bbox)
    return bbox[2] * bbox[3]


def format_keypoints(keypoints):
    keypoints = np.array(keypoints, dtype=np.uint32)
    visibility =np.full((keypoints.shape[0], 1), 2, dtype=np.uint32)  # per default visibility = 2, i.e. "visible"
    keypoints = np.concatenate((keypoints, visibility), axis=1)
    keypoints = keypoints.reshape((keypoints.shape[0] * keypoints.shape[1],))
    return keypoints.tolist()


def inferencer_output_to_coco(save_path, path_to_video, path_to_anno_dir, path_to_coco_template):
    with open(path_to_coco_template, "r") as coco_f:
        coco = json.load(coco_f)

    img_path = os.path.dirname(path_to_video)
    anno_file_list = natural_sort([a for a in os.listdir(path_to_anno_dir) if a.endswith(".json")])

    video_cap = cv2.VideoCapture(path_to_video)
    max_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for img_id, anno_f_name in tqdm(zip(range(max_frames), anno_file_list), desc="Anno. files"):
        ret, img = video_cap.read()
        img_name = f"{img_id}.png"
        with open(os.path.join(path_to_anno_dir, anno_f_name), "r") as anno_f:
            anno = json.load(anno_f)

        h, w = img.shape[:2]
        
        # copy the "images" dict template
        coco_image_dict = copy.deepcopy(coco["images"][0])
        coco_image_dict["id"] = img_id + 1
        coco_image_dict["path"] = os.path.join(img_path, img_name)
        coco_image_dict["width"] = w
        coco_image_dict["height"] = h
        coco_image_dict["file_name"] = img_name
        coco_image_dict["dataset_id"] = 1
        coco["images"].append(coco_image_dict)

        for obj_id, obj in enumerate(anno):
            # copy the "annotations" dict template
            coco_annotation_dict = copy.deepcopy(coco["annotations"][0])
            coco_annotation_dict["id"] = obj_id + 1
            coco_annotation_dict["area"] = calculate_bbox_area(obj["bbox"])
            coco_annotation_dict["bbox"] = adjust_bbox(obj["bbox"])
            coco_annotation_dict["color"] = ""
            coco_annotation_dict["isbbox"] = False
            coco_annotation_dict["iscrowd"] = False
            coco_annotation_dict["image_id"] = img_id + 1
            coco_annotation_dict["metadata"] = {}
            coco_annotation_dict["keypoints"] = format_keypoints(obj["keypoints"])
            coco_annotation_dict["category_id"] = coco["categories"][0]["id"]
            coco_annotation_dict["segmentation"] = []
            coco_annotation_dict["num_keypoints"] = len(obj["keypoints"])
            coco["annotations"].append(coco_annotation_dict)

    # remove the templates
    coco["images"].pop(0)
    coco["annotations"].pop(0)
    video_name = os.path.splitext(os.path.basename(path_to_video))[0]
    save_name = f"coco_{video_name}.json"
    with open(os.path.join(save_path, save_name), "w") as save_f:
        json.dump(coco, save_f)

    video_cap.release()
    return coco


def main(args):
    inferencer_output_to_coco(
        save_path=args.save_path,
        path_to_video=args.path_to_video,
        path_to_anno_dir=args.path_to_anno_dir,
        path_to_coco_template=args.path_to_coco_template
    )


if __name__ == "__main__":
    args = get_args()
    main(args)
    print("done")
