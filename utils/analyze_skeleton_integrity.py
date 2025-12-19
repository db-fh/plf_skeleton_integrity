import os
import json
import math
import random
import argparse
import numpy as np
import matplotlib.pyplot as plt


def get_args():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--anno_file", type=str, default="coco.json")
    argparser.add_argument("--top_n_frames", type=int, default=100)
    argparser.add_argument("--save_path", type=str, default="outputs/frame_selection")
    argparser.add_argument("--seed", type=int, default=0)
    args = argparser.parse_args()
    return args


def ensure_reproducability(seed):
    random.seed(seed)
    np.random.seed(seed)


IDEAL_SKELETON_RATIOS = [
    # ## format: [from, to, ratio_mean, ratio_std] --> ratio_std is not used currently and can be set to 0
    # ['Snout', 'Neck', 0.3122470132840544, 0.15193838449391459],
    ['Neck', 'Left shoulder', 0.2398608352964306, 0.07536246136645366],
    ['Neck', 'Right shoulder', 0.2111297410843671, 0.09373499515608481],
    ['Left shoulder', 'Left flank', 0.36814999016088507, 0.07155495541797009],
    ['Right shoulder', 'Right flank', 0.35734541078295956, 0.03930372112458964],
    ['Left flank', 'Base tail', 0.5044397656017384, 0.08218419207224596],
    ['Right flank', 'Base tail',  0.48810561082972753, 0.0741001298950002]
    # ['Left flank', 'Left hip', 0.3542712026184903, 0.061699452954197334],
    # ['Right flank', 'Right hip', 0.3537034857814312, 0.06294553370204464],
    # ['Left hip', 'Base tail', 0.18131895768059975, 0.06555917797411669],
    # ['Right hip', 'Base tail', 0.175769305838613, 0.046153530576533104]
]


def eucl_dist(pt1, pt2, img_dim):
    # correct for overflows
    pt1 = [min(pt1[0], img_dim[0]), min(pt1[1], img_dim[1])]
    pt2 = [min(pt2[0], img_dim[0]), min(pt2[1], img_dim[1])]
    return np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)


def calc_skeleton_integrity(coco):
    """
    Takes as input a full COCO keypoints file, i.e. the output of either COCO Annotator or inferencer_output_to_coco.py.
    """
    ideal_skeleton_ratios = IDEAL_SKELETON_RATIOS

    kp_names = coco["categories"][0]["keypoints"]

    neck_idx = kp_names.index("Neck")
    base_tail_idx = kp_names.index("Base tail")

    frame_divergences = []
    image_names = []

    for image in coco["images"]:
        image_id = image["id"]
        annos_frame = [anno for anno in coco["annotations"] if anno["image_id"] == image_id]

        object_divergences = []

        num_objects = len(annos_frame)

        if num_objects == 0:
            continue
        
        w, h, = image["width"], image["height"]

        # object level
        for j in range(num_objects):
            keypoints = np.array(annos_frame[j]["keypoints"])
            keypoints = [keypoints[i:i+2] for i in range(0, len(keypoints), 3)]

            pig_length = eucl_dist(keypoints[neck_idx], keypoints[base_tail_idx], (w, h))

            # joint-pair level
            object_divergence = 0
            for n, connection in enumerate(ideal_skeleton_ratios):
                kp1_idx = kp_names.index(connection[0])
                kp2_idx = kp_names.index(connection[1])
                kp_dist = eucl_dist(keypoints[kp1_idx], keypoints[kp2_idx], (w, h))
                ratio = kp_dist / pig_length
                gt_ratio = connection[2]
                divergence = np.abs((ratio - gt_ratio) * 100)
                object_divergence += divergence
            object_divergences.append(object_divergence)

        image_names.append(image["file_name"])
        frame_divergences.append(np.median(np.array(object_divergences)))

    return frame_divergences


def analyze_skeleton_integrity(anno_file, top_n_frames, save_path):
    with open(anno_file, "r") as coco_f:
        coco = json.load(coco_f)

    frame_divergences = calc_skeleton_integrity(coco=coco)

    out_dict = {
        "easy": np.argsort(frame_divergences)[:top_n_frames].tolist(),
        "medium": np.argsort(frame_divergences)[
            len(frame_divergences)//2 - math.floor(top_n_frames/2):len(frame_divergences)//2 + math.ceil(top_n_frames/2)
        ].tolist(),
        "hard": np.argsort(frame_divergences)[-top_n_frames:].tolist()
    }

    save_name = f"skeleton_integrity_{os.path.basename(anno_file)}"
    with open(os.path.join(save_path, save_name), "w") as save_f:
        json.dump(out_dict, save_f)

    plt.figure()
    plt.title("Median skeleton divergences")
    plt.plot(range(len(frame_divergences)), frame_divergences)
    plt.xlabel("frame id")
    plt.ylabel("ratio difference")
    plt.savefig(os.path.join(save_path, "median_skeleton_divergences.png"))
    plt.close()

    return out_dict


def main(args):
    analyze_skeleton_integrity(
        anno_file=args.anno_file,
        top_n_frames=args.top_n_frames,
        save_path=args.save_path,
    )


if __name__ == "__main__":
    args = get_args()
    ensure_reproducability(seed=args.seed)
    main(args)
    print("done")
