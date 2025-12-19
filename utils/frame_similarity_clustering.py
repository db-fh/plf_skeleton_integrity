import os
import cv2
import json
import torch
import random
import argparse
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from torchvision.models import resnet50, ResNet50_Weights
from torch_intermediate_layer_getter import IntermediateLayerGetter

import warnings
warnings.filterwarnings("ignore")


def get_args():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--path_to_cluster_cfg", type=str, default="configs/cluster_config.json")
    argparser.add_argument("--num_clusters", type=int)
    argparser.add_argument("--num_pca_components", type=int)
    argparser.add_argument("--save_path", type=str, default="outputs/frame_selection/")
    argparser.add_argument("--seed", type=int, default=0)
    args = argparser.parse_args()
    return args


def ensure_reproducability(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def frame_similarity_clustering(path_to_cluster_cfg, num_clusters, num_pca_components, save_path, seed):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(save_path, exist_ok=True)

    # prepare model
    weights = ResNet50_Weights.DEFAULT
    preprocess = weights.transforms()
    net = resnet50(weights=weights).to(device)
    mid_getter = IntermediateLayerGetter(net, return_layers={"avgpool": "AdaptiveAvgPool2d"})

    embeds = []
    
    with open(path_to_cluster_cfg, "r") as exp_cfg_f:
        exp_cfg = json.load(exp_cfg_f)
    paths_to_videos = exp_cfg["video_list"]

    num_frames_per_video = []

    for path_to_video in paths_to_videos:
        # extract frames from video
        video_cap = cv2.VideoCapture(path_to_video)
        max_frames = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        num_frames_per_video.append(max_frames)

        for frame_count in tqdm(range(max_frames), desc="Extracting embeddings"):
            ret, frame = video_cap.read()

            proc_frame = preprocess(torch.permute(torch.from_numpy(frame), (2, 0, 1)))
            mid_output, model_output = mid_getter(proc_frame.unsqueeze(0).to(device))

            embed = mid_output["AdaptiveAvgPool2d"].squeeze().cpu().detach().numpy()
            # embed = model_output.squeeze().cpu().detach().numpy()
            embeds.append(embed)
        video_cap.release()

    # pca
    print(f"Performing PCA ({embeds[0].shape[0]}->{num_pca_components} features)...")
    pca = PCA(n_components=min(num_pca_components, len(embeds)), random_state=seed)
    pca.fit(embeds)
    embeds_pca = pca.transform(embeds)

    # k-means
    print(f"Performing K-Means clustering ({num_clusters} clusters)...")
    kmeans = KMeans(n_clusters=num_clusters, random_state=seed)
    kmeans.fit(embeds_pca)

    cluster_ids, cluster_idxs = np.unique(kmeans.labels_, return_index=True)

    out_dict = {
        "cluster": kmeans.labels_.tolist(),
        "most_dissimilar_frame_indices": {},
    }

    # the clustering is global (over all videos), but for the subsequent extraction, the output_dict
    # contains the indices of the most dissimilar frames relative to each input video
    prev_len = 0
    cluster_idxs_split = [[] for i in num_frames_per_video]
    for i, num_frames in enumerate(num_frames_per_video):
        for idx in sorted(cluster_idxs):
            if prev_len <= idx < prev_len + num_frames:
                cluster_idxs_split[i].append(idx)
        # set the indices relative to the current video
        cluster_idxs_split[i] = (np.array(cluster_idxs_split[i]) - prev_len).tolist()
        prev_len += num_frames

    for i, path_to_video in enumerate(paths_to_videos):
        out_dict["most_dissimilar_frame_indices"][path_to_video] = cluster_idxs_split[i]

    save_name = "cluster.json"
    with open(os.path.join(save_path, save_name), "w") as save_f:
        json.dump(out_dict, save_f)

    return out_dict


def main(args):
    frame_similarity_clustering(
        path_to_cluster_cfg=args.path_to_cluster_cfg,
        num_clusters=args.num_clusters,
        num_pca_components=args.num_pca_components,
        save_path=args.save_path,
        seed=args.seed
    )


if __name__ == "__main__":
    args = get_args()
    ensure_reproducability(seed=args.seed)
    main(args)
    print("done")
