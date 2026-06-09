from visualization.loaders.smpl_loader import load_smpl
from visualization.loaders.smpl_tokenhmr_loader import load_smpl_tokenhmr
from visualization.visualize_meshes import visualize_meshes
from error_metrics.matching import match_reconstructions_to_gt
from pathlib import Path
import smplx
import numpy as np
import json
import torch
import argparse

SMPL_MODEL_PATH = "./error_metrics/SMPL_NEUTRAL.pkl"

def get_joints_from_vertices(vertices: torch.Tensor) -> torch.Tensor:
    """
    Computes joint locations from a set of SMPL vertices using the model's joint regressor.
    :param vertices: A tensor of shape (6890, 3) representing SMPL vertices.
    :return: A tensor of shape (6890, 3) for the joint locations.
    """
    # Create a base SMPL model instance just to access its joint regressor
    base_smpl_model = smplx.create(
        model_path=SMPL_MODEL_PATH,
        model_type="smpl",
    ).to(vertices.device)

    joint_regressor = base_smpl_model.J_regressor
    # Shape: (num_joints, 6890) @ (6890, 3) -> (num_joints, 3)
    return torch.matmul(joint_regressor, vertices)


def calc_pa_mpjpe(gt, pred) -> float:
    """
    GIven two sets of SMPL joints (23 joints; ground truth and predictions) computes the PA-MPJPE error.

    :param gt: ground truth (23, 3)
    :param pred: prediction SMPL model (23, 3)

    :return: PA-MPJE error
    """
    gt_mean : torch.Tensor = torch.mean(gt, dim=0)
    pred_mean : torch.Tensor = torch.mean(pred, dim=0)

    gt = gt - gt_mean
    pred = pred - pred_mean

    gt_norm = torch.linalg.norm(gt)
    pred_norm = torch.linalg.norm(pred)

    gt0 = gt / gt_norm
    pred0 = pred / pred_norm

    # 3. Optimal Rotation using SVD
    # Compute covariance matrix H (3x3)
    H = torch.matmul(pred0.T, gt0)

    # SVD: H = U * S * V^T. PyTorch returns U, S, Vh (where Vh is V^T)
    U, S, Vh = torch.linalg.svd(H)

    # Calculate rotation matrix R
    R = torch.matmul(Vh.T, U.T)

    # Handle reflection case (ensure determinant is 1, not -1)
    if torch.linalg.det(R) < 0:
        Vh[-1, :] *= -1  # Flip the sign of the last row of V^T
        S[-1] *= -1  # Flip the sign of the last singular value
        R = torch.matmul(Vh.T, U.T)  # Recompute R

    # 4. Optimal Scale factor
    # Trace of S multiplied by the ratio of the original norms
    s = torch.sum(S) * (gt_norm / pred_norm)

    # 5. Apply the Procrustes Transformation
    # Rotate, scale, and translate back to the ground truth's center
    aligned_reconstruction = s * torch.matmul(pred, R)

    # 6. Calculate MPJPE
    # Euclidean distance per joint (dim=1 computes norm across the x,y,z coordinates)
    joint_distances = torch.linalg.norm(aligned_reconstruction - gt, dim=1)

    # Mean error across all 24 joints
    pa_mpjpe = joint_distances.mean()


    return pa_mpjpe

def calc_mpjpe(gt : torch.Tensor, pred : torch.Tensor) -> float:
    """
    GIven two sets of SMPL joints (23 joints; ground truth and predictions) computes the MPJPE error.

    :param gt: ground truth joints of shape (23, 3)
    :param pred: prediction SMPL model of shape (23, 3)

    :return: MPJPE error
    """
    return torch.mean(torch.sqrt(torch.sum(torch.square(gt - pred), dim=-1)))

def calc_mve(gt : torch.Tensor, pred : torch.Tensor) -> float:
    """
    GIven two sets vertices (ground truth and predictions) computes the mean vertice error (MVE).

    :param gt: ground truth vertices of shape (6890, 3)
    :param pred: prediction SMPL model of shape (6890, 3)

    :return: MVE error
    """

    return torch.mean(torch.sqrt(torch.sum(torch.square(gt - pred), dim=-1)))



def compute_metrics_for_frame(sub_seq_path: str | Path, frame_id: int, recon_person_id: int = 0, gt_person_id: int = 1) :
    """
    :param sub_seq_path: Pass in the path to the folder containing the folder processed_data
    :param frame_id: frame id for which to compute the metrics
    :param recon_person_id: the person id for the reconstruction (e.g., 0 for person_0 in the TokenHMR output)
    :param gt_person_id: the person id for the ground truth (e.g., 1 for aria01 in the SMPL output)
    :return:
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load groundtruth (joints, meshes, etc.) and recontruction (meshes)
    smpl_gt = load_smpl(sub_seq_path, frame_id)
    gt_person = f"aria{gt_person_id:02d}"

    smpl_tokenhmr = load_smpl_tokenhmr(sub_seq_path, frame_id)
    recon_person = f"person_{recon_person_id}"

    try:
        gt_data = smpl_gt[gt_person]
    except KeyError:
        print(f"Ground truth data for {gt_person} not found in TokenHMR output.")
        print(f"The available gt persons are: {smpl_gt.keys()}")
        return



    # load reconstructed vertices
    try:
        recon_data = smpl_tokenhmr[recon_person]
    except KeyError:
        print(f"Reconstruction data for {recon_person} not found in TokenHMR output.")
        print(f"The available reconstructions are: {smpl_tokenhmr.keys()}")
        return

    recon_vertices : torch.Tensor = torch.tensor(recon_data["vertices"]).to(device)

    # calculate the joints based on the reconstructed vertices
    recon_joints :  torch.Tensor = get_joints_from_vertices(recon_vertices)

    # Note that the groundtruth has 54 joints, but we only need the first 24
    mpjpe_err : float = calc_mpjpe(torch.tensor(gt_data["joints"])[:24,].to(device), recon_joints)
    pa_mpjpe_err : float = calc_pa_mpjpe(torch.tensor(gt_data["joints"])[:24,].to(device), recon_joints)
    mve_err : float = calc_mve(torch.tensor(gt_data["vertices"]).to(device), recon_vertices)


    print(f"MPJPE: {mpjpe_err}")
    print(f"PA-MPJPE: {pa_mpjpe_err}")
    print(f"MVE: {mve_err}")


def visualize_meshes_for_frame(sub_seq_path: str | Path, frame_id: int, recon_person_id: int = 0, gt_person_id: int = 1):
    """
    Calls the visualization script to display the meshes.
    """
    visualize_meshes(sub_seq_path, frame_id, recon_person_id, gt_person_id)


if __name__=="__main__":
    gt_to_recon_match : dict[int, dict[int, int]] = {} # dict[frame, dict[gt_person_id, recon_person_id]]
    # gt_to_recon_match[1] = {1:2, 2:3, 3:1,4:0}


    parser = argparse.ArgumentParser(description="Compute error metrics or visualize human meshes.")
    parser.add_argument("--mode", type=str, default="metrics", choices=["metrics", "visualize"], help="Mode to run: 'metrics' or 'visualize'.")
    parser.add_argument("--sub_seq_path", type=str, default="./data/01_tagging/001_tagging/", help="Path to the subsequence data.")
    parser.add_argument("--frame_id", type=int, default=1, help="Frame ID to process.")
    parser.add_argument("--cam", type=str, default="cam01", help="Exo camera name used for detections/COLMAP.")
    parser.add_argument("--event_name", type=str, default=None, help="Event name used in detection keys (default: sub_seq_path folder name).")
    parser.add_argument("--bb_pickle", type=str, default="detections_exo.pkl", help="Path to detections_exo.pkl.")
    parser.add_argument("--colmap_dir", type=str, default=None, help="Explicit path to COLMAP model directory (overrides sub_seq_path lookup).")
    parser.add_argument("--depth_weight", type=float, default=0.3, help="Weight for depth term in matching cost.")
    parser.add_argument("--auto_match", dest="auto_match", action="store_true", help="Auto-match reconstructions to GT using bboxes and depth.")
    parser.add_argument("--no_auto_match", dest="auto_match", action="store_false", help="Disable auto-matching and use manual mapping.")
    parser.set_defaults(auto_match=True)
    # parser.add_argument("--gt_person_id", type=int, default=1, help="Ground truth person ID.")
    # parser.add_argument("--recon_person_id", type=int, default= 2, help="Reconstruction person ID.")
    args = parser.parse_args()

    if args.auto_match:
        mapping = match_reconstructions_to_gt(
            args.sub_seq_path,
            args.frame_id,
            cam_name=args.cam,
            event_name=args.event_name,
            bb_pickle_path=args.bb_pickle,
            depth_weight=args.depth_weight,
            colmap_dir=args.colmap_dir,
        )
    else:
        # mapping = gt_to_recon_match.get(args.frame_id, {})
        raise NotImplementedError("Manual mapping is not implemented yet. Please use --auto_match for now.")

    if not mapping:
        print(f"No GT-to-reconstruction mapping found for frame {args.frame_id}.")


    print(mapping)

    for gt_id, recon_id in mapping.items():
        if args.mode == "metrics":
            # compute_metrics_for_frame(args.sub_seq_path, args.frame_id, recon_person_id=args.recon_person_id, gt_person_id=args.gt_person_id)
            compute_metrics_for_frame(args.sub_seq_path, args.frame_id, recon_person_id=recon_id, gt_person_id=gt_id)

        elif args.mode == "visualize":
            visualize_meshes_for_frame(args.sub_seq_path, args.frame_id, recon_person_id=recon_id, gt_person_id=gt_id)
