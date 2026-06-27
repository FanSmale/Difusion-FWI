import os
import numpy as np
import torch
import matplotlib.pylab as plt
import time

from diffusion import GaussianDiffusionSampler
from networks.DiFusionFWI import DiFusionFWI
from fwi_dataset import FWIDataset
from utils import minmax_denormalize
from metrics import Metrics
from data_processing import data_interp_and_norm


def single_test(model_config: dict, out_id: int = 0, inner_id: int = 99, save_path=None):
    """

    The data set is actually stored as .npy files in batches.
    This function tests the diffusion model for specific files and data.

    :param model_config:    The model configuration
    :param out_id:          "out_id" indicates the specific batch number (numbered from 0)
    :param inner_id:        "in_id" indicates the data number in a batch (numbered from 0)
    :param save_path:       File save path (opt.)
    :return:
    """
    device = torch.device(model_config["device"])

    vmodel_datasets = FWIDataset(readtxt_dir=model_config["readtxt_dir"], dataset_name=model_config["datasets"],
                                 is_training=False, read_range=[out_id])
    vmodel_datasets.load2memory()

    print("· Data preprocessing in progress...")

    common_shot_gathers, velocity_models, rtm, lowres_vmodels \
        = data_interp_and_norm(datasets=vmodel_datasets, interp_size_dict=model_config["interp_size_dict"],
                               batch_size=model_config["batch_size"], ret_loader=False, idx=inner_id)

    with torch.no_grad():

        # Network eps setup
        difffwi = DiFusionFWI(
            image_size=64,
            in_channels=model_config["in_channel"],
            model_channels=64,
            out_channels=1,
            num_res_blocks=2,
            attention_resolutions=tuple([4]),
            dropout=0,
            channel_mult=(1, 2, 3, 4, 8),
            num_heads=1,
            use_scale_shift_norm=True
        ).to(device)
        difffwi.load_state_dict(
            torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                       map_location=device), strict=False)
        difffwi.eval()

        common_shot_gathers_tensor = torch.tensor(common_shot_gathers).to(device)
        lowres_vmodels_tensor = torch.tensor(lowres_vmodels).to(device)
        rtm_tensor = torch.tensor(rtm).to(device)

        priors = torch.cat((rtm_tensor, common_shot_gathers_tensor, lowres_vmodels_tensor), dim=1).to(device)

        sampler = GaussianDiffusionSampler(model=difffwi,
                                           beta_1=model_config["beta_1"],
                                           beta_T=model_config["beta_T"],
                                           T=model_config["T"],
                                           section_counts=model_config["section_counts"]).to(device)

        # get x_T
        noise = torch.randn([1, 1, 64, 64]).to(device)

        # x_T -> x_0
        pred_vmodel_img_tensor = sampler.ddim_sample_loop(model_config["sampling_T"], noise, priors)

        pred_vmodel_img = pred_vmodel_img_tensor.detach().cpu().numpy()

    metrics = Metrics()
    metrics.update_samples(velocity_models[0][0], pred_vmodel_img[0][0])
    metrics.print_metrics_multiline()

    pred = minmax_denormalize(pred_vmodel_img[0][0], vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    gt = minmax_denormalize(velocity_models[0][0], vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    lv = minmax_denormalize(lowres_vmodels[0][0], vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)

    _, ax = plt.subplots(1, 3, figsize=(10.5, 3.5), sharex=True, sharey=True)
    ax[0].imshow(gt, vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    ax[0].set_title("Ground truth")
    ax[1].imshow(pred, vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    ax[1].set_title("Prediction")
    # ax[2].imshow(lv, vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    ax[2].imshow(np.abs(gt - pred), vmax=2000)
    ax[2].set_title("Residual")
    plt.tight_layout()
    plt.show()

    if save_path is not None:
        np.save(save_path, pred)


def batch_test(model_config: dict, read_range=None):
    """

    The data set is actually stored as .npy files in batches.
    This function tests the diffusion model for multiple files and data.

    :param model_config:    The model configuration
    :param read_range:      The batch test range for the diffusion model.
                            If [0, 2], it means only testing the first 2 * batch_size data of the testing set.
                            batch_size can be set as a dict in the "model_config".
                            If None, it means testing the whole testing set.
    :return:
    """

    device = torch.device(model_config["device"])

    vmodel_datasets = FWIDataset(readtxt_dir=model_config["readtxt_dir"], dataset_name=model_config["datasets"],
                                 is_training=False, read_range=read_range)
    vmodel_datasets.load2memory()

    print("· Data preprocessing in progress...")

    dataset_loader = data_interp_and_norm(datasets=vmodel_datasets,
                                          interp_size_dict=model_config["interp_size_dict"],
                                          batch_size=model_config["batch_size"],
                                          ret_loader=True)
    metrics = Metrics()

    with torch.no_grad():

        difffwi = DiFusionFWI(
            image_size=64,
            in_channels=model_config["in_channel"],
            model_channels=64,
            out_channels=1,
            num_res_blocks=2,
            attention_resolutions=tuple([4]),
            dropout=0,
            channel_mult=(1, 2, 3, 4, 8),
            num_heads=1,
            use_scale_shift_norm=True
        ).to(device)
        difffwi.load_state_dict(
            torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                       map_location=device), strict=False)
        difffwi.eval()

        for idx, (seismic, vmodel, rtm, lowres_vmodel) in enumerate(dataset_loader):
            tt = time.time()

            seismic = seismic.cuda(non_blocking=True)
            rtm = rtm.cuda(non_blocking=True)
            lowres_vmodel = lowres_vmodel.cuda(non_blocking=True)

            priors = torch.cat((rtm, seismic, lowres_vmodel), dim=1).to(device)

            sampler = GaussianDiffusionSampler(model=difffwi,
                                               beta_1=model_config["beta_1"],
                                               beta_T=model_config["beta_T"],
                                               T=model_config["T"],
                                               section_counts=model_config["section_counts"]).to(device)
            # get x_T
            noise = torch.randn([model_config["batch_size"], 1, 64, 64]).to(device)
            # x_T -> x_0
            pred_vmodel_img_tensor = sampler.ddim_sample_loop(model_config["sampling_T"], noise, priors)

            pred = pred_vmodel_img_tensor.detach().cpu().numpy()
            gt = vmodel.numpy()

            for b in range(model_config["batch_size"]):
                metrics.update_samples(gt[b, 0, :, :], pred[b, 0, :, :])
                # metrics.print_metrics_singleline(idx * model_config["batch_size"] + b + 1)        # displays metrics for each batch

            print("Runtime: {} sec".format(time.time() - tt))

        metrics.avg_dict()
        result_dict = metrics.get_metrics()
        for metric in result_dict:
            print("The average of {}: {:.6f}".format(metric, result_dict[metric]))

def conf():

    networks_config = {
        "DiFusion-FWI": {
            "learning_rate": 1e-4,
            "batch_size": 250,
            "interp_size_dict":
                {"seismic": (64, 64),
                 "vmodel": (64, 64),
                 "rtm": (64, 64),
                 "lvmodel": (64, 64)},
            "in_channel": 1 + 7 + 1 + 1,
            "test_load_weight": "difusionfwi_cvb120.pt"
        }
    }
    return networks_config


if __name__ == '__main__':
    networks_config = conf()

    eval_config = {
        # cvb_base.txt, cfb_base.txt, ffb_base.txt, maR_base.txt, ma20_base.txt
        "readtxt_dir": "./configuration/cvb_base.txt",
        # CurveVelB, CurveFaultB, FlatFaultB, Marmousi_Random, Marmousi_Slice20
        "datasets": "CurveVelB",
        "in_channel": networks_config["DiFusion-FWI"]["in_channel"],
        "section_counts": "ddim200",
        "batch_size": networks_config["DiFusion-FWI"]["batch_size"],
        "T": 1000,
        "sampling_T": 200,
        "lr": networks_config["DiFusion-FWI"]["learning_rate"],
        "beta_1": 0.0001,
        "beta_T": 0.02,
        "device": "cuda:0",
        "interp_size_dict": networks_config["DiFusion-FWI"]["interp_size_dict"],
        "test_load_weight": networks_config["DiFusion-FWI"]["test_load_weight"],
        "save_weight_dir": "./checkpoints/",
        "sampled_dir": "./sampled_imgs/"
    }

    single_test(model_config=eval_config, out_id=5, inner_id=273)
    # batch_test(model_config=eval_config)



