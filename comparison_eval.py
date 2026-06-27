import os
import torch
import numpy as np
from networks.DDNet70_mmd import DDNet70Model as DDNet70Model_mmd
from networks.ABAFWI_mmd import ABAFWI as ABAFWI_mmd
from networks.ABAFWI import ABAFWI, LossABA
from networks.DDNet70 import DDNet70Model, LossDDNet
from networks.MAUnet70 import MAUNet, LossMSESSIM
from fwi_dataset import FWIDataset
from utils import minmax_denormalize
from metrics import Metrics
from data_processing import data_interp_and_norm
import matplotlib.pylab as plt
import time


def batch_test(model_config: dict):
    """
    The data set is actually stored as .npy files in batches.
    This function tests the end-to-end network for multiple files and data.

    :param model_config:            The model configuration
    :return:
    """
    device = torch.device(model_config["device"])

    vmodel_datasets = FWIDataset(readtxt_dir=model_config["readtxt_dir"], dataset_name=model_config["datasets"],
                                 is_training=False)
    vmodel_datasets.load2memory()

    print("· Data preprocessing in progress...")

    testing_loader = data_interp_and_norm(datasets=vmodel_datasets,
                                          interp_size_dict=model_config["interp_size_dict"],
                                          batch_size=model_config["batch_size"],
                                          ret_loader=True)
    net = None

    tt = time.time()

    with torch.no_grad():

        if model_config["networks"] == "DDNet70_mmd":
            net = DDNet70Model_mmd(n_classes=1, in_channels=model_config["in_channel"],
                                  is_deconv=True, is_batchnorm=True).to(device)
        elif model_config["networks"] == "DDNet70":
            net = DDNet70Model(n_classes=1, in_channels=model_config["in_channel"],
                                  is_deconv=True, is_batchnorm=True).to(device)
        elif model_config["networks"] == "ABAFWI_mmd":
            net = ABAFWI_mmd().to(device)
        elif model_config["networks"] == "ABAFWI":
            net = ABAFWI().to(device)
        elif model_config["networks"] == "MAUnet70":
            net = MAUNet().to(device)
        else:
            exit(0)

        net.load_state_dict(torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                                       map_location=device), strict=False)

        net.eval()

        metrics = Metrics()

        for i, data_zip in enumerate(testing_loader):
            seismic = data_zip[0]
            vmodel = data_zip[1]
            rtm = data_zip[2]
            lowres_vmodel = data_zip[3]

            if model_config["networks"] == "DDNet70_mmd":
                pred, _ = net(seismic.cuda(non_blocking=True),
                              lowres_vmodel.cuda(non_blocking=True),
                              rtm.cuda(non_blocking=True))
            elif model_config["networks"] == "DDNet70":
                pred, _ = net(seismic.cuda(non_blocking=True))
            elif model_config["networks"] == "ABAFWI_mmd":
                pred = net(seismic.cuda(non_blocking=True),
                           lowres_vmodel.cuda(non_blocking=True),
                           rtm.cuda(non_blocking=True))
            elif model_config["networks"] == "ABAFWI":
                pred = net(seismic.cuda(non_blocking=True))
            elif model_config["networks"] == "MAUnet70":
                pred = net(seismic.cuda(non_blocking=True),
                           lowres_vmodel.cuda(non_blocking=True))
            else:
                exit(0)

            pred = pred.detach().cpu().numpy()
            gt = vmodel.detach().numpy()

            for b in range(model_config["batch_size"]):
                metrics.update_samples(gt[b, 0, :, :], pred[b, 0, :, :])
                # metrics.print_metrics_singleline(i * model_config["batch_size"] + b + 1)          # displays metrics for each batch

        metrics.avg_dict()
        result_dict = metrics.get_metrics()
        for metric in result_dict:
            print("The average of {}: {:.6f}".format(metric, result_dict[metric]))

    print("Time: {:.5f}".format(time.time() - tt))

def single_test(model_config: dict, out_id=5, inner_id=205, save_path=None):
    """
    The data set is actually stored as .npy files in batches.
    This function tests the end-to-end network for specific files and data.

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
    net = None
    pred = None
    with torch.no_grad():
        if model_config["networks"] == "DDNet70":
            net = DDNet70Model(n_classes=1, in_channels=model_config["in_channel"],
                               is_deconv=True, is_batchnorm=True).to(device)
            net.load_state_dict(
                torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                           map_location=device), strict=False)
            net.eval()
            pred, _ = net(torch.tensor(common_shot_gathers).cuda(non_blocking=True))
        elif model_config["networks"] == "DDNet70_mmd":
            net = DDNet70Model_mmd(n_classes=1, in_channels=model_config["in_channel"],
                                  is_deconv=True, is_batchnorm=True).to(device)
            net.load_state_dict(
                torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                           map_location=device), strict=False)
            net.eval()
            pred, _ = net(torch.tensor(common_shot_gathers).cuda(non_blocking=True),
                          torch.tensor(lowres_vmodels).cuda(non_blocking=True),
                          torch.tensor(rtm).cuda(non_blocking=True))
        elif model_config["networks"] == "ABAFWI":
            net = ABAFWI().to(device)
            net.load_state_dict(
                torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                           map_location=device), strict=False)
            net.eval()
            pred = net(torch.tensor(common_shot_gathers).cuda(non_blocking=True))
        elif model_config["networks"] == "ABAFWI_mmd":
            net = ABAFWI_mmd().to(device)
            net.load_state_dict(
                torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                           map_location=device), strict=False)
            net.eval()
            pred = net(torch.tensor(common_shot_gathers).cuda(non_blocking=True),
                       torch.tensor(lowres_vmodels).cuda(non_blocking=True),
                       torch.tensor(rtm).cuda(non_blocking=True))
        elif model_config["networks"] == "MAUnet70":
            net = MAUNet().to(device)
            net.load_state_dict(
                torch.load(os.path.join(model_config["save_weight_dir"], model_config["test_load_weight"]),
                           map_location=device), strict=False)
            net.eval()
            pred = net(torch.tensor(common_shot_gathers).cuda(non_blocking=True),
                       torch.tensor(lowres_vmodels).cuda(non_blocking=True))
        else:
            exit(0)

        pred = pred.detach().cpu().numpy()[0][0]
        gt = velocity_models[0][0]

    metrics = Metrics()
    metrics.update_samples(gt, pred)
    metrics.print_metrics_multiline()

    gt = minmax_denormalize(gt, vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    pred = minmax_denormalize(pred, vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)

    _, ax = plt.subplots(1, 2, figsize=(7, 3.5), sharex=True, sharey=True)
    ax[0].imshow(gt, vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    ax[0].set_title("Ground truth")
    ax[1].imshow(pred, vmax=vmodel_datasets.vmax, vmin=vmodel_datasets.vmin)
    ax[1].set_title("Prediction")
    plt.tight_layout()
    plt.show()

    if save_path is not None:
        np.save(save_path, pred)

def conf():
    networks_config = {
        "InversionNet": {
            "batch_size": 5,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (140, 140),
                 "lvmodel": (70, 70)},
            "in_channel": 7,
            "save_model_name": "inversionnet_ffb",
            "test_load_weight": "inversionnet_ffb110.pt"
        },
        "DDNet70_mmd": {
            "batch_size": 5,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "in_channel": 7,
            "save_model_name": "[I17]ddnet70_maR",
            "test_load_weight": "[I17]ddnet70_maR120.pt"
        },
        "DDNet70": {
            "batch_size": 5,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "in_channel": 7,
            "save_model_name": "ddnet70_maR",
            "test_load_weight": "ddnet70_maR120.pt"
        },
        "ABAFWI_mmd": {
            "batch_size": 5,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "in_channel": 7,
            "save_model_name": "[I17]abafwi_maR",
            "test_load_weight": "[I17]abafwi_maR120.pt"
        },
        "MAUnet70": {
            "batch_size": 5,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "in_channel": 7,
            "save_model_name": "MAUnet70_cfb",
            "test_load_weight": "MAUnet70_cfb100.pt"
        },
        "ABAFWI": {
            "batch_size": 5,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "in_channel": 7,
            "save_model_name": "abafwi_maR",
            "test_load_weight": "abafwi_maR120.pt"
        },
    }
    return networks_config


if __name__ == '__main__':
    networks_config = conf()

    # DDNet70_mmd, ABAFWI_mmd, MAUnet70
    networks = "MAUnet70"

    eval_config = {
        # cvb_base.txt, cfb_base.txt, ffb_base.txt, maR_base.txt, ma20_base.txt
        "readtxt_dir": "./configuration/cfb_base.txt",
        # CurveVelB, CurveFaultB, FlatFaultB, Marmousi_Random, Marmousi_Slice20
        "datasets": "CurveFaultB",
        "networks": networks,
        "in_channel": networks_config[networks]["in_channel"],
        "batch_size": networks_config[networks]["batch_size"],
        "device": "cuda:0",
        "interp_size_dict": networks_config[networks]["interp_size_dict"],
        "save_model_name": networks_config[networks]["save_model_name"],
        "test_load_weight": networks_config[networks]["test_load_weight"],
        "save_weight_dir": "./checkpoints/",
        "sampled_dir": "./sampled_imgs/"
    }

    # batch_test(eval_config)
    single_test(eval_config, out_id=5, inner_id=205)
