import os
import re
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
from diffusion import GaussianDiffusionTrainer
from networks.DiFusionFWI import DiFusionFWI
from networks.DDNet70_mmd import DDNet70Model as DDNet70Model_mmd
from networks.ABAFWI_mmd import ABAFWI as ABAFWI_mmd
from networks.ABAFWI import ABAFWI, LossABA
from networks.DDNet70 import DDNet70Model, LossDDNet
from networks.MAUnet70 import MAUNet, LossMSESSIM
from fwi_dataset import FWIDataset
from data_processing import data_interp_and_norm


def train(model_config: dict):
    """

    :param model_config:            Configuration information
    :return:
    """

    device = torch.device(model_config["device"])

    net = None
    criterion = None
    trainer = None

    if model_config["networks"] == "DiFusion-FWI":
        net = DiFusionFWI(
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
        trainer = GaussianDiffusionTrainer(net,
                                           model_config["beta_1"],
                                           model_config["beta_T"],
                                           model_config["T"]).to(device)
    elif model_config["networks"] == "DDNet70":
        net = DDNet70Model(n_classes=1, in_channels=model_config["in_channel"],
                           is_deconv=True, is_batchnorm=True).to(device)
        criterion = LossDDNet(weights=[1, 0.01])
    elif model_config["networks"] == "DDNet70_mmd":
        net = DDNet70Model_mmd(n_classes=1, in_channels=model_config["in_channel"],
                           is_deconv=True, is_batchnorm=True).to(device)
        criterion = LossDDNet(weights=[1, 0.01])
    elif model_config["networks"] == "ABAFWI":
        net = ABAFWI().to(device)
        criterion = LossABA()
    elif model_config["networks"] == "ABAFWI_mmd":
        net = ABAFWI_mmd().to(device)
        criterion = LossABA()
    elif model_config["networks"] == "MAUnet70":
        net = MAUNet().to(device)
        criterion = LossMSESSIM()
    else:
        exit(0)

    vmodel_datasets = FWIDataset(readtxt_dir=model_config["readtxt_dir"],
                                 dataset_name=model_config["datasets"],
                                 is_training=True)
    vmodel_datasets.load2memory()
    print("· Data preprocessing in progress...")
    dataset_loader = data_interp_and_norm(datasets=vmodel_datasets,
                                          interp_size_dict=model_config["interp_size_dict"],
                                          batch_size=model_config["batch_size"],
                                          ret_loader=True,
                                          use_contour=True if model_config["networks"] in
                                                              ["DDNet70_mmd", "ABAFWI_mmd", "DDNet70", "ABAFWI"]
                                          else False)

    ##############
    # validation #
    ##############

    if model_config["is_valid"]:
        validation_datasets = FWIDataset(readtxt_dir=model_config["readtxt_dir"],
                                         dataset_name=model_config["datasets"],
                                         is_training=False, read_range=[0])
        validation_datasets.load2memory()
        print("· Validation data preprocessing in progress...")
        vdataset_loader = data_interp_and_norm(datasets=validation_datasets,
                                               interp_size_dict=model_config["interp_size_dict"],
                                               batch_size=5,
                                               ret_loader=True,
                                               use_contour=True if model_config["networks"] in
                                                                   ["DDNet70_mmd", "ABAFWI_mmd", "DDNet70", "ABAFWI"]
                                               else False)
        if model_config["networks"] in ["DDNet70_mmd", "DDNet70"]:
            valid_mse_criterion = nn.MSELoss()
        elif model_config["networks"] in ["ABAFWI_mmd", "ABAFWI"]:
            valid_mse_criterion = LossABA(weights=[1, 1])
        elif model_config["networks"] == "MAUnet70":
            valid_mse_criterion = LossMSESSIM()

    # Read existing network eps .pt files (opt.)
    if model_config["training_load_weight"] is not None:
        net.load_state_dict(
            torch.load(os.path.join(model_config["save_weight_dir"], model_config["training_load_weight"]), map_location=device),
            strict=False
        )
        print("Model weight load down.")

    optimizer = torch.optim.Adam(net.parameters(), lr=model_config["lr"])

    for e in range(model_config["epoch"]):

        if model_config["training_load_weight"] is not None \
                and e < int(re.findall(r'\d+', model_config["training_load_weight"][-6:])[0]):
            continue

        cur_ep_loss_lst = []
        with tqdm(dataset_loader, dynamic_ncols=True) as tqdmDataLoader:
            for data_zip in tqdmDataLoader:

                optimizer.zero_grad()

                seismic = data_zip[0].cuda(non_blocking=True)
                vmodel = data_zip[1].cuda(non_blocking=True)
                rtm = data_zip[2].cuda(non_blocking=True)
                lowres_vmodel = data_zip[3].cuda(non_blocking=True)

                net.train()

                if model_config["networks"] == "DiFusion-FWI":

                    loss, mse1, mse2 = trainer(torch.cat((rtm, seismic, lowres_vmodel), dim=1), vmodel)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), model_config["grad_clip"])
                    optimizer.step()

                    tqdmDataLoader.set_postfix(ordered_dict={
                        "epoch": e + 1,
                        "sum_loss: ": loss.item(),
                        "mse1: ": mse1.item(),
                        "mse2: ": mse2.item(),
                        "lr": optimizer.state_dict()['param_groups'][0]["lr"]
                    })
                    cur_ep_loss_lst.append(loss.item())
                elif model_config["networks"][:7] == "DDNet70":

                    contour_label = data_zip[4].cuda(non_blocking=True)
                    # lowres_vmodel and rtm are parameters added in the modified version
                    pred, pred_cont = net(seismic) if len(model_config["networks"]) == 7 \
                        else net(seismic, lowres_vmodel, rtm)
                    loss = criterion(pred, pred_cont, vmodel, contour_label)
                    mse_loss = criterion.mse
                    cross_loss = criterion.cross
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), model_config["grad_clip"])
                    optimizer.step()

                    tqdmDataLoader.set_postfix(ordered_dict={
                        "epoch": e + 1,
                        "sum_loss: ": loss.item(),
                        "mse_loss: ": mse_loss.item(),
                        "cross_loss: ": cross_loss.item(),
                        "lr": optimizer.state_dict()['param_groups'][0]["lr"]
                    })
                    cur_ep_loss_lst.append(mse_loss.item())     # Note that the loss recorded by DD-Net70 is the loss of the first decoder.
                elif model_config["networks"][:6] == "ABAFWI":

                    contour_label = data_zip[4].cuda(non_blocking=True)
                    # lowres_vmodel and rtm are parameters added in the modified version
                    pred = net(seismic) if len(model_config["networks"]) == 6 \
                        else net(seismic, lowres_vmodel, rtm)
                    loss = criterion(pred, vmodel, contour_label)
                    loss.backward()
                    optimizer.step()

                    tqdmDataLoader.set_postfix(ordered_dict={
                        "epoch": e + 1,
                        "sum_loss: ": loss.item(),
                        "lr": optimizer.state_dict()['param_groups'][0]["lr"]
                    })
                    cur_ep_loss_lst.append(loss.item())
                elif model_config["networks"] == "MAUnet70":

                    pred = net(seismic, lowres_vmodel)
                    loss = criterion(pred, vmodel)
                    mse_loss = criterion.mse
                    one_minus_ssim_loss = criterion.one_minus_ssim
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), model_config["grad_clip"])
                    optimizer.step()

                    tqdmDataLoader.set_postfix(ordered_dict={
                        "epoch": e + 1,
                        "mse: ": mse_loss.item(),
                        "1-ssim": one_minus_ssim_loss.item()
                    })
                    cur_ep_loss_lst.append(mse_loss.item())
                else:
                    exit(0)

        # save model
        torch.save(net.state_dict(), os.path.join(model_config["save_weight_dir"], model_config["save_model_name"] + str(e + 1) + ".pt"))

        # save loss
        save_dir = os.path.join(model_config["loss_save_dir"], model_config["save_model_name"] + "_loss" + ".npy")
        if os.path.exists(save_dir):
            loss_list = np.load(save_dir)
        else:
            loss_list = np.array([])

        loss_values = np.append(loss_list, np.mean(np.array(cur_ep_loss_lst)))
        np.save(save_dir, loss_values)

        ##############
        # validation #
        ##############

        if model_config["is_valid"]:
            valid_loss_lst = []
            for data_zip in vdataset_loader:
                with torch.no_grad():

                    seismic = data_zip[0].cuda(non_blocking=True)
                    vmodel = data_zip[1]
                    rtm = data_zip[2].cuda(non_blocking=True)
                    lres_vmod = data_zip[3].cuda(non_blocking=True)

                    net.eval()
                    if model_config["networks"] == "DDNet70":
                        pred, __ = net(seismic)
                        valid_loss_lst.append(valid_mse_criterion(pred.detach().cpu(), vmodel).item())
                    elif model_config["networks"] == "ABAFWI":
                        pred = net(seismic)
                        valid_loss_lst.append(valid_mse_criterion(pred.detach().cpu(), vmodel).item())
                    elif model_config["networks"] == "DDNet70_mmd":
                        pred, __ = net(seismic, lres_vmod, rtm)
                        valid_loss_lst.append(valid_mse_criterion(pred.detach().cpu(), vmodel).item())
                    elif model_config["networks"] == "ABAFWI_mmd":
                        pred = net(seismic, lres_vmod, rtm)
                        valid_loss_lst.append(valid_mse_criterion(pred.detach().cpu(), vmodel).item())
                    elif model_config["networks"] == "MAUnet70":
                        pred = net(seismic, lres_vmod)
                        valid_mse_criterion(pred.detach().cpu(), vmodel)
                        valid_loss_lst.append(valid_mse_criterion.mse.item())
                    else:
                        exit(0)

            # save vloss
            save_dir = os.path.join(model_config["loss_save_dir"], model_config["save_model_name"] + "_vloss" + ".npy")
            if os.path.exists(save_dir):
                vloss_list = np.load(save_dir)
            else:
                vloss_list = np.array([])
            vloss_values = np.append(vloss_list, np.mean(np.array(valid_loss_lst)))
            np.save(save_dir, vloss_values)


if __name__ == '__main__':
    networks_config = {
        "DDNet70": {
            "learning_rate": 1e-3,
            "batch_size": 64,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "is_valid": False,
            "in_channel": 7,
            "epoch": 120,
            "save_model_name": "ddnet70_cvb",
            "training_load_weight": None
        },
        "DDNet70_mmd": {
            "learning_rate": 1e-3,
            "batch_size": 64,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "is_valid": False,
            "in_channel": 7,
            "epoch": 120,
            "save_model_name": "ddnet70mmd_cvb",
            "training_load_weight": None
        },
        "ABAFWI": {
            "learning_rate": 1e-4,
            "batch_size": 20,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "is_valid": False,
            "in_channel": 7,
            "epoch": 120,
            "save_model_name": "abafwi_cvb",
            "training_load_weight": None
        },
        "ABAFWI_mmd": {
            "learning_rate": 1e-4,
            "batch_size": 128,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "is_valid": False,
            "in_channel": 7,
            "epoch": 120,
            "save_model_name": "abafwimmd_cvb",
            "training_load_weight": None
        },
        "MAUnet70": {
            "learning_rate": 2e-4,
            "batch_size": 15,
            "interp_size_dict":
                {"seismic": (1000, 70),
                 "vmodel": (70, 70),
                 "rtm": (70, 70),
                 "lvmodel": (70, 70)},
            "is_valid": True,
            "in_channel": 7,
            "epoch": 100,
            "save_model_name": "maunet70_cfb",
            "training_load_weight":  None
        },
        "DiFusion-FWI": {
            "learning_rate": 1e-4,
            "batch_size": 128,
            "interp_size_dict":
                {"seismic": (64, 64),
                 "vmodel": (64, 64),
                 "rtm": (64, 64),
                 "lvmodel": (64, 64)},
            "in_channel": 1 + 7 + 1 + 1,
            "is_valid": False,
            "epoch": 120,
            "save_model_name": "difusionfwi_cvb",
            "training_load_weight": None
        }
    }

    # DiFusion-FWI, ABAFWI_mmd, DDNet70_mmd, MAUnet70
    networks_name = "DiFusion-FWI"

    train_config = {
        # cvb_base, ffb_base, cfb_base, maR_base
        "readtxt_dir": "./configuration/cvb_base.txt",
        # CurveVelB, FlatFaultB, CurveFaultB, Marmousi_Random
        "datasets": "CurveVelB",
        "networks": networks_name,
        "epoch": networks_config[networks_name]["epoch"],
        "batch_size": networks_config[networks_name]["batch_size"],
        "in_channel": networks_config[networks_name]["in_channel"],
        "lr": networks_config[networks_name]["learning_rate"],
        "is_valid": networks_config[networks_name]["is_valid"],
        "T": 1000,
        "beta_1": 0.0001,
        "beta_T": 0.02,
        "grad_clip": 1.,
        "interp_size_dict": networks_config[networks_name]["interp_size_dict"],
        "save_model_name": networks_config[networks_name]["save_model_name"],
        "device": "cuda:0",
        "training_load_weight": networks_config[networks_name]["training_load_weight"],
        "save_weight_dir": "./checkpoints/",
        "loss_save_dir": "./results/"
    }
    train(train_config)