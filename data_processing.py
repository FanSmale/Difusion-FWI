import math
import torch
import deepwave
import numpy as np
import cv2
import time
import matplotlib.pyplot as plt
from fwi_dataset import FWIDataset
from deepwave import scalar_born
from utils import minmax_normalize
from torch.utils.data import RandomSampler, DataLoader


def run_rtm(single_vm: np.ndarray, is_use_welllog: bool = False):
    """

    Generate all the corresponding training data based on the input single velocity model,
    including RTM images, seismic records, and initial models.

    :param single_vm:           Input velocity model
    :param is_use_welllog:      Whether to obtain the initial model through well logging sampling
    :return:
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Interpolate to 140x140
    vmod = np.zeros([140, 140], dtype=np.float32)
    for i in range(70):
        for j in range(70):
            I = i * 2
            J = j * 2
            vmod[I][J] = single_vm[i][j]
            vmod[I + 1][J] = single_vm[i][j]
            vmod[I][J + 1] = single_vm[i][j]
            vmod[I + 1][J + 1] = single_vm[i][j]

    # To initial model
    if is_use_welllog:
        init_model = well_log_generate_vmod(vmod, log_loc=[10, 30, 70, 90, 110, 130])
    else:
        init_model = vmod.copy()
        for i in range(10):
            init_model = cv2.GaussianBlur(init_model, (17, 17), 0)

    # The initial model is interpolated back to 70x70 for local storage
    ret_blurred_model = cv2.resize(init_model, (70, 70), interpolation=cv2.INTER_LINEAR)

    vmod = torch.tensor(vmod.T).to(device)
    init_model = torch.tensor(init_model.T).to(device)

    # Acquisition geometry
    dx = 10
    n_shots = 14
    n_sources_per_shot = 1
    d_source = 10
    first_source = 5
    source_depth = 0

    n_receivers_per_shot = 140
    d_receiver = 1
    first_receiver = 0
    receiver_depth = 0

    freq = 25
    nt = 1000
    dt = 0.001
    peak_time = 1 / freq

    source_locations = torch.zeros(n_shots, n_sources_per_shot, 2, dtype=torch.long, device=device)
    source_locations[..., 1] = source_depth
    source_locations[:, 0, 0] = (torch.arange(n_shots) * d_source + first_source)

    receiver_locations = torch.zeros(n_shots, n_receivers_per_shot, 2, dtype=torch.long, device=device)
    receiver_locations[..., 1] = receiver_depth
    receiver_locations[:, :, 0] = ((torch.arange(n_receivers_per_shot) * d_receiver + first_receiver).repeat(n_shots, 1))

    source_amplitudes = (deepwave.wavelets.ricker(freq, nt, dt, peak_time).repeat(n_shots, n_sources_per_shot, 1).to(device))

    out = deepwave.scalar(vmod, dx, dt, source_amplitudes=source_amplitudes,
                          source_locations=source_locations,
                          receiver_locations=receiver_locations,
                          accuracy=8,
                          pml_freq=freq)
    observed_data = out[-1].detach()

    # Create mask to attenuate direct arrival
    mask = torch.ones_like(observed_data)
    flat_len = 100
    taper_len = 200
    taper = torch.cos(torch.arange(taper_len) / taper_len * math.pi / 2)
    mute_len = flat_len + 2 * taper_len
    mute = torch.zeros(mute_len, device=device)
    mute[:taper_len] = taper
    mute[-taper_len:] = taper.flip(0)
    v_direct = vmod[0][0]

    for shot_idx in range(n_shots):
        sx = (shot_idx * d_source + first_source) * dx
        for receiver_idx in range(n_receivers_per_shot):
            rx = (receiver_idx * d_receiver + first_receiver) * dx
            dist = abs(sx - rx)
            arrival_time = dist / v_direct / dt
            mute_start = int(arrival_time) - mute_len // 2
            mute_end = mute_start + mute_len
            if (mute_start > nt):
                continue
            actual_mute_start = max(mute_start, 0)
            actual_mute_end = min(mute_end, nt)
            mask[shot_idx, receiver_idx, actual_mute_start:actual_mute_end]\
                = mute[actual_mute_start - mute_start: actual_mute_end - mute_start]
    observed_scatter_masked = observed_data * mask

    ret_csg = observed_scatter_masked.cpu().detach().permute(0, 2, 1).numpy()[::2, ..., ::2]    # adjust the output size of seismic records to 1000x70 instead of 1000x140
    # Clipping maximum and minimum values
    for shot in range(len(ret_csg)):
        mean = np.mean(ret_csg[shot])
        std_dev = np.std(ret_csg[shot])
        ret_csg[shot][ret_csg[shot] > mean + 3 * std_dev] = mean + 3 * std_dev
        ret_csg[shot][ret_csg[shot] < mean - 3 * std_dev] = mean - 3 * std_dev

    scatter = torch.zeros_like(init_model).to(device)
    scatter.requires_grad_()

    optimiser = torch.optim.SGD([scatter], lr=1e9)
    loss_fn = torch.nn.MSELoss()

    n_epochs = 1
    n_batch = 1  # The number of batches to use
    n_shots_per_batch = (n_shots + n_batch - 1) // n_batch
    for epoch in range(n_epochs):
        epoch_loss = 0
        optimiser.zero_grad()
        for batch in range(n_batch):
            batch_start = batch * n_shots_per_batch
            batch_end = min(batch_start + n_shots_per_batch, n_shots)
            if batch_end <= batch_start:
                continue
            s = slice(batch_start, batch_end)
            out = scalar_born(
                init_model, scatter, dx, dt,
                source_amplitudes=source_amplitudes[s],
                source_locations=source_locations[s],
                receiver_locations=receiver_locations[s],
                pml_freq=freq
            )
            loss = (
                loss_fn(out[-1] * mask[s],
                        observed_scatter_masked[s])
            )
            epoch_loss += loss.item()
            loss.backward()
        optimiser.step()

    rtm = scatter.detach().cpu().numpy().T
    mean = np.mean(rtm)
    std_dev = np.std(rtm)
    rtm[rtm > mean + 3 * std_dev] = mean + 3 * std_dev
    rtm[rtm < mean - 3 * std_dev] = mean - 3 * std_dev

    return ret_csg, rtm, ret_blurred_model


def well_log_generate_vmod(single_vm: np.ndarray, log_loc: list):
    """

    A single velocity model is sampled by logging to obtain an initial model.

    :param single_vm:           Input velocity model
    :param log_loc:             The location of the well log
    :return:
    """
    num_log = len(log_loc)

    assert num_log > 0, "The number of well log must be greater than 0!"

    log_loc_np = np.array(log_loc)
    sub_log_loc_np = (log_loc_np[1:] + log_loc_np[:-1]) // 2
    sub_log_loc_np = np.insert(sub_log_loc_np, 0, 0)
    sub_log_loc_np = np.insert(sub_log_loc_np, len(sub_log_loc_np), len(single_vm))
    copy_num_list = sub_log_loc_np[1:] - sub_log_loc_np[:-1]

    log_inversion_vmod = np.hstack([np.tile(single_vm[:, loc].reshape(-1, 1), (1, copy_num_list[idx])) for idx, loc in enumerate(log_loc)])
    for i in range(10):
        log_inversion_vmod = cv2.GaussianBlur(log_inversion_vmod, (17, 17), 0)
    return log_inversion_vmod


def generate_lres(vmodel_path: str = r".\data\CurveVelB", start_id: int = 1, end_id: int = 60, bnum: int = 500):
    """

    Batch generate initial models (use Gaussian smooth)

    :param vmodel_path:             Path to store velocity models
    :param start_id:                Scope of processing: starting number
    :param end_id:                  Scope of processing: end number
    :param bnum:                    The number of velocity models contained in a single file
    :return:
    """
    for k in range(start_id, end_id + 1):
        tt = time.time()

        vmodel_data = np.load(vmodel_path + f"\\vmodel{k}.npy")                 # vmodel_data shape: [bnum, 1, 70, 70]

        blurred_models = []

        for j in range(bnum):
            single_vm = vmodel_data[j, 0]                                    # shape: [70, 70]

            # Interpolate to 140x140
            vmod = np.zeros([140, 140], dtype=np.float32)
            for i in range(70):
                for j in range(70):
                    I = i * 2
                    J = j * 2
                    vmod[I][J] = single_vm[i][j]
                    vmod[I + 1][J] = single_vm[i][j]
                    vmod[I][J + 1] = single_vm[i][j]
                    vmod[I + 1][J + 1] = single_vm[i][j]

            # Default initial model
            for i in range(10):
                vmod = cv2.GaussianBlur(vmod, (17, 17), 0)

            # # First ablation strategy: Gaussian smooth with a kernel size of 35x35 to obtain an initial model
            # for i in range(10):
            #     vmod = cv2.GaussianBlur(vmod, (35, 35), 0)

            vmod = cv2.resize(vmod, (70, 70), interpolation=cv2.INTER_LINEAR)

            # # Display
            # _, ax = plt.subplots(1, 2, figsize=(7, 3.5), sharex=True, sharey=True)
            # ax[0].imshow(single_vm)
            # ax[0].set_title("Ground truth")
            # ax[1].imshow(vmod)
            # ax[1].set_title("Smooth")
            # plt.tight_layout()
            # plt.show()

            blurred_models.append(vmod)

        blurred_models = np.expand_dims(np.stack(blurred_models), axis=1)  # shape: [bnum, 1, 70, 70]

        lvmodel_path = f"\\lvmodel{k}.npy"
        np.save(vmodel_path + lvmodel_path, blurred_models)

        interval_time = time.time() - tt

        print(f"Processed and saved lvmodel{k}.npy. Took {str(interval_time)} sec")


def generate_welllog_lres(vmodel_path: str = r".\data\CurveVelB",
                         start_id: int = 1, end_id: int = 60, bnum: int = 500):
    """

    Batch generate initial models (use well logging sampling)

    :param vmodel_path:             Path to store velocity models
    :param start_id:                Scope of processing: starting number
    :param end_id:                  Scope of processing: end number
    :param bnum:                    The number of velocity models contained in a single file
    :return:
    """

    for k in range(start_id, end_id + 1):
        tt = time.time()

        vmodel_data = np.load(vmodel_path + f"\\vmodel{k}.npy")                 # vmodel_data shape: [bnum, 1, 70, 70]

        blurred_models = []

        for j in range(bnum):
            single_vm = vmodel_data[j, 0]                                    # shape: [70, 70]

            # run lres
            vmod = np.zeros([140, 140], dtype=np.float32)
            for i in range(70):
                for j in range(70):
                    I = i * 2
                    J = j * 2
                    vmod[I][J] = single_vm[i][j]
                    vmod[I + 1][J] = single_vm[i][j]
                    vmod[I][J + 1] = single_vm[i][j]
                    vmod[I + 1][J + 1] = single_vm[i][j]

            vmod = well_log_generate_vmod(vmod, log_loc=[10, 30, 70, 90, 110, 130])

            vmod = cv2.resize(vmod, (70, 70), interpolation=cv2.INTER_LINEAR)

            # # Display
            # _, ax = plt.subplots(1, 2, figsize=(7, 3.5), sharex=True, sharey=True)
            # ax[0].imshow(single_vm)
            # ax[0].set_title("Ground truth")
            # ax[1].imshow(vmod)
            # ax[1].set_title("Smooth")
            # plt.tight_layout()
            # plt.show()

            blurred_models.append(vmod)

        blurred_models = np.expand_dims(np.stack(blurred_models), axis=1)  # shape: [bnum, 1, 70, 70]

        lvmodel_path = f"\\lvmodel{k}.npy"
        np.save(vmodel_path + lvmodel_path, blurred_models)

        interval_time = time.time() - tt

        print(f"Processed and saved lvmodel{k}.npy. Took {str(interval_time)} sec")


def generate_rtm_seismic_lres(vmodel_path: str = r".\data\CurveVelB",
                         start_id: int = 1, end_id: int = 60, is_use_welllog: bool = False, bnum: int = 500):
    """
    Generate all the corresponding training data based on the batch of velocity model,
    including RTM images, seismic records, and initial models.

    :param vmodel_path:             Path to store velocity models
    :param start_id:                Scope of processing: starting number
    :param end_id:                  Scope of processing: end number
    :param is_use_welllog:      Whether to obtain the initial model through well logging sampling
    :param bnum:                    The number of velocity models contained in a single file
    :return:
    """
    for i in range(start_id, end_id + 1):
        tt = time.time()

        vmodel_data = np.load(vmodel_path + f"\\vmodel{i}.npy")                 # vmodel_data shape: [bnum, 1, 70, 70]

        seismic_records = []
        rtm_images = []
        blurred_models = []

        for j in range(bnum):
            single_model = vmodel_data[j, 0]                                    # shape: [70, 70]

            seismic_record, rtm_image, blurred_model = run_rtm(single_model, is_use_welllog)

            seismic_records.append(seismic_record)
            rtm_images.append(rtm_image)
            blurred_models.append(blurred_model)

            # Display
            plt.imshow(seismic_record[3], aspect='auto', cmap='gray')
            plt.show()
            plt.imshow(rtm_image, cmap='gray')
            plt.show()
            _, ax = plt.subplots(1, 2, figsize=(7, 3.5), sharex=True, sharey=True)
            ax[0].imshow(single_model)
            ax[0].set_title("Ground truth")
            ax[1].imshow(blurred_model)
            ax[1].set_title("Smooth")
            plt.tight_layout()
            plt.show()

        seismic_records = np.stack(seismic_records)                             # shape: [bnum, 7, 1000, 140]
        rtm_images = np.expand_dims(np.stack(rtm_images), axis=1)               # shape: [bnum, 1, 140, 140]
        blurred_models = np.expand_dims(np.stack(blurred_models), axis=1)       # shape: [bnum, 1, 70, 70]

        seismic_path = f"\\seismic{i}.npy"
        rtm_path = f"\\rtm{i}.npy"
        lvmodel_path = f"\\lvmodel{i}.npy"
        np.save(vmodel_path + seismic_path, seismic_records)
        np.save(vmodel_path + rtm_path, rtm_images)
        np.save(vmodel_path + lvmodel_path, blurred_models)

        interval_time = time.time() - tt

        print(f"Processed and saved seismic{i}.npy, rtm{i}.npy, and lvmodel{i}.npy. Took {str(interval_time)} sec")


def generate_rtm(vmodel_path: str = r".\data\CurveVelB",
                 start_id: int = 1, end_id: int = 60, is_use_welllog: bool = False, bnum: int = 500):
    """
    Generate RTM images based on the batch of velocity model.

    :param vmodel_path:             Path to store velocity models
    :param start_id:                Scope of processing: starting number
    :param end_id:                  Scope of processing: end number
    :param is_use_welllog:          Whether to obtain the initial model through well logging sampling
    :param bnum:                    The number of velocity models contained in a single file
    :return:
    """
    for i in range(start_id, end_id + 1):
        tt = time.time()

        vmodel_data = np.load(vmodel_path + f"\\vmodel{i}.npy")                 # vmodel_data shape: [bnum, 1, 70, 70]

        rtm_images = []

        for j in range(bnum):
            single_model = vmodel_data[j, 0]                                    # shape: [70, 70]

            _, rtm_image, _ = run_rtm(single_model, is_use_welllog)

            rtm_images.append(rtm_image)

        rtm_images = np.expand_dims(np.stack(rtm_images), axis=1)               # shape: [bnum, 1, 140, 140]

        rtm_path = f"\\rtm{i}.npy"
        np.save(vmodel_path + rtm_path, rtm_images)

        interval_time = time.time() - tt

        print(f"Processed and saved rtm{i}.npy. Took {str(interval_time)} sec")


def check_max_min(multimodal_path: str = r".\data\CurveVelB",
                  start_id: int = 1, end_id: int = 60):
    """

    Check the maximum and minimum values of all multi-modal data in the folder.

    :param multimodal_path:         Path to multi-modal data
    :param start_id:                Scope of processing: starting number
    :param end_id:                  Scope of processing: end number
    :return:
    """

    vmin = smin = rmin = 99999
    vmax = smax = rmax = -99999
    for i in range(start_id, end_id + 1):

        vmodel_data_batch = np.load(multimodal_path + f"\\vmodel{i}.npy")
        seismic_data_batch = np.load(multimodal_path + f"\\seismic{i}.npy")
        rtm_data_batch = np.load(multimodal_path + f"\\rtm{i}.npy")

        vmin, vmax = min(vmin, np.min(vmodel_data_batch)), max(vmax, np.max(vmodel_data_batch))
        smin, smax = min(smin, np.min(seismic_data_batch)), max(smax, np.max(seismic_data_batch))
        rmin, rmax = min(rmin, np.min(rtm_data_batch)), max(rmax, np.max(rtm_data_batch))

    print(f"The maximum value of velocity models is {vmax}, and the minimum value is {vmin}")
    print(f"The maximum value of seismic records is {smax}, and the minimum value is {smin}")
    print(f"The maximum value of RTMs is {rmax}, and the minimum value is {rmin}")

def memory_efficient_resize(data, target_size):
    """

    Interpolation

    :param data:                    Input data
    :param target_size:             Interpolated size
    :return:
    """
    out = np.empty((*data.shape[:-2], *target_size), dtype=data.dtype)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            out[i,j] = cv2.resize(data[i,j], target_size[::-1], interpolation=cv2.INTER_LINEAR)
    return out

def data_interp_and_norm(datasets: FWIDataset, interp_size_dict: dict,
                         batch_size: int, ret_loader: bool = True, idx: int = 0, use_contour=False):
    """

    Organize local data into a size that can be learned by the network

    :param datasets:                Dataset object
    :param interp_size_dict:        Correspondence dict of interpolation size
    :param batch_size:              The amount of data contained in each file
    :param ret_loader:              Dataset loader object
    :param idx:                     If loader is not returned, the idx-th data in the first file is returned
    :param use_contour:             Whether to additionally synthesize the contours of the velocity model (only used by DD-Net)
    :return:
    """

    common_shot_gathers = datasets.data_zip[0]          # np.ndarray [bnum, 7, 1000, 140]
    velocity_models = datasets.data_zip[1]              # np.ndarray [bnum, 1, 70, 70]
    rtm = datasets.data_zip[2]                          # np.ndarray [bnum, 1, 140, 140]
    lowres_vmodels = datasets.data_zip[3]               # np.ndarray [bnum, 1, 70, 70]

    if use_contour:
        datasets.data_zip.append(velocity_models.copy())
        cvmodel = datasets.data_zip[4]
        datasets.dir_num += 1
        for i in range(len(common_shot_gathers)):
            cvmodel[i] = extract_contours(velocity_models[i])

    for i in range(len(common_shot_gathers)):

        common_shot_gathers[i] = minmax_normalize(memory_efficient_resize(common_shot_gathers[i], interp_size_dict["seismic"]),
                                                  datasets.smin, datasets.smax)

        velocity_models[i] = minmax_normalize(memory_efficient_resize(velocity_models[i], interp_size_dict["vmodel"]),
                                              datasets.vmin, datasets.vmax)

        rtm[i] = minmax_normalize(memory_efficient_resize(rtm[i], interp_size_dict["rtm"]),
                                  datasets.rmin, datasets.rmax)

        lowres_vmodels[i] = minmax_normalize(memory_efficient_resize(lowres_vmodels[i], interp_size_dict["lvmodel"]),
                                             datasets.vmin, datasets.vmax)

    if ret_loader:
        sampler = RandomSampler(datasets)
        dataset_loader = DataLoader(
            datasets, batch_size=batch_size,
            sampler=sampler, pin_memory=True, drop_last=True)
        return dataset_loader
    else:
        if use_contour:
            return common_shot_gathers[0][idx: idx + 1], velocity_models[0][idx: idx + 1], \
                   rtm[0][idx: idx + 1], lowres_vmodels[0][idx: idx + 1], cvmodel[0][idx: idx + 1]
        else:
            return common_shot_gathers[0][idx: idx + 1], velocity_models[0][idx: idx + 1], \
                   rtm[0][idx: idx + 1], lowres_vmodels[0][idx: idx + 1]


def extract_contours(para_image: np.ndarray):
    """

    Extracting contour data of single/batch velocity model

    :param para_image:                Input velocity model
    :return:
    """
    image = para_image

    if len(image.shape) == 2:
        norm_image = cv2.normalize(image, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
        norm_image_to_255 = norm_image * 255
        norm_image_to_255 = norm_image_to_255.astype(np.uint8)
        canny = cv2.Canny(norm_image_to_255, 10, 15)
        bool_canny = np.clip(canny, 0, 1)
        return bool_canny
    elif len(image.shape) == 4:
        temp_img = np.zeros_like(image)
        for i in range(image.shape[0]):
            temp_img[i, 0, ...] = extract_contours(image[i, 0, ...])
        return temp_img
    else:
        print("'extract_ccontours(...)' only accepts input data with dimensions of 2 or 4!")
        exit(0)


if __name__ == '__main__':

    # Run the following command to generate all the data needed for training.
    # The velocity model is provided, but RTM image, initial model and seismic records are not provided because the file is too large.
    # They need to be generated by the following code, the time of this process is related to the GPU.

    # After each dataset is generated, the maximum and minimum values of the data will be checked through "check_max_min(...)".
    # Please update the dataset_config.json file in the configuration folder according to the maximum and minimum value ranges provided.

    print("-----------FFB----------------")

    generate_rtm_seismic_lres(vmodel_path=r".\data\FlatFaultB", start_id=1, end_id=108,
                              is_use_welllog=False)

    check_max_min(multimodal_path=r".\data\FlatFaultB", start_id=1, end_id=108)

    print("-----------CFB----------------")

    generate_rtm_seismic_lres(vmodel_path=r".\data\CurveFaultB", start_id=1, end_id=108,
                              is_use_welllog=False)

    check_max_min(multimodal_path=r".\data\CurveFaultB", start_id=1, end_id=108)

    print("-----------CVB----------------")

    generate_rtm_seismic_lres(vmodel_path=r".\data\CurveVelB", start_id=1, end_id=60,
                              is_use_welllog=False)

    check_max_min(multimodal_path=r".\data\CurveVelB", start_id=1, end_id=60)

    print("-----------Marmousi_Ramdom----------------")

    generate_rtm_seismic_lres(vmodel_path=r".\data\Marmousi_Random", start_id=1, end_id=42,
                              is_use_welllog=False, bnum=500)

    check_max_min(multimodal_path=r".\data\Marmousi_Random", start_id=1, end_id=42)

    print("-----------Marmousi_Slice3----------------")

    generate_rtm_seismic_lres(vmodel_path=r".\data\Marmousi_Slice3", start_id=1, end_id=1,
                              is_use_welllog=False, bnum=3)

    check_max_min(multimodal_path=r".\data\Marmousi_Slice3", start_id=1, end_id=1)

    print("-----------Marmousi_Slice20----------------")

    generate_rtm_seismic_lres(vmodel_path=r".\data\Marmousi_Slice20", start_id=1, end_id=1,
                              is_use_welllog=False, bnum=20)

    check_max_min(multimodal_path=r".\data\Marmousi_Slice20", start_id=1, end_id=1)
