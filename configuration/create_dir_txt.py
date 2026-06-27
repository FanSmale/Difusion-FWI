# This file is used to generate the content in the XXX_base.txt file
import numpy as np

if __name__ == '__main__':
    dataset_name = "Marmousi_Random"

    id_boundary = {
        "CurveVelB": [48, 60],
        "FlatFaultB": [96, 108],
        "CurveFaultB": [96, 108],
        "Marmousi_Random": [40, 42]
    }

    ids = id_boundary[dataset_name]

    dir_path = r'.\data\{}'.format(dataset_name)

    train_ids = list(np.arange(1, ids[0] + 1))
    test_ids = list(np.arange(ids[0] + 1, ids[1] + 1))

    print("train")
    for id in train_ids:
        print(dir_path + f"\seismic{id}.npy", end="+")
        print(dir_path + fr"\vmodel{id}.npy", end="+")
        print(dir_path + fr"\rtm{id}.npy", end="+")
        print(dir_path + f"\lvmodel{id}.npy")

    print("test")
    for id in test_ids:
        print(dir_path + f"\seismic{id}.npy", end="+")
        print(dir_path + fr"\vmodel{id}.npy", end="+")
        print(dir_path + fr"\rtm{id}.npy", end="+")
        print(dir_path + f"\lvmodel{id}.npy")
