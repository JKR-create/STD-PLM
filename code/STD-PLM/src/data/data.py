import torch
import numpy as np
import torch.utils.data
from typing import Dict
from data.dataprovider import PEMSFLOWProvider,PEMSMISSINGProvider,NYCTAXIProvider

data_dict = {
    'PEMS08FLOW': PEMSFLOWProvider,
    'PEMS04FLOW': PEMSFLOWProvider,
    'PEMS03FLOW': PEMSFLOWProvider,
    'PEMS07FLOW': PEMSFLOWProvider,
    'PEMS08MISSING': PEMSMISSINGProvider,
    'PEMS04MISSING': PEMSMISSINGProvider,
    'PEMS03MISSING': PEMSMISSINGProvider,
    'PEMS07MISSING': PEMSMISSINGProvider,
    'NYCTAXI':NYCTAXIProvider,
    'CHITAXI':NYCTAXIProvider,
}

def data_loader(dataset, batch_size, shuffle=True, drop_last=True):
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                             shuffle=shuffle, drop_last=drop_last)
    return dataloader


def split_validation_set(dataset, selection_fraction):
    if not 0 < selection_fraction <= 1:
        raise ValueError("selection_fraction must be in (0, 1]")
    if selection_fraction == 1:
        return dataset, None

    split_index = int(len(dataset) * selection_fraction)
    if split_index == 0 or split_index == len(dataset):
        raise ValueError("validation split must leave samples in both subsets")
    selection = torch.utils.data.Subset(dataset, range(split_index))
    calibration = torch.utils.data.Subset(dataset, range(split_index, len(dataset)))
    return selection, calibration


def load_data(dataset,batch_size, sample_len,output_len, window_size, \
              input_dim , output_dim ,\
               train_ratio, val_ratio, data_path , adj_path ,target_strategy, few_shot = 1, node_shuffle_seed = None,
               validation_selection_fraction=1.0):

    dataprovider = data_dict[dataset](data_path, adj_path,dataset,node_shuffle_seed)

    train_set, val_set, test_set = dataprovider.getdataset(sample_len=sample_len,output_len=output_len,window_size=window_size, \
                                                           input_dim = input_dim , output_dim = output_dim,
                                                           train_ratio=train_ratio,val_ratio=val_ratio,target_strategy=target_strategy, few_shot = few_shot)

    selection_set, calibration_set = split_validation_set(
        val_set, validation_selection_fraction
    )

    train_loader = data_loader(train_set, batch_size=batch_size)

    val_loader = data_loader(selection_set, batch_size=batch_size, shuffle=False, drop_last=False)

    calibration_loader = None
    if calibration_set is not None:
        calibration_loader = data_loader(
            calibration_set, batch_size=batch_size, shuffle=False, drop_last=False
        )

    test_loader = data_loader(test_set, batch_size=batch_size, shuffle=False, drop_last=False)


    scaler = dataprovider.scaler
    node_num, features = dataprovider.node_num, dataprovider.features

    adj_mx, distance_mx = dataprovider.getadj()

    return train_loader, val_loader, calibration_loader, test_loader,\
           scaler,  node_num, features , \
           adj_mx, distance_mx
