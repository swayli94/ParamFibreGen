'''
Basic functions for I/O
'''
import os
import random
import numpy as np
import torch
import torch.utils.data as Data
# from torch.utils.data import Dataset, DataLoader
import datetime
import json
from typing import Any


class Parameters():
    '''
    Load and use parameters in *.json
    '''
    def __init__(self, json_name: str, dict_name="Model") -> None:
        
        self.dictionary = self.load_parameters(json_name, dict_name)
        
    @staticmethod
    def load_parameters(json_name: str, dict_name="Model") -> dict:
        '''
        Load dictionaries from .json file.
        
        Parameters
        -----------------
        json_name: str
            json file name
            
        dict_name: str
            dictionary name.
        
        Returns
        -----------------
        dictionary: dict
            parameter dictionary
        '''
        dicts = []
        with open(json_name, 'r') as f:
            dicts = json.load(f)
            
        dictionary = None
        
        for d in dicts:
            if dict_name == d['DictName']:
                dictionary = d
        
        if dictionary is None:
            raise Exception('There is not a dictionary with DictName = %s'%(dict_name))
        
        return dictionary

    def __call__(self, key: str) -> Any:
        '''
        Get the value of `key` in the dictionary.
        '''
        return self.dictionary[key][1]

    def help(self, key: str) -> str:
        '''
        Get the help of `key` in the dictionary.
        
        Each value is a list of [string of help, value].
        '''
        return self.dictionary[key][0]

    def value(self, key: str) -> Any:
        '''
        Get the value of `key` in the dictionary.
        
        Each value is a list of [string of help, value].
        '''
        return self.dictionary[key][1]
    
    def set_value(self, key: str, value) -> None:
        '''
        Set value for `key` in the dictionary.
        
        Each value is a list of [string of help, value].
        '''
        self.dictionary[key][1] = value

    def has_key(self, key: str) -> bool:
        '''
        Check whether the key is in the dictionary.
        '''
        return key in self.dictionary.keys()


class DataProcessing():
    '''
    Data processing of the RVE data.
    
    Parameters
    --------------
    pModel: Parameters
        parameters of the model
    
    
    Attributes
    --------------
    n_sample: int
        number of samples
        
    n_train: int
        number of training samples
        
    n_test: int
        number of testing samples
        
    fibre: np.ndarray [n_sample, n_fibre, dim_data]
        data of the RVE fibres
        
    condition: np.ndarray [n_sample, dim_condition]
        condition of the RVE
        
    indices: np.ndarray [n_sample, n_fibre]
        indices of fibre position in the RVE
        
    label: np.ndarray [n_sample, dim_label]
        label of the RVE
        
    
    '''
    def __init__(self, pModel: Parameters, fname_log='run.log') -> None:
        
        np.set_printoptions(formatter={'float': '{: 0.3E}'.format}, linewidth=100)
        
        self.pModel = pModel
        self.fname_log = fname_log
        
        self.random_split = pModel('random_split')
        
        self.n_sample = 0
        
        self.fibre          : np.ndarray = None # [n_sample, n_fibre, dim_data]
        self.condition      : np.ndarray = None # [n_sample, dim_condition]
        self.indices        : np.ndarray = None # [n_sample, n_fibre]
        self.label          : np.ndarray = None # [n_sample, dim_label]
        
        self.train_fibre        : np.ndarray = None # [n_train, n_fibre, dim_data]
        self.train_condition    : np.ndarray = None # [n_train, dim_condition]
        self.train_indices      : np.ndarray = None # [n_train, dim_coef]
        self.train_label        : np.ndarray = None # [n_train, dim_label]
        
        self.test_fibre         : np.ndarray = None # [n_test, n_fibre, dim_data]
        self.test_condition     : np.ndarray = None # [n_test, dim_condition]
        self.test_indices       : np.ndarray = None # [n_test, dim_coef]
        self.test_label         : np.ndarray = None # [n_test, dim_label]
        
        self.train_fibre_tensor        : torch.Tensor = None
        self.train_condition_tensor    : torch.Tensor = None
        self.train_indices_tensor      : torch.Tensor = None
        self.train_label_tensor        : torch.Tensor = None
        
        self.test_fibre_tensor         : torch.Tensor = None
        self.test_condition_tensor     : torch.Tensor = None
        self.test_indices_tensor       : torch.Tensor = None
        self.test_label_tensor         : torch.Tensor = None
        
        self.min_fibre : np.ndarray = None
        self.max_fibre : np.ndarray = None
        
        self.min_condition : np.ndarray = None
        self.max_condition : np.ndarray = None

    def load_data(self, fname_data: str) -> None:
        '''
        Load data from files
        
        Parameters
        --------------
        fname_data: str
            file name of the data
        '''
        raise NotImplementedError        
        
    def split_database(self, specified_sample_indices=None) -> None:
        '''
        Split database to training and testing sets
        '''
        r_train  = self.pModel('r_train')
        max_test = self.pModel('max_test')
        
        self.n_train = int(self.n_sample*r_train)
        self.n_test  = min(self.n_sample-self.n_train, max_test)

        #* Split database by indices
        ii_list = [i for i in range(self.n_sample)]
        
        if specified_sample_indices is not None:
            
            specified_sample_indices.sort(reverse=True)
            
            for i in specified_sample_indices:
                ii_list.pop(ii_list.index(i))
                
            specified_sample_indices.sort()
        
        if self.random_split:
            random.shuffle(ii_list)
            
        if specified_sample_indices is not None:
            
            ii_list = specified_sample_indices + ii_list

        #* Assemble training and testing sets
        if self.fibre is not None:
            
            train_fibre = []; test_fibre = []
        
            for i in range(self.n_train):
                train_fibre.append(self.fibre[ii_list[i]])
        
            for i in range(self.n_test):
                test_fibre.append(self.fibre[ii_list[self.n_train+i]])
        
            self.train_fibre = np.array(train_fibre); self.test_fibre = np.array(test_fibre)
            
        if self.condition is not None:
                
            train_condition = []; test_condition = []
        
            for i in range(self.n_train):
                train_condition.append(self.condition[ii_list[i]])
        
            for i in range(self.n_test):
                test_condition.append(self.condition[ii_list[self.n_train+i]])
        
            self.train_condition = np.array(train_condition); self.test_condition = np.array(test_condition)
            
        if self.indices is not None:
                
            train_indices = []; test_indices = []
        
            for i in range(self.n_train):
                train_indices.append(self.indices[ii_list[i]])
        
            for i in range(self.n_test):
                test_indices.append(self.indices[ii_list[self.n_train+i]])
        
            self.train_indices = np.array(train_indices); self.test_indices = np.array(test_indices)
            
        if self.label is not None:
            
            train_label = []; test_label = []
        
            for i in range(self.n_train):
                train_label.append(self.label[ii_list[i]])
        
            for i in range(self.n_test):
                test_label.append(self.label[ii_list[self.n_train+i]])
        
            self.train_label = np.array(train_label); self.test_label = np.array(test_label)

    def cal_database_range(self) -> None:
        '''
        Calculate minimum and maximum value of fibre data
        '''
                
        if self.fibre is not None:
            self.min_fibre = np.min(self.fibre, axis=(0,1))
            self.max_fibre = np.max(self.fibre, axis=(0,1))
                
        if self.condition is not None:
            self.min_condition = np.min(self.condition, axis=0)
            self.max_condition = np.max(self.condition, axis=0)

    def dataloader(self, loader_content='data', gpu_id=0, shuffle=False) -> Data.DataLoader:
        '''
        Get a pytorch DataLoader
        
        Parameters
        -------------
        loader_content: str
            content of the data set inside data loader.
            - 'data': fibre ;
            - 'data-condition: fibre & condition ;
            - 'data-indices: fibre & indices ;
            
        gpu_id: int
            index of the GPU device
        
        shuffle: bool
            whether shuffle the indices
        
        '''
        batch_size = self.pModel('batch_size')
        
        if self.fibre is not None:
            
            self.train_fibre_tensor = create_tensor(self.train_fibre, gpu_id)
            self.test_fibre_tensor  = create_tensor(self.test_fibre,  gpu_id)
            
        if self.condition is not None:
            
            self.train_condition_tensor = create_tensor(self.train_condition, gpu_id)
            self.test_condition_tensor  = create_tensor(self.test_condition,  gpu_id)
            
        if self.indices is not None:
            
            self.train_indices_tensor = create_tensor(self.train_indices, gpu_id)
            self.test_indices_tensor  = create_tensor(self.test_indices,  gpu_id)
            
        if self.label is not None:
            
            self.train_label_tensor = create_tensor(self.train_label, gpu_id)
            self.test_label_tensor  = create_tensor(self.test_label,  gpu_id)
        
        if loader_content=='data':
            train_set = Data.TensorDataset(self.train_fibre_tensor)
        elif loader_content=='data-condition':
            train_set = Data.TensorDataset(self.train_fibre_tensor, self.train_condition_tensor, self.train_indices_tensor)
        else:
            raise Exception

        drop_last = self.n_train > batch_size
        
        loader = Data.DataLoader(train_set, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
            
        return loader


def create_tensor(data, gpu_id=0, device=None, requires_grad=True) -> torch.Tensor:
    '''
    When `cuda` is available, create a tensor in the GPU device #`gpu_id`.
    '''
    if device is None:
        if torch.cuda.is_available():
            device='cuda:%d'%(gpu_id)
        else:
            device='cpu'
                    
    return torch.tensor(data, dtype=torch.float32, device=device).requires_grad_(requires_grad)

def get_lr(optimizer: torch.optim.Optimizer):
    return optimizer.state_dict()['param_groups'][0]['lr']
 
 
def init_log(folder_result, fname='logging.log'):
    '''
    Initialize logging
    '''
    pid = os.getpid()

    f0 = open(fname, 'w')
    f0.write('\n')
    now_time = datetime.datetime.now()
    f0.write('Time:        '+now_time.strftime('%Y-%m-%d %H:%M:%S \n'))
    f0.write('Result path: ' + str(folder_result) + '\n')
    f0.write('PID:         ' + str(pid) + '\n')

    f0.write('\n')
    f0.write('============================== \n')
    f0.write('\n')
    f0.close()
    
def log(text: str, prefix='', show_time=True, fname='logging.log'):
    '''
    Log time and text
    '''
    if fname is None:
        return
    
    print(prefix+text)
    
    _time = ''
    if show_time:
        now_time = datetime.datetime.now()
        _time = now_time.strftime('%Y-%m-%d %H:%M:%S | ')
    
    with open(fname, 'a') as f:
        f.write(_time+prefix+text+'\n')


def loss_history(epoch: int, info: dict, fname_loss='loss-history.dat'):
    '''
    info.keys = ['epoch', 'time(s)', 'loss', ..., 'lr']
    '''
    keys = info.keys()
    
    if epoch<=0:
        with open(fname_loss, 'w') as f:
            f.write('Variables=')
            for key in keys:
                f.write(' %19s'%(key))
            f.write('\n')
    
    with open(fname_loss, 'a') as f:
        f.write('          ')
        for key in keys:
            f.write(' %19.10E'%(info[key]))
        f.write('\n')

def to_numpy(tensor: torch.Tensor) -> np.ndarray:   
    '''
    Convert a tensor to a numpy array.
    
    Parameters
    --------------
    tensor: torch.Tensor
        tensor to be converted
    
    Returns
    --------------
    numpy array
    '''
    if tensor.is_cuda:  # Check if the tensor is on GPU
        return tensor.cpu().numpy()
    
    return tensor.numpy()

