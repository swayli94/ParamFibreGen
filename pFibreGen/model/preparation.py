'''
Preparation of training data and model for RVE generation.
'''
import random
import numpy as np
import torch
import torch.utils.data as Data

from typing import List

from pFibreGen.model.basic import Parameters, DataProcessing, log, create_tensor
from pFibreGen.rve.parameterization import RVE_sub


class DataProcessing_RVE_sub(DataProcessing):
    '''
    Data processing of the 2D sub-RVE data.
    
    Parameters
    --------------
    pModel: Parameters
        parameters of the model
        
    rve: RVE_2D
        2D RVE object
    
    
    Attributes
    --------------
    n_sample: int
        number of samples
        
    n_train: int
        number of training samples
        
    n_test: int
        number of testing samples
        
    sub_fibre_params : ndarray [n_sample, n_division, n_division, n_sub_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
    
    sub_fibre_numbers : ndarray[int] [n_sample, n_division, n_division]
        Number of fibres in the sub-RVEs.
        
    condition: np.ndarray [n_sample, n_division, n_division, dim_condition]
        condition of the RVE, i.e., (n_sub_fibre, ...)
        
    coefficient: np.ndarray [n_sample, dim_coef]
        coefficient of the RVE
        
    label: np.ndarray [n_sample, dim_label]
        label of the RVE
        
    rve: RVE_2D
        2D RVE object
    '''
    def __init__(self, pModel: Parameters, rve_sub: RVE_sub, fname_log='run.log') -> None:
        
        super().__init__(pModel, fname_log)

        self.rve = rve_sub
        
        self.name_fibre_params = ['center-y, center-x, diameter']
        self.name_condition = ['n_sub_fibre', 'vf']

        self.sub_fibre_params   : np.ndarray = None # [n_sample, n_division, n_division, n_sub_fibre_max, n_fibre_param]
        self.sub_fibre_numbers  : np.ndarray = None # [n_sample, n_division, n_division]

        self.train_fibre_params : np.ndarray = None # [n_train, n_division, n_division, n_sub_fibre_max, n_fibre_param]
        self.train_fibre_numbers: np.ndarray = None # [n_train, n_division, n_division]
        
        self.test_fibre_params  : np.ndarray = None # [n_test, n_division, n_division, n_sub_fibre_max, n_fibre_param]
        self.test_fibre_numbers : np.ndarray = None # [n_test, n_division, n_division]

        self.train_fibre_params_tensor  : torch.Tensor = None
        self.train_fibre_numbers_tensor : torch.Tensor = None
        
        self.test_fibre_params_tensor   : torch.Tensor = None
        self.test_fibre_numbers_tensor  : torch.Tensor = None

        self.train_condition_tensor : torch.Tensor = None   # [n_train, n_division, n_division, dim_condition]
        self.test_condition_tensor  : torch.Tensor = None   # [n_test,  n_division, n_division, dim_condition]

    def cal_database_range(self) -> None:
        '''
        Calculate minimum and maximum value of fibre data
        '''
        fibre_axes_to_reduce = tuple(range(self.rve.fibre_params.ndim - 1))
        self.min_fibre = np.min(self.rve.fibre_params, axis=fibre_axes_to_reduce)
        self.max_fibre = np.max(self.rve.fibre_params, axis=fibre_axes_to_reduce)
                
        if self.condition is not None:
            # Calculate min and max for each dimension in the last axis (dim_condition)
            # by taking min/max over all other axes
            axes_to_reduce = tuple(range(self.condition.ndim - 1))
            self.min_condition = np.min(self.condition, axis=axes_to_reduce)
            self.max_condition = np.max(self.condition, axis=axes_to_reduce)

    def load_data(self) -> None:
        '''
        Load the data of 2D RVEs.
        '''
        self.n_sample = self.rve.n_rve
        
        self.sub_fibre_params = self.rve.sub_fibre_params
        self.sub_fibre_numbers = self.rve.sub_fibre_numbers
        self.fibre_numbers = self.rve.fibre_numbers
        
        self.condition = np.zeros((self.n_sample, self.rve.n_division, self.rve.n_division, len(self.name_condition)))

        vol_fibre_fraction = self.rve.calculate_fibre_volume_fraction(self.sub_fibre_params)
        
        self.condition[:,:,:,0] = self.rve.sub_fibre_numbers*1.0
        self.condition[:,:,:,1:2] = vol_fibre_fraction
        
        self.cal_database_range()
        
        if self.fname_log is not None:
            
            log(' ', prefix='> ', fname=self.fname_log)
            log('Data source: %s'%(self.rve.fname_rve_params), prefix='> ', fname=self.fname_log)
            log(' ', prefix='> ', fname=self.fname_log)
            
            log('Data      variable: %s'%(str(self.name_fibre_params)), prefix='> ', fname=self.fname_log)
            log('Condition variable: %s'%(str(self.name_condition)), prefix='> ', fname=self.fname_log)
            log(' ', prefix='> ', fname=self.fname_log)
            
            log('Data range: ', prefix='> ', fname=self.fname_log)
            log(str(self.min_fibre), prefix='> ', fname=self.fname_log)
            log(str(self.max_fibre), prefix='> ', fname=self.fname_log)
            log(' ', prefix='> ', fname=self.fname_log)
            
            log('Condition range: ', prefix='> ', fname=self.fname_log)
            log(str(self.min_condition), prefix='> ', fname=self.fname_log)
            log(str(self.max_condition), prefix='> ', fname=self.fname_log)
            log(' ', prefix='> ', fname=self.fname_log)
        
    def split_database(self, specified_sample_indices:List[int] = None) -> None:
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
        if self.sub_fibre_params is not None:
            
            train_fibre_params = []; test_fibre_params = []
            train_fibre_numbers = []; test_fibre_numbers = []
        
            for i in range(self.n_train):
                train_fibre_params.append(self.sub_fibre_params[ii_list[i]])
                train_fibre_numbers.append(self.sub_fibre_numbers[ii_list[i]])
        
            for i in range(self.n_test):
                test_fibre_params.append(self.sub_fibre_params[ii_list[self.n_train+i]])
                test_fibre_numbers.append(self.sub_fibre_numbers[ii_list[self.n_train+i]])
        
            self.train_fibre_params = np.array(train_fibre_params); self.test_fibre_params = np.array(test_fibre_params)
            self.train_fibre_numbers = np.array(train_fibre_numbers); self.test_fibre_numbers = np.array(test_fibre_numbers)
        
        if self.condition is not None:
                
            train_condition = []; test_condition = []
        
            for i in range(self.n_train):
                train_condition.append(self.condition[ii_list[i]])
        
            for i in range(self.n_test):
                test_condition.append(self.condition[ii_list[self.n_train+i]])
        
            self.train_condition = np.array(train_condition); self.test_condition = np.array(test_condition)
            
    def dataloader(self, loader_content='data', gpu_id=0, shuffle=False) -> Data.DataLoader:
        '''
        Get a pytorch DataLoader
        
        Parameters
        -------------
        loader_content: str
            content of the data set inside data loader.
            - 'data': sub-RVE fibre params & fibre numbers;
            - 'data-condition: fibre & condition ;
            - 'data-coefficient: fibre & coefficient ;
            
        gpu_id: int
            index of the GPU device
        
        shuffle: bool
            whether shuffle the indices
        
        '''
        batch_size = self.pModel('batch_size')
        
        if self.sub_fibre_params is not None:
            
            self.train_fibre_params_tensor = create_tensor(self.train_fibre_params, gpu_id)
            self.train_fibre_numbers_tensor = create_tensor(self.train_fibre_numbers, gpu_id)
            self.test_fibre_params_tensor  = create_tensor(self.test_fibre_params,  gpu_id)
            self.test_fibre_numbers_tensor  = create_tensor(self.test_fibre_numbers,  gpu_id)
        
        if self.condition is not None:
            
            self.train_condition_tensor = create_tensor(self.train_condition, gpu_id)
            self.test_condition_tensor  = create_tensor(self.test_condition,  gpu_id)
        
        if loader_content=='data':
            train_set = Data.TensorDataset(self.train_fibre_params_tensor, self.train_fibre_numbers_tensor)
            
        elif loader_content=='data-condition':
            train_set = Data.TensorDataset(self.train_fibre_params_tensor, self.train_fibre_numbers_tensor, self.train_condition_tensor)
        
        else:
            raise Exception

        drop_last = self.n_train > batch_size
        
        loader = Data.DataLoader(train_set, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
            
        return loader
        
    def prepare_data(self, specified_sample_indices=None, shuffle=False, gpu_id=0) -> Data.DataLoader:
        '''
        Prepare the data for training.
        
        Parameters
        --------------
        specified_sample_indices: list
            indices of the specified samples
            
        shuffle: bool
            shuffle the data or not
            
        gpu_id: int
            GPU ID
        '''
        self.load_data()
        
        self.split_database(specified_sample_indices)
        
        loader_content = 'data-condition'
        
        loader = self.dataloader(loader_content, gpu_id, shuffle=shuffle)
        
        #* Print the data information
        batch_size = self.pModel('batch_size')
        n_batch = max(1, self.n_train//(batch_size))
        
        log('Data  size = %d; Train size = %d; Test size = %d;'%(self.n_sample, self.n_train, self.n_test), prefix='> ', fname=self.fname_log)
        log('Batch size = %d; Batches = %d;'%(batch_size, n_batch), prefix='> ', fname=self.fname_log)
        log(' ', prefix='> ', fname=self.fname_log)
        
        return loader
    
    
    