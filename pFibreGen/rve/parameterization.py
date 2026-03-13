'''
The parameterization of the 2D Representative Volume Element (RVE).

The RVE is stored in an array (tensor) with the shape of [n_rve, n_fibre_max, n_fibre_param], 
where n_rve is the number of samples, n_fibre_max is the maximum number of fibres in the RVEs, and n_fibre_param is the number of fibre parameters (y, x, d).
The default order of the fibre parameters is (y, x, d), where y is the vertical coordinate, x is the horizontal coordinate, and d is the diameter of the fibre.
The default order of the fibres in a RVE is from 0 to 1 for y-coordinate and x-coordinate in ascending order,
i.e., the fibres are sorted in the order of x from 0 to width_x, y from 0 to width_y.
When n_fibre_max > n_fibre, the remaining fibres in the end of the array are filled with zeros.

The number of fibres in the RVEs is stored in a list `n_RVE_fibres` with the length of n_rve.

'''
import matplotlib.pyplot as plt
import matplotlib.cm as cm

import copy
import numpy as np
from typing import Tuple, List

import torch

from pFibreGen.rve.basic import DPI, LINEWIDTH, FONTSIZE, FONTWEIGHT


class RVE():
    '''
    Class for the 2D Representative Volume Element (RVE).
    
    Parameters
    ----------
    fname_rve_params : str
        File name of the fibre parameters in the RVEs.
    
    x_range : list [2]
        The range of x coordinates (pixels) of the RVE (image), i.e., [x_min, x_max].
        
    y_range : list [2]
        The range of y coordinates (pixels) of the RVE (image), i.e., [y_min, y_max].
        
    d_range_filter : list [2]
        The range of the diameter (pixels) of the fibres to be filtered, i.e., [d_min, d_max].
        
    scaled_width_ghost_domain : float
        The scaled width of the ghost domain. It is suggested to be at least two times of the maximum diameter of the fibres.
    
    n_ghost_fibre_max : int
        The maximum number of ghost fibres in the RVEs.
    
    Attributes
    ----------
    n_rve : int
        Number of samples.
        
    n_fibre_max : int
        Maximum number of fibres in the RVEs.
        
    n_fibre_param : int
        Number of fibre parameters (y,x,d).
        
    fibre_params : ndarray [n_rve, n_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the NaN values are replaced with zeros.
    
    fibre_numbers : list [n_rve]
        Number of fibres in the RVEs.
    
    fibre_indices : ndarray [n_rve, n_fibre_max]
        Indices of the fibre position in the RVEs after sorting and shuffling.
    
    n_fibre_norm_info : dict {'mean', 'std'}
        Normalization information of the number of fibres.
    
    rve_scale : float
        The scaling factor for the RVE image.
    
    index_x : int
        The index of the x coordinate in the fibre parameters. Default is 1.
        
    index_y : int
        The index of the y coordinate in the fibre parameters. Default is 0.
        
    index_d : int
        The index of the diameter in the fibre parameters. Default is 2.
    
    '''
    def __init__(self, fname_rve_params: str, x_range=[0, 128], y_range=[0, 128], d_range_filter=[5, 15],
                 n_fibre_max: int=200, scaled_width_ghost_domain=0.1, n_ghost_fibre_max=200) -> None:
        
        self.index_x = 1
        self.index_y = 0
        self.index_d = 2
        
        self.fname_rve_params = fname_rve_params
        
        self.x_range = x_range
        self.y_range = y_range
        self.d_range_filter = d_range_filter        
        self.min_d = d_range_filter[0]
        self.n_fibre_max = n_fibre_max
        
        self.width_x = x_range[1] - x_range[0]
        self.width_y = y_range[1] - y_range[0]
        self.width_ghost_domain = scaled_width_ghost_domain
        
        self.n_ghost_fibre_max = n_ghost_fibre_max

        self.rve_scale = max(self.width_x, self.width_y)
        
        if fname_rve_params is None:
            
            self.fibre_params = None
            self.n_rve = None
            self.fibre_statistics = None
            
            self.n_fibre_param = 3
            
            self.scale_fibre_params()
            
        else:
        
            self.fibre_params = np.load(fname_rve_params, allow_pickle=False)   # [n_rve, n_fibre_max, n_fibre_param]
                
            self.fibre_params, self.fibre_numbers = self.assemble_training_data(self.fibre_params)
            
            self.n_rve = self.fibre_params.shape[0]
            self.n_fibre_param = self.fibre_params.shape[2]

            self.scale_fibre_params()

            self.get_fibre_statics()
            
            if not self.check_ghost_domain_setup():
                raise ValueError('The ghost domain setup is not reasonable.')
    
    def assemble_training_data(self, fibre_parameter_with_nan: np.ndarray, 
                sort_fibres: bool=True) -> Tuple[np.ndarray, List[int]]:
        '''
        Assemble training data for the neural network.
        
        Parameters
        ----------
        fibre_parameter_with_nan : ndarray [n_rve, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs.
            
        sort_fibres : bool, optional
            If True, fibres within each RVE will be sorted from 0 to 1 for y-coordinate and x-coordinate in ascending order.
            Default is True.

        Returns
        -------
        fibre_parameter_selected : ndarray [n_rve, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the NaN values are replaced with zeros.
            
        n_RVE_fibres : list [n_rve]
            Number of fibres in the RVEs.
        '''

        n_rve = fibre_parameter_with_nan.shape[0]
        n_fibre_temp = fibre_parameter_with_nan.shape[1] 
        n_fibre_param = fibre_parameter_with_nan.shape[2]
        
        #* Filter fibres out of the range of diameter
        fibre_parameter_filter   = np.zeros((n_rve, self.n_fibre_max, n_fibre_param))
        fibre_parameter_selected = np.zeros((n_rve, self.n_fibre_max, n_fibre_param))
        
        n_RVE_fibres = []

        for i_sample in range(n_rve):
            
            n_fibre = 0
            
            for i_fibre in range(n_fibre_temp):
                
                if np.isnan(fibre_parameter_with_nan[i_sample, i_fibre, self.index_x]):
                    continue
                
                diameter = fibre_parameter_with_nan[i_sample, i_fibre, self.index_d]
                
                if (diameter < self.d_range_filter[0] or diameter > self.d_range_filter[1]):
                    continue

                fibre_parameter_filter[i_sample, n_fibre, :] = fibre_parameter_with_nan[i_sample, i_fibre, :]
                
                n_fibre += 1
                    
            
            n_RVE_fibres.append(n_fibre)
            

        #* Sort the fibres in the order of x from 0 to width_x, y from 0 to width_y
        if sort_fibres:
                         
            for i_sample in range(n_rve):
                
                n_fibre = n_RVE_fibres[i_sample]
                            
                sorted_indices = sorted(enumerate(fibre_parameter_filter[i_sample,:n_fibre,:]), key=lambda p: (p[1][1], p[1][0]))

                sorted_indices_only = [index for index, _ in sorted_indices]
                
                # For the case of the distance to the centre to rank fibres position
                # fibre_dist_to_centre = self.dist_to_centre(fibre_parameter_filter[i_sample,:n_fibre])
                # sorted_indices = sorted(enumerate(fibre_dist_to_centre), key=lambda p: p[1])
                # sorted_indices_only = [index for index, _ in sorted_indices]
                
                for i_fibre in range(n_fibre):
                    
                    fibre_parameter_selected[i_sample, i_fibre, :] = fibre_parameter_filter[i_sample, sorted_indices_only[i_fibre], :]
                
        else:
            
            fibre_parameter_selected = fibre_parameter_filter
        
        return fibre_parameter_selected, n_RVE_fibres
    
    def scale_fibre_params(self) -> None:
        '''
        Scale the fibre parameters to [0,1).
        '''
        if self.fibre_params is not None:
            self.fibre_params[:,:,self.index_y] = (self.fibre_params[:,:,self.index_y] - self.y_range[0]) / self.rve_scale    # y
            self.fibre_params[:,:,self.index_x] = (self.fibre_params[:,:,self.index_x] - self.x_range[0]) / self.rve_scale    # x
            self.fibre_params[:,:,self.index_d] =  self.fibre_params[:,:,self.index_d]                    / self.rve_scale    # d
        
        self.width_x = self.width_x / self.rve_scale
        self.width_y = self.width_y / self.rve_scale
        
        self.d_range_filter = [self.d_range_filter[0] / self.rve_scale, self.d_range_filter[1] / self.rve_scale]
        self.min_d = self.min_d / self.rve_scale
    
    def get_training_data(self) -> Tuple[np.ndarray, List[int]]:
        '''
        Get the training data for the neural network.
        
        Returns
        -------
        fibre_params : ndarray [n_rve, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the NaN values are replaced with zeros.
        
        fibre_numbers : list [n_rve]
            Number of fibres in the RVEs.
        '''
        return self.fibre_params, self.fibre_numbers

    def get_fibre_statics(self) -> dict:
        '''
        Get the statistics of the fibres in the RVEs.
        
        Returns
        -------
        fibre_statistics : dict
            Statistics of the fibres in the RVEs.
        '''
        self.fibre_statistics = {}
        
        X_fibre = []
        Y_fibre = []
        D_fibre = []
        
        for i_rve in range(self.n_rve):
            
            for i_fibre in range(self.fibre_numbers[i_rve]):
                X_fibre.append(self.fibre_params[i_rve,i_fibre,self.index_x])
                Y_fibre.append(self.fibre_params[i_rve,i_fibre,self.index_y])
                D_fibre.append(self.fibre_params[i_rve,i_fibre,self.index_d])
        
        self.fibre_statistics['min_fibre_number'] = np.min(self.fibre_numbers)
        self.fibre_statistics['max_fibre_number'] = np.max(self.fibre_numbers)
        self.fibre_statistics['mean_fibre_number'] = np.mean(self.fibre_numbers)
        self.fibre_statistics['std_fibre_number'] = np.std(self.fibre_numbers)
        self.fibre_statistics['min_fibre_x'] = np.min(X_fibre)
        self.fibre_statistics['max_fibre_x'] = np.max(X_fibre)
        self.fibre_statistics['min_fibre_y'] = np.min(Y_fibre)
        self.fibre_statistics['max_fibre_y'] = np.max(Y_fibre)
        self.fibre_statistics['min_fibre_d'] = np.min(D_fibre)
        self.fibre_statistics['max_fibre_d'] = np.max(D_fibre)

        return self.fibre_statistics
        
    def filter_valid_fibres_in_one_RVE(self, fibre_params: np.ndarray) -> Tuple[np.ndarray, int]:
        '''
        Filter the valid fibres in a RVE, i.e., the fibres with the diameter in the range of d_range_filter.
        
        Parameters
        ----------
        fibre_params : ndarray [n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the RVE.
        
        Returns
        ------- 
        fibre_params_filtered : ndarray [n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the RVE with the valid fibres.
            The valid fibres are stored in the beginning of the array.
            The remaining fibres are filled with zeros.
            
        n_fibre_valid : int
            Number of valid fibres in the RVE.
        '''
        fibre_params_filtered = np.zeros_like(fibre_params)
        n_fibre_valid = 0
        
        for i_fibre in range(fibre_params.shape[0]):
            
            diameter = fibre_params[i_fibre, self.index_d]
            
            if (diameter < self.d_range_filter[0] or diameter > self.d_range_filter[1]):
                continue
            
            fibre_params_filtered[n_fibre_valid, :] = fibre_params[i_fibre, :]
            
            n_fibre_valid += 1

        return fibre_params_filtered, n_fibre_valid
        
    def check_ghost_domain_setup(self) -> bool:
        '''
        Check whether the parameters of ghost domain and ghost fibres are reasonable.
        
        Returns
        -------
        is_ghost_domain_valid : bool
            True if the ghost domain setup is reasonable, False otherwise.
        '''
        is_ghost_domain_valid = True
        
        if self.width_ghost_domain < 0.5* self.fibre_statistics['max_fibre_d']:
            print('>>> [Error]   The width of ghost domain is smaller than half the maximum diameter of the fibres.')
            print('              The width of ghost domain is suggested to be at least the maximum diameter of the fibres.')
            print('              The maximum diameter of the fibres: %.3f'%(self.fibre_statistics['max_fibre_d']))
            is_ghost_domain_valid = False

        suggested_number = int(self.width_ghost_domain*5*self.fibre_statistics['max_fibre_number'])
        
        if self.n_ghost_fibre_max < suggested_number:
            print('>>> [Error]   The maximum number of ghost fibres is smaller than the suggested number: %d'%(suggested_number))
            is_ghost_domain_valid = False
    
        return is_ghost_domain_valid

    def get_ghost_fibres(self, 
            batch_fibre_params: np.ndarray, 
            batch_fibre_numbers: List[int] = None, 
            info=True) -> Tuple[List[int], np.ndarray, np.ndarray]:
        '''
        Get the ghost fibres in the RVEs, i.e., the fibre index, 
        and the coordinate displacement of the ghost fibres.

        Note: only the fibres of which the diameter is in the range of d_range_filter are considered.
        
        Parameters
        ----------
        batch_fibre_params : ndarray [n_rve, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs in this batch.
        
        batch_fibre_numbers : list [n_rve]
            Number of fibres in the RVEs in this batch. Default is None.
            If None, the fibre number is assumed to be `n_fibre_max`.
            
        info : bool
            If True, print the information. Default is True.
        
        Returns
        -------
        ghost_fibre_numbers : list [n_rve]
            Number of ghost fibres in the RVEs in this batch.
        
        ghost_fibre_indexes: ndarray [n_rve, n_ghost_fibre_max]
            The index of the ghost fibres in the RVEs in this batch.
        
        ghost_fibres_displacements: ndarray [n_rve, n_ghost_fibre_max, n_fibre_param]
            The coordinate displacement of the ghost fibres in the RVEs in this batch.
        '''
        n_rve = len(batch_fibre_params)

        ghost_fibre_numbers = []
        ghost_fibre_indexes = np.zeros((n_rve, self.n_ghost_fibre_max), dtype=np.int32)
        ghost_fibres_displacements = np.zeros((n_rve, self.n_ghost_fibre_max, self.n_fibre_param))

        if batch_fibre_numbers is None:
            n_fibre_max = batch_fibre_params.shape[1]
            batch_fibre_numbers = [n_fibre_max for _ in range(n_rve)]
        
        for i_rve in range(n_rve):
            
            fibre_params = batch_fibre_params[i_rve]
            
            i_ghost = 0
            
            for i_fibre in range(batch_fibre_numbers[i_rve]):
                
                x = fibre_params[i_fibre, self.index_x]
                y = fibre_params[i_fibre, self.index_y]
                d = fibre_params[i_fibre, self.index_d]

                #* Filter the fibre with the diameter in the range of d_range_filter
                if d < self.d_range_filter[0] or d > self.d_range_filter[1]:
                    continue

                if i_ghost >= self.n_ghost_fibre_max:
                    print()
                    print('>>> [Warning] RVE_2D.get_ghost_fibres():')
                    print('              The number of ghost fibres exceeds the maximum number of ghost fibres (%d).'%(self.n_ghost_fibre_max))
                    print('              The ghost fibres are truncated.')
                    break

                #* Left  ghost domain, i.e., x in [width_x-width_ghost_domain, width_x]
                #  displacement = (-width_x, 0)
                if x >= self.width_x - self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = -self.width_x
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = 0.0
                    i_ghost += 1

                #* Right ghost domain, i.e., x in [0, width_ghost_domain]
                # displacement = (width_x, 0)
                if x <= self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = self.width_x
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = 0.0
                    i_ghost += 1
                    
                #* Lower ghost domain, i.e., y in [width_y-width_ghost_domain, width_y]
                # displacement = (0, -width_y)
                if y >= self.width_y - self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = 0.0
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = -self.width_y
                    i_ghost += 1
            
                #* Upper ghost domain, i.e., y in [0, width_ghost_domain]
                # displacement = (0, width_y)
                if y <= self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = 0.0
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = self.width_y
                    i_ghost += 1
            
                #* Lower-left  ghost domain, i.e., x in [width_x-width_ghost_domain, width_x], y in [width_y-width_ghost_domain, width_y]
                # displacement = (-width_x, -width_y)
                if x >= self.width_x - self.width_ghost_domain and y >= self.width_y - self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = -self.width_x
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = -self.width_y
                    i_ghost += 1
                
                #* Lower-right ghost domain, i.e., x in [0, width_ghost_domain], y in [width_y-width_ghost_domain, width_y]
                # displacement = (width_x, -width_y)
                if x <= self.width_ghost_domain and y >= self.width_y - self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = self.width_x
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = -self.width_y
                    i_ghost += 1
                
                #* Upper-left  ghost domain, i.e., x in [width_x-width_ghost_domain, width_x], y in [0, width_ghost_domain]
                # displacement = (-width_x, width_y)
                if x >= self.width_x - self.width_ghost_domain and y <= self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = -self.width_x
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = self.width_y
                    i_ghost += 1
                
                #* Upper-right ghost domain, i.e., x in [0, width_ghost_domain], y in [0, width_ghost_domain]
                # displacement = (width_x, width_y)
                if x <= self.width_ghost_domain and y <= self.width_ghost_domain:
                    ghost_fibre_indexes         [i_rve, i_ghost]                = i_fibre
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_x]  = self.width_x
                    ghost_fibres_displacements  [i_rve, i_ghost, self.index_y]  = self.width_y
                    i_ghost += 1
                
            ghost_fibre_numbers.append(i_ghost)    
        
        if info:
            
            print('>>> Maximum number of ghost fibres in the RVEs: %d'%(np.max(ghost_fibre_numbers)))
        
        return ghost_fibre_numbers, ghost_fibre_indexes, ghost_fibres_displacements
        
    @staticmethod
    def assemble_ghost_fibres(batch_fibre_params: torch.Tensor, 
                              ghost_fibre_numbers: np.ndarray,
                              ghost_fibre_indexes: np.ndarray, 
                              ghost_fibres_displacements: np.ndarray) -> torch.Tensor:
        '''
        Assemble the ghost fibres for the GPU calculation.
        
        Parameters
        ----------
        batch_fibre_params : tensor [n_rve, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs in this batch.

        ghost_fibre_numbers: ndarray [n_rve]
            Number of ghost fibres in the RVEs in this batch.
        
        ghost_fibre_indexes: ndarray [n_rve, n_ghost_fibre_max]
            The index of the ghost fibres in the RVEs in this batch.
        
        ghost_fibres_displacements: ndarray [n_rve, n_ghost_fibre_max, n_fibre_param]
            The coordinate displacement of the ghost fibres in the RVEs in this batch.
        
        Returns
        -------
        batch_ghost_fibre_params : tensor [n_rve, n_ghost_fibre_max, n_fibre_param]
            Ghost fibre parameters (y,x,d) of RVEs in this batch.
        '''
        n_fibre_param = batch_fibre_params.shape[2]
        
        device = batch_fibre_params.device
        
        #* Gather ghost fibres
        #  Note: torch.from_numpy() does not track the gradient.
        #  Note: torch.gather() retains the gradient.
        indices = torch.from_numpy(ghost_fibre_indexes)                 # [n_rve, n_ghost_fibre_max]
        indices = indices.to(torch.int64)                               # Ensuring the tensor is of dtype torch.int64
        indices = indices.unsqueeze(-1).expand(-1, -1, n_fibre_param)   # [n_rve, n_ghost_fibre_max, n_fibre_param]
        
        #* Change the coordinates of ghost fibres
        displacements = torch.from_numpy(ghost_fibres_displacements)    # [n_rve, n_ghost_fibre_max, n_fibre_param]
        
        if torch.cuda.is_available():
            indices = indices.to(device)
            displacements = displacements.to(device)
        
        batch_ghost_fibre_params = torch.gather(batch_fibre_params, 1, indices) # [n_rve, n_ghost_fibre_max, n_fibre_param]
        batch_ghost_fibre_params = batch_ghost_fibre_params + displacements

        #* Set the fibre parameters to zero for ghost fibres that are outside the range ghost_fibre_numbers
        for i_rve in range(batch_fibre_params.shape[0]):
            batch_ghost_fibre_params[i_rve, ghost_fibre_numbers[i_rve]:, :] = 0.0
        
        return batch_ghost_fibre_params
    
    def plot_rve(self, rve_fibre_param: np.ndarray, n_fibre: int = None, 
                    image_grey: np.ndarray=None,
                    fname_fibre='fibres_info.dat', fname_fig='rve-fibres.png', 
                    plot=False, fibre_randomness=None) -> Tuple[plt.Figure, plt.Axes]:
        '''
        Plot the RVE with fibres.
        The fibres with the diameter out of the range of d_range_filter are not plotted.
        
        Parameters
        ----------
        rve_fibre_param : ndarray [n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the RVE.
            
        n_fibre : int or None
            Specify number of fibres in the RVE.
            Default is None, which means the fibre number is the number of fibres with a valid fibre diameter.
            If n_fibre is specified, only the beginning n_fibre fibres are plotted without checking the diameter.
            
        image_grey : ndarray [n_px, n_py], optional
            Grey image of the RVE. Default is None.
            
        fname_fig : str or None
            File name of the figure. If None, the figure is not saved.
            
        plot : bool
            If True, plot the figure. Default is False.
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object.
            
        ax : matplotlib.axes.Axes
            The axes object.
        '''
        if n_fibre is None:
            rve_fibre_param, n_fibre_valid = self.filter_valid_fibres_in_one_RVE(rve_fibre_param)
        else:
            n_fibre_valid = n_fibre
        
        fibre_diam = rve_fibre_param[:, self.index_d] * self.rve_scale
        
        if isinstance(fname_fibre, str):
        
            with open(fname_fibre, 'w') as f0:
                
                f0.write('# In the data: \n')
                f0.write(f'#     mean value of the fibre diameter is:     {np.mean(fibre_diam)}  \n')
                f0.write(f'#     std  value of the fibre diameter is:     {np.std(fibre_diam)}   \n')
                f0.write(f'#     min  value of the fibre diameter is:     {np.min(fibre_diam)}   \n')
                f0.write(f'#     max  value of the fibre diameter is:     {np.max(fibre_diam)}   \n')
                if fibre_randomness is not None:
                    f0.write(f'#  under this number of fibre:  {n_fibre_valid}  \n')
                    f0.write(f'#     value of the 1st and 10th order D-index for real data is:  {fibre_randomness[0]}  \n')
                    f0.write(f'#     value of the 1st and 10th order D-index for predict data is:  {fibre_randomness[1]}  \n')
                f0.write(f'# \n')
                f0.write('Variables=   "i_fibre (self)"   "diameter" \n')

                for i_fibre in range(n_fibre_valid):
                    f0.write(' %9d %9.4f \n'%(i_fibre, fibre_diam[i_fibre]))            

                f0.write('\n')
        
        x_max = self.width_x*self.rve_scale
        y_max = self.width_y*self.rve_scale
        wid_ghost = self.width_ghost_domain*self.rve_scale

        fig, ax = plt.subplots(1, 1)
        
        ax.set_xlim(-wid_ghost, x_max+wid_ghost)
        ax.set_ylim(-wid_ghost, y_max+wid_ghost)
        ax.set_aspect('equal', 'box')
        ax.axis('off')
                
        plt.title('# fibres count: %d'%(n_fibre_valid), fontsize=FONTSIZE)
        
        if image_grey is not None:
            ax.imshow(image_grey, cmap=cm.gray)

        for i_fibre in range(n_fibre_valid):
            
            x0 = rve_fibre_param[i_fibre, self.index_x] * self.rve_scale
            y0 = rve_fibre_param[i_fibre, self.index_y] * self.rve_scale
            dd = rve_fibre_param[i_fibre, self.index_d] * self.rve_scale
            
            circle = plt.Circle((x0, y0), dd/2, color='r', fill=False, linewidth=LINEWIDTH)
            ax.add_artist(circle)
        
        square = plt.Rectangle((0, 0), x_max, y_max, fill=True, 
                                edgecolor='black', facecolor='grey', alpha=0.2, linewidth=LINEWIDTH)
        ax.add_patch(square)
        
        if isinstance(fname_fig, str):
            plt.savefig(fname_fig, dpi=DPI)
            plt.close(fig)

        if plot:
            plt.show()
    
        return fig, ax
    
    def plot_rve_ghost_domain(self, rve_fibre_param: np.ndarray, ghost_fibre_param: np.ndarray, 
                                n_fibre: int = None, n_ghost_fibre: int = None,
                                fname_fig='rve-ghost-fibres.png', plot=False) -> Tuple[plt.Figure, plt.Axes]:
        '''
        Plot the RVE with ghost domain.
        
        Parameters
        ----------
        rve_fibre_param : ndarray [n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the RVE.
            
        ghost_fibre_param : ndarray [n_ghost_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the ghost fibres.
            
        n_fibre : int
            Number of fibres in the RVE.
            
        n_ghost_fibre : int
            Number of ghost fibres in the RVE.
            
        fname_fig : str or None
            File name of the figure. If None, the figure is not saved.
            
        plot : bool
            If True, plot the figure. Default is False.
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object.
            
        ax : matplotlib.axes.Axes
            The axes object.
        '''
        if n_fibre is None:
            rve_fibre_param, n_fibre = self.filter_valid_fibres_in_one_RVE(rve_fibre_param)
        if n_ghost_fibre is None:
            ghost_fibre_param, n_ghost_fibre = self.filter_valid_fibres_in_one_RVE(ghost_fibre_param)

        x_max = self.width_x*self.rve_scale
        y_max = self.width_y*self.rve_scale
        wid_ghost = self.width_ghost_domain*self.rve_scale

        fig, ax = plt.subplots(1, 1)
        
        ax.set_xlim(-wid_ghost, x_max+wid_ghost)
        ax.set_ylim(-wid_ghost, y_max+wid_ghost)
        # ax.axis('equal')
        ax.set_aspect('equal', 'box')
        ax.axis('off')
        
        plt.title(f'Fibre count: {n_fibre}; \n Ghost fibre count:{n_ghost_fibre}', 
                    fontsize=FONTSIZE, fontweight=FONTWEIGHT)
        
        offset = 0
        dash_pattern = (8, 4)
        square = plt.Rectangle((0, 0), x_max, y_max, fill=True, 
                        edgecolor='black', facecolor='grey', alpha=0.2, linewidth=LINEWIDTH)
        ax.add_patch(square)
        
        for x, y, dx, dy in [
            (x_max, 0, wid_ghost, y_max), (-wid_ghost, 0, wid_ghost, y_max), 
            (0, y_max, x_max, wid_ghost), (0, -wid_ghost, x_max, wid_ghost)]:
            
            square = plt.Rectangle((x, y), dx, dy, linestyle='--', fill=True, 
                        edgecolor='black', facecolor='lightblue', alpha=0.5, linewidth=LINEWIDTH)
            square.set_linestyle((offset, (dash_pattern)))
            ax.add_patch(square)
        
        for x, y, dx, dy in [
            (0, 0, -wid_ghost, -wid_ghost), (x_max, 0, wid_ghost, -wid_ghost), 
            (0, y_max, -wid_ghost, wid_ghost), (x_max, y_max, wid_ghost, wid_ghost)]:
            
            square = plt.Rectangle((x, y), dx, dy, linestyle='--',  fill=True, 
                        edgecolor='black', facecolor='lightgreen', alpha=0.5, linewidth=LINEWIDTH)
            square.set_linestyle((offset, (dash_pattern)))
            ax.add_patch(square)

        for i_fibre in range(n_fibre):
            
            x0 = rve_fibre_param[i_fibre, self.index_x] * self.rve_scale
            y0 = rve_fibre_param[i_fibre, self.index_y] * self.rve_scale
            dd = rve_fibre_param[i_fibre, self.index_d] * self.rve_scale
            
            circle = plt.Circle((x0, y0), dd/2, color='r', fill=False, linewidth=LINEWIDTH)
            ax.add_artist(circle)

        for i_fibre in range(n_ghost_fibre):
            
            x0 = ghost_fibre_param[i_fibre, self.index_x] * self.rve_scale
            y0 = ghost_fibre_param[i_fibre, self.index_y] * self.rve_scale
            dd = ghost_fibre_param[i_fibre, self.index_d] * self.rve_scale
            
            circle = plt.Circle((x0, y0), dd/2, color='g', fill=False, linewidth=LINEWIDTH)
            ax.add_artist(circle)
    
        if isinstance(fname_fig, str):
            plt.savefig(fname_fig, dpi=DPI)
            plt.close(fig)

        if plot:
            plt.show()
    
        return fig, ax
    
    def plot_rve_with_overlap(self, rve_fibre_param: np.ndarray, ghost_fibre_param: np.ndarray, 
                                rve_fibre_numbers: List[int], ghost_fibre_numbers: List[int],
                                rve_fibre_overlap: np.ndarray, ghost_fibre_overlap: np.ndarray,
                                fname_overlap='overlap-fibres.dat', fname_fig='rve-ghost-fibres-overlap', 
                                fname_fibre=None, fibre_randomness=None, 
                                n_sample_max=None, info=True, plot=False) -> Tuple[plt.Figure, plt.Axes]:
        '''
        Plot the RVE with ghost domain, highlighting the overlap between fibres.
        
        Parameters
        ----------
        rve_fibre_param : ndarray [n_sample, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the RVE.
            
        ghost_fibre_param : ndarray [n_sample, n_ghost_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the ghost fibres.
            
        rve_fibre_numbers : list [n_sample]
            Number of fibres in the RVE.
            
        ghost_fibre_numbers : list [n_sample]
            Number of ghost fibres in the RVE.
            
        rve_fibre_overlap : torch.Tensor [n_sample, n_fibre_max, n_fibre_max]
            The overlap between fibres in RVE. Range: (-inf, +inf).
            
        ghost_fibre_overlap : torch.Tensor [n_sample, n_fibre_max, n_ghost_fibre_max]
            The overlap between RVE fibres and ghost fibres. Range: (-inf, +inf).
                        
        fname_fig : str or None
            File name of the figure. If None, the figure is not saved.
        
        fname_fibre : str or None
            File name to save the fibre diameter and randomness. If None, the fibre_info will not be saved.
        
        n_sample_max : int or None
            Maximum number of samples to be plotted. If None, all samples are plotted. Default is None.
        
        info : bool
            If True, print the information. Default is True.
            
        plot : bool
            If True, plot the figure. Default is False.
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object.
            
        ax : matplotlib.axes.Axes
            The axes object.
        '''
        n_sample = rve_fibre_overlap.shape[0]
        if isinstance(n_sample_max, int):
            n_sample = min(n_sample, n_sample_max)
        
        f0 = open(fname_overlap, 'w')
        f0.write('# The loss in zone name is the intersection loss function: \n')
        f0.write('#     (RVE)   means the loss is calculated within the RVE itself. \n')
        f0.write('#     (Ghost) means the loss is calculated between RVE fibres and ghost fibres. \n')
        f0.write('# In the data: \n')
        f0.write('#     (RVE)   means the fibre is indexed in the RVE itself (red and orange fibres in the figure). \n')
        f0.write('#     (Ghost) means the fibre is indexed as the ghost fibre of the RVE (green fibres in the figure). \n')
        f0.write('# \n')
        f0.write('Variables=   "i_fibre (self)"   "i_fibre (neighbor)"  "overlap" \n')

        for index_rve in range(n_sample):

            n_fibre = rve_fibre_numbers[index_rve]
            n_ghost_fibre = ghost_fibre_numbers[index_rve]
            
            n_intersection_rve = 0
            n_intersection_ghost = 0
            
            n_intersected_fibre_rve = 0
            n_intersected_fibre_ghost = 0
            
            index_overlap_rve = {}
            index_overlap_ghost = {}
            
            #* Find the fibres that have overlap with other fibres

            f0.write('zone T="RVE: %d " \n'%(index_rve))
            
            for i_fibre in range(n_fibre):
                for j_fibre in range(n_fibre):
                    
                    overlap = rve_fibre_overlap[index_rve, i_fibre, j_fibre]

                    if overlap > 0:
                        
                        n_intersection_rve += 1
                        index_overlap_rve['%d'%(i_fibre)] = (j_fibre, overlap)
                        index_overlap_rve['%d'%(j_fibre)] = (i_fibre, overlap)
                        
                        f0.write(' %9d (RVE) %9d (RVE)   %9.4f \n'%(i_fibre, j_fibre, overlap))

            for i_fibre in range(n_fibre):
                for j_fibre in range(n_ghost_fibre):
                    
                    overlap = ghost_fibre_overlap[index_rve, i_fibre, j_fibre]

                    if overlap > 0:
                        
                        n_intersection_ghost += 1
                        index_overlap_ghost['rve-%d'%(i_fibre)] = (j_fibre, overlap)
                        index_overlap_ghost['ghost-%d'%(j_fibre)] = (i_fibre, overlap)
                        
                        f0.write(' %9d (RVE) %9d (Ghost) %9.4f \n'%(i_fibre, j_fibre, overlap))
            
            f0.write('\n')
            
            #* Plot the RVE with fibres and ghost fibres
            
            fig, ax = self.plot_rve_ghost_domain(rve_fibre_param[index_rve], ghost_fibre_param[index_rve], 
                                                 n_fibre, n_ghost_fibre, fname_fig=None)
            
            #* Highlight the fibres that have overlap with other fibres
            
            for key_fibre in list(index_overlap_rve.keys()):
                
                i_fibre = int(key_fibre)
                j_fibre = index_overlap_rve[key_fibre][0]
                overlap = index_overlap_rve[key_fibre][1]
                            
                x0 = rve_fibre_param[index_rve, i_fibre, self.index_x] * self.rve_scale
                y0 = rve_fibre_param[index_rve, i_fibre, self.index_y] * self.rve_scale
                dd = rve_fibre_param[index_rve, i_fibre, self.index_d] * self.rve_scale
                
                circle = plt.Circle((x0, y0), dd/2, fill=True, 
                                edgecolor='red', facecolor='lightcoral', alpha=0.8, linewidth=LINEWIDTH)
                ax.add_artist(circle)
                
                text = '%d'%(i_fibre)
                ax.text(x0, y0, text, verticalalignment='center', horizontalalignment='center', 
                                fontsize=6, color='red')
            

            for key_fibre in list(index_overlap_ghost.keys()):
                
                key_fibre_s = key_fibre.split('-')
                i_fibre = int(key_fibre_s[1])
                
                j_fibre = index_overlap_ghost[key_fibre][0]
                overlap = index_overlap_ghost[key_fibre][1]
                
                if key_fibre_s[0] == 'rve':
                    
                    x0 = rve_fibre_param[index_rve, i_fibre, self.index_x] * self.rve_scale
                    y0 = rve_fibre_param[index_rve, i_fibre, self.index_y] * self.rve_scale
                    dd = rve_fibre_param[index_rve, i_fibre, self.index_d] * self.rve_scale
                    
                    n_intersected_fibre_rve += 1
                    
                    circle = plt.Circle((x0, y0), dd/2, fill=True, 
                                edgecolor='orange', facecolor='bisque', alpha=0.8, linewidth=LINEWIDTH)
                    
                    text = '%d'%(i_fibre)
                    ax.text(x0, y0, text, verticalalignment='center', horizontalalignment='center', 
                                fontsize=6, color='orange')
                    
                elif key_fibre_s[0] == 'ghost':
                    
                    x0 = ghost_fibre_param[index_rve, i_fibre, self.index_x] * self.rve_scale
                    y0 = ghost_fibre_param[index_rve, i_fibre, self.index_y] * self.rve_scale
                    dd = ghost_fibre_param[index_rve, i_fibre, self.index_d] * self.rve_scale
                    
                    n_intersected_fibre_ghost += 1

                    circle = plt.Circle((x0, y0), dd/2, fill=True, 
                                edgecolor='green', facecolor='limegreen', alpha=0.8, linewidth=LINEWIDTH)
                    
                    text = '%d'%(i_fibre)
                    ax.text(x0, y0, text, verticalalignment='center', horizontalalignment='center', 
                                fontsize=6, color='green')
                        
                ax.add_artist(circle)
                
            if isinstance(fname_fig, str):
                # plt.savefig(fname_fig+'-%d.png'%(index_rve), dpi=DPI)
                plt.savefig(fname_fig+'-%d.svg'%(index_rve), format="svg")
                plt.close(fig)

            if plot:
                plt.show()
                
            if info:
                print('===============================================================')
                print('    Index of sample:         ', index_rve)
                print('    Number of fibres:        ', n_fibre)
                print('    Number of ghost fibres:  ', n_ghost_fibre)
                print()
                print('    Number of RVE   fibres intersect with RVE   fibres: ', len(index_overlap_rve))
                print('    Number of RVE   fibres intersect with ghost fibres: ', n_intersected_fibre_rve)
                print('    Number of ghost fibres intersect with RVE   fibres: ', n_intersected_fibre_ghost)
                print()
                print('    Number of intersection between fibres in RVE:                 ', int(n_intersection_rve/2))
                print('    Number of intersection between ghost fibres and fibres in RVE:', int(n_intersection_ghost))
                print()
            
        f0.close()
        
                    
        if fname_fibre is not None:
        
            with open(fname_fibre, 'w') as f0:
                
                for index_rve in range(n_sample):
                    
                    n_fibre = rve_fibre_numbers[index_rve]
                    n_ghost_fibre = ghost_fibre_numbers[index_rve]
                    
                    fibre_diam = rve_fibre_param[index_rve, :n_fibre, self.index_d] * self.rve_scale
                     
                    f0.write('zone T="RVE: %d " \n'%(index_rve))
                    f0.write(f'#  (RVE)   mean value of the fibre diameter is:     {np.mean(fibre_diam)}  \n')
                    f0.write(f'#  (RVE)   std  valu, of the fibre diameter is:     {np.std(fibre_diam)}   \n')
                    f0.write(f'#  (RVE)   min  value of the fibre diameter is:     {np.min(fibre_diam)}   \n')
                    f0.write(f'#  (RVE)   max  value of the fibre diameter is:     {np.max(fibre_diam)}   \n')
                                  
                    ghost_fibre_diam = ghost_fibre_param[index_rve, :n_ghost_fibre, self.index_d] * self.rve_scale
                    f0.write(f'#  (ghost)   mean value of the fibre diameter is:     {np.mean(ghost_fibre_diam)}  \n')
                    f0.write(f'#  (ghost)   std  valu, of the fibre diameter is:     {np.std(ghost_fibre_diam)}   \n')
                    f0.write(f'#  (ghost)   min  value of the fibre diameter is:     {np.min(ghost_fibre_diam)}   \n')
                    f0.write(f'#  (ghost)   max  value of the fibre diameter is:     {np.max(ghost_fibre_diam)}   \n')
                    
                    if fibre_randomness is not None:
                        f0.write(f'#  under this number of fibre:  {n_fibre}  \n')
                        f0.write(f'#  (whole RVE)  value of the 1st and 10th order D-index for real data is:  {fibre_randomness[0]}  \n')
                        f0.write(f'#  (whole RVE)  value of the 1st and 10th order D-index for predict data is:  {fibre_randomness[1]}  \n')
      
                f0.write('\n')
                
        return fig, ax


class RVE_sub(RVE):
    '''
    Class for the sub-RVEs in a 2D RVE.
    
    The local parametric coordinates of all the sub-RVEs are in the range of [0,1).
    
    Parameters
    ----------
    fname_rve_params : str
        File name of the fibre parameters in the RVEs.
    
    x_range : list [2]
        The range of x coordinates (pixels) of the RVE (image), i.e., [x_min, x_max].
        
    y_range : list [2]
        The range of y coordinates (pixels) of the RVE (image), i.e., [y_min, y_max].
        
    d_range_filter : list [2]
        The range of the diameter (pixels) of the fibres to be filtered, i.e., [d_min, d_max].
    
    n_fibre_max : int
        Maximum number of fibres in the RVEs.
    
    n_division : int
        Number of divisions in each side of a RVE, i.e., the RVE is divided into n_division * n_division sub-RVEs.
        
    Attributes
    ----------
    n_rve : int
        Number of samples.
        
    n_fibre_max : int
        Maximum number of fibres in the RVEs.
        
    n_fibre_param : int
        Number of fibre parameters (y,x,d).
        
    fibre_params : ndarray [n_rve, n_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the x,y coordinates are in the range of [0,1).
        
    sub_fibre_params : ndarray [n_rve, n_division, n_division, n_sub_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
    
    fibre_numbers : list [n_rve]
        Number of fibres in the RVEs.
    
    sub_fibre_numbers : ndarray[int] [n_rve, n_division, n_division]
        Number of fibres in the sub-RVEs.
    
    n_fibre_norm_info : dict {'mean', 'std'}
        Normalization information of the number of fibres.
    
    rve_scale : float
        The scaling factor for the RVE image.
    
    index_x : int
        The index of the x coordinate in the fibre parameters. Default is 1.
        
    index_y : int
        The index of the y coordinate in the fibre parameters. Default is 0.
        
    index_d : int
        The index of the diameter in the fibre parameters. Default is 2.
    '''
    
    def __init__(self, fname_rve_params: str, x_range=[0, 128], y_range=[0, 128], d_range_filter=[5, 15],
                    n_fibre_max: int=200, n_sub_fibre_max: int=15, n_division=4,
                    scaled_width_ghost_domain=0.1, n_ghost_fibre_max=200,
                    sort_sub_fibres: bool=True,
                    warning=True) -> None:
        
        super().__init__(fname_rve_params, x_range, y_range, d_range_filter, n_fibre_max, scaled_width_ghost_domain, n_ghost_fibre_max)
        
        self.n_sub_fibre_max = n_sub_fibre_max
        self.n_division = n_division
        self.sort_sub_fibres = sort_sub_fibres
        
        self.dx_sub = self.width_x / self.n_division
        self.dy_sub = self.width_y / self.n_division
        self.min_d_sub = self.min_d / self.n_division
        
        self.d_range_filter_sub = copy.deepcopy(d_range_filter)

        self.warning = warning
        
        if fname_rve_params is not None:
        
            self.sub_fibre_params  = np.zeros((self.n_rve, self.n_division, self.n_division, self.n_sub_fibre_max, self.n_fibre_param))
            self.sub_fibre_numbers = np.zeros((self.n_rve, self.n_division, self.n_division), dtype=np.int32)
            self.create_sub_RVEs()
    
    def create_sub_RVEs(self) -> None:
        '''
        Create the sub-RVEs.
        
        Attributes
        ----------
        fibre_params : ndarray [n_rve, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the x,y coordinates are in the range of [0,1).
            
        sub_fibre_params : ndarray [n_rve, n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs.
            
        sub_fibre_numbers : ndarray[int] [n_rve, n_division, n_division]
            Number of fibres in the sub-RVEs.
        '''
        self.d_range_filter_sub = [self.d_range_filter[0]*self.n_division, self.d_range_filter[1]*self.n_division]

        for i_rve in range(self.n_rve):
            
            for i_fibre in range(self.fibre_numbers[i_rve]):
                
                #* The x,y coordinates of the fibre in the RVE
                x = self.fibre_params[i_rve, i_fibre, self.index_x]     # range: [0,1)
                y = self.fibre_params[i_rve, i_fibre, self.index_y]     # range: [0,1)
                d = self.fibre_params[i_rve, i_fibre, self.index_d]     # range: [d_range_filter[0], d_range_filter[1]]
                
                i = int(x / self.dx_sub)
                j = int(y / self.dy_sub)

                i_sub = self.sub_fibre_numbers[i_rve, i, j]

                if i_sub >= self.n_sub_fibre_max:
                    if self.warning:
                        print('>>> [Warning] RVE_sub.create_sub_RVEs():')
                        print('              The number of sub-fibres exceeds the maximum number of sub-fibres (%d).'%(self.n_sub_fibre_max))
                        print('              The sub-fibres are truncated.')
                    continue

                self.sub_fibre_params[i_rve, i, j, i_sub, self.index_x] = (x - i * self.dx_sub) / self.dx_sub   # range: [0,1)
                self.sub_fibre_params[i_rve, i, j, i_sub, self.index_y] = (y - j * self.dy_sub) / self.dy_sub   # range: [0,1)
                self.sub_fibre_params[i_rve, i, j, i_sub, self.index_d] = d * self.n_division                   # range: [d_range_filter_sub[0], d_range_filter_sub[1]]
        
                self.sub_fibre_numbers[i_rve, i, j] += 1

        #* Sort the fibres in the order of x from 0 to width_x, y from 0 to width_y
        if self.sort_sub_fibres:

            sub_fibre_parameter_selected = np.zeros_like(self.sub_fibre_params)
                         
            for i_rve in range(self.n_rve):

                for i_sub in range(self.n_division):
                    for j_sub in range(self.n_division):

                        n_sub_fibre = self.sub_fibre_numbers[i_rve, i_sub, j_sub]

                        if n_sub_fibre == 0:
                            continue

                        sorted_indices = sorted(enumerate(self.sub_fibre_params[i_rve, i_sub, j_sub, :n_sub_fibre, :]), 
                                                key=lambda p: (p[1][1], p[1][0]))

                        sorted_indices_only = [index for index, _ in sorted_indices]

                        sub_fibre_parameter_selected[i_rve, i_sub, j_sub, :n_sub_fibre, :] = \
                            self.sub_fibre_params[i_rve, i_sub, j_sub, sorted_indices_only, :]

            self.sub_fibre_params = sub_fibre_parameter_selected.copy()
        
    def filter_valid_fibres_in_sub_RVE(self, sub_fibre_param: np.ndarray) -> Tuple[np.ndarray, int]:
        '''
        Filter the valid fibres in a RVE with divisions, i.e., the fibres with the diameter in the range of d_range_filter.
        
        Parameters
        ----------
        sub_fibre_param : ndarray [n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the RVE.
        
        Returns
        ------- 
        sub_fibre_params_filtered : ndarray [n_division, n_division, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of the RVE with the valid fibres.
            The valid fibres are stored in the beginning of the array.
            The remaining fibres are filled with zeros.
            
        sub_fibre_numbers : ndarray[int] [n_division, n_division]
            Number of valid fibres in the RVE.
        '''
        n_division = sub_fibre_param.shape[0]   # do not use the default value of self.n_division, because this function may be used for other purposes
        sub_fibre_params_filtered = np.zeros((n_division, n_division, self.n_sub_fibre_max, self.n_fibre_param))
        sub_fibre_numbers = np.zeros((n_division, n_division), dtype=np.int32)
        
        for i_division in range(n_division):
            
            for j_division in range(n_division):
                
                n_fibre_valid = 0
                
                for i_fibre in range(self.n_sub_fibre_max):
                    
                    diameter = sub_fibre_param[i_division, j_division, i_fibre, self.index_d]
                    
                    if (diameter < self.d_range_filter_sub[0] or diameter > self.d_range_filter_sub[1]):
                        continue
                    
                    sub_fibre_params_filtered[i_division, j_division, n_fibre_valid, :] = sub_fibre_param[i_division, j_division, i_fibre, :]
                    n_fibre_valid += 1
                
                sub_fibre_numbers[i_division, j_division] = n_fibre_valid
        
        return sub_fibre_params_filtered, sub_fibre_numbers
        
    def get_training_data(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        '''
        Get the training data for the neural network.
        
        Returns
        -------
        sub_fibre_params : ndarray [n_rve, n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
        
        sub_fibre_numbers : ndarray[int] [n_rve, n_division, n_division]
            Number of fibres in the sub-RVEs.
            
        fibre_numbers : list [n_rve]
            Number of fibres in the RVEs.
        '''
        return self.sub_fibre_params, self.sub_fibre_numbers, self.fibre_numbers
    
    def assemble_sub_to_complete_RVEs_numpy(self, batch_sub_fibre_params: np.ndarray) -> np.ndarray:
        '''
        Assemble the sub-RVEs to complete RVEs for post processing. Fibre are ranking.
        
        Parameters
        ----------
        batch_sub_fibre_params : ndarray [n_batch, n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
        
        Returns
        -------
        batch_fibre_params : ndarray [n_batch, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the x,y coordinates are in the range of [0,1).
        '''
        n_batch = batch_sub_fibre_params.shape[0]

        batch_fibre_params = np.zeros((n_batch, self.n_fibre_max, self.n_fibre_param))

        for i_rve in range(n_batch):
            
            i_fibre = 0
            
            for i in range(self.n_division):
                for j in range(self.n_division):
                    
                    for k in range(self.n_sub_fibre_max):

                        x = batch_sub_fibre_params[i_rve, i, j, k, self.index_x]
                        y = batch_sub_fibre_params[i_rve, i, j, k, self.index_y]
                        d = batch_sub_fibre_params[i_rve, i, j, k, self.index_d]
                        
                        if (d < self.d_range_filter_sub[0] or d > self.d_range_filter_sub[1]):
                            continue
                        
                        if i_fibre >= self.n_fibre_max:
                            print('>>> [Warning] RVE_2D_sub.assemble_sub_to_complete_RVEs_numpy():')
                            print('              The number of fibres exceeds the maximum number of fibres (%d).'%(self.n_fibre_max))
                            print('              The fibres are truncated.')
                            continue
                        
                        batch_fibre_params[i_rve, i_fibre, self.index_x] = (x + i) * self.dx_sub
                        batch_fibre_params[i_rve, i_fibre, self.index_y] = (y + j) * self.dy_sub
                        batch_fibre_params[i_rve, i_fibre, self.index_d] = d / (1.0*self.n_division)
                        i_fibre += 1
                                
        return batch_fibre_params
    
    def assemble_sub_to_complete_RVEs_torch(self, batch_sub_fibre_params: torch.Tensor) -> torch.Tensor:
        '''
        Assemble the sub-RVEs to complete RVEs for post processing. Fibre are ranking.
         
        Parameters
        ----------
        batch_sub_fibre_params : torch.Tensor [n_batch, n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
        
        Returns
        -------
        batch_fibre_params : torch.Tensor [n_batch, n_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the x,y coordinates are in the range of [0,1).
        '''
        device = batch_sub_fibre_params.device
        n_batch = batch_sub_fibre_params.shape[0]
        
        # Create coordinate offsets for each division
        i_coords = torch.arange(self.n_division, device=device).view(1, self.n_division, 1, 1, 1).expand(n_batch, -1, self.n_division, self.n_sub_fibre_max, 1)
        j_coords = torch.arange(self.n_division, device=device).view(1, 1, self.n_division, 1, 1).expand(n_batch, self.n_division, -1, self.n_sub_fibre_max, 1)
        
        # Transform coordinates and scale diameter while maintaining gradients
        x = batch_sub_fibre_params[..., self.index_x]
        y = batch_sub_fibre_params[..., self.index_y]
        d = batch_sub_fibre_params[..., self.index_d]
        
        x_global = (x + i_coords.squeeze(-1)) * self.dx_sub
        y_global = (y + j_coords.squeeze(-1)) * self.dy_sub
        d_global = d / self.n_division
        
        # Create global parameters array with correct ordering based on indices
        param_list = [None] * self.n_fibre_param
        param_list[self.index_x] = x_global
        param_list[self.index_y] = y_global
        param_list[self.index_d] = d_global
        transformed_params = torch.stack(param_list, dim=-1)
        transformed_params = transformed_params.view(n_batch, -1, self.n_fibre_param)
        
        # Create priority scores for sorting (negative values for invalid fibres)
        d_scaled = transformed_params[..., self.index_d]
        priority = -torch.ones_like(d_scaled)
        valid_mask = ((d_scaled >= self.d_range_filter[0]) & 
                     (d_scaled <= self.d_range_filter[1]))
        priority = torch.where(valid_mask, d_scaled, priority)
        
        # Sort by priority (valid fibres first, sorted by diameter)
        sorted_indices = priority.argsort(dim=1, descending=True)
        sorted_indices = sorted_indices[:, :self.n_fibre_max]  # Truncate to n_fibre_max
        
        # Expand indices for gathering
        sorted_indices_expanded = sorted_indices.unsqueeze(-1).expand(-1, -1, self.n_fibre_param)
        
        # Gather valid fibres while maintaining gradients
        batch_fibre_params = torch.gather(transformed_params, dim=1, index=sorted_indices_expanded)

        return batch_fibre_params

    def plot_rve_with_divisions(self, sub_fibre_param: np.ndarray, sub_fibre_numbers: np.ndarray = None,
                                fname_fig='sub-rve-fibres.png', plot=False) -> Tuple[plt.Figure, plt.Axes]:
        '''
        Plot the fibres in one RVE, and specify the fibres in each division with different color.
        
        Parameters
        ----------
        sub_fibre_param : ndarray [n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
        
        sub_fibre_numbers : ndarray[int] [n_division, n_division] or None
            Number of fibres in the sub-RVEs.
            Default is None, which means the fibre number is the number of fibres with a valid fibre diameter.
            If n_fibre is specified, only the beginning n_fibre fibres are plotted without checking the diameter.
                    
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object.
            
        ax : matplotlib.axes.Axes
            The axes object.
        '''
        x_max = self.width_x*self.rve_scale
        y_max = self.width_y*self.rve_scale
        wid_ghost = self.width_ghost_domain*self.rve_scale

        if sub_fibre_numbers is None:
            sub_fibre_param, sub_fibre_numbers = self.filter_valid_fibres_in_sub_RVE(sub_fibre_param)

        n_sub_rve = self.n_division * self.n_division
        n_fibre = np.sum(sub_fibre_numbers)

        fig, ax = plt.subplots(1, 1)
        
        ax.set_xlim(-wid_ghost, x_max+wid_ghost)
        ax.set_ylim(-wid_ghost, y_max+wid_ghost)
        ax.set_aspect('equal', 'box')
        
        plt.title('# fibres: %d'%(n_fibre))

        # Create a colormap
        cmap = cm.get_cmap('viridis', n_sub_rve)

        offset = 0
        dash_pattern = (8, 4)

        square = plt.Rectangle((0, 0), x_max, y_max, fill=True, edgecolor='black', facecolor='grey', alpha=0.2)
        ax.add_patch(square)
        
        i_sub_rve = 0
        for i in range(self.n_division):
            for j in range(self.n_division):
                
                i_sub_rve += 1
                
                #* Draw the sub-RVE background
                
                x0 = i * self.dx_sub * self.rve_scale
                y0 = j * self.dy_sub * self.rve_scale
                dx = self.dx_sub * self.rve_scale
                dy = self.dy_sub * self.rve_scale

                square = plt.Rectangle((x0, y0), dx, dy, linestyle='--', linewidth=0.5, 
                                        fill=True, edgecolor='b', facecolor=cmap(i_sub_rve), alpha=0.1)
                square.set_linestyle((offset, (dash_pattern)))
                ax.add_patch(square)
                
                ax.text(x0+0.5*dx, y0+0.5*dy, 'N=%d'%(sub_fibre_numbers[i,j]), fontsize=15, style ='italic', color='tomato',
                            verticalalignment='center', horizontalalignment='center',)
                
                #* Draw the fibres
                
                for i_fibre in range(sub_fibre_numbers[i,j]):
                    
                    x = sub_fibre_param[i, j, i_fibre, self.index_x]
                    y = sub_fibre_param[i, j, i_fibre, self.index_y]
                    d = sub_fibre_param[i, j, i_fibre, self.index_d]

                    x = (x + i) * self.dx_sub
                    y = (y + j) * self.dy_sub
                    d = d / (1.0*self.n_division)
                    
                    x0 = x * self.rve_scale
                    y0 = y * self.rve_scale
                    dd = d * self.rve_scale

                    circle = plt.Circle((x0, y0), dd/2, color=cmap(i_sub_rve), fill=False)
                    ax.add_artist(circle)
                    
                    ax.text(x0, y0, '%d'%(i_sub_rve), verticalalignment='center', 
                                horizontalalignment='center', fontsize=6, color='black')

        if isinstance(fname_fig, str):
            plt.savefig(fname_fig, dpi=DPI)
            plt.close(fig)

        if plot:
            plt.show()
    
        return fig, ax
    
    def plot_rve_divisions(self, sub_fibre_param: np.ndarray, sub_fibre_numbers: np.ndarray = None,
                                fname_fig='sub-rve-fibres.png'):
        '''
        Plot the fibres in each division separately.
        
        Parameters
        ----------
        sub_fibre_param : ndarray [n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
        
        sub_fibre_numbers : ndarray[int] [n_division, n_division] or None
            Number of fibres in the sub-RVEs.
            Default is None, which means the fibre number is the number of fibres with a valid fibre diameter.
            If n_fibre is specified, only the beginning n_fibre fibres are plotted without checking the diameter.
                    
        '''
        if sub_fibre_numbers is None:
            sub_fibre_param, sub_fibre_numbers = self.filter_valid_fibres_in_sub_RVE(sub_fibre_param)

        plt.figure(figsize=(16, 16))
        
        i_sub_rve = 0
        
        for j in range(self.n_division-1, -1, -1):
            for i in range(self.n_division):
                
                i_sub_rve += 1
                
                ax = plt.subplot(self.n_division, self.n_division, i_sub_rve)
                ax.set_aspect('equal', 'box')
                
                for i_fibre in range(sub_fibre_numbers[i,j]):
                    
                    x = sub_fibre_param[i, j, i_fibre, self.index_x]
                    y = sub_fibre_param[i, j, i_fibre, self.index_y]
                    d = sub_fibre_param[i, j, i_fibre, self.index_d]

                    circle = plt.Circle((x, y), d/2, fill=False)
                    ax.add_artist(circle)

                    ax.text(x, y, '%d'%(i_fibre), verticalalignment='center', 
                                horizontalalignment='center', fontsize=15, color='black')

        if isinstance(fname_fig, str):
            plt.savefig(fname_fig, dpi=DPI)
            plt.close()

    def plot_rve_with_divisions_and_values(self, sub_fibre_param: np.ndarray, sub_rve_values: np.ndarray,
                min_value: float = 0.0, max_value: float = 1.0, n_color: int = 10,
                fname_fig='sub-rve-values.png') -> Tuple[plt.Figure, plt.Axes]:
        '''
        Plot the fibres in one RVE, and specify the fibres in each division with different color.
        
        Parameters
        ----------
        sub_fibre_param : ndarray [n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
        
        sub_rve_values : ndarray [n_division, n_division]
            Values to be plotted in the center of each sub-RVE.

        min_value, max_value : float
            The minimum and maximum values of the sub-RVE values.
                    
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object.
            
        ax : matplotlib.axes.Axes
            The axes object.
        '''
        x_max = self.width_x*self.rve_scale
        y_max = self.width_y*self.rve_scale
        wid_ghost = self.width_ghost_domain*self.rve_scale

        sub_fibre_param, sub_fibre_numbers = self.filter_valid_fibres_in_sub_RVE(sub_fibre_param)

        n_sub_rve = self.n_division * self.n_division
        n_fibre = np.sum(sub_fibre_numbers)

        fig, ax = plt.subplots(1, 1)
        
        ax.set_xlim(-wid_ghost, x_max+wid_ghost)
        ax.set_ylim(-wid_ghost, y_max+wid_ghost)
        ax.set_aspect('equal', 'box')
        
        plt.title('# fibres: %d'%(n_fibre))

        # Create a colormap
        cmap = cm.get_cmap('viridis', n_color)

        def _get_cmap_color(value: float) -> str:
            i = int((value - min_value) / (max_value - min_value) * (n_color - 1))
            return cmap(i)

        offset = 0
        dash_pattern = (8, 4)

        square = plt.Rectangle((0, 0), x_max, y_max, fill=True, edgecolor='black', facecolor='grey', alpha=0.2)
        ax.add_patch(square)
        
        i_sub_rve = 0
        for i in range(self.n_division):
            for j in range(self.n_division):
                
                i_sub_rve += 1
                
                #* Draw the sub-RVE background
                
                x0 = i * self.dx_sub * self.rve_scale
                y0 = j * self.dy_sub * self.rve_scale
                dx = self.dx_sub * self.rve_scale
                dy = self.dy_sub * self.rve_scale

                square = plt.Rectangle((x0, y0), dx, dy, linestyle='--', linewidth=0.5, 
                                        fill=True, edgecolor='b', 
                                        facecolor=_get_cmap_color(sub_rve_values[i,j]), 
                                        alpha=0.1)
                square.set_linestyle((offset, (dash_pattern)))
                ax.add_patch(square)
                
                ax.text(x0+0.5*dx, y0+0.5*dy, '%.2f'%(sub_rve_values[i,j]), fontsize=4, style ='italic', color='tomato',
                            verticalalignment='center', horizontalalignment='center',)
                
                #* Draw the fibres
                
                for i_fibre in range(sub_fibre_numbers[i,j]):
                    
                    x = sub_fibre_param[i, j, i_fibre, self.index_x]
                    y = sub_fibre_param[i, j, i_fibre, self.index_y]
                    d = sub_fibre_param[i, j, i_fibre, self.index_d]

                    x = (x + i) * self.dx_sub
                    y = (y + j) * self.dy_sub
                    d = d / (1.0*self.n_division)
                    
                    x0 = x * self.rve_scale
                    y0 = y * self.rve_scale
                    dd = d * self.rve_scale

                    circle = plt.Circle((x0, y0), dd/2, color='k', fill=False)
                    ax.add_artist(circle)
                    
                    ax.text(x0, y0, '%d'%(i_sub_rve), verticalalignment='center', 
                                horizontalalignment='center', fontsize=6, color='black')

        if isinstance(fname_fig, str):
            plt.savefig(fname_fig, dpi=DPI)
            plt.close(fig)

        return fig, ax
    

    def calculate_fibre_volume_fraction(self, sub_fibre_params: np.ndarray) -> np.ndarray:
        '''
        Calculate the fibre volume fraction in each sub-RVE.

        For each sub-RVE, the fibre volume fraction is the division of the sub-RVE area by the total fibre area.
        The total fibre area is the sum of the areas of the fibres with diameter within the valid range.

        Parameters
        ----------
        sub_fibre_params : ndarray [n_rve, n_division, n_division, n_sub_fibre_max, n_fibre_param]
            Fibre parameters (y,x,d) of RVEs.
        
        Returns
        -------
        sub_vfs : ndarray [n_rve, n_division, n_division, 1]
            Fibre volume fraction in each sub-RVE.
        '''
        n_rve = sub_fibre_params.shape[0]
        n_division = sub_fibre_params.shape[1]   # do not use the default value of self.n_division, because this function may be used for other purposes
        
        sub_vfs = np.zeros((n_rve, n_division, n_division, 1))

        for i_rve in range(n_rve):
            for i_division in range(n_division):
                for j_division in range(n_division):
                
                    for i_fibre in range(self.n_sub_fibre_max):
                        
                        diameter = sub_fibre_params[i_rve, i_division, j_division, i_fibre, self.index_d]
                        
                        if (diameter < self.d_range_filter_sub[0] or diameter > self.d_range_filter_sub[1]):
                            continue
                    
                        sub_vfs[i_rve, i_division, j_division, 0] += 0.25 * np.pi * diameter**2

        sub_rve_area = self.dx_sub * self.dy_sub
        scaling_diameter = 1.0*self.n_division

        sub_vfs = sub_vfs / sub_rve_area / scaling_diameter**2

        return sub_vfs
