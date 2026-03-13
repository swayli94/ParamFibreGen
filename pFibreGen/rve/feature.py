'''
Class for feature extraction of the representative volume element (RVE).

Including the following features:

    1. Fibre number;
    2. Fibre volume fraction;
    3. Resin pocket number; -> TODO
    4. Resin pocket volume fraction; -> TODO
    5. random degree; -> TODO

'''

import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List
from scipy.spatial import Delaunay, KDTree

import torch
from pFibreGen.rve.basic import DPI


class RVE_Feature_2D():
    '''
    Class for feature extraction of the representative volume element (RVE).

    Features:

    1. Fibre volume fraction
    2. Resin pocket volume fraction
    
    Parameters
    ----------
    fibre_params : ndarray [n_rve, n_fibre_max, n_fibre_param]
        Fibre parameters (y, x, d) of the RVE.
    
    threshold : float, optional
        Threshold for determining significant areas (default is 0.003).
    
    img_size_scaled : Tuple[float, float], optional
        Scaled size of the image (default is (1, 1)).
        
    Attributes
    ----------
    n_rve : int
        Number of RVE samples.
    
    fibre_coords : ndarray
        Coordinates of the fibres.
        
    fibre_diameters : ndarray
        Diameters of the fibres.
        
    img_area_scaled : float
        Scaled area of the image.
        
    vf : ndarray
        Volume fraction of the fibres.
        
    tri_info : list
        List of Delaunay triangulation objects.
        
    rrp_areas : ndarray
        Array of resin-rich pocket areas.
        
    rrp_ratio : ndarray
        Ratio of resin-rich pocket areas to the image area.
    
    '''
    def __init__(self, fibre_params: np.ndarray, 
                d_range_filter: List[float] = [5.0, 15.0],
                threshold: float = 0.003, 
                img_size_scaled: Tuple[float, float] = (1, 1)) -> None:

        self.d_range_filter = d_range_filter
        self.threshold = threshold
        self.img_size_scaled = img_size_scaled
        self.img_area_scaled = img_size_scaled[0] * img_size_scaled[1]

        self.n_rve = fibre_params.shape[0]
        self.n_fibre_max = fibre_params.shape[1]
        self.n_fibre_param = fibre_params.shape[2]

        self.fibre_coords = fibre_params[:,:,0:2].copy()
        self.fibre_diameters = fibre_params[:,:,-1].copy()
        
        #* Features
        self.n_rve_fibres : List[int] = None    # Number of fibres in the RVEs
        self.vf : np.ndarray = None             # Volume fraction of the fibres in the RVEs
        self.tri_info : list = None             # Triangulation information
        self.rrp_areas : np.ndarray = None      # Resin-rich pocket areas
        self.rrp_ratio : np.ndarray = None      # Resin-rich pocket volume fraction

        if d_range_filter is not None:
            self.filter_fibre_by_nan_and_diameter()

    def filter_fibre_by_nan_and_diameter(self) -> None:
        '''
        Filter out the fibres with NaN values or diameters outside the range.
        '''
        #* Filter fibres out of the range of diameter
        fibre_coords = np.zeros((self.n_rve, self.n_fibre_max, 2))
        fibre_diameters = np.zeros((self.n_rve, self.n_fibre_max))
    
        self.n_rve_fibres = []

        for i_sample in range(self.n_rve):
            
            n_fibre = 0
            
            for i_fibre in range(self.n_fibre_max):
                
                if np.any(np.isnan(self.fibre_coords[i_sample, i_fibre])):
                    continue
                
                diameter = self.fibre_diameters[i_sample, i_fibre]
                
                if (diameter < self.d_range_filter[0] or diameter > self.d_range_filter[1]):
                    continue

                fibre_coords[i_sample, n_fibre, :] = self.fibre_coords[i_sample, i_fibre, :]
                fibre_diameters[i_sample, n_fibre] = diameter
                
                n_fibre += 1
                    
            self.n_rve_fibres.append(n_fibre)

        self.fibre_coords = fibre_coords
        self.fibre_diameters = fibre_diameters

    def calculate_vf(self) -> None:
        '''
        Calculate the fibre volume fraction
        '''
        radii = self.fibre_diameters / 2
        fibre_areas = np.pi * radii**2
        total_fibre_area = np.sum(fibre_areas, axis=1)

        # Calculate the volume fraction
        self.vf = total_fibre_area / self.img_area_scaled
        
    def summarize_diameters(self) -> np.ndarray:
        '''
        Collect the fibre diameter from all RVEs.
        
        Returns
        -------
        diameters : np.ndarray [n_unknown]
            Array of fibre diameters.
        '''
        diameters = np.ravel(self.fibre_diameters)  # [n_rve * n_fibre_max]
        diameters = diameters[diameters != 0]       # remove zeros in the array
        
        return diameters

