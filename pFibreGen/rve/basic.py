'''
Basic functions for the parameterization of the RVEs.

Some constants are defined here, and some basic functions are implemented here.

'''
import numpy as np

from typing import Tuple


def load_rve_fibre_params(fname_image: str = None, fname_params: str = None) -> Tuple[np.ndarray, np.ndarray]:
    '''
    Load the image and fibre data from the given file names.

    Parameters
    ----------
    fname_image : str
        File name of the image data of RVEs.
        
    fname_params : str
        File name of the fibre parameters in the RVEs.

    Returns
    -------
    image_grey : ndarray [n_rve, n_px, n_py]
        Image data of RVEs. 
        
    fibre_parameter : ndarray [n_rve, n_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs.
        
    Note
    ------
    The image data is a 3D array, where the first dimension is the index of the image, and the second and third dimensions are the pixel coordinates.
    The fibre parameter data is a 3D array, where the first dimension is the index of the image, the second dimension is the index of the fibre, and the third dimension is the fibre parameter.
    The fibre parameter is a 1D array with the following elements: [y, x, d], where y and x are the coordinates of the fibre center, and d is the diameter of the fibre.
    '''
    if isinstance(fname_image,  str):
        image_grey      = np.load(fname_image,  allow_pickle=False)  # [n_rve, n_px, n_py]
    else:
        image_grey = None
        
    if isinstance(fname_params, str):
        fibre_parameter = np.load(fname_params, allow_pickle=False)  # [n_rve, n_fibre_max, n_fibre_param]
    else:
        fibre_parameter = None
    
    return image_grey, fibre_parameter

def remove_nan_fibre_params(fibre_param_rve: np.ndarray) -> np.ndarray:
    '''
    Remove the rows with NaN values from the fibre parameters.

    Parameters
    ----------
    fibre_param_rve : ndarray [n_fibre_max, n_fibre_param]
        Fibre parameters of one RVE.

    Returns
    -------
    clean_fibre_param_rve : ndarray [n_fibre, n_fibre_param]
        Cleaned fibre parameters of the RVE.
    '''
    clean_fibre_param_rve = fibre_param_rve[~np.isnan(fibre_param_rve).any(axis=1)]
    
    return clean_fibre_param_rve


#* Constants for plotting

DPI = 100
LINEWIDTH = 2
FONTSIZE = 18
FONTWEIGHT = 'normal' # 'normal' or 'bold'


