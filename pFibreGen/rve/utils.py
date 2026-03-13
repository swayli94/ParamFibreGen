'''

'''

import numpy as np
from typing import Tuple, List
import matplotlib.pyplot as plt

from pFibreGen.rve.basic import FONTSIZE, DPI
from pFibreGen.rve.parameterization import RVE_sub

from pFibreGen.rve.feature import RVE_Feature_2D
import torch
import os
import pandas as pd

def plot_rve_divisions(rve: RVE_sub,
            pred_sub_fibre_param: np.ndarray,
            real_sub_fibre_param: np.ndarray = None,
            fname_fig='sub-rve-fibres.png',
            filter=True):
    '''
    Plot the fibres in each division separately.
    
    Parameters
    ----------
    sub_fibre_param : ndarray [n_division, n_division, n_sub_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
    '''
    n_division = pred_sub_fibre_param.shape[0]

    if real_sub_fibre_param is not None:

        if filter:
            real_sub_fibre_param, real_sub_fibre_numbers = rve.filter_valid_fibres_in_sub_RVE(real_sub_fibre_param)
        else:
            real_sub_fibre_numbers = np.ones((n_division, n_division), dtype=int) * rve.n_sub_fibre_max

    if filter:
        pred_sub_fibre_param, pred_sub_fibre_numbers = rve.filter_valid_fibres_in_sub_RVE(pred_sub_fibre_param)
    else:
        pred_sub_fibre_numbers = np.ones((n_division, n_division), dtype=int) * rve.n_sub_fibre_max

    plt.figure(figsize=(16, 16))
    
    i_sub_rve = 0
    for j in range(n_division-1, -1, -1):
        for i in range(n_division):
            
            i_sub_rve += 1
            
            ax = plt.subplot(n_division, n_division, i_sub_rve)
            ax.set_aspect('equal', 'box')
            
            if real_sub_fibre_param is not None:

                for i_fibre in range(real_sub_fibre_numbers[i,j]):
                    
                    x = real_sub_fibre_param[i, j, i_fibre, rve.index_x]
                    y = real_sub_fibre_param[i, j, i_fibre, rve.index_y]
                    d = real_sub_fibre_param[i, j, i_fibre, rve.index_d]

                    circle = plt.Circle((x, y), d/2, fill=False, color='black', linewidth=1.0)
                    ax.add_artist(circle)

                    ax.text(x, y, '%d'%(i_fibre), verticalalignment='center', 
                                horizontalalignment='center', fontsize=10, color='black')

            for i_fibre in range(pred_sub_fibre_numbers[i,j]):

                x = pred_sub_fibre_param[i, j, i_fibre, rve.index_x]
                y = pred_sub_fibre_param[i, j, i_fibre, rve.index_y]
                d = pred_sub_fibre_param[i, j, i_fibre, rve.index_d]

                circle = plt.Circle((x, y), d/2, fill=False, color='green', linewidth=0.5)
                ax.add_artist(circle)

                ax.text(x, y, '%d'%(i_fibre), verticalalignment='center', 
                            horizontalalignment='center', fontsize=10, color='green')

    if isinstance(fname_fig, str):
        plt.savefig(fname_fig, dpi=DPI)
        plt.close()

def plot_rve(rve: RVE_sub, 
            pred_sub_fibre_param: np.ndarray,
            real_sub_fibre_param: np.ndarray,
            fname_fig='rve-fibres.png',
            filter=True):
    '''
    Plot the fibres in a RVE.
    
    Parameters
    ----------
    sub_fibre_param : ndarray [n_division, n_division, n_sub_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
    '''
    pred_rve_params_np = rve.assemble_sub_to_complete_RVEs_numpy(pred_sub_fibre_param[None,...])
    real_rve_params_np = rve.assemble_sub_to_complete_RVEs_numpy(real_sub_fibre_param[None,...])

    if filter:
        real_rve_params_np, real_fibre_number = rve.filter_valid_fibres_in_one_RVE(real_rve_params_np[0])
        pred_rve_params_np, pred_fibre_number = rve.filter_valid_fibres_in_one_RVE(pred_rve_params_np[0])
    else:
        real_rve_params_np = real_rve_params_np[0]
        pred_rve_params_np = pred_rve_params_np[0]
        real_fibre_number = real_sub_fibre_param.shape[0]
        pred_fibre_number = pred_sub_fibre_param.shape[0]

    fig, ax = plt.subplots(1, 1)

    x_max = rve.width_x*rve.rve_scale
    y_max = rve.width_y*rve.rve_scale
    wid_ghost = rve.width_ghost_domain*rve.rve_scale

    ax.set_xlim(-wid_ghost, x_max+wid_ghost)
    ax.set_ylim(-wid_ghost, y_max+wid_ghost)
    ax.set_aspect('equal', 'box')
    ax.axis('off')

    plt.title('# fibres count: %d (%d)'%(real_fibre_number, pred_fibre_number), fontsize=FONTSIZE)

    square = plt.Rectangle((0, 0), x_max, y_max, fill=True, 
                        edgecolor='black', facecolor='grey', alpha=0.2, linewidth=1.0)

    ax.add_patch(square)

    for i_fibre in range(real_fibre_number):
        
        x0 = real_rve_params_np[i_fibre, rve.index_x] * rve.rve_scale
        y0 = real_rve_params_np[i_fibre, rve.index_y] * rve.rve_scale
        dd = real_rve_params_np[i_fibre, rve.index_d] * rve.rve_scale
        
        circle = plt.Circle((x0, y0), dd/2, color='k', fill=False, alpha=1.0, linewidth=2.0)
        ax.add_artist(circle)

        ax.text(x0, y0, '%d'%(i_fibre), verticalalignment='center', 
                    horizontalalignment='center', fontsize=5, color='black')

    for i_fibre in range(pred_fibre_number):
        
        x0 = pred_rve_params_np[i_fibre, rve.index_x] * rve.rve_scale
        y0 = pred_rve_params_np[i_fibre, rve.index_y] * rve.rve_scale
        dd = pred_rve_params_np[i_fibre, rve.index_d] * rve.rve_scale
        
        circle = plt.Circle((x0, y0), dd/2, color='g', fill=True, alpha=0.2, linewidth=1.0)
        ax.add_artist(circle)

        ax.text(x0, y0, '%d'%(i_fibre), verticalalignment='center', 
                    horizontalalignment='center', fontsize=5, color='green')

    if isinstance(fname_fig, str):
        plt.savefig(fname_fig, dpi=DPI)
        plt.close()

def plot_generated_rve(rve: RVE_sub, 
            sub_fibre_param: np.ndarray,
            fname_fig='rve-fibres.png',
            filter=True):
    '''
    Plot the fibres in a RVE.
    
    Parameters
    ----------
    sub_fibre_param : ndarray [n_division, n_division, n_sub_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).
    '''
    sub_fibre_param = rve.assemble_sub_to_complete_RVEs_numpy(sub_fibre_param[None,...])

    if filter:
        sub_fibre_param, fibre_number = rve.filter_valid_fibres_in_one_RVE(sub_fibre_param[0])
    else:
        sub_fibre_param = sub_fibre_param[0]

    fig, ax = plt.subplots(1, 1)

    x_max = rve.width_x*rve.rve_scale
    y_max = rve.width_y*rve.rve_scale
    wid_ghost = rve.width_ghost_domain*rve.rve_scale

    ax.set_xlim(-wid_ghost, x_max+wid_ghost)
    ax.set_ylim(-wid_ghost, y_max+wid_ghost)
    ax.set_aspect('equal', 'box')
    ax.axis('off')

    plt.title('# fibres count: %d (generated)'%(fibre_number), fontsize=FONTSIZE)

    square = plt.Rectangle((0, 0), x_max, y_max, fill=True, 
                        edgecolor='black', facecolor='grey', alpha=0.2, linewidth=1.0)

    ax.add_patch(square)

    for i_fibre in range(fibre_number): 
        
        x0 = sub_fibre_param[i_fibre, rve.index_x] * rve.rve_scale
        y0 = sub_fibre_param[i_fibre, rve.index_y] * rve.rve_scale
        dd = sub_fibre_param[i_fibre, rve.index_d] * rve.rve_scale
        
        circle = plt.Circle((x0, y0), dd/2, color='k', fill=False, alpha=1.0, linewidth=2.0)
        ax.add_artist(circle)

        ax.text(x0, y0, '%d'%(i_fibre), verticalalignment='center', 
                    horizontalalignment='center', fontsize=5, color='black')

    if isinstance(fname_fig, str):
        plt.savefig(fname_fig, dpi=DPI)
        plt.close()

def plot_generated_rves(
        rve: RVE_sub, 
        generated_sub_fibre_params: np.ndarray,
        fname_fig: str = 'generated_rves.png',
        filter=True) -> None:
    '''
    Plot sub-conditions of RVEs.
    
    Parameters
    ----------
    generated_sub_fibre_params : ndarray [n_sample, n_division, n_division, n_sub_fibre_max, n_fibre_param]
        Fibre parameters (y,x,d) of RVEs, the local parametric coordinates are in the range of [0,1).

    fname_fig : str, optional
        File name of the figure.
    '''
    n_samples = generated_sub_fibre_params.shape[0]
    n_fig = int(np.sqrt(n_samples))
    fig = plt.figure(figsize=(8*n_fig, 8*n_fig))

    generated_fibre_params = rve.assemble_sub_to_complete_RVEs_numpy(generated_sub_fibre_params)
    
    for i in range(n_samples):

        ax = fig.add_subplot(n_fig, n_fig, i+1)

        if filter:
            generated_fibre_param, fibre_number = rve.filter_valid_fibres_in_one_RVE(generated_fibre_params[i])
        else:
            generated_fibre_param = generated_fibre_params[i]

        x_max = rve.width_x*rve.rve_scale
        y_max = rve.width_y*rve.rve_scale
        wid_ghost = rve.width_ghost_domain*rve.rve_scale

        ax.set_xlim(-wid_ghost, x_max+wid_ghost)
        ax.set_ylim(-wid_ghost, y_max+wid_ghost)
        ax.set_aspect('equal', 'box')
        ax.axis('off')

        plt.title('# fibres count: %d (generated)'%(fibre_number), fontsize=FONTSIZE)

        square = plt.Rectangle((0, 0), x_max, y_max, fill=True, 
                            edgecolor='black', facecolor='grey', alpha=0.2, linewidth=1.0)

        ax.add_patch(square)

        for i_fibre in range(fibre_number): 
            
            x0 = generated_fibre_param[i_fibre, rve.index_x] * rve.rve_scale
            y0 = generated_fibre_param[i_fibre, rve.index_y] * rve.rve_scale
            dd = generated_fibre_param[i_fibre, rve.index_d] * rve.rve_scale
            
            circle = plt.Circle((x0, y0), dd/2, color='k', fill=False, alpha=1.0, linewidth=2.0)
            ax.add_artist(circle)

            ax.text(x0, y0, '%d'%(i_fibre), verticalalignment='center', 
                        horizontalalignment='center', fontsize=10, color='black')

        ax.set_title(f'Generated RVE {i+1}; fibres count: {fibre_number}')

    plt.tight_layout()
    plt.savefig(fname_fig)
    plt.close()

from pFibreGen.model.loss import Loss_RVE

def plot_generated_rves_with_overlaping(
        rve: RVE_sub, 
        generated_sub_fibre_params: torch.Tensor,
        pM,
        fname_fig: str='rve-ghost-fibres',
        fname_overlap: str='overlap-fibres.dat'
        ) -> None:

        # Add an axis for sub-fibres [batch_size, n_division, n_division, 1, n_parameter]
        xs_recon = generated_sub_fibre_params.unsqueeze(3)
        x_assemble = rve.assemble_sub_to_complete_RVEs_torch(xs_recon)
        
        results = Loss_RVE.loss_rve_overlap(rve, x_assemble, 
                is_fixed_diameter=pM('is_fixed_diameter'),
                critical_distance_between_fibres=pM('critical_distance_between_fibres'))
        
        rve_fibre_params = results['rve_fibre_params']
        diameter = rve_fibre_params[..., rve.index_d]
        valid_fibres = (diameter > rve.d_range_filter[0]) & (diameter < rve.d_range_filter[1])
        rve_fibre_numbers = np.sum(valid_fibres, axis=-1)  # Sum along last axis
        ghost_fibre_params = results['ghost_fibre_params_tensor'].cpu().detach().numpy()
        ghost_fibre_numbers = results['ghost_fibre_numbers']
        fibre_overlap_rve = results['fibre_overlap_rve_tensor'].cpu().detach().numpy()
        fibre_overlap_ghost = results['fibre_overlap_ghost_tensor'].cpu().detach().numpy()
        
        rve.plot_rve_with_overlap(
                rve_fibre_params, ghost_fibre_params, 
                rve_fibre_numbers, ghost_fibre_numbers,
                fibre_overlap_rve, fibre_overlap_ghost,
                fname_fig=fname_fig, 
                fname_overlap=fname_overlap,
                info=True)
            
def process_rve(rve, generated_samples_np):
    """
    Process RVE diffusion parameters and ghost fibres.

    Args:
        rve: The RVE object with necessary methods.
        generated_samples_np (torch.Tensor): Reconstructed samples.

    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            - assem_rve_params_np: Assembled RVE parameters as numpy array.
            - ghost_fibre_params: Ghost fibre parameters as numpy array.
    """
    assem_rve_params_np = rve.assemble_sub_to_complete_RVEs_numpy(generated_samples_np)

    ghost_fibre_numbers, ghost_fibre_indexes, ghost_fibres_displacements = \
        rve.get_ghost_fibres(assem_rve_params_np)

    rve_fibre_params_tensor = torch.from_numpy(assem_rve_params_np)

    ghost_fibre_params_tensor = rve.assemble_ghost_fibres(
        rve_fibre_params_tensor, 
        ghost_fibre_numbers, ghost_fibre_indexes, ghost_fibres_displacements)

    ghost_fibre_params = ghost_fibre_params_tensor.cpu().detach().numpy()
    
    return assem_rve_params_np, ghost_fibre_params
        

def count_fibre_occurrences(fibre_numbers: List[int]) -> dict:
    # Dictionary to store the number of occurrences of each unique number
    fibre_occurrences = {}
    
    # Iterate over the list to populate the dictionary
    for index, number in enumerate(fibre_numbers):
        if number in fibre_occurrences:
            fibre_occurrences[number]["count"] += 1
            fibre_occurrences[number]["indices"].append(index)
        else:
            fibre_occurrences[number] = {"count": 1, "indices": [index]}
    
    return fibre_occurrences

def save_fibre_occurrences_to_excel(fibre_occurrences, file_name="fibre_occurrences.xlsx"):
    # Prepare data for saving to Excel
    data = []
    for fibre_num, details in fibre_occurrences.items():
        data.append({
            "Fibre number": fibre_num,
            "Count": details["count"],
            "Indices": ', '.join(map(str, details["indices"]))
        })

    # Convert to DataFrame
    df = pd.DataFrame(data)

    # Save to Excel
    df.to_excel(file_name, index=False)

def plot_comparison_of_n_fibre_vf_statics(
        fibre_params: np.ndarray, d_range_filter: List[float],
        fname_fig: str) -> None:
    '''
    Plot the comparison of fibre numbers and fibre volume fraction (Vf) of RVEs.
    '''
    # Calculate the statics of the generated RVEs

    rve_feature = RVE_Feature_2D(fibre_params, 
                                d_range_filter=d_range_filter,
                                threshold=0.003, img_size_scaled=(1, 1))
    
    rve_feature.calculate_vf()

    rve_n_fibre = rve_feature.n_rve_fibres
    rve_diameter = rve_feature.summarize_diameters()
    rve_vf = rve_feature.vf

    # Load data from the CSV file
    path = os.path.join('examples', '2-rve-features')
    
    real_rve_n_fibre = np.load(os.path.join(path, 'rve_n_fibre.npy'))
    real_rve_diameter = np.load(os.path.join(path, 'rve_diameter.npy')) / 128.0
    real_rve_vf = np.load(os.path.join(path, 'rve_vf.npy'))
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.hist(real_rve_n_fibre, bins=30, color='b', alpha=0.7, edgecolor='k', label='Real', density=True)
    plt.hist(rve_n_fibre,      bins=30, color='g', alpha=0.7, edgecolor='k', label='Generated', density=True)
    plt.legend()
    plt.xlabel('Fibre Number')
    plt.ylabel('Probability Density')
    plt.title('Fibre Number Distribution')
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.hist(real_rve_diameter, bins=30, color='b', alpha=0.7, edgecolor='k', label='Real', density=True)
    plt.hist(rve_diameter,      bins=30, color='g', alpha=0.7, edgecolor='k', label='Generated', density=True)
    plt.xlabel('Fibre Diameter')
    plt.ylabel('Frequency')
    plt.title('Fibre Diameter Distribution')
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.hist(real_rve_vf, bins=30, color='b', alpha=0.7, edgecolor='k', label='Real', density=True)
    plt.hist(rve_vf,      bins=30, color='g', alpha=0.7, edgecolor='k', label='Generated', density=True)
    plt.legend()
    plt.xlabel('Fibre Volume Fraction')
    plt.ylabel('Probability Density')
    plt.title('Fibre Volume Fraction Distribution')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(fname_fig)
    plt.close()