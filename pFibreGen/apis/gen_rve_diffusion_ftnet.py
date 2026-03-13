'''
Diffusion model for RVE fibre parameters in sub-RVEs.
'''
import os
import sys


current_file = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file)
path0 = os.path.dirname(os.path.dirname(current_dir))

import time
import shutil
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from typing import List

from pFibreGen.model.basic import Parameters, init_log, log, loss_history, get_lr, create_tensor
from pFibreGen.model.preparation import DataProcessing_RVE_sub
from pFibreGen.model.diffusion_ftnet import RVE_Diffusion, RVE_FTNet

from pFibreGen.rve.parameterization import RVE_sub
# from pFibreGen.rve.utils import plot_generated_rves, process_rve, plot_comparison_of_n_fibre_vf_statics
from pFibreGen.rve.utils import plot_generated_rves_with_overlaping, plot_comparison_of_n_fibre_vf_statics
from pFibreGen.rve.utils import process_rve

ONLY_EVAL = True
ONLY_PLOT = False


def DiffFT_generate(load_diffusion_model='old-diffusion-model.pth', 
                    load_ftnet_model='old-ftnet-model.pth',
                    fname_params=None,
                    gpu_id=0,
                    add_fine_tune=True,
                    results_folder=None) -> None:
    
    #* ==================================================================================
    #* Parameters

    model_name = "RVE-Diffusion-FTnet"
    fname_load_rve = os.path.join(path0+'/data', 'rve-fibre-params-5830.npy')

    DEVICE = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')

    #* ==================================================================================
    #* Preparation
    if True:
        
        if fname_params is None:
            fname_params = 'gen_parameters.json'
            fname_params = os.path.join(path0+'/pFibreGen', fname_params)
        
        pM = Parameters(fname_params, model_name)
        pM.set_value('n_sub_fibre_max', 1)

        pF = Parameters(fname_params, "FibreInformation")
        
        if results_folder is None:
            path = os.path.join(path0, 'results-%d'%(pM('test_run')))
        else:
            path = os.path.join(path0, results_folder)
        
        fname_log  = path+'/'+model_name+'.log'

        #* Folder setup
        os.makedirs(path, exist_ok=True)
        os.makedirs(path+'/img', exist_ok=True)
        shutil.copy(fname_params, path)
        
        init_log(path, fname=fname_log)

        log(' ', prefix='> ', fname=fname_log)
        log('Result folder = '+path, prefix='> ', fname=fname_log)
        
        #* Data preparation
        rve = RVE_sub(fname_load_rve, 
                    d_range_filter=pM('d_range_filter'),
                    n_fibre_max=pM('n_fibre_max'),
                    n_sub_fibre_max=pM('n_sub_fibre_max'), 
                    n_division=pM('n_division'),
                    warning=False)
        
        Dp = DataProcessing_RVE_sub(pM, rve, fname_log)
        
        #* Model Setup
        
        min_params = np.zeros(3)
        max_params = np.array([1.0, 1.0, rve.d_range_filter_sub[1]])
        
        min_params = create_tensor(min_params, gpu_id=gpu_id, requires_grad=False)
        max_params = create_tensor(max_params, gpu_id=gpu_id, requires_grad=False)
        
        net_diffusion = RVE_Diffusion(
                                        n_division=pM('n_division'),
                                        n_parameter=pM('n_fibre_params'),
                                        hidden_dims=pM('hidden_dims_diffusion'),  # Symmetric architecture
                                        time_embedding_dim=pM('time_embedding_dim'),
                                        kernel_size=pM('kernel_size'),
                                        norm=pM('norm'),
                                        activation=nn.LeakyReLU,
                                        beta_min=pM('beta_min'),
                                        beta_max=pM('beta_max'),
                                        n_timesteps=pM('n_timesteps'),
                                        device=DEVICE,
                                        min_params=min_params,
                                        max_params=max_params,
                                        standardization=pM('standardization')
                                    )
        
        net_ftnet = RVE_FTNet(
                                    pModel=pM, pFibre=pF, rve=rve,
                                    n_division=pM('n_division'),
                                    n_parameter=pM('n_fibre_params'),
                                    ftnet_hidden_dims=pM('hidden_dims_ftnet'),
                                    ftnet_layer_number=pM('layer_number_ftnet'),
                                    add_residual=pM('add_residual'),
                                    min_features=min_params,
                                    max_features=max_params,
                                    standardization=pM('standardization')
                                )

        if torch.cuda.is_available():
            net_diffusion = net_diffusion.to(DEVICE)
            net_ftnet = net_ftnet.to(DEVICE)

        fname_diffusion_model = os.path.join(path, load_diffusion_model)
        if os.path.exists(fname_diffusion_model):
            net_diffusion.load_state_dict(torch.load(fname_diffusion_model))
            # net_diffusion.load_state_dict(torch.load(fname_diffusion_model, map_location='cuda:0'))
            log('Loaded diffusion model from '+fname_diffusion_model, fname=fname_log)
        else:
            log('No diffusion model found', fname=fname_log)
        
        fname_ftnet_model = os.path.join(path, load_ftnet_model)
        if os.path.exists(fname_ftnet_model):
            net_ftnet.load_state_dict(torch.load(fname_ftnet_model))
            # net_ftnet.load_state_dict(torch.load(fname_ftnet_model, map_location='cuda:0'))
            log('Loaded FTnet model from '+fname_ftnet_model, fname=fname_log)
                
    #* ==================================================================================
    #* Model generation
    if True:
                
        # Set model to evaluation mode
        net_diffusion.eval()
        net_ftnet.eval()
        with torch.no_grad():
            diffusion_samples = net_diffusion.sample(pM('n_generate'))
            ftnet_samples = net_ftnet(diffusion_samples)
        
        n_generate_fig = pM('n_generate_fig')
        plot_generated_rves_with_overlaping(
                                            rve,
                                            diffusion_samples.detach()[:n_generate_fig],
                                            pM,
                                            fname_fig=os.path.join(path,'img/rve-diffusion-ghost-fibres'),
                                            fname_overlap=os.path.join(path,'img/overlap-diffusion-fibres.dat')
                                            )
        
        plot_generated_rves_with_overlaping(
                                            rve,
                                            ftnet_samples.detach()[:n_generate_fig],
                                            pM,
                                            fname_fig=os.path.join(path,'img/rve-ftnet-ghost-fibres'),
                                            fname_overlap=os.path.join(path,'img/overlap-ftnet-fibres.dat')
                                            )
        
        xs_ftnet_recon_np = ftnet_samples.detach().cpu().numpy()
        xs_ftnet_recon_np = xs_ftnet_recon_np[:, :, :, None, :]
        assem_rve_params_ftnet_np = rve.assemble_sub_to_complete_RVEs_numpy(xs_ftnet_recon_np)
        
        #* Fine tune
        if add_fine_tune:
            results = net_ftnet.fine_tune_by_overlap(
                rve, ftnet_samples,
                num_steps=pM('num_steps_fine_tune'),
                learning_rate=pM('lr_fine_tune'),
                is_fixed_diameter=pM('is_fixed_diameter'),
                critical_distance_between_fibres=pM('critical_distance_between_fibres'),
                diameter_scaler=pM('diameter_scaler'),
                step_size=pM('step_size_fine_tune'),
                early_stop_threshold=pM('early_stop_threshold'),
                min_delta=pM('min_delta')
            )
        
            fine_tune_log = results['fine_tune_log']
            for text in fine_tune_log:
                log(text, prefix='> ', fname=fname_log)
            
            rve_fibre_params = results['x_assemble_np']
            diameter = rve_fibre_params[..., rve.index_d]
            valid_fibres = (diameter > rve.d_range_filter[0]) & (diameter < rve.d_range_filter[1])
            rve_fibre_numbers = np.sum(valid_fibres, axis=-1)  # Sum along last axis
            ghost_fibre_params = results['ghost_fibre_params_tensor'].cpu().detach().numpy()
            ghost_fibre_numbers = results['ghost_fibre_numbers']
            fibre_overlap_rve = results['fibre_overlap_rve_tensor'].cpu().detach().numpy()
            fibre_overlap_ghost = results['fibre_overlap_ghost_tensor'].cpu().detach().numpy()
            
            rve.plot_rve_with_overlap(
                    rve_fibre_params[:n_generate_fig], ghost_fibre_params[:n_generate_fig], 
                    rve_fibre_numbers[:n_generate_fig], ghost_fibre_numbers[:n_generate_fig],
                    fibre_overlap_rve[:n_generate_fig], fibre_overlap_ghost[:n_generate_fig],
                    fname_fig=os.path.join(path,'img/rve-tuned-ghost-fibres'), 
                    fname_overlap=os.path.join(path,'img/overlap-tuned-fibres.dat'),
                    info=True)
        
        else:   
            rve_fibre_params = assem_rve_params_ftnet_np
            fibre_diameter = rve_fibre_params[..., rve.index_d]
            valid_fibres = (fibre_diameter > rve.d_range_filter[0]) & (fibre_diameter < rve.d_range_filter[1])
            rve_fibre_numbers = np.sum(valid_fibres, axis=-1)  # Sum along last axis

        np.save(os.path.join(path, 'generated_rve_fibre_params.npy'), rve_fibre_params)
        np.save(path+'/generated_fibres_num.npy', rve_fibre_numbers)
        
        # plot_comparison_of_n_fibre_vf_statics(
        #     rve_fibre_params, d_range_filter=rve.d_range_filter, 
        #     fname_fig=os.path.join(path, 'img', 'rve_n_fibre_vf_distribution.png'))

if __name__ == '__main__':
    
    load_diffusion_model='results-14-diffusion-model.pth' 
    load_ftnet_model='results-14-ftnet-model.pth'
    fname_params='gen_parameters.json'
    gpu_id=0
    add_fine_tune = True # True or False
    
    if ONLY_PLOT:
        
        pM = Parameters('parameters.json', 'RVE-Diffusion-FTnet')

        path = os.path.join(path0, 'results-%d'%(pM('test_run')))
        
        rve_fibre_params = np.load(os.path.join(path, 'generated_rve_fibre_params.npy'))
        
        plot_comparison_of_n_fibre_vf_statics(
            rve_fibre_params, d_range_filter=np.array(pM('d_range_filter'))/128.0, 
            fname_fig=os.path.join(path, 'img', 'rve_n_fibre_vf_distribution.png'))
        
    else:
    
        DiffFT_generate(
            load_diffusion_model=load_diffusion_model,
            load_ftnet_model=load_ftnet_model,
            fname_params=fname_params,
            gpu_id=gpu_id,
            add_fine_tune=add_fine_tune)
