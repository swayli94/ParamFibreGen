'''
Diffusion model for RVE fibre parameters in sub-RVEs.
'''
import os
import sys
sys.path.append('.')
path0 = os.path.dirname(sys.argv[0])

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
from pFibreGen.rve.utils import plot_generated_rves, process_rve, plot_comparison_of_n_fibre_vf_statics

ONLY_EVAL = False
ONLY_PLOT = False


def train_diffusion_ftnet(gpu_id: int, fname_params: str=None, fname_load_rve: str=None) -> None:
    
    #* ==================================================================================
    #* Parameters

    model_name = 'RVE-Diffusion-FTnet'
    if fname_load_rve is None:
        fname_load_rve = os.path.join(path0+'/data', 'rve-fibre-params-5830.npy')

    DEVICE = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    
    if DEVICE.type == 'cpu':
        print("Warning: Running on CPU, this may be slow for large models.")
    
    #* ==================================================================================
    #* Preparation
    if True:
        
        #* File names
        if fname_params is None:
            fname_params = 'parameters.json'
            fname_params = os.path.join(path0+'/pFibreGen', fname_params)
        
        pM = Parameters(fname_params, model_name)
        pM.set_value('n_sub_fibre_max', 1)
        
        pF = Parameters(fname_params, "FibreInformation")
        
        path = os.path.join(path0, 'results-%d'%(pM('test_run')))
        
        fname_loss = path+'/loss-history.dat'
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

        loader = Dp.prepare_data(specified_sample_indices=[0, 1], shuffle=False, gpu_id=gpu_id)
        
        if pM('max_test') > 0:
            test_xs = Dp.test_fibre_params_tensor   # [n_test, n_division, n_division, n_sub_fibre_max, n_fibre_param]
            test_xs = test_xs[:,:,:,0,:]
            batch_test_size = test_xs.shape[0]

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

        fname_diffusion_model = os.path.join(path, 'old-diffusion-model.pth')
        if os.path.exists(fname_diffusion_model):
            net_diffusion.load_state_dict(torch.load(fname_diffusion_model))
            # net_diffusion.load_state_dict(torch.load(fname_diffusion_model, map_location='cuda:0'))
            log('Loaded diffusion model from '+fname_diffusion_model, fname=fname_log)
        
        fname_ftnet_model = os.path.join(path, 'old-ftnet-model.pth')
        if os.path.exists(fname_ftnet_model):
            net_ftnet.load_state_dict(torch.load(fname_ftnet_model))
            # net_ftnet.load_state_dict(torch.load(fname_ftnet_model, map_location='cuda:0'))
            log('Loaded FTnet model from '+fname_ftnet_model, fname=fname_log)
                
        #* Optimizer
        diffusion_optimizer = torch.optim.Adam(net_diffusion.parameters(), lr=pM('lr_diffusion'), betas=(pM('b1'), pM('b2')))
        lr_diffusion_scheduler = torch.optim.lr_scheduler.StepLR(diffusion_optimizer, gamma=0.8, step_size=pM('step_size'))
        
        ftnet_optimizer = torch.optim.Adam(net_ftnet.parameters(), lr=pM('lr_ftnet'), betas=(pM('b1'), pM('b2')))
        lr_ftnet_scheduler = torch.optim.lr_scheduler.StepLR(ftnet_optimizer, gamma=0.8, step_size=pM('step_size'))
        
    #* ==================================================================================
    #* Model training
    if True:
        
        log('Model training: GPU ID = %d'%(gpu_id), fname=fname_log)

        t0 = time.perf_counter()
        info = {}
        
        batch_size = pM('batch_size')
        
        loss_diffusion = torch.tensor(+999999999)
        loss_valid = 1e6
        USE_DIFF_SAMPLE = False
        USE_PHYSICS_LOSS = False
        all_diff_samples = None
        
        #* Model training
        for epoch in range(pM('n_epochs')):
                
            info['epoch']    = epoch
            info['loss-diffusion'] = []
            info['loss-ftnet-recon'] = []
            info['loss-ftnet-diameter'] = []
            info['loss-overlap-rve'] = []
            info['loss-overlap-ghost'] = []

            prefix='> '
            
            # USE_PHYSICS_LOSS = False
            # USE_DIFF_SAMPLE = False
            
            if loss_diffusion.item() <= pM('diffusion_threshold') and pM('r_diffusion_sample')>0 and (epoch+1)%pM('diffusion_sample_gap')==0:
                net_diffusion.eval()
                with torch.no_grad():  # disable gradients
                    total_sample_size = int(len(loader.dataset) * pM('r_diffusion_sample'))
                    all_diff_samples = net_diffusion.sample(total_sample_size)
                net_diffusion.train()
            
            if loss_valid <= pM('cri_loss_physics_activation'):
                USE_PHYSICS_LOSS = True
            else:
                USE_PHYSICS_LOSS = False
                
            for _, (xs, _, _) in enumerate(loader):
                
                '''
                xs [batch_size, n_division, n_division, n_sub_fibre_max, 3]
                '''
                xs = xs[:,:,:,0,:]  # [batch_size, n_division, n_division, 3]
                batch_size = xs.shape[0]
                
                # --- Unified Forward Pass ---
                if not ONLY_EVAL:
                    diffusion_optimizer.zero_grad()
                    ftnet_optimizer.zero_grad()
                
                # 1. Compute diffusion loss
                loss_diffusion = net_diffusion.compute_loss(xs)
                
                # 2. Prepare FTNet input
                ftnet_xs_noise = net_ftnet.add_noise(xs.clone(), noise_factor_list=pM('noise_factor_schedule'))
                ftnet_xs = xs.clone()
                if all_diff_samples is not None:
                    USE_DIFF_SAMPLE = True
                    sample_size = int(batch_size * pM('r_diffusion_sample'))
                    rand_idx = torch.randint(0, total_sample_size, (sample_size,))
                    diff_sample = all_diff_samples[rand_idx].to(xs.device)
                    
                    ftnet_xs_noise = torch.cat([ftnet_xs_noise, diff_sample], dim=0)
                    ftnet_xs = torch.cat([ftnet_xs, diff_sample], dim=0)
                    
                    perm = torch.randperm(ftnet_xs_noise.size(0)) # Shuffling the order
                    ftnet_xs_noise = ftnet_xs_noise[perm]
                    ftnet_xs = ftnet_xs[perm]
                    
                # 3. Compute FTNet loss
                ftnet_xs_recon = net_ftnet(ftnet_xs_noise)
                loss_ftnet_recon = net_ftnet.compute_loss(ftnet_xs, ftnet_xs_recon)
                
                # 4. Physics loss (if enabled)
                # if loss_ftnet_recon.item() < pM('cri_loss_physics_activation'):
                #     USE_PHYSICS_LOSS = True
                    
                if USE_PHYSICS_LOSS:
                    results = net_ftnet.physics_loss(xs_recon=ftnet_xs_recon,
                                                     has_dia_loss=True, 
                                                     has_overlap_loss=True,
                                                     is_fixed_diameter=pM('is_fixed_diameter'), 
                                                     critical_distance_between_fibres=pM('critical_distance_between_fibres'))
                    
                    info['loss-ftnet-diameter'].append(results['loss_fibre_dia'].item())
                    info['loss-overlap-rve'].append(results['loss_overlap_rve'].item())
                    info['loss-overlap-ghost'].append(results['loss_overlap_ghost'].item())
                    
                    loss_ftnet = loss_ftnet_recon * pM('r_reconstruction') + results['loss_physics']
                else:
                    loss_ftnet = loss_ftnet_recon * pM('r_reconstruction')
                    
                info['loss-diffusion'].append(loss_diffusion.item())
                info['loss-ftnet-recon'].append(loss_ftnet_recon.item())
                
                # --- Combined Backward Pass ---
                if not ONLY_EVAL:
                    total_loss = loss_diffusion + loss_ftnet
                    total_loss.backward()
                    
                    # Separate optimizer steps
                    diffusion_optimizer.step()
                    ftnet_optimizer.step()

            info['loss-diffusion'] = np.mean(info['loss-diffusion'])
            info['loss-ftnet-recon'] = np.mean(info['loss-ftnet-recon']) 
            info['loss-ftnet-diameter'] = (
                                np.mean(info['loss-ftnet-diameter']) 
                                if (USE_PHYSICS_LOSS and len(info['loss-ftnet-diameter']) > 0)
                                else 0.0
                                )
            info['loss-overlap-rve'] = (
                                np.mean(info['loss-overlap-rve']) 
                                if (USE_PHYSICS_LOSS and len(info['loss-overlap-rve']) > 0)
                                else 0.0
                                )
            info['loss-overlap-ghost'] = (
                                np.mean(info['loss-overlap-ghost']) 
                                if (USE_PHYSICS_LOSS and len(info['loss-overlap-ghost']) > 0)
                                else 0.0
                                )

            info['USE_DIFF_SAMPLE'] = USE_DIFF_SAMPLE
            info['USE_PHYSICS_LOSS'] = USE_PHYSICS_LOSS
            loss_valid = info['loss-ftnet-recon']
            
            #* --------------------------------------------------
            #* Test set
            TEST = False
            if epoch%pM('n_fig')==0 or epoch==pM('n_epochs')-1:
                prefix='= '
                if pM('max_test') > 0:
                    TEST = True
                    
                    with torch.no_grad():
                        loss_test_diffusion = net_diffusion.compute_loss(test_xs)
                        info['loss-test-diffusion'] = loss_test_diffusion.item()
                        
                        test_xs_recon_ftnet = net_ftnet(test_xs)
                        loss_test_ftnet = net_ftnet.compute_loss(test_xs, test_xs_recon_ftnet)
                        results = net_ftnet.physics_loss(xs_recon=test_xs_recon_ftnet,
                                                        has_dia_loss=True, 
                                                        has_overlap_loss=True,
                                                        is_fixed_diameter=pM('is_fixed_diameter'), 
                                                        critical_distance_between_fibres=pM('critical_distance_between_fibres'))
                    
                        info['loss-test-ftnet'] = loss_test_ftnet.item()
                        info['loss-test-ftnet-diameter'] = results['loss_fibre_dia'].item()
                        info['loss-test-overlap-rve'] = results['loss_overlap_rve'].item()
                        info['loss-test-overlap-ghost'] = results['loss_overlap_ghost'].item()
                                    
                torch.save(net_diffusion.state_dict(), os.path.join(path, 'diffusion-model.pth'))
                torch.save(net_ftnet.state_dict(), os.path.join(path, 'ftnet-model.pth'))

            #* --------------------------------------------------
            #* Monitor training process
            if epoch%pM('n_show')==0:
                
                t1 = time.perf_counter()
                
                lr_diffusion = get_lr(diffusion_optimizer)
                lr_ftnet = get_lr(ftnet_optimizer)
                
                info['time'] = t1-t0
                info['lr_diffusion'] = lr_diffusion
                info['lr_ftnet'] = lr_ftnet

                #* Print information
                
                train_line = [
                        f"Epoch {epoch:04d}",
                        # Losses
                        f"Train Diff:{info['loss-diffusion']:.2e}",
                        f"ftnet:{info['loss-ftnet-recon']:.2e}",
                        f"Dia:{info['loss-ftnet-diameter']:.2e}",
                        f"OL_RVE:{info['loss-overlap-rve']:.2e}",
                        f"OL_Ghost:{info['loss-overlap-ghost']:.2e}",
                        # Training phases
                        f"DiffSample:{'ON' if USE_DIFF_SAMPLE else 'OFF'}",
                        f"Phys:{'ON' if USE_PHYSICS_LOSS else 'OFF'}",
                        # Learning rates
                        f"LR-D:{info['lr_diffusion']:.1e}",
                        f"LR-ftnet:{info['lr_ftnet']:.1e}",
                        # Timing
                        f"{info['time']:.1f}s"
                    ]

                test_line = []
                if TEST: 
                    test_line = [ "\n" + "   ",
                        f"Test Diff:{info['loss-test-diffusion']:.2e}",
                        f"FTNET:{info['loss-test-ftnet']:.2e}",
                        f"Dia:{info['loss-test-ftnet-diameter']:.2e}",
                        f"OL_RVE:{info['loss-test-overlap-rve']:.2e}",
                        f"OL_Ghost:{info['loss-test-overlap-ghost']:.2e}",
                    ]
                    
                # Filter out empty entries and join
                log(' '.join(train_line + test_line), prefix=prefix, fname=fname_log)

                loss_history(epoch, info, fname_loss)

            if lr_diffusion > pM('min_lr') and not ONLY_EVAL:
                lr_diffusion_scheduler.step()

            if lr_ftnet > pM('min_lr') and not ONLY_EVAL:
                lr_ftnet_scheduler.step() 
                
            #* --------------------------------------------------
            #* Generation
            if (epoch+1)%pM('n_fig')==0 or epoch==pM('n_epochs')-1:
                
                sample_size = np.min([pM('n_generate_fig'), batch_size])
                
                # Set model to evaluation mode
                net_diffusion.eval()
                net_ftnet.eval()
                with torch.no_grad():
                    if all_diff_samples is not None:
                        rand_idx = torch.randint(0, total_sample_size, (sample_size,))
                        diffusion_samples = all_diff_samples[rand_idx].to(xs.device)
                    else:
                        diffusion_samples = net_diffusion.sample(sample_size)
                    ftnet_samples = net_ftnet(diffusion_samples)
                net_diffusion.train()
                net_ftnet.train()
                
                # -> 1. Plot diffusion model generated samples
                xs_recon_diffusion_np = diffusion_samples.detach().cpu().numpy()[:pM('n_generate_fig')]
                xs_recon_diffusion_np = xs_recon_diffusion_np[:, :, :, None, :]
                assem_rve_params_diffusion_np, ghost_fibre_params_diffusion = process_rve(rve, xs_recon_diffusion_np)
                
                # -> 2. Plot autoencoder generated samples
                xs_ftnet_recon_np = ftnet_samples.detach().cpu().numpy()[:pM('n_generate_fig')]
                xs_ftnet_recon_np = xs_ftnet_recon_np[:, :, :, None, :]
                assem_rve_params_ftnet_np, ghost_fibre_params_ftnet = process_rve(rve, xs_ftnet_recon_np)
                
                # Plot the diffusion model generated RVE
                for i_rve in range(pM('n_generate_fig')):
                    
                    rve.plot_rve_ghost_domain(
                        assem_rve_params_diffusion_np[i_rve], 
                        ghost_fibre_params_diffusion[i_rve], 
                        fname_fig=os.path.join(path, 'img', 'rve-diffusion-%d.png'%(i_rve)))
                
                    # Plot the autoencoder generated RVE                    
                    rve.plot_rve_ghost_domain(
                        assem_rve_params_ftnet_np[i_rve], 
                        ghost_fibre_params_ftnet[i_rve], 
                        fname_fig=os.path.join(path, 'img', 'rve-ftnet-%d.png'%(i_rve)))
            
            if epoch==pM('n_epochs')-1 or ONLY_EVAL:
                #* Fine tune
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
                    log(text, prefix=prefix, fname=fname_log)
                
                rve_fibre_params = results['x_assemble_np']                 
                ghost_fibre_params = results['ghost_fibre_params_tensor'].detach().cpu().numpy()
                np.save(os.path.join(path, 'generated_rve_fibre_params.npy'), rve_fibre_params)

                for i_rve in range(pM('n_generate_fig')):
                # Plot the fine tuned RVE after the autoencoder                        
                    rve.plot_rve_ghost_domain(
                        rve_fibre_params[i_rve], 
                        ghost_fibre_params[i_rve], 
                        fname_fig=os.path.join(path, 'img', 'rve-tuned-%d.png'%(i_rve)))
                
                # plot_comparison_of_n_fibre_vf_statics(
                #     rve_fibre_params, d_range_filter=rve.d_range_filter, 
                #     fname_fig=os.path.join(path, 'img', 'rve_n_fibre_vf_distribution.png'))

            if ONLY_EVAL:
                break

        
if __name__ == '__main__':
    
    if ONLY_PLOT:
        
        pM = Parameters('parameters.json', 'RVE-Diffusion-FTnet')

        path = os.path.join(path0, 'results-%d'%(pM('test_run')))
        
        rve_fibre_params = np.load(os.path.join(path, 'generated_rve_fibre_params.npy'))
        
        plot_comparison_of_n_fibre_vf_statics(
            rve_fibre_params, d_range_filter=np.array(pM('d_range_filter'))/128.0, 
            fname_fig=os.path.join(path, 'img', 'rve_n_fibre_vf_distribution.png'))
        
    else:
    
        train_diffusion_ftnet(gpu_id=0, fname_params=None, fname_load_rve=None)