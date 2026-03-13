from pFibreGen import DiffFT_generate
from pFibreGen import ftnet_generate
import argparse
import os
import sys

def generator(gpu_id: int, 
              results_folder: str,
              load_diffusion_model: str,
              load_ftnet_model: str,
              model_type: str = 'DiffFT',
              fname_params: str = 'gen_parameters.json',
              fname_load_rve: str = None,
              add_fine_tune: bool = False):
    '''
    Train the model based on the provided parameters.

    Parameters
    ----------
    gpu_id : int
        GPU ID to use for training.
    
    load_diffusion_model : str
        Path to pretrained diffusion model.
    
    load_ftnet_model : str
        Path to pretrained FTNet model.
    
    model_type : str
        The model to train. Options are 'DiffFT' or 'FT'.
    
    fname_params : str
        Filename of the parameters JSON file containing training configurations.
    
    fname_load_rve : str, optional
        Filename to load the RVE data. If not provided, no RVE data will be loaded.

    add_fine_tune : bool, optional
        Whether to add fine tuning. Default False.
    '''
    
    if model_type == 'DiffFT':
        print(f"Using GPU ID: {gpu_id}")
        print(f"Loading diffusion model from: {load_diffusion_model}")
        print(f"Loading FTNet model from: {load_ftnet_model}")
        print(f"Parameters file: {fname_params}")
        DiffFT_generate(gpu_id=gpu_id, 
                        results_folder=results_folder,
                        fname_params=fname_params, 
                        load_diffusion_model=load_diffusion_model,
                        load_ftnet_model=load_ftnet_model,
                        add_fine_tune=add_fine_tune
                        )
    elif model_type == 'FT':
        ftnet_generate(gpu_id=gpu_id, 
                       results_folder=results_folder,
                       fname_params=fname_params, 
                       load_ftnet_model=load_ftnet_model,
                       fname_load_rve=fname_load_rve,
                       add_fine_tune=add_fine_tune)
    else:
        raise ValueError(f"Unknown training model: {model_type}. Supported models are 'DiffFT' and 'FT'.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train DiffFT or FTNet models")
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU ID to use for training')
    parser.add_argument('--model_type', type=str, default='DiffFT', choices=['DiffFT', 'FT'], help="Model type: 'DiffFT' or 'FT'")
    parser.add_argument('--fname_params', type=str, default=None, help='Parameters JSON filename')
    parser.add_argument('--fname_load_rve', type=str, default=None, help='Optional RVE data filename to load')
    parser.add_argument('--load_diffusion_model', type=str, help='Path to diffusion model')
    parser.add_argument('--load_ftnet_model', type=str, required=True, help='Path to FTNet model')
    parser.add_argument('--add_fine_tune', default=True, action='store_true', help='Whether to add fine tuning')
    parser.add_argument('--results_folder', type=str, default='results-0', help='Folder to save results')

    args = parser.parse_args()

    generator(
        gpu_id=args.gpu_id,
        model_type=args.model_type,
        fname_params=args.fname_params,
        fname_load_rve=args.fname_load_rve,
        load_diffusion_model=args.load_diffusion_model,
        load_ftnet_model=args.load_ftnet_model,
        add_fine_tune=args.add_fine_tune,
        results_folder=args.results_folder
    )