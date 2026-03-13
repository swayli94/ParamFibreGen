from pFibreGen import train_diffusion_ftnet
from pFibreGen import train_ftnet
import argparse


def train_model(gpu_id: int, model_type: str='DiffFT', fname_params: str='parameters.json', fname_load_rve: str=None):
    '''
    Train the model based on the provided parameters.

    Parameters
    ----------
    gpu_id : int
        GPU ID to use for training.
    
    model_type : str
        The model to train. Options are 'DiffFT' for Diffusion FTNet or 'FT' for Fine-Tuning FTNet.
    
    fname_params : str
        Filename of the parameters JSON file containing training configurations.
    
    fname_load_rve : str, optional
        Filename to load the RVE data. If not provided, no RVE data will be loaded.
    '''

    if model_type == 'DiffFT':
        train_diffusion_ftnet(gpu_id, fname_params, fname_load_rve)
    elif model_type == 'FT':
        train_ftnet(gpu_id, fname_params, fname_load_rve)
    else:
        raise ValueError(f"Unknown training model: {model_type}. Supported models are 'DiffFT' and 'FT'.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train DiffFT or FTnet models")
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU ID to use for training')
    parser.add_argument('--model_type', type=str, default='DiffFT', choices=['DiffFT', 'FT'], help="Model type: 'DiffFT' or 'FT'")
    parser.add_argument('--params', type=str, default=None, help='Parameters JSON filename')
    parser.add_argument('--fname_load_rve', type=str, default=None, help='Optional RVE data filename to load')
    args = parser.parse_args()

    train_model(args.gpu_id, args.model_type, args.params, args.fname_load_rve)
