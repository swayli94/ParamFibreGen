'''
Diffusion model for the generation of sub-conditions of RVE.

The shape of sub-conditions is [n_sample, n_division, n_division, n_parameter],
where each RVE sample contains n_division*n_division sub-RVEs,
and each sub-RVE has n_parameter conditions.

In this study, the sub_condition is the fibre volume fraction.

'''
from typing import Tuple, List, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random

from pFibreGen.model.basic import get_lr

class DoubleConv(nn.Module):
    """
    A module that performs two consecutive convolution operations, 
    optionally with a residual connection.
    see: https://github.com/Nishanksingla/UNet-with-ResBlock/blob/master/UNet_with_ResBlock.png
    https://github.com/dome272/Diffusion-Models-pytorch/blob/main/modules.py
    
    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    mid_channels : int, optional
        Number of channels in the intermediate layer.
    residual : bool, optional
        If True, use a residual connection.
    """
    def __init__(self, in_channels: int, out_channels: int, mid_channels: Optional[int]=None, residual: bool=False):
        super().__init__()
        self.residual = residual
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
        )
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the DoubleConv module.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [batch_size, in_channels, height, width].
        
        Returns
        -------
        torch.Tensor
            Output tensor of shape [batch_size, out_channels, height, width].
        """
        if self.residual:
            identity = self.residual_conv(x)
            return F.gelu(identity + self.double_conv(x))
        else:
            return  self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels, emb_dim=256, down_smaple=True):
        super().__init__()
        if down_smaple:
            self.maxpool_conv = nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                DoubleConv(in_channels, out_channels, residual=True),
                DoubleConv(out_channels, out_channels, residual=True)
                )
        else:
            self.maxpool_conv = nn.Sequential(
                DoubleConv(in_channels, out_channels, residual=True),
                DoubleConv(out_channels, out_channels, residual=True)
                )

        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, t):
        x = self.maxpool_conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, emb_dim=256, up_smaple=True):
        super().__init__()
        
        self.up_sample = up_smaple
        if up_smaple:
            # self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
            self.conv = nn.Sequential(
                DoubleConv(out_channels+skip_channels, out_channels, residual=True),
                DoubleConv(out_channels, out_channels, residual=True)
                )
        else:
            self.conv = nn.Sequential(
                DoubleConv(in_channels+skip_channels, out_channels, residual=True),
                DoubleConv(out_channels, out_channels, residual=True)
                )
    
        self.emb_layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_dim,
                out_channels
            ),
        )

    def forward(self, x, skip_x, t):
        if self.up_sample:
            x = self.up(x)
        x = torch.cat([x, skip_x], dim=1)
        x = self.conv(x)
        emb = self.emb_layer(t)[:, :, None, None].repeat(1, 1, x.shape[-2], x.shape[-1])
        return x + emb

class Diffusion(nn.Module):
    """
    A simplified diffusion model for generating sub-conditions of RVEs.
    
    Parameters
    ----------
    n_division : int
        Number of divisions in each direction of the RVE.
    n_parameter : int
        Number of conditions for each sub-RVE.
    hidden_dims : List[int]
        Hidden dimensions of the neural network.
    time_embedding_dim : int
        Dimension of the time embedding.
    kernel_size : int
        Kernel size of the convolutional layers.
    activation : nn.Module
        Activation function to use.
    norm : bool
        Whether to use batch normalization.
    beta_min : float
        Minimum noise level.
    beta_max : float
        Maximum noise level.
    n_timesteps : int
        Number of timesteps in the diffusion process.
    device : torch.device
        Device to run the model on.
    """
    def __init__(
        self,
        n_division: int = 16,
        n_parameter: int = 3,
        hidden_dims: list = [64, 128, 256, 128, 64],
        time_embedding_dim: int = 128,
        kernel_size: int = 3,
        activation: nn.Module = nn.LeakyReLU,
        norm: bool = True,
        beta_min: float = 1e-4,
        beta_max: float = 0.02,
        n_timesteps: int = 1000,
        device: torch.device = torch.device('cpu'),
        min_conditions: Optional[torch.Tensor] = None,
        max_conditions: Optional[torch.Tensor] = None,
        standardization: bool = True,
        add_residual: bool = True
        ):

        super(Diffusion, self).__init__()
        
        self.n_division = n_division
        self.n_parameter = n_parameter
        self.n_timesteps = n_timesteps
        self.device = device
        self.standardization = standardization
        
        # Parameter bounds for standardization
        if min_conditions is not None and max_conditions is not None:
            self.min_conditions = min_conditions.view(1, 1, -1)  # [1, 1, n_parameter]
            self.max_conditions = max_conditions.view(1, 1, -1)  # [1, 1, n_parameter]
        else:
            self.min_conditions = 0.0
            self.max_conditions = 1.0

        # Define noise schedule (linear beta schedule)
        betas = torch.linspace(beta_min, beta_max, n_timesteps)
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        
        # Register all tensors as buffers so they're moved to the correct device automatically
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', sqrt_alphas_cumprod)
        self.register_buffer('sqrt_one_minus_alphas_cumprod', sqrt_one_minus_alphas_cumprod)
        self.register_buffer('sqrt_recip_alphas', sqrt_recip_alphas)
        self.register_buffer('posterior_variance', posterior_variance)
        
        self.time_embedding_dim = time_embedding_dim
        # Simplified U-Net architecture with fixed dimensions
        # Input: [batch_size, n_parameter, n_division, n_division]
        
        # Input layer            
        self.inc = DoubleConv(n_parameter, hidden_dims[0], residual=True)
        
        # Downsample
        self.down1 = Down(hidden_dims[0], hidden_dims[1], self.time_embedding_dim, down_smaple=False)
        self.down2 = Down(hidden_dims[1], hidden_dims[2], self.time_embedding_dim, down_smaple=False)
        
        # Upsample
        self.up1 = Up(hidden_dims[2], hidden_dims[3], hidden_dims[1], self.time_embedding_dim, up_smaple=False)
        self.up2 = Up(hidden_dims[3], hidden_dims[4], hidden_dims[0], self.time_embedding_dim, up_smaple=False)
        
        # Output layer
        self.output_layer = nn.Conv2d(hidden_dims[4], n_parameter, kernel_size=1)
    
    def _time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """
        Create a time embedding for the given timestep.
        
        Parameters
        ----------
        t : torch.Tensor, Shape: [batch_size]
            Timestep.
            
        Returns
        -------
        torch.Tensor
            Time embedding.
        """
        t_emb = t.unsqueeze(-1).float() / self.n_timesteps
        return self.time_embed(t_emb)
    
    def pos_encoding(self, t, channels):
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Predict the noise in the data at timestep t.
        
        Parameters
        ----------
        x : torch.Tensor
            Noisy data at timestep t. Shape: [batch_size, n_division, n_division, n_parameter]
        t : torch.Tensor
            Timestep. Shape: [batch_size]
            
        Returns
        -------
        torch.Tensor
            Predicted noise. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        # Reshape input to [batch_size, n_parameter, n_division, n_division]
        x = x.permute(0, 3, 1, 2)
        
        # Get time embedding
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_embedding_dim)
        
        # Input layer
        x = self.inc(x)        
        
        # Encoder
        d1 = self.down1(x, t)
        d2 = self.down2(d1, t)
        
        # Decoder
        u1 = self.up1(d2, d1, t)
        u2 = self.up2(u1, x, t)
        
        # Output layer
        x = self.output_layer(u2)
        
        # Reshape back to [batch_size, n_division, n_division, n_parameter]
        x = x.permute(0, 2, 3, 1)
        
        return x
    
    def standardize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standardize the input data to the range [0, 1].
        
        Parameters
        ----------
        x : torch.Tensor
            Input data. Shape: [batch_size, n_division, n_division, n_parameter]
            
        Returns
        -------
        torch.Tensor
            Standardized data. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        return (x - self.min_conditions) / (self.max_conditions - self.min_conditions)
    
    def unstandardize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Unstandardize the data from [0, 1] to the original range.
        
        Parameters
        ----------
        x : torch.Tensor
            Standardized data. Shape: [batch_size, n_division, n_division, n_parameter]
            
        Returns
        -------
        torch.Tensor
            Unstandardized data. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        return (x * (self.max_conditions - self.min_conditions)) + self.min_conditions
    
    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Sample from q(x_t | x_0) - the forward diffusion process.
        
        Parameters
        ----------
        x_0 : torch.Tensor
            Clean data. Shape: [batch_size, n_division, n_division, n_parameter]
        t : torch.Tensor
            Timestep. Shape: [batch_size]
            
        Returns
        -------
        torch.Tensor
            Noisy data at timestep t. Shape: [batch_size, n_division, n_division, n_parameter]
        torch.Tensor
            The added noise.
        """
        # Standardize the input data if standardization is enabled
        if self.standardization:
            x_0 = self.standardize(x_0)
            
        noise = torch.randn_like(x_0)
        
        # Extract coefficients for the specific timesteps
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        # Add noise according to the diffusion process
        return sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise, noise
    
    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Sample from p(x_{t-1} | x_t) - the reverse diffusion process (one step).
        
        Parameters
        ----------
        x_t : torch.Tensor
            Noisy data at timestep t. Shape: [batch_size, n_division, n_division, n_parameter]
        t : torch.Tensor
            Timestep. Shape: [batch_size]
            
        Returns
        -------
        torch.Tensor
            Less noisy data at timestep t-1. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        # Predict noise
        predicted_noise = self.forward(x_t, t)
        
        # Extract coefficients for the specific timesteps
        alpha = self.alphas[t].view(-1, 1, 1, 1)
        alpha_cumprod = self.alphas_cumprod[t].view(-1, 1, 1, 1)
        alpha_cumprod_prev = self.alphas_cumprod_prev[t].view(-1, 1, 1, 1)
        beta = self.betas[t].view(-1, 1, 1, 1)
        
        # Compute mean for p(x_{t-1} | x_t)
        mean = (1 / torch.sqrt(alpha)) * (x_t - (beta / torch.sqrt(1 - alpha_cumprod)) * predicted_noise)
        
        # Add noise for variance
        noise = torch.randn_like(x_t)
        variance = torch.sqrt(self.posterior_variance[t].view(-1, 1, 1, 1))
        
        # No noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).view(-1, 1, 1, 1)
        
        # Calculate the sample
        sample = mean + nonzero_mask * variance * noise
        
        # If this is the final step (t==0), ensure the values are within bounds and unstandardize
        # This is just a post-process to ensure the values are within bounds, does not affect training
        if t[0] == 0 and self.standardization:
            # Simply clamp the values to [0, 1] range
            sample = torch.clamp(sample, 0.0, 1.0)
            # Apply unstandardization to map from [0,1] to the actual parameter range
            sample = self.unstandardize(sample)
        
        return sample
    
    @torch.no_grad()
    def p_sample_loop(self, shape: Tuple[int, int, int, int]) -> torch.Tensor:
        """
        Sample from the model by iteratively applying p_sample.
        
        Parameters
        ----------
        shape : tuple
            Shape of the data to generate. (batch_size, n_division, n_division, n_parameter)
            
        Returns
        -------
        torch.Tensor
            Generated data. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        device = self.device
        batch_size = shape[0]
        
        # Start from pure noise
        x = torch.randn(shape, device=device)
        
        # Iterate over timesteps in reverse order
        for i in reversed(range(self.n_timesteps)):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(x, t)

        return x
    
    @torch.no_grad()
    def sample(self, batch_size=1) -> torch.Tensor:
        """
        Generate samples from the model.
        
        Parameters
        ----------
        batch_size : int
            Number of samples to generate.
            
        Returns
        -------
        torch.Tensor
            Generated samples. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        shape = (batch_size, self.n_division, self.n_division, self.n_parameter)
        # p_sample_loop will handle the unstandardization at the final step
        return self.p_sample_loop(shape)
    
    def compute_loss(self, x_0: torch.Tensor, t: torch.Tensor = None) -> torch.Tensor:
        """
        Compute the loss for training the diffusion model.
        
        Parameters
        ----------
        x_0 : torch.Tensor
            Clean data. Shape: [batch_size, n_division, n_division, n_parameter]
        t : torch.Tensor, optional
            Timesteps. If None, random timesteps will be generated.
            
        Returns
        -------
        torch.Tensor
            Loss value.
        """
        batch_size = x_0.shape[0]
        
        # Generate random timesteps if not provided
        if t is None:
            t = torch.randint(0, self.n_timesteps, (batch_size,), device=self.device).long()
        
        # Add noise to the data according to the timesteps
        # Note: q_sample will standardize the data if standardization is enabled
        x_t, noise = self.q_sample(x_0, t)
        
        # Predict the noise
        predicted_noise = self.forward(x_t, t)
        
        # Compute loss (mean squared error between actual and predicted noise)
        loss = F.mse_loss(predicted_noise, noise)
        
        return loss
    
    def generate_samples_with_grad(self, batch_size: int) -> torch.Tensor:
        """
        Generate samples from the model while maintaining the computation graph for gradient flow.
        
        Parameters
        ----------
        batch_size : int
            Number of samples to generate.
            
        Returns
        -------
        torch.Tensor
            Generated samples with gradients. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        # Start from pure noise (part of computation graph)
        shape = (batch_size, self.n_division, self.n_division, self.n_parameter)
        x = torch.randn(shape, device=self.device, requires_grad=True)
        
        # Save the current training state
        training = self.training
        
        # Set model to eval mode to prevent batch norm statistics from updating
        self.eval()
        
        try:
            # Run all steps with gradient tracking
            for i in reversed(range(self.n_timesteps)):
                t_batch = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
                
                # Predict noise - model is in eval mode so BN stats won't update
                predicted_noise = self.forward(x, t_batch)
                
                # Extract coefficients for the specific timesteps
                alpha = self.alphas[i].view(-1, 1, 1, 1)
                alpha_cumprod = self.alphas_cumprod[i].view(-1, 1, 1, 1)
                beta = self.betas[i].view(-1, 1, 1, 1)
                
                # Compute mean for p(x_{t-1} | x_t)
                mean = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * predicted_noise)
                
                # Add noise for variance (only if not the final step)
                if i > 0:
                    noise = torch.randn_like(x)
                    variance = torch.sqrt(self.posterior_variance[i].view(-1, 1, 1, 1))
                    x = mean + variance * noise
                else:
                    x = mean
            
            # Apply clamping and unstandardization for the final step
            if self.standardization:
                x = torch.clamp(x, 0.0, 1.0)
                x = self.unstandardize(x)
                
            return x

        finally:
            # Restore the original training state
            # This is called before the return in try block
            if training:
                self.train()



from pFibreGen.model.loss import Loss_RVE
from pFibreGen.rve.parameterization import RVE_sub


class RVE_Diffusion(Diffusion):
    '''
    A simplified diffusion model for generating fibre parameters in sub-RVEs.

    Note that the default shape of RVEs is [n_sample, n_division, n_division, n_sub_fibre_max, n_parameter].
    In this model, we have a large n_division so that each sub-RVE has at most 1 fibre.
    Then, the shape of data is [n_sample, n_division, n_division, n_parameter],
    where each RVE sample contains n_division*n_division sub-RVEs,
    each fibre contains n_parameter parameters.

    Parameters
    ----------
    n_division : int
        Number of divisions in each direction of the RVE.
    n_parameter : int
        Number of parameters per fibre.
    hidden_dims : List[int]
        Hidden dimensions of the neural network.
    time_embedding_dim : int
        Dimension of the time embedding.
    kernel_size : int
        Kernel size of the convolutional layers.
    activation : nn.Module
        Activation function to use.
    norm : bool
        Whether to use batch normalization.
    beta_min : float
        Minimum noise level.
    beta_max : float
        Maximum noise level.
    n_timesteps : int
        Number of timesteps in the diffusion process.
    device : torch.device
        Device to run the model on.
    min_params : torch.Tensor or None, optional
        Minimum values for each parameter. Shape should be [n_parameter].
        If None, will be set during training. Default is None.
    max_params : torch.Tensor or None, optional
        Maximum values for each parameter. Shape should be [n_parameter].
        If None, will be set during training. Default is None.
    standardization : bool, optional
        Whether to standardize the data. Default is True.

    '''
    def __init__(
        self,
        n_division: int = 16,
        n_parameter: int = 1,
        hidden_dims: list = [64, 128, 256, 128, 64],
        time_embedding_dim: int = 128,
        kernel_size: int = 3,
        activation: nn.Module = nn.LeakyReLU,
        norm: bool = True,
        beta_min: float = 1e-4,
        beta_max: float = 0.02,
        n_timesteps: int = 1000,
        device: torch.device = torch.device('cpu'),
        min_params: Optional[torch.Tensor] = None,
        max_params: Optional[torch.Tensor] = None,
        standardization: bool = True,
        ):

        super(RVE_Diffusion, self).__init__(
            n_division=n_division,
            n_parameter=n_parameter,
            hidden_dims=hidden_dims,
            time_embedding_dim=time_embedding_dim,
            kernel_size=kernel_size,
            activation=activation,
            norm=norm,
            beta_min=beta_min,
            beta_max=beta_max,
            n_timesteps=n_timesteps,
            device=device,
            min_conditions=min_params,
            max_conditions=max_params,
            standardization=standardization,
        )

    def compute_loss_of_generated_samples(self, 
            rve: RVE_sub, batch_size: int,
            is_fixed_diameter: bool = False,
            critical_distance_between_fibres: float = 0.001
            ) -> Dict[str, torch.Tensor]:
        '''
        Compute the loss for training the diffusion model.
        
        Parameters
        ----------
        rve : RVE_sub
            The parameterization method of the sub-RVEs.

        batch_size : int
            Number of samples to generate.

        is_fixed_diameter : bool
            Whether the diameter of the fibres is fixed. Default: False.

        critical_distance_between_fibres : float
            The critical distance between fibres. Default: 0.001.


        Returns
        -------
        Dict[str, torch.Tensor]
            - x_gen: generated samples [batch_size, n_division, n_division, 1, n_parameter]
            - rve_fibre_params: ndarray [batch_size, n_fibre_max, n_parameter]
            - loss_overlap_rve: loss value
            - loss_overlap_ghost
            - ghost_fibre_numbers
            - ghost_fibre_params_tensor
            - fibre_overlap_rve_tensor
            - fibre_overlap_ghost_tensor
        '''
        # Generate samples with gradients [batch_size, n_division, n_division, n_parameter]
        x_gen = self.generate_samples_with_grad(batch_size)

        # Add an axis for sub-fibres [batch_size, n_division, n_division, 1, n_parameter]
        x_gen = x_gen.unsqueeze(3)

        # Assemble sub-fibres to complete RVEs [batch_size, n_fibre_max, n_parameter]
        x_assemble = rve.assemble_sub_to_complete_RVEs_torch(x_gen)

        # Compute the overlap loss
        results = Loss_RVE.loss_rve_overlap(rve, x_assemble, 
            is_fixed_diameter=is_fixed_diameter,
            critical_distance_between_fibres=critical_distance_between_fibres)

        results['x_assemble'] = x_assemble
        results['x_gen'] = x_gen

        return results

    def fine_tune_by_overlap(self, rve: RVE_sub, x_gen: torch.Tensor,
            num_steps: int = 100,
            learning_rate: float = 0.01,
            is_fixed_diameter: bool = False,
            critical_distance_between_fibres: float = 0.001,
            diameter_scaler: float = 1.0
            ) -> Dict[str, torch.Tensor]:
        '''
        Fine-tune the model by the overlap loss.

        Parameters
        ----------
        rve : RVE_sub
            The parameterization method of the sub-RVEs.

        x_gen : torch.Tensor
            Generated samples [batch_size, n_division, n_division, n_parameter].

        num_steps : int
            Number of steps to fine-tune.

        learning_rate : float
            Learning rate for fine-tuning.

        is_fixed_diameter : bool
            Whether the diameter of the fibres is fixed. Default: False.

        critical_distance_between_fibres : float
            The critical distance between fibres. Default: 0.001.
            
        diameter_scaler : float
            The scaler for the diameter of the fibres. Default: 1.0.
            This is used to adjust the diameter of the fibres, consequently,
            it adjusts the fibre volume fraction (Vf) distribution of the generation of RVEs.

        Returns
        -------
        Dict[str, torch.Tensor]
            - x_gen: generated samples [batch_size, n_division, n_division, 1, n_parameter]
            - x_assemble: assembled samples [batch_size, n_fibre, n_parameter]
            - rve_fibre_params: ndarray [batch_size, n_fibre, n_parameter]
            - loss_overlap_rve: loss value
            - loss_overlap_ghost
            - ghost_fibre_numbers
            - ghost_fibre_params_tensor
            - fibre_overlap_rve_tensor
            - fibre_overlap_ghost_tensor
        '''
        # Add an axis for sub-fibres [batch_size, n_division, n_division, 1, n_parameter]
        x_gen = x_gen.unsqueeze(3)

        # Assemble sub-fibres to complete RVEs [batch_size, n_fibre, n_parameter]
        x_assemble = rve.assemble_sub_to_complete_RVEs_torch(x_gen)
        x_assemble_old_np = x_assemble.detach().cpu().numpy()

        # Adjust fibre diameter
        x_assemble[:,:,rve.index_d] = x_assemble[:,:,rve.index_d] * diameter_scaler

        # Detach x_assemble and tune its value by minimizing the overlap loss
        x_assemble = x_assemble.detach().requires_grad_(True)

        # Fine-tune the model by minimizing the overlap loss

        optimizer = torch.optim.Adam([x_assemble], lr=learning_rate, betas=(0.8, 0.999))

        for _ in range(num_steps):

            optimizer.zero_grad()

            results = Loss_RVE.loss_rve_overlap(rve, x_assemble, 
                is_fixed_diameter=is_fixed_diameter,
                critical_distance_between_fibres=critical_distance_between_fibres)

            loss_overlap = results['loss_overlap_rve'] + results['loss_overlap_ghost']
            loss_overlap.backward()

            optimizer.step()

            print('Loss overlap: %.4f' % loss_overlap.item())

        results['x_assemble_np'] = x_assemble.detach().cpu().numpy()
        results['x_assemble_old_np'] = x_assemble_old_np

        return results
    
    def fine_tune_by_physcis(self, rve: RVE_sub, x_gen: torch.Tensor, pF,
                             r_fibre_diameters: float = 2.0, 
                             num_steps: int = 100,
                             learning_rate: float = 0.01,
                             is_fixed_diameter: bool = False,
                             critical_distance_between_fibres: float = 0.001,
                             diameter_scaler: float = 1.0,
                             is_learn_diameter_scaler: bool = True
                             ) -> Dict[str, torch.Tensor]:
        '''
        Fine-tune the model by the overlap loss.

        Parameters
        ----------
        rve : RVE_sub
            The parameterization method of the sub-RVEs.

        x_gen : torch.Tensor
            Generated samples [batch_size, n_division, n_division, n_parameter].
        
        pF :
            The physics information for fibres.
            
        r_fibre_diameters : float
            The ratio of the diameter of the fibres for loss calculation.
            
        num_steps : int
            Number of steps to fine-tune.

        learning_rate : float
            Learning rate for fine-tuning.

        is_fixed_diameter : bool
            Whether the diameter of the fibres is fixed. Default: False.

        critical_distance_between_fibres : float
            The critical distance between fibres. Default: 0.001.
            
        diameter_scaler : float
            The scaler for the diameter of the fibres. Default: 1.0.
            This is used to adjust the diameter of the fibres, consequently,
            it adjusts the fibre volume fraction (Vf) distribution of the generation of RVEs.

        Returns
        -------
        Dict[str, torch.Tensor]
            - x_gen: generated samples [batch_size, n_division, n_division, 1, n_parameter]
            - x_assemble: assembled samples [batch_size, n_fibre, n_parameter]
            - rve_fibre_params: ndarray [batch_size, n_fibre, n_parameter]
            - loss_overlap_rve: loss value
            - loss_overlap_ghost
            - ghost_fibre_numbers
            - ghost_fibre_params_tensor
            - fibre_overlap_rve_tensor
            - fibre_overlap_ghost_tensor
        '''
        
        prefix = "[Fine-tune]"
        
        # Add an axis for sub-fibres [batch_size, n_division, n_division, 1, n_parameter]
        x_gen = x_gen.unsqueeze(3)

        # Assemble sub-fibres to complete RVEs [batch_size, n_fibre, n_parameter]
        x_assemble = rve.assemble_sub_to_complete_RVEs_torch(x_gen)
        x_assemble_old_np = x_assemble.detach().cpu().numpy()
        
        # Get the valid fibres in the RVE
        diameter = x_assemble[..., rve.index_d: rve.index_d+1].detach()
        valid_mask = ((diameter >= rve.d_range_filter[0]) & 
                     (diameter <= rve.d_range_filter[1]))
        
        # Adjust fibre diameter
        if is_learn_diameter_scaler:
            diameter_scaler = torch.nn.Parameter(torch.tensor(diameter_scaler, dtype=x_assemble.dtype, device=x_assemble.device))
        else:
            diameter_scaler = torch.tensor(diameter_scaler, dtype=x_assemble.dtype, device=x_assemble.device)

        x_assemble[:,:,rve.index_d] = x_assemble[:,:,rve.index_d] * diameter_scaler
        
        # Detach x_assemble and tune its value by minimizing the overlap loss
        x_assemble = x_assemble.detach().requires_grad_(True)
        
        # Fine-tune the model by minimizing the overlap loss
        params = [x_assemble]
        if is_learn_diameter_scaler:
            params.append(diameter_scaler)
            
        optimizer = torch.optim.Adam(params, lr=learning_rate, betas=(0.8, 0.999))
        
        fine_tune_log = []
        for step in range(num_steps):

            optimizer.zero_grad()
            
            x_assemble_scaled = x_assemble.clone()
            x_assemble_scaled[:,:,rve.index_d] = x_assemble[:,:,rve.index_d] * diameter_scaler

            diameter = x_assemble_scaled[..., rve.index_d: rve.index_d+1]
            loss_fibre_dia = Loss_RVE.loss_fibre_diameter(diameter, 
                                                          valid_mask, pF('dia_mean_px'), pF('dia_std_px'))
            
            results = Loss_RVE.loss_rve_overlap(rve, x_assemble, 
                is_fixed_diameter=is_fixed_diameter,
                critical_distance_between_fibres=critical_distance_between_fibres)
            
            results['loss_fibre_dia'] = loss_fibre_dia

            loss_overlap = results['loss_overlap_rve'] + results['loss_overlap_ghost']

            loss = loss_overlap + loss_fibre_dia*r_fibre_diameters


            loss_fibre_dia.backward()

            optimizer.step()
            
            #* Print information
            text = (
                f"[Fine-tune step {step:5d}] {prefix} "
                f"OL-RVE: {results['loss_overlap_rve'].item():8.1E} "
                f"OL-Ghost: {results['loss_overlap_ghost'].item():8.1E} "
                f"FDia: {results['loss_fibre_dia'].item():8.3E} | "
                f"lr= {learning_rate:.2E} | "
            )
            fine_tune_log.append(text)

        results['x_assemble_np'] = x_assemble_scaled.detach().cpu().numpy()
        results['x_assemble_old_np'] = x_assemble_old_np
        results['fine_tune_log'] = fine_tune_log
        
        return results
    
    

class FTNet(nn.Module):
    """
    A FTNet to refine the outputs generated by the diffusion model.
    
    Expected input shape: [batch_size, n_division, n_division, n_parameter]
    """
    def __init__(self, n_division: int = 16, 
                 n_parameter: int = 3, 
                 ftnet_hidden_dims: int = 96,
                 ftnet_layer_number: int = 5,
                 add_residual: bool = False,
                 min_features: Optional[torch.Tensor] = None,
                 max_features: Optional[torch.Tensor] = None,
                 standardization: bool = True):
        """
        Initialize the ConvAutoencoder.
        
        Parameters
        ----------
        n_division: int
            Number of divisions in the input data.
            
        n_parameter: int
            Number of sub-features in the input data.
            
        ftnet_hidden_dims: list
            List of hidden dimensions for the ftnet.
        
        ftnet_layer_number: int
            Number of layers in the ftnet.
            
        add_residual: bool
            Whether to add residual connections in the convolutional layers.
        
        min_features : Optional[torch.Tensor]
            Tensor indicating minimum feature values for standardization.
        
        max_features : Optional[torch.Tensor]
            Tensor indicating maximum feature values for standardization.
        
        standardization : bool
            If True, perform standardization before encoding.
        """
        
        super(FTNet, self).__init__()
        
        self.n_division = n_division
        self.n_parameter = n_parameter
        self.ftnet_hidden_dims = ftnet_hidden_dims
        self.ftnet_layer_number = ftnet_layer_number
        self.add_residual = add_residual
        self.standardization = standardization
        # Parameter bounds for standardization
        if min_features is not None and max_features is not None:
            self.min_features = min_features.view(1, 1, -1)  # [1, 1, n_parameter]
            self.max_features = max_features.view(1, 1, -1)  # [1, 1, n_parameter]
        else:
            self.min_features = 0.0
            self.max_features = 1.0
        
        # Initializ networks.
        self.ftnet = self.init_ftnet()
        
    def init_ftnet(self) -> nn.Sequential:
        """"
        Initialize the encoder part of the ftnet.
        
        Returns
        -------
        network: nn.Sequential
         network.
        """
        
        layers = []
        layers.append(DoubleConv(self.n_parameter, self.ftnet_hidden_dims, residual=self.add_residual))
        for i in range(1, self.ftnet_layer_number - 1):
            layers.append(DoubleConv(self.ftnet_hidden_dims, self.ftnet_hidden_dims, residual=self.add_residual))
        
        layers.append(nn.Conv2d(self.ftnet_hidden_dims, self.n_parameter, kernel_size=1))
        network = nn.Sequential(*layers)
        
        return network
    
    @staticmethod
    def get_noise_factor(noise_factor_list: List[float]) -> float:
        """
        Get the noise factor.
        
        Parameters
        ----------
        noise_factor_list: float
            Noise factor.
            
        Returns
        -------
        noise_factor: float
            Noise factor.
        """
        min_noise_factor = noise_factor_list[0]
        max_noise_factor = noise_factor_list[1]
        noise_factor = random.uniform(min_noise_factor, max_noise_factor)
        
        return noise_factor
    
    def add_noise(self, input_tensor: torch.Tensor, noise_factor_list: List) -> torch.Tensor:
        """
        Add Gaussian noise to the input tensor.
        Args:
            input_tensor (torch.Tensor): The input image tensor.
            noise_factor_list List[float]: Standard deviation of the noise to add.
        Returns:
            torch.Tensor: Noisy image.
        """
        noise_factor = self.get_noise_factor(noise_factor_list)
        noise = torch.randn_like(input_tensor) * noise_factor
        noisy_input = input_tensor + noise
        # noisy_input = torch.clip(noisy_input, 0.0, 1.0)  # Ensure pixel values are between 0 and 1 (assuming image range is [0, 1])
        return noisy_input

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the ftnet.
        
        Parameters
        ----------
        xs : torch.Tensor
            Input tensor of shape [batch_size, n_division, n_division, n_parameter].
        
        Returns
        -------
        torch.Tensor
            Reconstructed tensor of shape [batch_size, n_division, n_division, n_parameter].
        """
        # Permute to [batch, n_parameter, n_division, n_division]
        if self.standardization:
            xs = self.standardize(xs)
            
        xs = xs.permute(0, 3, 1, 2)
                
        xs_recon = self.ftnet(xs)
                
        xs_recon = xs_recon.permute(0, 2, 3, 1)
        
        if self.standardization:
            # Simply clamp the values to [0, 1] range
            xs_recon = torch.clamp(xs_recon, 0.0, 1.0)
            xs_recon = self.unstandardize(xs_recon)
        
        return xs_recon
    
    def standardize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standardize the input data to the range [0, 1].
        
        Parameters
        ----------
        x : torch.Tensor
            Input data. Shape: [batch_size, n_division, n_division, n_parameter]
            
        Returns
        -------
        torch.Tensor
            Standardized data. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        return (x - self.min_features) / (self.max_features - self.min_features)
    
    def unstandardize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Unstandardize the data from [0, 1] to the original range.
        
        Parameters
        ----------
        x : torch.Tensor
            Standardized data. Shape: [batch_size, n_division, n_division, n_parameter]
            
        Returns
        -------
        torch.Tensor
            Unstandardized data. Shape: [batch_size, n_division, n_division, n_parameter]
        """
        return (x * (self.max_features - self.min_features)) + self.min_features
    
    def compute_loss(self, xs: torch.Tensor, xs_recon: torch.Tensor) -> torch.Tensor:
        '''
        Compute the reconstruction loss of the ftnet.
        
        Parameters
        ----------
        xs: torch.Tensor [n_batch, n_division, n_division, n_parameter]
            Input data.
        
        xs_recon: torch.Tensor [n_batch, n_division, n_division, n_parameter]
            Reconstructed data.
        
        Returns
        -------
        loss_recon: torch.Tensor
            Mean squared error loss.
        '''
        loss_recon = nn.MSELoss()(xs, xs_recon)

        return loss_recon

    def save_params(self, fname: str = 'ftnet-params.pth'):
        """
        Save the parameters of the ftnet.
        
        Parameters
        ----------
        fname : str
            Filename in which to save the parameters.
        """
        torch.save(self.state_dict(), fname)
        
    def load_params(self, fname: str = 'ftnet-params.pth', cpu: bool = False, gpu_id: int = 0):
        """
        Load the parameters of the ftnet.
        
        Parameters
        ----------
        fname : str
            Filename from which to load the parameters.
        cpu : bool
            If True, load the model onto the CPU.
        gpu_id : int
            GPU device id for loading the model if cpu is False.
        """
        if cpu:
            map_location = torch.device('cpu')

        else:
            map_location = torch.device(f'cuda:{gpu_id}')
        
        self.load_state_dict(torch.load(fname, map_location=map_location))
    
    def freeze_network(self, n_ftnet_freeze: int = 4):
        """
        Freeze the first `n_ftnet_freeze` layers of the FTNet.

        Parameters
        ----------
        n_ftnet_freeze : int
            Number of layers from the start of the ftnet to freeze.
        """
        for i, layer in enumerate(self.ftnet):
            if i < n_ftnet_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

class RVE_FTNet(FTNet):
    """
    An extension of ConvAutoencoder that includes physics-informed losses for RVE generation.
    
    In addition to the reconstruction loss, this class provides a physics_loss method
    that computes losses based on fibre diameter and overlap.
    """
    def __init__(self, 
                 pModel, pFibre, rve,
                 n_division: int = 16, 
                 n_parameter: int = 3, 
                 ftnet_hidden_dims: int=96,
                 ftnet_layer_number: int=5,
                 add_residual: bool = False,
                 min_features: Optional[torch.Tensor] = None,
                 max_features: Optional[torch.Tensor] = None,
                 standardization: bool = True):
        """
        Initialize the RVE_AutoEncoder.
        
        Parameters
        ----------
        pModel
            Parameter model for RVE.
        pFibre
            Parameter related to fibre properties.
        rve : RVE_sub
            RVE parameterization object.
        n_division : int
            Number of divisions in the RVE.
        n_parameter : int
            Number of sub-features.
        ftnet_hidden_dims : list of int
            Hidden dimensions for the ftnet.
        ftnet_layer_number : int
            Number of layers in the ftnet.
        add_residual : bool
            Whether to add residual connections in convolution layers.
        min_features : Optional[torch.Tensor]
            Minimum feature values for standardization.
        max_features : Optional[torch.Tensor]
            Maximum feature values for standardization.
        standardization : bool
            Standardize the input/output if True.
        """
        super(RVE_FTNet, self).__init__(n_division=n_division, 
                                              n_parameter=n_parameter, 
                                              ftnet_hidden_dims=ftnet_hidden_dims, 
                                              ftnet_layer_number=ftnet_layer_number,
                                              add_residual=add_residual, 
                                              min_features=min_features, 
                                              max_features=max_features, 
                                              standardization=standardization)     
    
        self.pModel = pModel
        self.pFibre = pFibre
        self.rve = rve          
        self.lossRVE = Loss_RVE()
        
        self.dia_mean = self.pFibre('dia_mean_px')/self.rve.rve_scale
        self.dia_std = self.pFibre('dia_std_px')/self.rve.rve_scale
        self.dia_small_thresh, self.dia_large_thresh = self.get_range(self.dia_mean, self.dia_std)
        
    @staticmethod
    def get_range(dia_mean, dia_std, multiplier=3) -> Tuple[float, float]:
        """
        Calculate the upper and lower thresholds based on the mean and standard deviation.

        Parameters
        ----------
        dia_mean : float
            The mean value of the diameters.

        dia_std : float
            The standard deviation of the diameters.

        multiplier : float, optional
            The number of standard deviations to use for determining the thresholds (default is 3).

        Returns
        -------
        small_thresh : float
            The lower threshold, calculated as `dia_mean - multiplier * dia_std`.

        large_thresh : float
            The upper threshold, calculated as `dia_mean + multiplier * dia_std`.
        """
        
        small_thresh  = dia_mean - multiplier * dia_std
        large_thresh = dia_mean + multiplier * dia_std
        
        return (small_thresh, large_thresh)
    
    def physics_loss(self, xs_recon: torch.Tensor,
                     has_dia_loss=True, has_overlap_loss=True,
                     is_fixed_diameter=True, critical_distance_between_fibres=0.001) -> torch.Tensor:
        '''
        Compute the physics loss function.
        
        Parameters
        ----------
        
        xs_recon: torch.Tensor [n_batch, n_division, n_division, n_parameter]
            Reconstructed data.
        
        has_dia_loss: bool
            Whether to compute the diameter loss.
        
        has_overlap_loss: bool
            Whether to compute the overlap loss.
            
        is_fixed_diameter: bool
            Whether to fix the diameter of the fibres.
            
        critical_distance_between_fibres: float
            Critical distance between fibres.
            
        Returns
        -------
        Dict[str, torch.Tensor]
            - x_gen: generated samples [batch_size, n_division, n_division, 1, n_parameter]
            - x_assemble: assembled samples [batch_size, n_fibre, n_parameter]
            - rve_fibre_params: ndarray [batch_size, n_fibre, n_parameter]
            - loss_overlap_rve: loss value
            - loss_overlap_ghost: loss value
            - loss_fibre_dia: loss value
            - ghost_fibre_numbers
            - ghost_fibre_params_tensor
            - fibre_overlap_rve_tensor
            - fibre_overlap_ghost_tensor
        '''
            
        # Add an axis for sub-fibres [batch_size, n_division, n_division, 1, n_parameter]
        xs_recon = xs_recon.unsqueeze(3)

        # Assemble sub-fibres to complete RVEs [batch_size, n_fibre, n_parameter]
        x_assemble = self.rve.assemble_sub_to_complete_RVEs_torch(xs_recon)
        
        # Get the valid fibres in the RVE
        diameter = x_assemble[..., self.rve.index_d: self.rve.index_d+1]
        valid_mask = ((diameter.detach() >= self.rve.d_range_filter[0]) & 
                      (diameter.detach() <= self.rve.d_range_filter[1]))
        
        #* Fibre diameter loss function
        if has_dia_loss:
            loss_fibre_dia = self.lossRVE.loss_fibre_diameter(diameter, 
                                                              valid_mask, 
                                                              self.dia_mean, 
                                                              self.dia_std)
        else:
            loss_fibre_dia = 0.0
        
        #* Fibre overlap loss function
        if has_overlap_loss:
            results = self.lossRVE.loss_rve_overlap(self.rve, x_assemble, 
                                is_fixed_diameter=is_fixed_diameter,
                                critical_distance_between_fibres=critical_distance_between_fibres)
        else:
            results = {'loss_overlap_rve': 0.0, 'loss_overlap_ghost': 0.0}
        

        results['loss_fibre_dia'] = loss_fibre_dia
        results['loss_physics'] = (
            loss_fibre_dia * self.pModel('r_fibre_diameters') + 
            results['loss_overlap_rve'] * self.pModel('r_overlap_rve') + 
            results['loss_overlap_ghost'] * self.pModel('r_overlap_ghost')
        )
        
        return results

    def fine_tune_by_overlap(self, rve: RVE_sub, x_gen: torch.Tensor,
            num_steps: int = 100,
            learning_rate: float = 0.01,
            is_fixed_diameter: bool = False,
            critical_distance_between_fibres: float = 0.001,
            diameter_scaler: float = 1.0,
            step_size: Optional[int] = None,
            early_stop_threshold: Optional[float] = None,
            min_delta: Optional[float] = 1e-8
            ) -> Dict[str, torch.Tensor]:
        '''
        Fine-tune the model by the overlap loss.

        Parameters
        ----------
        rve : RVE_sub
            The parameterization method of the sub-RVEs.

        x_gen : torch.Tensor
            Generated samples [batch_size, n_division, n_division, n_parameter].

        num_steps : int
            Number of steps to fine-tune.

        learning_rate : float
            Learning rate for fine-tuning.

        is_fixed_diameter : bool
            Whether the diameter of the fibres is fixed. Default: False.

        critical_distance_between_fibres : float
            The critical distance between fibres. Default: 0.001.
            
        diameter_scaler : float
            The scaler for the diameter of the fibres. Default: 1.0.
            This is used to adjust the diameter of the fibres, consequently,
            it adjusts the fibre volume fraction (Vf) distribution of the generation of RVEs.
        
        min_delta : float
            Early stopping criterion. Default: 1e-8.
            
        Returns
        -------
        Dict[str, torch.Tensor]
            - x_gen: generated samples [batch_size, n_division, n_division, 1, n_parameter]
            - x_assemble: assembled samples [batch_size, n_fibre, n_parameter]
            - rve_fibre_params: ndarray [batch_size, n_fibre, n_parameter]
            - loss_overlap_rve: loss value
            - loss_overlap_ghost
            - ghost_fibre_numbers
            - ghost_fibre_params_tensor
            - fibre_overlap_rve_tensor
            - fibre_overlap_ghost_tensor
        '''
        
        prefix = "[Fine-tune]"
        
        # Add an axis for sub-fibres [batch_size, n_division, n_division, 1, n_parameter]
        x_gen = x_gen.unsqueeze(3)

        # Assemble sub-fibres to complete RVEs [batch_size, n_fibre, n_parameter]
        x_assemble = rve.assemble_sub_to_complete_RVEs_torch(x_gen)
        x_assemble_old_np = x_assemble.detach().cpu().numpy()

        # Adjust fibre diameter
        # Limit the diameter of the fibres to the range of valid diameter size
        diameter = x_assemble[..., rve.index_d:rve.index_d+1].detach()
        # Create masks for outliers
        mask_lower = (diameter > rve.d_range_filter[0]) & (diameter < self.dia_small_thresh)
        mask_upper = (diameter < rve.d_range_filter[1]) & (diameter > self.dia_large_thresh)
        # Update the tensor
        diameter[mask_lower] = torch.normal(self.dia_mean, self.dia_std, size=diameter[mask_lower].shape, device=diameter.device)
        diameter[mask_upper] = torch.normal(self.dia_mean, self.dia_std, size=diameter[mask_upper].shape, device=diameter.device)

        x_assemble[..., rve.index_d:rve.index_d+1] = diameter

        # Detach x_assemble and tune its value by minimizing the overlap loss
        x_assemble = x_assemble.detach().requires_grad_(True)

        # Fine-tune the model by minimizing the overlap loss
        if step_size is None:
            step_size = self.pModel('step_size')
        optimizer = torch.optim.Adam([x_assemble], lr=learning_rate, betas=(0.8, 0.999))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, gamma=0.8, step_size=step_size)
        
        fine_tune_log = []
        best_loss = float('inf')
        patience_counter = 0
        patience = 5*step_size
        
        for step in range(num_steps):

            optimizer.zero_grad()

            results = Loss_RVE.loss_rve_overlap(rve, x_assemble, 
                is_fixed_diameter=is_fixed_diameter,
                critical_distance_between_fibres=critical_distance_between_fibres)

            loss_overlap = results['loss_overlap_rve'] + results['loss_overlap_ghost']
            loss_overlap.backward()
            
            learning_rate = get_lr(optimizer)
            optimizer.step()
            scheduler.step()  # update learning rate according to the scheduler
            
            #* Print information
            text = (
                f"[Fine-tune step {step:5d}] {prefix} "
                f"OL-RVE: {results['loss_overlap_rve'].item():8.1E} "
                f"OL-Ghost: {results['loss_overlap_ghost'].item():8.1E} "
                f"lr= {learning_rate:.2E} | "
            )
            fine_tune_log.append(text)
            
            if early_stop_threshold is not None:
                if loss_overlap.item() < early_stop_threshold:
                    fine_tune_log.append(
                        f"[Fine-tune step {step:5d}] Early stopping (threshold) triggered, loss < {early_stop_threshold}."
                    )
                    break
            
            # Early stop if loss does not improve for 'patience' steps
            if best_loss - loss_overlap.item() > min_delta:
                best_loss = loss_overlap.item()
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= patience:
                fine_tune_log.append(
                    f"[Fine-tune step {step:5d}] Early stopping (patience) triggered, loss did not improve for {patience} steps."
                )
                break

        results['x_assemble_np'] = x_assemble.detach().cpu().numpy()
        results['x_assemble_old_np'] = x_assemble_old_np
        results['fine_tune_log'] = fine_tune_log

        return results