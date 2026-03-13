'''
Loss functions for training the model.
'''

import torch
from typing import Optional, List, Dict

from pFibreGen.rve.parameterization import RVE


class Loss_RVE():
    '''
    Loss functions of 2D RVEs.
    '''
    def __init__(self) -> None:
        pass

    @staticmethod
    def cal_distance_between_point_sets(points1: torch.Tensor, points2: torch.Tensor) -> torch.Tensor:
        '''
        Calculate the distance between two sets of points.
        
        Parameters
        ----------
        points1 : tensor [n_sample, n_points1, n_dim]
            The first set of points.
        
        points2 : tensor [n_sample, n_points2, n_dim]
            The second set of points.
        
        Returns
        -------
        distances : tensor [n_sample, n_points1, n_points2]
            The distance between the two sets of points.
        '''
        # Expand points1 and points2 for broadcasting
        p1_expanded = points1.unsqueeze(2)  # Expanding the third dimension,  [n_sample, n_points1, 1, n_dim]
        p2_expanded = points2.unsqueeze(1)  # Expanding the second dimension, [n_sample, 1, n_points2, n_dim]
        
        # Calculate squared differences, sum over the last dimension (n_dim), and take the square root
        # The subtraction `p1_expanded - p2_expanded`` exploits broadcasting to 
        # compute the difference between each pair of points in the two sets.
        
        # Use PyTorch’s built-in functions for distance calculations to avoid NaNs
        # distances = torch.sqrt(((p1_expanded - p2_expanded)**2).sum(-1))
        distances = torch.norm(p1_expanded - p2_expanded, dim=-1)

        return distances

    @staticmethod
    def cal_fibre_overlap(distances: torch.Tensor, 
                          diameters1: torch.Tensor, diameters2: torch.Tensor, 
                          is_same_group: bool = False, 
                          critical_diameter: float = 0.0) -> torch.Tensor:
        '''
        Calculate the overlap of fibres, which is the distance between the sum of their radii minus the centres of two fibres.
        
        When the overlap is positive, the fibres intersect. This overlap is used as the loss of the fibre intersection.
        
        Parameters
        ----------
        distances : torch.Tensor [n_sample, n_fibre_max_1, n_fibre_max_2]
            The distance between the centres of the fibres. Range: [0, +inf).
            
        diameters1 : torch.Tensor [n_sample, n_fibre_max_1]
            The diameters of the fibres in RVE group 1. Range: [0, +inf).
            
        diameters2 : torch.Tensor [n_sample, n_fibre_max_2]
            The diameters of the fibres in RVE group 2. Range: [0, +inf).
        
        is_same_group : bool
            Whether the two groups of fibres are the same. Default: False.
            If True, then `n_fibre_max_1` should be equal to `n_fibre_max_2`, and the diagonal elements of the overlap matrix are set to zero.
        
        critical_diameter : float
            The critical diameter of fibres. Default: 0.0.
            When the fibre diameter is smaller than the critical diameter, 
            they are considered to be not existed and have overlap 0.

        Returns
        -------
        fibre_overlap : torch.Tensor [n_sample, n_fibre_max_1, n_fibre_max_2]
            The overlap of fibres. Range: (-inf, +inf).
            
        Notes
        -----
        Since the diameter is set to zero when the fibre is not present, the overlap of the non-existing fibres is zero.
        '''
        # Expand diameters1 and diameters2 for broadcasting
        d1_expanded = diameters1.unsqueeze(2)   # Expanding the third dimension,  [n_sample, n_fibre_max_1, 1]
        d2_expanded = diameters2.unsqueeze(1)   # Expanding the second dimension, [n_sample, 1, n_fibre_max_2]
        
        diameters = d1_expanded + d2_expanded   # [n_sample, n_fibre_max_1, n_fibre_max_2]

        # Calculate the overlap between fibres
        # When the overlap is positive, the fibres intersect
        fibre_overlap = (diameters*0.5) - distances

        # Set the diagonal elements to zero if same group
        if is_same_group:

            n_fibre_max_1 = diameters1.shape[1]
            n_fibre_max_2 = diameters2.shape[1]
            
            if n_fibre_max_1 != n_fibre_max_2 or n_fibre_max_1 != fibre_overlap.shape[1] or n_fibre_max_2 != fibre_overlap.shape[2]:
                print('>>> [Error] When `is_same_group` = True, the dimensions of `diameters1`, `diameters2`, and `fibre_overlap` must be consistent.')
                print('            fibre_overlap.shape =', fibre_overlap.shape)
                print('            diameters1.shape =   ', diameters1.shape)
                print('            diameters2.shape =   ', diameters2.shape)
                raise ValueError()
            
            # Create a mask with ones and zeros on the diagonal
            device = fibre_overlap.device
            
            mask = torch.ones(n_fibre_max_1, n_fibre_max_1, requires_grad=False, device=device) - \
                    torch.eye(n_fibre_max_1, requires_grad=False, device=device)
            fibre_overlap = fibre_overlap * mask
        
        # Create masks for fibres smaller than critical diameter
        if critical_diameter > 0.0:

            mask1 = (diameters1 < critical_diameter).unsqueeze(2)  # [n_sample, n_fibre_max_1, 1]
            mask2 = (diameters2 < critical_diameter).unsqueeze(1)  # [n_sample, 1, n_fibre_max_2]
            
            # Combine masks - if either fibre is smaller than critical diameter, mask out overlap
            combined_mask = ~(mask1 | mask2)  # Using ~ to invert since we want to keep valid fibres
            
            # Apply mask to fibre_overlap
            fibre_overlap = fibre_overlap * combined_mask

        return fibre_overlap

    @staticmethod
    def loss_fibre_intersection(fibre_overlap: torch.Tensor, 
                fibre_numbers1 : Optional[List[int]] =None, 
                fibre_numbers2 : Optional[List[int]] =None, 
                critical_distance_between_fibres: float =0.001, 
                get_individual_rve_overlap: bool =False) -> torch.Tensor:
        '''
        The loss function to penalize the intersection of fibres.
        
        Parameters
        ----------
        fibre_overlap : torch.Tensor [n_sample, n_fibre_max_1, n_fibre_max_2]
            The overlap of fibres.
            
        fibre_numbers1 : list [n_sample], or None
            Number of fibres in RVE group 1.
            If None, the fibre number is assumed to be `n_fibre_max_1`.
            
        fibre_numbers2 : list [n_sample], or None
            Number of fibres in RVE group 2.
            If None, the fibre number is assumed to be `n_fibre_max_2`.
            
        critical_distance_between_fibres : float
            The critical distance between fibres. Default: 0.001.
            If the distance between two fibres is less than this value, they are considered to intersect.
            
        get_individual_rve_overlap : bool
            Whether to return the individual RVE overlap. Default: False.
            If True, the returned loss has shape [n_sample], and the loss of each RVE is returned.
            
        Returns
        -------
        loss : torch.Tensor [1]
            The loss of the fibre intersection.
            The average total overlap of fibres in one RVE of this batch.
            In other words, the value represents the summation of overlap of all fibres in one RVE.
            
        Notes
        -----
        Since the diameter is set to zero when the fibre is not present, the overlap of the non-existing fibres is zero.
        '''
        fibre_overlap = torch.relu(fibre_overlap + critical_distance_between_fibres)
        
        if isinstance(fibre_numbers1, list) and isinstance(fibre_numbers2, list):
            
            n_sample = fibre_overlap.shape[0]
            
            if n_sample != len(fibre_numbers1) or n_sample != len(fibre_numbers2):
                
                print('>>> [Error] The length of `fibre_numbers1` and `fibre_numbers2` must be equal to the first dimension of `fibre_overlap`.')
                print('            n_sample =           ', n_sample)
                print('            len(fibre_numbers1) =', len(fibre_numbers1))
                print('            len(fibre_numbers2) =', len(fibre_numbers2))
                raise ValueError()

            flag_matrix = torch.zeros_like(fibre_overlap, requires_grad=False, device=fibre_overlap.device)
            
            for i_sample in range(n_sample):
                
                n_fibre1 = fibre_numbers1[i_sample]
                n_fibre2 = fibre_numbers2[i_sample]
                
                flag_matrix[i_sample, :n_fibre1, :n_fibre2] = 1.0

            fibre_overlap = fibre_overlap*flag_matrix

        if get_individual_rve_overlap:
            return torch.sum(fibre_overlap, dim=(1, 2))
        else:
            return torch.mean(torch.sum(fibre_overlap, dim=(1, 2)))
    
    @staticmethod
    def loss_fibre_diameter(diameters, mask, mu_true, sigma_true):
        '''
        Computes the loss function to penalize the deviation of the predicted fiber diameter distribution
        from the true fiber diameter distribution using KL divergence.
    
        Parameters
        ----------
        diameters : torch.Tensor [n_sample, n_fibre_max]
            The predicted fiber diameters. This tensor is used to compute the predicted mean and standard deviation.

        mask : torch.Tensor [n_sample, n_fibre_max]
            A boolean tensor where `True` indicates the valid fiber diameter values (excluding zeros), and `False`
            indicates the zeros which should be excluded from the calculations.
            
        mu_true : torch.Tensor [n_sample, n_fibre_max]
            The true mean of the fiber diameter.
            
        sigma_true : torch.Tensor [n_sample, n_fibre_max]
            The true standard deviation of the fiber diameter.
        
        Returns
        -------
        loss : torch.Tensor [1]
            The loss of the fiber diameter.
        '''
        
        mu_true = torch.tensor(mu_true)
        sigma_true = torch.tensor(sigma_true)
        
        effect_num = torch.sum(mask)
        effect_sum = torch.sum(diameters * mask)
        
        # Calculate mean and standard deviation excluding zeros
        mu_pred = effect_sum / effect_num
        sigma_pred = torch.sqrt(torch.sum((mask * (diameters - mu_pred)**2)) / effect_num)
        logvar_pred = torch.log((sigma_pred ** 2))
        var_pred = torch.exp(logvar_pred)
        
        logvar_true = torch.log(sigma_true ** 2)
        var_true = torch.exp(logvar_true)

        # Compute KL divergence
        kl_div = 0.5 * (logvar_true - logvar_pred + (var_pred + (mu_pred - mu_true)**2) / var_true - 1)
        return kl_div.mean()

    @staticmethod
    def loss_rve_overlap(rve: RVE, xs: torch.Tensor,
                is_fixed_diameter: bool = True,
                critical_distance_between_fibres: float = 0.001
                ) -> Dict[str, torch.Tensor]:
        '''
        Calculate the overlap of fibres in the RVE and ghost domain.

        Parameters
        ----------
        rve : RVE
            The RVE object.

        xs : torch.Tensor [n_sample, n_fibre_max, n_fibre_param]
            The predicted fibre parameters.

        is_fixed_diameter : bool
            Whether the diameter of the fibres is fixed. Default: True.

        critical_distance_between_fibres : float
            The critical distance between fibres. Default: 0.001.

        Returns
        -------
        loss_overlap_rve : torch.Tensor [1]
            The loss of the fibre intersection within the RVE.

        loss_overlap_ghost : torch.Tensor [1]
            The loss of the fibre intersection between the RVE fibres and ghost fibres.
        '''
        rve_fibre_params = xs.cpu().detach().numpy()

        ghost_fibre_numbers, ghost_fibre_indexes, ghost_fibres_displacements = \
            rve.get_ghost_fibres(rve_fibre_params, info=False)
        
        ghost_fibre_params_tensor = rve.assemble_ghost_fibres(xs, 
                ghost_fibre_numbers, ghost_fibre_indexes, ghost_fibres_displacements)

        dis_rve_tensor_tensor   = Loss_RVE.cal_distance_between_point_sets(xs[:,:,:2], xs[:,:,:2])
        dis_ghost_tensor_tensor = Loss_RVE.cal_distance_between_point_sets(xs[:,:,:2], ghost_fibre_params_tensor[:,:,:2])

        if is_fixed_diameter:
            
            fibre_overlap_rve_tensor   = Loss_RVE.cal_fibre_overlap(dis_rve_tensor_tensor,   
                                            xs[:,:,2].detach(), xs[:,:,2].detach(), is_same_group=True)
            fibre_overlap_ghost_tensor = Loss_RVE.cal_fibre_overlap(dis_ghost_tensor_tensor, 
                                            xs[:,:,2].detach(), ghost_fibre_params_tensor[:,:,2].detach())

        else:
            
            fibre_overlap_rve_tensor   = Loss_RVE.cal_fibre_overlap(dis_rve_tensor_tensor,   xs[:,:,2], xs[:,:,2], is_same_group=True)
            fibre_overlap_ghost_tensor = Loss_RVE.cal_fibre_overlap(dis_ghost_tensor_tensor, xs[:,:,2], ghost_fibre_params_tensor[:,:,2])


        loss_overlap_rve = Loss_RVE.loss_fibre_intersection(fibre_overlap_rve_tensor,   
                                critical_distance_between_fibres=critical_distance_between_fibres)
        
        loss_overlap_ghost  = Loss_RVE.loss_fibre_intersection(fibre_overlap_ghost_tensor, 
                                critical_distance_between_fibres=critical_distance_between_fibres)
        

        results = {
            'loss_overlap_rve': loss_overlap_rve,
            'loss_overlap_ghost': loss_overlap_ghost,
            'rve_fibre_params': rve_fibre_params,
            'ghost_fibre_numbers': ghost_fibre_numbers,
            'ghost_fibre_params_tensor': ghost_fibre_params_tensor,
            'fibre_overlap_rve_tensor': fibre_overlap_rve_tensor,
            'fibre_overlap_ghost_tensor': fibre_overlap_ghost_tensor
        }

        return results


