import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List
from scipy.spatial import Delaunay, KDTree
from shapely.geometry import Point, box

import torch

'''
Class for feature extraction of the representative volume element (RVE).

'''

class RVE_feature_2D():
    '''
    Class for feature extraction of the representative volume element (RVE).
    Parameters
    ----------
    fibre_coords : ndarray
        Array of fibre coordinates.
    
    fibre_diams : ndarray
        Array of fibre diameters.
        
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
        
    fibre_diams : ndarray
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
    def __init__(self, FIBRE_PARAMS, threshold: float = 0.003, 
                 img_size_scaled: Tuple[float, float] = (1, 1)) -> None:
        
        self.n_rve = FIBRE_PARAMS.shape[0]
        self.fibre_coords = FIBRE_PARAMS[:,:,0:2]
        self.fibre_diams = FIBRE_PARAMS[:,:,-1]
        self.img_width = img_size_scaled[0]
        self.img_height = img_size_scaled[1]
        self.img_area_scaled = img_size_scaled[0] * img_size_scaled[1]
        
        self.calcu_vf()
        self.perform_triangulation()
        self.calc_rrp_ratio(threshold)

    @staticmethod
    def triangle_area(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        '''
        Calculate the area of a triangle given its vertices.
        
        Parameters
        ----------
        p1, p2, p3 : ndarray
            Coordinates of the triangle vertices.
        
        Returns
        -------
        float
            Area of the triangle.
        '''
        return 0.5 * np.abs(
            p1[0] * (p2[1] - p3[1]) +
            p2[0] * (p3[1] - p1[1]) +
            p3[0] * (p1[1] - p2[1])
        )
        
    @staticmethod
    def subtended_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        '''
        Calculate the angle subtended by the fibre in the triangle.
        
        Parameters
        ----------
        p1, p2, p3 : ndarray
            Coordinates of the triangle vertices.
        
        Returns
        -------
        float
            Subtended angle at p1.
        '''
        
        a = np.linalg.norm(p2 - p3)
        b = np.linalg.norm(p1 - p3)
        c = np.linalg.norm(p1 - p2)
        angle = np.arccos((a**2 + b**2 - c**2) / (2 * a * b))
        
        return angle
    
    def calcu_vf(self):
        '''
        Calculate the volume fraction of the fibres in the image.
        '''
        
        image_poly = box(0, 0, self.img_width, self.img_height)  # Image boundary
        
        n_rve = self.fibre_coords.shape[0]
        self.vf = np.zeros(n_rve)
        for i in range(n_rve):
            fibre_coords = self.fibre_coords[i]
            fibre_diams = self.fibre_diams[i]
            
            total_intersection_area = 0.0
            # Calculate the area of the intersection between the fibre and the image
            for center, diameter in zip(fibre_coords, fibre_diams):
                radius = diameter / 2.0
                fibre_circle = Point(center).buffer(radius)
                fibre_clip = fibre_circle.intersection(image_poly)
                total_intersection_area += fibre_clip.area
            vf = total_intersection_area / (self.img_width * self.img_height)
            
            self.vf[i] = vf

    def perform_triangulation(self) -> Tuple[Delaunay, List[float]]:
        '''
        Perform Delaunay triangulation and calculate the areas of the triangles.        
        '''
        
        self.tri_info = []
        rrp_areas_list = []
        
        for i in range(self.n_rve):
            fibre_coord = self.fibre_coords[i]
            fibre_diam = self.fibre_diams[i]
            areas_temp = []
            tri = Delaunay(fibre_coord)
            
            for simplex in tri.simplices:
                p1, p2, p3 = fibre_coord[simplex]
                d1, d2, d3 = fibre_diam[simplex]
                a1 = self.subtended_angle(p3, p2, p1)
                a2 = self.subtended_angle(p1, p3, p2)
                a3 = self.subtended_angle(p1, p2, p3)
                fibre_area = 0.5 * ((d1/2)**2*a1 + (d2/2)**2*a2 + (d3/2)**2*a3)
                area = self.triangle_area(p1, p2, p3) - fibre_area
                areas_temp.append(area)
                
            rrp_areas_list.append(areas_temp)
            self.tri_info.append(tri)
        
        # Determine the maximum shape among all arrays
        max_shape = max(len(rrp) for rrp in rrp_areas_list)

        rrp_areas_temp = np.zeros((len(rrp_areas_list), max_shape))

        # Fill the new array with values from the original arrays
        for i, area in enumerate(rrp_areas_list):
            rrp_areas_temp[i, :len(area)] = area

        self.rrp_areas = rrp_areas_temp
    
    def calc_rrp_ratio(self, threshold: float = 0.003):
        '''
         Calculate the ratio of the resin-rich pocket to the image size.
        
        Parameters
        ----------
        threshold : float, optional
            Threshold for determining significant areas (default is 0.003).
        
          '''
                
        # Create a boolean mask where elements are >= threshold
        mask = self.rrp_areas >= threshold

        rrp_sum = np.sum(self.rrp_areas * mask, axis=1)
            
        self.rrp_ratio = rrp_sum / self.img_area_scaled
    
    def plot_triangulation(self, image: np.ndarray, index_img: int = 0, 
                           threshold: float = 0.003, save_as: str = None, show: bool = False) -> Tuple[plt.Figure, plt.Axes]:
        '''
        Plot the Delaunay triangulation with area coloring.
        
        Parameters
        ----------
        image : ndarray
            The image data to be displayed as background.
            
        index_img : int, optional
            Index of the image to plot (default is 0).
            
        threshold : float, optional
            Threshold for coloring the areas (default is 0.003).
            
        save_as : str or None, optional
            File name for saving the figure. If None, the figure is not saved (default is None).
        
        show : bool, optional
            If True, display the plot. Default is False.
        
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object.
            
        ax : matplotlib.axes.Axes
            The axes object.
            
        '''
        scale = 1
        if image is not None:
            scale = image.shape[0] # We assume the image size is square
        tri = self.tri_info[index_img]
        rrp_area = self.rrp_areas[index_img]
        fibre_coord = self.fibre_coords[index_img]
        # fibre_diam = self.fibre_diams[index_img]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        for i, simplex in enumerate(tri.simplices):
            p1, p2, p3 = fibre_coord[simplex]*scale
            x = [p1[0], p2[0], p3[0], p1[0]]
            y = [p1[1], p2[1], p3[1], p1[1]]
            color = 'cyan' if rrp_area[i] >= threshold else 'lightgrey'
            ax.fill(x, y, color=color, edgecolor='black', alpha=0.5)
        
        ax.imshow(image.T, cmap='gray')
        ax.plot(fibre_coord[:, 0]*scale, fibre_coord[:, 1]*scale, 'ro')
        ax.set_title(f'The ratio of resin-rich pocket to the image {index_img} is {self.rrp_ratio[index_img]:.2f}')
        ax.set_xlabel('X-axis')
        ax.set_ylabel('Y-axis')
        ax.axis('equal')
        ax.axis('off')
        
        if save_as is not None:
            plt.savefig(save_as, dpi=300)
            plt.close(fig)
        
        if show:
            plt.show()
        
        return fig, ax
    
class RVE_randomness():
    """
    Class for analyzing the randomness of fibre distributions in a representative volume element (RVE).

    Parameters
    ----------
    FIBRE_PARAMS : ndarray
        Array of shape (n_rve, fibre_num, 3), where each entry contains the x and y coordinates and diameter of a fibre.

    Attributes
    ----------
    n_rve : int
        Number of RVE samples.
    
    fibre_num : int
        Number of fibres in each RVE.
    
    fibre_coords : ndarray
        Array of shape (n_rve, fibre_num, 2) containing the coordinates of the fibres.
        
    fibre_diams : ndarray
        Array of shape (n_rve, fibre_num) containing the diameters of the fibres.
        
    f_dist_1st : ndarray
        Array of shape (n_rve, fibre_num) containing the sorted distances to the 1st nearest neighbour for each fibre.
        
    f_dist_10th : ndarray
        Array of shape (n_rve, fibre_num) containing the sorted distances to the 10th nearest neighbour for each fibre.
        
    p_dist_1st : ndarray
        Array of shape (n_rve, fibre_num) containing the sorted distances to the 1st nearest neighbour for each Poisson model point.
        
    p_dist_10th : ndarray
        Array of shape (n_rve, fibre_num) containing the sorted distances to the 10th nearest neighbour for each Poisson model point.
    
    d_index_1st : float
        Measure of randomness based on the 1st nearest neighbour distances.
        
    d_index_10th : float
        Measure of randomness based on the 10th nearest neighbour distances.
    """
    def __init__(self, FIBRE_PARAMS, rve_fibre_numbers, img_size=1) -> None:
        self.n_rve = FIBRE_PARAMS.shape[0]
        self.n_fibre_max =FIBRE_PARAMS.shape[1]
        self.rve_fibre_numbers = rve_fibre_numbers
        
        self.fibre_coords = FIBRE_PARAMS[:,:,0:2]
        self.fibre_diams = FIBRE_PARAMS[:,:,-1]
        
        self.D_value = {}
        
        d_index_1st_list = []
        d_index_10th_list = []
        
        for i in range(self.n_rve):
            fibre_num = self.rve_fibre_numbers[i]
            fibre_coords = self.fibre_coords[i][:fibre_num]
           
            # Calculate the nearest distance for fibres
            self.f_dist_1st, self.f_dist_10th = self.calc_nearest_dist(fibre_coords)
            
            # Generate the poisson points and calculate the nearest distance
            poisson_coords = self.gen_poisson_model(fibre_num, img_size)
            self.p_dist_1st, self.p_dist_10th = self.calc_nearest_dist(poisson_coords)
            
            # Calculate the randomness
            d_index_1st, d_index_10th = self.calc_randomness()
            
            d_index_1st_list.append(d_index_1st)	
            d_index_10th_list.append(d_index_10th)
            
        self.D_value['d_index_1st'] = d_index_1st_list
        self.D_value['d_index_10th'] = d_index_10th_list
        
    @staticmethod
    def gen_poisson_model(fibre_num, img_size=1) -> np.ndarray:
        '''
        Generate a Poisson distribution model for fiber placement.

       Returns
        -------
        poisson_coords : ndarray
            Array of shape (n_rve, fibre_num, 2) containing Poisson-distributed fibre coordinates.
        '''

        poisson_coords = np.random.rand(fibre_num, 2)*img_size

        return poisson_coords

    @staticmethod
    def kdtree_nn_dist(points_sets, k=11) -> Tuple[np.ndarray, np.ndarray]:
        """
        Finds and sorts the nearest neighbor distances and indices for each point in each dataset using KDTree.

         Parameters
        ----------
        points_sets : numpy.ndarray
            A 3D array of shape (n_rve, fibre_num, 2) where each RVE along the first axis represents all fibres in an RVE.
        k : int
            The number of nearest neighbors to find (including the point itself).

        Returns
        -------
        all_distances : numpy.ndarray
            A 3D array of shape (n_rve, fibre_num, k) where each RVE contains the distances to the k nearest neighbors for each fibre.
        
        all_indices : numpy.ndarray
            A 3D array of shape (n_rve, fibre_num, k) where each RVE contains the indices of the k nearest neighbors for each fibre.
        """

        tree = KDTree(points_sets)
        distances, indices = tree.query(points_sets, k=k)
        
        return distances, indices
    
    @staticmethod
    def get_nth_nn(distances, n) -> np.ndarray:
        """
        Extracts the n-th nearest neighbor distances and indices from each list of nearest neighbors.

        Parameters
        ----------
        distances : numpy.ndarray
            A 3D array of shape (n_rve, fibre_num, k) where each RVE contains the distances to the k nearest neighbors for each fibre.
        n : int
            The rank of the nearest neighbor to extract (e.g., 10 for the 10th nearest neighbor, excluding itself).

        Returns
        -------
        nth_distances : numpy.ndarray
            A 2D array of shape (n_rve, fibre_num) containing the n-th nearest neighbor distances for each fibre in each RVE.
        """
        
        if n >= distances.shape[1]:
            print(f'The rank of the nearest neighbor is less than {n}')
            return np.full(distances.shape[:1], np.nan)
        
        nth_distances = distances[:, n]
        # nth_indices = indices[:, n]
        
        return nth_distances

    def calc_nearest_dist(self, coords) -> Tuple[np.ndarray, np.ndarray]:
        '''
        Calculate the nearest fibre distance and then sort it.

        Parameters
        ----------
        coords : ndarray
            Array of shape (n_rve, fibre_num, 2) containing the coordinates of the fibres.

        Returns
        -------
        dist_1st_sorted : ndarray
            Array of shape (n_rve, fibre_num) containing the sorted distances to the 1st nearest neighbour.
            
        dist_10th_sorted : ndarray
            Array of shape (n_rve, fibre_num) containing the sorted distances to the 10th nearest neighbour.
        '''
        
        dist, _ = self.kdtree_nn_dist(coords, k=11)
        dist_1st = self.get_nth_nn(dist, 1)
        dist_10st = self.get_nth_nn(dist, 10)

        return np.sort(dist_1st, axis=-1)[::-1], np.sort(dist_10st, axis=-1)[::-1]

    def calc_randomness(self):
        '''
        Calculate the randomness of the fibre distribution.

        Attributes
        ----------
        d_index_1st : float
            Measure of randomness based on the 1st nearest neighbour distances.
            
        d_index_10th : float
            Measure of randomness based on the 10th nearest neighbour distances.
        '''
        # self.d_index_1st = np.mean(np.sum(np.abs(self.f_dist_1st - self.p_dist_1st), axis=1))
        # self.d_index_10th = np.mean(np.sum(np.abs(self.f_dist_10th - self.p_dist_10th), axis=1))

        self.d_index_1st = np.abs(np.sum(self.f_dist_1st - self.p_dist_1st))
        self.d_index_10th = np.abs(np.sum(self.f_dist_10th - self.p_dist_10th))
        
        # self.d_index_1st = np.sum(self.f_dist_1st - self.p_dist_1st)
        # self.d_index_10th = np.sum(self.f_dist_10th - self.p_dist_10th)
        
        return self.d_index_1st, self.d_index_10th
    
    def calc_randomness_degree(self, vf):
        '''
        Calculate the randomness of the fibre distribution. # this is only for our data
        '''
        # This is for paper
        # self.randomness_1st = 1-self.d_index_1st/(1.83*np.sqrt(vf))
        # self.randomness_10th = 1-self.d_index_10th/(0.73*np.sqrt(vf))
        
        self.randomness_1st = 1-self.d_index_1st/(0.58*np.sqrt(vf))
        self.randomness_10th = 1-self.d_index_10th/(0.14*np.sqrt(vf))

        return self.randomness_1st, self.randomness_10th
        