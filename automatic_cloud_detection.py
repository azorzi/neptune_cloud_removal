"""
Neptune Bright Methane Cloud Detection and Removal
Single-band clear atmosphere model using FITS images

Author: Andrea Zorzi
Date: 2026-01-22

Requirements:
    astropy
    numpy
    scipy
    scikit-learn
    scikit-image
    matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy import ndimage
from sklearn.linear_model import HuberRegressor, RANSACRegressor
from sklearn.preprocessing import PolynomialFeatures
import warnings
import glob
from matplotlib.path import Path
warnings.filterwarnings('ignore')


class NeptuneCloudDetector:
    """
    Detect and remove bright methane clouds on Neptune using a robust
    clear-atmosphere background model fitted to single-band images.
    """
    
    def __init__(self, fits_filepath, extension=None, verbose=True):
        """
        Initialize detector and load FITS file.
        
        Parameters
        ----------
        fits_filepath : str
            Path to FITS file containing Neptune methane image
        extension : int or None
            FITS HDU extension to use. If None, auto-detect first HDU with data.
        verbose : bool
            Print status messages
        """
        self.filepath = fits_filepath
        self.verbose = verbose
        self.image = None
        self.header = None
        self.background_2d = None
        self.residuals_2d = None
        self.cloud_mask = None
        self.sigma_noise = None
        self.extension_used = None
        
        self._load_fits(extension)
    
    def _load_fits(self, extension=None):
        """Load image data and header from FITS file."""
        if self.verbose:
            print(f"Loading FITS file: {self.filepath}")
        
        try:
            with fits.open(self.filepath) as hdul:
                if self.verbose:
                    print(f"  Total HDUs in file: {len(hdul)}")
                
                image_data = None
                header = None
                hdu_index = None
                
                # If extension specified, use it
                if extension is not None:
                    hdu = hdul[extension]
                    if hdu.data is not None:
                        image_data = hdu.data
                        header = hdu.header
                        hdu_index = extension
                    else:
                        raise ValueError(
                            f"HDU {extension} exists but contains no data. "
                            f"Try a different extension."
                        )
                else:
                    # Auto-detect: find first HDU with data
                    for i, hdu in enumerate(hdul):
                        if hdu.data is not None:
                            image_data = hdu.data
                            header = hdu.header
                            hdu_index = i
                            break
                
                if image_data is None:
                    raise ValueError(
                        "No image data found in any HDU. "
                        "Check that the FITS file contains image data, "
                        "or specify the correct extension parameter."
                    )
                
                ## Consider only emi>0.2
                filepath_emi=self.filepath[:-9]+'mu_proj.fits'
                with fits.open(filepath_emi) as hdul:
                    emi=hdul[0].data
                filepath_inc=self.filepath[:-9]+'mu0_proj.fits'
                with fits.open(filepath_inc) as hdul:
                    inc=hdul[0].data
                filepath_lat=self.filepath.split('_rotate')[0]+'_lat_proj.fits'
                with fits.open(filepath_lat) as hdul:
                    lat=hdul[0].data
                valid_mask=valid_mask=(emi>0.2) & (inc>0.2) & (image_data>0)
                image_data = np.where(valid_mask, image_data, np.nan)

                self.image = np.asarray(image_data).astype(np.float64)
                self.header = header
                self.extension_used = hdu_index
                self.date_obs=self.header['DATE-OBS']
                self.time_obs=self.header['TIME-OBS']
                self.latitudes=np.asarray(lat).astype(np.float64)

                try:
                    self.filter=self.header['FILTER']
                except:
                    self.filter=self.header['FILTNAM1']
                
                if self.verbose:
                    print(f"  Using HDU {hdu_index}")
                    print(f"  Image shape: {self.image.shape}")
                    print(f"  Data type: {self.image.dtype}")
                    print(f"  Min/Max: {np.nanmin(self.image):.2f} / "
                          f"{np.nanmax(self.image):.2f}")
        except Exception as e:
            print(f"Error loading FITS file: {e}")
            raise
    
    def fit_background(self, method='huber', poly_degree=2, 
                       huber_epsilon=1.35, ransac_threshold=None):
        """
        Fit a smooth 2D polynomial background model using robust regression.
        
        Parameters
        ----------
        method : str
            'huber' (default, recommended) or 'ransac'
        poly_degree : int
            Polynomial degree (1=linear, 2=quadratic, etc.)
        huber_epsilon : float
            Huber regressor epsilon parameter (robustness tuning)
        ransac_threshold : float
            RANSAC residual threshold; if None, auto-computed from std dev
        
        Returns
        -------
        None (sets self.background_2d)
        """
        if self.image is None:
            raise ValueError("No image loaded. Call _load_fits() first.")
        
        ny, nx = self.image.shape
        
        # Create coordinate grids and flatten
        y_coord, x_coord = np.mgrid[0:ny, 0:nx]
        x_flat = x_coord.ravel()
        y_flat = y_coord.ravel()
        I_flat = self.image.ravel()
        
        # Remove NaN/invalid values
        valid = ~(np.isnan(I_flat) | np.isinf(I_flat))
        x_flat = x_flat[valid]
        y_flat = y_flat[valid]
        I_flat = I_flat[valid]
        
        if self.verbose:
            print(f"\nFitting background model ({method})...")
            print(f"  Valid pixels: {len(I_flat)} / {ny * nx}")
            print(f"  Polynomial degree: {poly_degree}")
        
        # Create polynomial features
        X = np.column_stack([x_flat, y_flat])
        poly = PolynomialFeatures(degree=poly_degree, include_bias=True)
        X_poly = poly.fit_transform(X)
        
        if method == 'huber':
            # Huber regression: robust, automatic outlier handling
            regressor = HuberRegressor(
                epsilon=huber_epsilon,
                max_iter=1000,
                tol=1e-5,
                alpha=0.0  # No L2 regularization
            )
            regressor.fit(X_poly, I_flat)
            I_pred = regressor.predict(X_poly)
            
        elif method == 'ransac':
            # RANSAC: extremely robust, fits subset of points
            if ransac_threshold is None:
                ransac_threshold = np.std(I_flat) * 1.5
            
            regressor = RANSACRegressor(
                estimator=None,  # Default linear regressor
                min_samples=max(50, len(I_flat) // 100),
                residual_threshold=ransac_threshold,
                max_trials=200,
                random_state=42
            )
            regressor.fit(X_poly, I_flat)
            I_pred = regressor.predict(X_poly)
            
            if self.verbose:
                n_inliers = np.sum(regressor.inlier_mask_)
                print(f"  RANSAC inliers: {n_inliers} / {len(I_flat)}")
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Map back to 2D
        background_flat = np.full(ny * nx, np.nan)
        background_flat[valid] = I_pred
        self.background_2d = background_flat.reshape((ny, nx))
        
        if self.verbose:
            print(f"  Background fitted.")

    
    def compute_residuals(self,mad_percentile=50):
        """
        Compute residuals (image - background model) and estimate noise.
        
        Returns
        -------
        None (sets self.residuals_2d, self.sigma_noise)
        """
        if self.background_2d is None:
            raise ValueError("Background not fitted. Call fit_background() first.")
        
        if self.verbose:
            print("\nComputing residuals...")
        
        # Residuals
        self.residuals_2d = self.image - self.background_2d
        
        # Robust noise estimation using Median Absolute Deviation (MAD)
        # Focus on the lower half (faintest pixels, likely cloud-free)
        residuals_flat = self.residuals_2d[~np.isnan(self.residuals_2d)].ravel()
        sorted_residuals = np.sort(np.abs(residuals_flat))
        
        # MAD from lower half (faintest)
        percentile_idx = len(sorted_residuals) * mad_percentile // 100
        lower_half = sorted_residuals[:percentile_idx]
        median_abs_dev = np.median(lower_half)
        
        # Convert MAD to sigma (for Gaussian): sigma â‰ˆ 1.4826 * MAD
        self.sigma_noise = 1.4826 * median_abs_dev
        print(self.sigma_noise)
        
        if self.verbose:
            print(f"  Median Absolute Deviation (lower half): {median_abs_dev:.4f}")
            print(f"  Estimated noise (1-sigma): {self.sigma_noise:.4f}")
            print(f"  Residuals range: [{np.nanmin(self.residuals_2d):.4f}, "
                  f"{np.nanmax(self.residuals_2d):.4f}]")
    
    def detect_clouds(self, k_threshold=4.0, min_cloud_size=5):
        """
        Detect bright methane clouds as outliers above the background.
        
        Parameters
        ----------
        k_threshold : float
            Detection threshold in units of sigma (default 4.0)
        min_cloud_size : int
            Minimum connected-component size to count as a cloud (default 5 pixels)
        
        Returns
        -------
        cloud_mask : ndarray (bool)
            Boolean mask where True = cloud pixel
        """
        if self.residuals_2d is None:
            raise ValueError("Residuals not computed. Call compute_residuals() first.")
        
        if self.verbose:
            print(f"\nDetecting clouds (threshold = {k_threshold}Ïƒ)...")
        
        # Initial detection: positive residuals > k * sigma
        threshold_value = k_threshold * self.sigma_noise
        cloud_mask_raw = self.residuals_2d > threshold_value
        
        # Remove small noise artifacts via connected-component analysis
        labeled_array, num_features = ndimage.label(cloud_mask_raw)
        cloud_areas = ndimage.sum(
            cloud_mask_raw.astype(int), labeled_array, range(num_features + 1)
        )
        
        # Keep only clouds above minimum size
        large_clouds = np.where(cloud_areas >= min_cloud_size)[0]
        self.cloud_mask = np.isin(labeled_array, large_clouds)
        
        n_clouds = len(large_clouds) - 1  # Exclude background label 0
        n_cloud_pixels = np.sum(self.cloud_mask)
        
        if self.verbose:
            print(f"  Cloud objects detected: {n_clouds}")
            print(f"  Cloud pixels: {n_cloud_pixels} ({100*n_cloud_pixels/self.image.size:.2f}%)")
            print(f"  Threshold value: {threshold_value:.4f}")
        
        return self.cloud_mask

    def detect_clouds_manual_addition(self,verts_file):
        """
        Detect bright methane clouds as outliers above the background.
        
        Parameters
        ----------
        k_threshold : float
            Detection threshold in units of sigma (default 4.0)
        min_cloud_size : int
            Minimum connected-component size to count as a cloud (default 5 pixels)
        
        Returns
        -------
        cloud_mask : ndarray (bool)
            Boolean mask where True = cloud pixel
        """
        polygons = {}
        with open(verts_file, "r") as f:
            for line in f:
                if line.startswith('#') or not line:
                    continue
                parts = line.strip().split()
                if not parts:
                    continue
                    
                fname = parts[0]                    # first: filename
                pairs = parts[1:]                   # rest: "x0,y0" "x1,y1" ...
                
                # Split each pair and flatten
                coords_flat = []
                for pair in pairs:
                    x, y = pair.split(',')
                    coords_flat.extend([float(x), float(y)])
                    
                verts = np.array(coords_flat).reshape(-1, 2)

                if fname not in polygons:
                    polygons[fname] = []
                polygons[fname].append(verts)
                # print(f"{fname}: {verts.shape[0]} vertices")

        ny, nx = self.image.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        coords = np.vstack((xx.ravel(), yy.ravel())).T

        target_fname = self.filepath.split('/')[-1][:18]
        # exit(1)
        if target_fname in polygons:
            polygon_mask = np.zeros(ny*nx,dtype=bool)
            for verts in polygons[target_fname]:
                path = Path(verts)
                polygon_mask |= path.contains_points(coords)
            polygon_mask = polygon_mask.reshape(self.image.shape)
            self.cloud_mask |= polygon_mask
        if self.verbose:
            print(f"  Cloud objects detected from manual selection")
        
        return self.cloud_mask

    
    def remove_clouds_nan(self):
        """
        Remove clouds by setting them to NaN. For scientific analysis.
        
        Returns
        -------
        image_cleaned : ndarray
            Image with cloud pixels set to NaN
        """
        if self.cloud_mask is None:
            raise ValueError("Cloud mask not computed. Call detect_clouds() first.")
        
        image_cleaned = self.image.copy()
        image_cleaned[self.cloud_mask] = np.nan
        image_cleaned[:,0] = np.nan
        image_cleaned[:,-1] = np.nan
        image_cleaned[-1,:] = np.nan
        image_cleaned[0,:] = np.nan
        
        if self.verbose:
            print(f"\nCloud removal (NaN): {np.sum(self.cloud_mask)} pixels masked")
        
        return image_cleaned
    
   
    def plot_results(self, figsize=(8,5), cmap='gray', output_file=None,pdf=None):
        """
        Visualize detection results with colorbar aligned to panel 4.
        
        Parameters
        ----------
        figsize : tuple
            Figure size (width, height)
        cmap : str
            Colormap for intensity images
        output_file : str, optional
            If provided, save figure to this file
        
        Returns
        -------
        fig : matplotlib.figure.Figure
        axes : ndarray of matplotlib.axes.Axes
        """
        if self.background_2d is None or self.cloud_mask is None:
            print("Warning: Not all analyses complete. Plotting available data.")
        
        import matplotlib.gridspec as gridspec
        
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1, 1, 0.05],
                               height_ratios=[1, 1], hspace=0.3, wspace=0.3)
        
        # Create axes
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[1, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 1])
        cbar_ax = fig.add_subplot(gs[1, 2])  # Colorbar aligned to row 1 (panel 4)
        cbar_res = fig.add_subplot(gs[0, 2])  # Colorbar aligned to row 1 (panel 4)

        pos = cbar_ax.get_position()
        # Manually adjust height (and optionally y-position)
        new_height = 0.25      # 50% of figure height
        new_bottom = 0.15      # where the colorbar should start vertically
        cbar_ax.set_position([pos.x0, new_bottom, pos.width, new_height])

        pos = cbar_res.get_position()
        # Manually adjust height (and optionally y-position)
        new_height = 0.25      # 50% of figure height
        new_bottom = 0.59      # where the colorbar should start vertically
        cbar_res.set_position([pos.x0, new_bottom, pos.width, new_height])
        
        axes = np.array([[ax0, ax1], [ax2, ax3]])
        
        # Get vmin/vmax for intensity images
        vmin = np.nanmin(self.image)
        vmax = np.nanmax(self.image)
        
        # Panel 1: Original image
        im0 = ax0.imshow(self.image, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
        ax0.set_title('Original Image')
        ax0.set_xlabel('X (pixels)')
        ax0.set_ylabel('Y (pixels)')
        
        # Panel 2: Fitted background
        if self.background_2d is not None:
            im1 = ax1.imshow(self.background_2d, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
            ax1.set_title('Fitted Clear Atmosphere Model')
            ax1.set_xlabel('X (pixels)')
            ax1.set_ylabel('Y (pixels)')
        
        # Panel 3: Residuals
        if self.residuals_2d is not None:
            im2 = ax2.imshow(self.residuals_2d, cmap='RdBu_r', origin='lower')
            ax2.set_title('Residuals (Image - Model)')
            ax2.set_xlabel('X (pixels)')
            ax2.set_ylabel('Y (pixels)')
            cbar = plt.colorbar(im2, cax=cbar_res, label='Residual')
            if self.sigma_noise is not None:
                cbar.ax.axhline(self.sigma_noise, color='red', linestyle='--',
                                   label=f'Ïƒ={self.sigma_noise:.4f}')
        
        # Panel 4: Cloud mask
        if self.cloud_mask is not None:
            masked_image = np.ma.array(self.image, mask=self.cloud_mask)
            ax3.imshow(masked_image, cmap=cmap, origin='lower', vmin=vmin, vmax=vmax)
            # ax3.imshow(masked_image, cmap='Reds', origin='lower', alpha=0.8)
            ax3.set_title('Detected Cloud Mask')
            ax3.set_xlabel('X (pixels)')
            ax3.set_ylabel('Y (pixels)')
            CS=ax3.contour(self.latitudes,levels=[-75,-65,-50,-30,5,20,35],colors='red')
            
            # Add statistics
            n_clouds = np.sum(self.cloud_mask)
            pct = 100 * n_clouds / self.image.size
        
        # Single shared colorbar aligned to panel 4 (bottom right)
        cbar = plt.colorbar(im0, ax=ax3, cax=cbar_ax, label='Intensity',pad=0.02, fraction=0.046)
        cbar_ax.tick_params(labelsize=9)
        title='%s (%s, %s)'%(self.filepath.split('/')[-1],self.date_obs,self.filter)
        plt.suptitle(title)
        
        if output_file:
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            if self.verbose:
                print(f"\nPlot saved to: {output_file}")

        if pdf is not None:
            pdf.savefig(fig, bbox_inches='tight')
            if self.verbose:
                print(f"Plot added to PDF")
        
        return fig, axes
    
    def save_results(self, cloud_mask_fits=None, cleaned_image_fits=None, 
                     background_fits=None):
        """
        Save detection results to FITS files.
        
        Parameters
        ----------
        cloud_mask_fits : str, optional
            Output file for cloud mask
        cleaned_image_fits : str, optional
            Output file for cleaned image (clouds = NaN)
        background_fits : str, optional
            Output file for fitted background model
        """
        # if self.cloud_mask is None:
        #     raise ValueError("No cloud mask to save. Run detect_clouds() first.")
        
        if cloud_mask_fits:
            fits.writeto(self.filepath+'_clouds_mask_nonmanual.fits', self.cloud_mask.astype(np.uint8), 
                        overwrite=True)
            if self.verbose:
                print('Cloud mask saved to: '+self.filepath+'_clouds_mask.fits')
        
        if cleaned_image_fits:
            cleaned = self.remove_clouds_nan()
            fits.writeto(self.filepath+'_noclouds.fits', cleaned, overwrite=True)
            print('written')
            if self.verbose:
                print(f"Cleaned image saved to: {cleaned_image_fits}")
        
        if background_fits:
            fits.writeto(self.filepath+'_background.fits', self.background_2d, overwrite=True)
            if self.verbose:
                print(f"Background model saved to: {background_fits}")
        
        
# ============================================================================
# MAIN EXECUTION
# ============================================================================

def process_neptune_image(fits_file, output_dir='./results', k_threshold=4.0,
                          min_cloud_size=5, method='huber', poly_degree=2, 
                          mad_percentile=50, extension=None,
                          edge_width=10):
    """
    Full pipeline: load, fit background, detect clouds, visualize, save.
    
    Parameters
    ----------
    fits_file : str
        Path to input FITS file
    output_dir : str
        Output directory for results
    k_threshold : float
        Cloud detection threshold (sigma)
    min_cloud_size : int
        Minimum cloud size (pixels)
    method : str
        Background fitting method ('huber' or 'ransac')
    poly_degree : int
        Polynomial degree for background fit
    extension : int or None
        FITS extension to use; None = auto-detect
    
    Returns
    -------
    detector : NeptuneCloudDetector
        Detector object with results
    """
    import os
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize detector
    detector = NeptuneCloudDetector(fits_file, extension=extension, verbose=False)

    if detector.filter[:2]=='F4' or detector.filter[:2]=='F5':
        print('Skipping since filter is %s'%(detector.filter))
        pass
    else:
        detector.fit_background(method=method, poly_degree=poly_degree)

        
        # Compute residuals
        detector.compute_residuals(mad_percentile=mad_percentile)
        
        # Detect clouds
        detector.detect_clouds(k_threshold=k_threshold, min_cloud_size=min_cloud_size)

        # Find manually detected clouds, if any
        detector.detect_clouds_manual_addition(verts_file='cloud_data_deproj.inp')

        # Plot results
        plot_file = os.path.join(output_dir, 'cloud_detection_results.png')
        detector.plot_results(output_file=plot_file)
        
        # Save results
        detector.save_results(
            cloud_mask_fits='True',
            cleaned_image_fits=None,
            background_fits=None
        )
    
    return detector

def save_detectors_to_pdf(detectors, output_file='detectors_results.pdf', figsize=(8,5), cmap='gray'):
    """
    Save all detector plots to separate pages in a single PDF file.
    
    Parameters
    ----------
    detectors : list of NeptuneCloudDetector
        List of detector objects with completed analyses
    output_file : str
        Path to output PDF file
    figsize : tuple
        Figure size (width, height)
    cmap : str
        Colormap for intensity images
    """
    from matplotlib.backends.backend_pdf import PdfPages
    
    with PdfPages(output_file) as pdf:
        for i, detector in enumerate(detectors, 1):
            print(f"Adding detector {i}/{len(detectors)} to PDF...")
            detector.plot_results(figsize=figsize, cmap=cmap, pdf=pdf)
            plt.close('all')
    
    print(f"\nPDF saved: {output_file}")
    print(f"Total pages: {len(detectors)}")


if __name__ == '__main__':
    # Example usage:
    # detector = process_neptune_image('neptune_ch4_band.fits', output_dir='./neptune_results')
    
    print("Neptune Cloud Detection Pipeline")
    print("=" * 60)
    print("Usage:")
    print("  detector = NeptuneCloudDetector('image.fits')")
    print("  detector.fit_background(method='huber')")
    print("  detector.compute_residuals()")
    print("  detector.detect_clouds(k_threshold=4.0)")
    print("  detector.plot_results()")
    print("  detector.save_results(...)")
    print("\nOr use the full pipeline:")
    print("  detector = process_neptune_image('image.fits')")
    print("\nFor FITS files with data in non-primary HDU:")
    print("  detector = process_neptune_image('image.fits', extension=1)")


    files=sorted(glob.glob('data/*_drz.fits_rotate.fits_proj.fits'))

    dirfile='data/'
    detectors = []
    for ifile,file in enumerate(files):
        detector = process_neptune_image(
            dirfile+file,
            output_dir='./results',
            k_threshold=3.5,          # Detection sensitivity
            min_cloud_size=4,         # Minimum cloud pixels
            method='huber',           # 'huber' or 'ransac'
            mad_percentile=25,
            poly_degree=2             # Polynomial background fit degree
        )
        print(ifile,file.split('/')[-1],detector.date_obs,detector.time_obs,detector.filter)
        detectors.append(detector)

    save_detectors_to_pdf(detectors, output_file='removal_2015_f845m.pdf')