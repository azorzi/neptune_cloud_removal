from astropy.io import fits
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from data_rt import factorIF, noise, cloud_remove_min
from matplotlib.widgets import LassoSelector
from matplotlib.path import Path
import matplotlib.patches as patches
import time as TIME
import matplotlib.gridspec as gridspec
import copy
import glob
from collections import defaultdict

# Store all polygons for each image
selected_polygons = []

def onselect(verts):
	"""
	Callback for freehand LassoSelector.
	'verts' is a list of (x, y) vertices defining the polygon.
	"""
	global selected_polygons
	selected_polygons.append(verts)

	ax = onselect.ax

	# Draw semi-transparent polygon
	poly = patches.Polygon(
		verts,
		closed=True,
		edgecolor='red',
		facecolor='red',
		alpha=0.3,
		linewidth=2
	)
	ax.add_patch(poly)
	ax.figure.canvas.draw_idle()

def live_crop_clouds(files_to_crop):
	fileout = open('cloud_data_deproj_add.inp', 'w')
	fileout.write('# Output file generated from cloud_manual_cropping.py at ')
	fileout.write(TIME.ctime())
	fileout.write('\n')
	fileout.write('# image   polygon_vertices\n')

	datadir = 'data/'
	filenames = files_to_crop

	for ifilename, filename in enumerate(filenames):
		print('Doing file %s (%i of %i)' % (filename, ifilename, len(filenames)))
		if filename in files_to_crop:
			if filename not in existing_filenames:

				global selected_polygons
				selected_polygons = []

				try:
					raw_image = fits.open(datadir + filename)[1].data
				except:
					raw_image = fits.open(datadir + filename)[0].data
				header = fits.open(datadir + filename)[0].header

				cen = fits.open(datadir + filename + '_rotate.fits_proj.fits')[0].data

				filepath_emi=datadir+filename+'_rotate.fits_mu_proj.fits'
				with fits.open(filepath_emi) as hdul:
					emi=hdul[0].data
				filepath_inc=datadir+filename+'_rotate.fits_mu0_proj.fits'
				with fits.open(filepath_inc) as hdul:
					inc=hdul[0].data
				filepath_lat=datadir+filename+'_lat_proj.fits'
				with fits.open(filepath_lat) as hdul:
					lat=hdul[0].data
				valid_mask=valid_mask=(emi>0.2) & (inc>0.2) & (cen>0)
				cen = np.where(valid_mask, cen, np.nan)
				deproj=cen[valid_mask]
				emi_=emi[valid_mask]
				inc_=inc[valid_mask]
				x_minn=np.log(emi_*inc_).flatten()
				y_minn=np.log(emi_*deproj).flatten()

				# Fit the Minnaert function to the data
				zz=np.polyfit(x_minn,y_minn,1)
				k_estimated=zz[0]
				image_data=cen*(inc**(-k_estimated))*(emi**(1-k_estimated))
				cen = np.asarray(cen).astype(np.float64)

				fig = plt.figure(figsize=(10, 8))
				ax = plt.subplot(111)

				ax.imshow(cen, origin='lower', cmap='gray',
						  vmin=np.nanmin(cen), vmax=np.nanmax(cen))
				color_cnt='red'
				contour_levels=[-90,-75,-65,-50,-30,-5,20,50]
				CS=ax.contour(lat, levels=contour_levels, colors=color_cnt, linewidths=1)
					

				print("\nDraw freehand around clouds. Close window when done.")

				# Activate freehand selector
				lasso = LassoSelector(ax, onselect)
				onselect.ax = ax

				# year = tstart.split(' ')[0].split('-')[0].strip()
				# ax.set_title(year + ' ' + filt)
				ax.set_title(filename)

				plt.tight_layout()
				plt.show()

				# Save polygons
				for verts in selected_polygons:
					# Format: x1,y1 x2,y2 x3,y3 ...
					vert_string = " ".join([f"{int(x)},{int(y)}" for x, y in verts])
					fileout.write(f"{filename}   {vert_string}\n")

			else:
				print('Already did for %s' % (filename))
		else:
			pass

	fileout.close()

if __name__=="__main__":
	files_to_crop =[
					'icpf28eqq_drz.fits',
					'icpf28evq_drz.fits',
					'icpf28f4q_drz.fits',
					'icpf28f5q_drz.fits',
					'icpf31iaq_drz.fits',
					'icpf31iuq_drz.fits',
					'icpf32jxq_drz.fits',
					'icpf32k2q_drz.fits',
					'icpf32kbq_drz.fits',
					'icpf32kcq_drz.fits',
					'icsr02rcq_drz.fits',
					'id9924dsq_drz.fits',
					'id9924dxq_drz.fits',
					'id9924e6q_drz.fits',
					'id9924e7q_drz.fits',
					'id9928i1q_drz.fits',
					'id9928i6q_drz.fits',
					'id9928ifq_drz.fits',
					'id9928igq_drz.fits',
					'iduy23ktq_drz.fits',
					'iduy23kyq_drz.fits',
					'iduy28ppq_drz.fits',
					]
	live_crop_clouds(files_to_crop)
