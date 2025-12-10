import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy import units as u
from scipy.optimize import curve_fit
from pybaselines import Baseline
from spectral_cube import SpectralCube
from JWST_tools.LineMappingGaussiansv2 import LineMap,IDEAL_cube
from astropy.visualization import ImageNormalize, MinMaxInterval, PowerStretch
from astropy.constants import c

def gauss(x, amp, mu, sigma, offset):
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + offset

def subtract_continuum(wavelength, flux, lam=1e5, p=0.25, method='asls'):
    base = Baseline(x_data=wavelength)
    fit_func = getattr(base, method)
    cont, _ = fit_func(flux, lam=lam, p=p)
    return cont, flux - cont

def load_lines(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return df

def rmsn(flux, mask=None):
    residual = flux[~mask] if mask is not None else flux
    return np.std(residual)

def fit_gaussians(wave, flux, line_lst, tol=0.02, lam=1e5, p=0.25):
    dets = []
    for _, row in line_lst.iterrows():
        exp_w = row['Wavelength']
        v, Q = row['v'], row['Q']

        mask = (wave > exp_w - tol) & (wave < exp_w + tol)
        x, y = wave[mask], flux[mask]

        if len(x) < 10: continue

        try:
            cont, y_sub = subtract_continuum(x, y, lam=lam, p=p)
            if y_sub.max() < 0: continue
            guess = [y_sub.max(), exp_w, 0.001, 0.0]
            popt, _ = curve_fit(gauss, x, y_sub, p0=guess)
            amp, mu, sigma, offset = popt
            rms=rmsn(y_sub)
            snr = amp / rms
            fwhm = 2.355 * sigma
            fwh= (fwhm / mu) * c.to('km/s').value
            if amp > 0 and abs(mu - exp_w) < tol and np.abs(snr) > 3 and (0.0005 < fwhm < 0.01):
                dets.append({'Lab':exp_w,'Detected': mu, 'v': v, 'Q': Q, 'fwhm': fwhm,'fwh':fwh,'cont_rms':rms,'Fit_peak': amp})
        except:
            continue
    return dets

def extract_spec(fits_path, ra, dec, rad_arcsec=2.0):
    with fits.open(fits_path) as hdul:
        data = hdul[1].data
        hdr = hdul[1].header
        w = WCS(hdr)
        nz = data.shape[0]

        pix_coords = np.zeros((nz, 3))
        pix_coords[:, 2] = np.arange(nz)
        wave = w.wcs_pix2world(pix_coords, 0)[:, 2]

        ny, nx = data.shape[1:]
        sky = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs')
        pix = w.wcs_world2pix([[sky.ra.deg, sky.dec.deg, wave[nz // 2]]], 0)[0]
        pix_x, pix_y = int(pix[0]), int(pix[1])

        if np.isnan(pix_x) or np.isnan(pix_y): raise ValueError("RA/Dec outside image")

        yy, xx = np.ogrid[:ny, :nx]
        dist2 = (xx - pix_x)**2 + (yy - pix_y)**2
        arcsec_per_pix = np.abs(w.wcs.cdelt[1]) * 3600
        pix_radius = rad_arcsec / arcsec_per_pix
        region_spec = data[:, dist2 <= pix_radius**2]

        return wave, np.nanmean(region_spec, axis=1)

def plot_spec(wave, flux, dets, cube_name):
    plt.figure(figsize=(10, 4))
    plt.plot(wave, flux, label="Spectrum")
    for d in dets:
        plt.axvline(d['Detected'], color='r', linestyle='--', alpha=0.6)
        plt.text(d['Detected'], max(flux)*0.9, f"{d['v']}, {d['Q']}", rotation=90, fontsize=6)
    plt.xlabel("Wavelength (μm)")
    plt.ylabel("Flux (MJy/sr)")
    plt.title(f"Z Profile - {cube_name}")
    plt.tight_layout()
    plt.grid(True)
    plt.show()

def line_maps(detected_csv, cube, target, testpix=[25, 25]):
    line_data = pd.read_csv(detected_csv)
    output_dir = f"./{target}/{target}_lineimages"
    os.makedirs(output_dir, exist_ok=True)
    updated_dets = []
    if "nirspec" in cube.lower():
        NIRSp = True
    else:
        NIRSp = False
    for index, row in line_data.iterrows():
        linepeak = row['Detected']
        linename = row['Q']

        Image, LinePeakImage, BI, BJ, NOLineI, NOLineJ, flux, err = LineMap(
            cube, linepeak, linename=linename,
            line_threshold=1.5e7, show_pixelfit=True,
            pix_coord=testpix, NIRSpec=NIRSp, target=target, SaveFITS=True)
        line_fluxint = np.nansum(Image)
        error_map=  f"./hops60/hops60_lineimages/{linename}_{np.round(linepeak, 4)}_error.fits"
        line_errint= np.nan
        with fits.open(cube, memmap=False) as hdulist_temp:
            hdr_temp = hdulist_temp[1].header
            cdelt1_temp = hdr_temp["CDELT1"]
            cdelt2_temp = hdr_temp["CDELT2"]
            pixel_area_steradians = np.abs(cdelt1_temp * cdelt2_temp * (np.pi/180)**2)
        line_error_integrated = pixel_area_steradians * np.sqrt(np.nansum(err**2))
        '''
        if os.path.exists(error_map):
            try:
                with fits.open(error_map) as hdul_err:
                    error_image_map = hdul_err[0].data
                    line_errint = np.sqrt(np.nansum(error_image_map**2))
            except Exception as e:
                print(f"Error loading or processing error map {error_map}: {e}")
        else:
            print(f"Warning: Error map FITS file not found at {error_map}")
        '''

        updated_row = row.to_dict()
        updated_row['Line_Flux(fit)'] = flux
        updated_row['Line_Flux(int)'] = line_fluxint
        updated_row['Line_Error(int)'] = line_error_integrated
        updated_dets.append(updated_row)
        '''
        plt.figure(figsize=(8, 6), dpi=100)
        plt.imshow(Image, origin='lower', vmin=0)
        plt.colorbar(label="Flux")
        plt.scatter(BJ, BI, s=10, marker='x', c='r')
        plt.scatter(NOLineJ, NOLineI, s=10, marker='+', c='r')
        plt.scatter(testpix[0], testpix[1], s=10, marker='o', ec='r', fc='none')
        plt.title(f"{target.upper()} - {linename} Line Map at {linepeak:.2f} µm")
        plt.xlabel("X Pixel")
        plt.ylabel("Y Pixel")
        plt.show()
        '''
    pd.DataFrame(updated_dets).to_csv(detected_csv, index=False)

def velocity(detected_csv, cube, target="target", testpix=[25, 25]):
    line_data = pd.read_csv(detected_csv)
    output_dir = f"./{target}/{target}_lineimages"
    os.makedirs(output_dir, exist_ok=True)
    if "nirspec" in cube.lower():
        NIRSp = True
    else:
        NIRSp = False
    updated_dets=[]
    for index, row in line_data.iterrows():
        linepeak = row['Detected']
        linename = row['Q']

        Image, LinePeakImage, *_ , flux = LineMap(
            cube, linepeak, linename=linename,
            line_threshold=1.5e7, show_pixelfit=True,
            pix_coord=testpix, NIRSpec=NIRSp, target=target, SaveFITS=True)
        shift= ((linepeak - row['Lab']) / linepeak) * c.to('km/s').value
        updated_row = row.to_dict()
        updated_row['Shift(km/s)'] = shift
        updated_dets.append(updated_row)
         # Convert to microns
        velocity_map = ((LinePeakImage - linepeak) / linepeak) * c.to('km/s').value
        '''
        plt.figure(figsize=(8, 6))
        plt.imshow(velocity_map, origin='lower', cmap='CMRmap', vmin=-50, vmax=50)
        plt.colorbar(label='Velocity (km/s)')
        plt.title(f"Velocity Map - {linename} at {linepeak:.2f} µm")
        plt.xlabel('X Pixel')
        plt.ylabel('Y Pixel')
        plt.show()
        '''
    pd.DataFrame(updated_dets).to_csv(detected_csv, index=False)
def main():
    cube= input("Enter path to JWST cube FITS file: ").strip()
    if not os.path.exists(cube):
        print("Cube not found.")
        return

    coords = "05:35:23.287 -05:12:03.3"
    center = SkyCoord(coords, unit=(u.hourangle, u.deg), frame='icrs')
    RA, DEC = center.ra.value, center.dec.value

    line_csv = "lineli.csv"
    out_csv = f"{cube}.csv"
    target = input("Enter target name: ").strip()

    wave, flux = extract_spec(cube, RA, DEC)
    wave *= 1e6  # Convert to microns
    line_lst = load_lines(line_csv)
    dets = fit_gaussians(wave, flux, line_lst)

    if dets:
        df_out = pd.DataFrame(dets)[['Lab', 'Detected', 'v', 'Q', 'fwhm','fwh', 'cont_rms', 'Fit_peak']]
        df_out.to_csv(out_csv, index=False)
        plot_spec(wave, flux, dets, cube)

        print("Choice: 1 - Line Maps, 2 - Velocity Maps")
        choice = input("Enter your choice: ")
        if choice == '1':
            line_maps(out_csv, cube, target)
        elif choice == '2':
            velocity(out_csv, cube, target)
    else:
        print("No lines detected.")

if __name__ == "__main__":
    main()
