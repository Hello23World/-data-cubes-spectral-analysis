import numpy as np
from astropy.io import fits
from astropy import wcs
import astropy.units as u
from astropy.constants import c
from astropy.table import Table, Column
import matplotlib.pyplot as plt
from spectral_cube import SpectralCube
import regions
import regions 
from astropy.coordinates import SkyCoord
from astropy.visualization.wcsaxes import add_beam, add_scalebar
import warnings
from lmfit.models import GaussianModel
from pybaselines import Baseline
import os
from scipy.signal import find_peaks
from matplotlib.ticker import ScalarFormatter
from astropy.visualization import (MinMaxInterval, PowerStretch, ImageNormalize, ZScaleInterval,
                                   LogStretch, SqrtStretch, AsinhStretch, LinearStretch)

warnings.filterwarnings("ignore")

plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True
plt.rcParams['font.size'] = 16
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 16
plt.rcParams['figure.titlesize'] = 16
# plt.rcParams['axes.labelweight']='bold'
plt.rcParams['axes.linewidth'] = 2
plt.rcParams['xtick.major.size'] = 10
plt.rcParams['xtick.minor.size'] = 4
plt.rcParams['ytick.major.size'] = 10
plt.rcParams['ytick.minor.size'] = 4
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True


def find_spectral_lines(wavelength, flux, threshold):
    peaks, _ = find_peaks(flux, prominence=threshold)
    line_wavelengths = wavelength[peaks]
    line_fluxes = flux[peaks]

    return line_wavelengths, line_fluxes




def resolution(wave):
    R = 4603 - 128*wave + 10**(-7.4 * wave)
    return R

    
def LineMap(file, line_wave, linename="LINEMAP", lam_cont = 1e5, line_threshold=1e5,
            p_cont=0.25, show_pixelfit=False, pix_coord=[36,49], NIRSpec=False,
            target="Protostar", SaveFITS="False", DLAMBDA=None, CenterShift=400,
            L_width=None):
    """
    This function fits gaussians at each pixel and produces line maps
    file: Path to cube
    line_wave: wavelength of line to map
    lam_cont: Controls lambda for baseline
    line_threshold: Controls line detection threshold
    p_cont: Controls p parameter for baseline
    DLAMBDA: controls the slab width
    CenterShift: Controls center bounds
    """
    flux=[]
    # Load continuum and Line cubes

    with fits.open(file, memmap=False) as hdulist1:
        sci = hdulist1['SCI'].data
        err = hdulist1['ERR'].data
        w = wcs.WCS(hdulist1[1].header)
        hdr = hdulist1[1].header
        cdel=hdr["CDELT1"]


    cube = SpectralCube.read(file, hdu=1)
    err_cube = SpectralCube(hdulist1[2].data, wcs=cube.wcs)
    err_cube = err_cube.with_spectral_unit(u.um)

    if NIRSpec and DLAMBDA==None:
        DLAMBDA = 0.02
    elif DLAMBDA==None:
        DLAMBDA = 0.05
    
    print("DLAMBDA = ", DLAMBDA)

    linepeak_filename = line_wave
    cube_slab = cube.spectral_slab((line_wave-DLAMBDA)*u.micron, (line_wave+DLAMBDA)*u.micron)
    err_slab = err_cube.spectral_slab((line_wave-DLAMBDA)*u.micron, (line_wave+DLAMBDA)*u.micron)
    c_w = cube_slab.spectral_axis.value

    slab_data = cube_slab.hdu.data
    slab_data_original = cube_slab.hdu.data
    slab_data = np.nan_to_num(slab_data, nan=0.0)

    err_slab_data = err_slab.hdu.data
    # err_slab_data = np.nan_to_num(err_slab_data, nan=0.0)


    cont_cube = np.zeros(np.shape(slab_data))

    baseline_fitter0 = Baseline(x_data=c_w)
    for i in range(np.shape(slab_data)[1]):
        for j in range(np.shape(slab_data)[2]):

            # base0 = baseline_fitter0.arpls(slab_data[:, i, j], lam=5e4)[0]
            base0 = baseline_fitter0.asls(slab_data[:, i, j], lam=lam_cont, p=p_cont)[0]

            cont_cube[:, i, j] = base0

                           
    CONT = SpectralCube(cont_cube, wcs=cube_slab.wcs)
    CONT = CONT.with_spectral_unit(u.micron)
    
    line_cube = slab_data-cont_cube
    LINE = SpectralCube(line_cube, wcs=cube_slab.wcs) # Flux units are MJy/sr
    LINE = LINE.with_spectral_unit(u.micron)
    # print(LINE)
    # return cont_cube, line_cube
    os.system(f'mkdir ./{target}/{target}_lineimages/')

    LINE.write(f'./{target}/{target}_lineimages/{linename}_{np.round(linepeak_filename, 4)}_cube.fits', overwrite=True)

    cont_cube, line_cube = CONT, LINE

    if L_width==None:
        wid_R = line_wave/(2*np.sqrt(2*np.log(2))*resolution(line_wave)) 
    else:
        wid_R = L_width*line_wave/(2*np.sqrt(2*np.log(2))*resolution(line_wave)) 

    wid = CenterShift*line_wave/3e5
    print("Line Width: ", wid)
    hdr = line_cube.header
    cdelt1 = hdr["CDELT1"]
    cdelt2 = hdr["CDELT2"]
    px_area = np.abs(cdelt1 * cdelt2 * (np.pi/180)**2)
    
    xaxis = line_cube.spectral_axis.value
    print("Data points: ", len(xaxis))
    line_data = line_cube.hdu.data*1e6  #in Jy/sr
    line_data = np.nan_to_num(line_data, nan=0.0)
    
    LineImage = np.zeros(np.shape(line_cube[0]))
    ErrorLineImage = np.zeros(np.shape(line_cube[0]))
    peak_index =  np.argmin(np.abs(xaxis-line_wave))

    LinePeakImage = np.zeros(np.shape(line_cube[0]))

    # Dpoints = 10
    # xaxis = xaxis[peak_index-Dpoints:peak_index+Dpoints]

    BI = []
    BJ = []

    NOLineI = []
    NOLineJ = []

    for i in range(np.shape(line_data)[1]):
        for j in range(np.shape(line_data)[2]):

            PixSpectrum = line_data[:, i, j] #peak_index-Dpoints:peak_index+Dpoints, i, j] 
            
            err_Spec = err_slab_data[:, i, j] # Error
            Original_Pix = slab_data_original[:, i, j] # Original Cube Data
            

            if len(Original_Pix[np.isnan(Original_Pix)])>=len(Original_Pix)/15:
                ErrorLineImage[i, j] = np.nan
                LineImage[i, j] = np.nan
                LinePeakImage[i, j] = np.nan
                # print(i, j)

            else:
                PixSpectrum = np.nan_to_num(PixSpectrum, copy=False)
                err_Spec = np.nan_to_num(err_Spec, copy=False, nan=1.0)

                line_wavelengths, line_peaks = find_spectral_lines(xaxis, PixSpectrum, threshold=line_threshold)

                if len(line_wavelengths)==0 or abs(line_wavelengths[np.argmin(np.abs(line_wavelengths-line_wave))]-line_wave)>3*wid:
                    NOLineI.append(i)
                    NOLineJ.append(j)
                else:
                    detected_Line_index = np.argmin(np.abs(line_wavelengths-line_wave))
                    # line_wave = line_wavelengths[detected_Line_index]
                
                

                line_loc = np.argmin(xaxis-line_wave)
                # amp = PixSpectrum[peak_index]*wid
                amp = np.nanmax(PixSpectrum)*wid_R #[line_loc]#*wid


                mod = GaussianModel()
                params = mod.make_params()
                params['center'].set(line_wave, min=line_wave-wid*1, max=line_wave+wid*1.5)
                params['amplitude'].set(value=amp, min=0)
                params['sigma'].set(wid_R, min=0.8*wid_R, max=4*wid_R) #line_wavelengths


                # print("Coords=", i,j, line_wavelengths)#, PixSpectrum, err_Spec)
                fit = mod.fit(PixSpectrum, params, x=xaxis, weights=1/err_Spec)
                
                fwhm = fit.params['fwhm'].value
                line = fit.params['center'].value
                Amp = fit.params['amplitude'].value
                Amp_err = fit.params['amplitude'].stderr

                dlam = xaxis[1]-xaxis[0]

                rms_filter = (xaxis<(line-4*dlam)) | (xaxis>(line+4*dlam))

                rmsx = xaxis[rms_filter]
                rmsy = PixSpectrum[rms_filter]

                RMS = np.sqrt(np.nanmean(rmsy**2))
                
                lineflux_fit = Amp*1.0e-23*c.value*1e6/(line**2) # erg⋅s−1⋅cm−2/sr
                
                if show_pixelfit and i==pix_coord[1] and j==pix_coord[0]:
                    flux=lineflux_fit
                    '''
                    plt.figure()
                    plt.plot(xaxis, PixSpectrum)
                    # print(params)
                    plt.plot(xaxis, fit.init_fit, c='k')
                    plt.plot(xaxis, fit.best_fit, ls='--')
                    plt.vlines(line_wave, np.nanmin(PixSpectrum), np.nanmax(PixSpectrum),
                               ls="--", colors='g', alpha=0.2)
                    plt.vlines(line, np.nanmin(PixSpectrum), np.nanmax(PixSpectrum),
                               ls="-.", colors='red', alpha=0.2)

                    plt.show()
                    print(fit.fit_report())
                    plt.figure()
                    plt.plot(xaxis, slab_data[:, i, j])
                    plt.plot(xaxis, cont_cube[:, i, j], ls='--')
                    plt.show()
                    # error_line_flux = Amp_err*1.0e-23*c.value*1e6/(line**2)
                    '''
                    print("LineFlux in cgs/sr:",lineflux_fit)#, "$\\pm$", error_line_flux)
                
                LineImage[i, j] = lineflux_fit
                LinePeakImage[i, j] = line

                try:
                    error_line_flux = Amp_err*1.0e-23*c.value*1e6/(line**2) # erg⋅s−1⋅cm−2/sr
                    ErrorLineImage[i, j] = error_line_flux
                except:
                    ErrorLineImage[i, j] = RMS*fwhm*1.0e-23*c.value*1e6/(line**2) # Saving errors using the local rms
                    # LineImage[i, j] = np.nan
                    
                    # print(i, j, fit.fit_report())
                    BI.append(i)
                    BJ.append(j)
            

    # Save image as FITS cube

    # hdul = fits.HDUList([hdu1, hdu2])
    cube_data = np.stack([LineImage, ErrorLineImage], axis=0)
                
    
    ww = cube.wcs.celestial
    # Write the HDUList to a FITS file

    dwcs = cube.wcs.celestial
    h0 = cube.header
    h0['BUNIT'] = 'erg/cm**2/s/sr'
    h0['NAXIS3'] = 2

    del h0['CTYPE*']
    del h0['CRPIX*']
    del h0['CRVAL*']
    del h0['CD*']

    h0.extend(dwcs.to_header().cards)


    hdu = fits.PrimaryHDU(cube_data)
    hdu.header.update(h0)
    
    if SaveFITS:
        
        cube_data = LineImage #np.stack([LineImage, ErrorLineImage], axis=0)
        ww = cube.wcs.celestial
        # Write the HDUList to a FITS file

        dwcs = cube.wcs.celestial
        h0 = cube.header
        h0['BUNIT'] = 'erg/cm**2/s/sr'
        h0['NAXIS3'] = 1

        h0.remove('CRPIX3')
        h0.remove('CRVAL3')
        h0.remove('CDELT3')
        h0.remove('CUNIT3')
        h0.remove('CTYPE3')

        h0.extend(dwcs.to_header().cards)


        hdu = fits.PrimaryHDU(cube_data)
        hdu.header.update(h0)

        fits_file = f'{target}/{target}_lineimages/{linename}_{np.round(linepeak_filename, 4)}_linemap.fits'
        hdu.writeto(fits_file, overwrite=True)

        cube_data2 = ErrorLineImage
        hdu2 = fits.PrimaryHDU(cube_data2)
        hdu2.header.update(h0)
        efits_file = f'{target}/{target}_lineimages/{linename}_{np.round(linepeak_filename, 4)}_error.fits'
        hdu2.writeto(efits_file, overwrite=True)

        cube_data3 = LinePeakImage
        hdu3 = fits.PrimaryHDU(cube_data3)
        h0['BUNIT'] = 'um'

        hdu3.header.update(h0)
        efits_file = f'{target}/{target}_lineimages/{linename}_{np.round(linepeak_filename, 4)}_LineCenter.fits'
        hdu3.writeto(efits_file, overwrite=True)

    
    if show_pixelfit:
        return LineImage, LinePeakImage, BI, BJ, NOLineI, NOLineJ, flux, ErrorLineImage
    else:
        return LineImage, LinePeakImage, BI, BJ, NOLineI, NOLineJ, None,None

    

def IDEAL_cube(w, cubelist):
    for cubes in cubelist:
        cube = SpectralCube.read(cubes, hdu=1)
        wave_range = (cube.spectral_axis.value)
        if w>wave_range[0] and w<wave_range[-1]:
            print(cubes)
            break
        else:
            pass
    return(cubes)

    
    