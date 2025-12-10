#
# Created on Thu Jan 04 2024
# Author: Himanshu Tyagi 
# 
#


# In[1]:


import numpy as np
import os
from astropy.io import fits
from astropy import wcs
import astropy.units as u
from astropy.table import Table, Column
import matplotlib.pyplot as plt
from spectral_cube import SpectralCube
import pandas as pd
import regions
import regions 
from astropy.coordinates import SkyCoord
from astropy.visualization.wcsaxes import add_beam, add_scalebar
import warnings
from lmfit.models import GaussianModel
import lmfit
from pybaselines import Baseline
from matplotlib.ticker import ScalarFormatter
import astropy.convolution as convolution
from astropy.visualization import (MinMaxInterval, PowerStretch, ImageNormalize, ZScaleInterval,
                                   LogStretch, SqrtStretch, AsinhStretch, LinearStretch)

from regions import CircleAnnulusSkyRegion, CircleAnnulusPixelRegion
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


# In[2]:
def Angular_resolution(wave):
    R = 0.033*wave+0.106
    return R

def resolution(wave):
    R = 4603 - 128*wave + 10**(-7.4 * wave)
    return R


def Extract1D(filename, cc, ap_radius=1, target="PROTOSTAR", saveSpec=False, saveOutput=False,
               out_dir="./", show_spec=False):
    """
    filename: path to FITS cube
    cc: The aperture coordinates for spectral extraction (format: "05h35m27.635s -05d09m34.44s"; 
        This will be marked on the lineimage)
    ap_radius: The radius of the aperture in arcsec units (Default is 1 arcsec)
    saveSpec: whether to save the 1-D spectrum as text file
    saveOutput: whether to save the generated plots as .png file
    Returns flux in units of Jy/sr
    """
    with fits.open(filename, memmap=False) as hdulist:
        sci = hdulist['SCI'].data
        err = hdulist['ERR'].data
        w = wcs.WCS(hdulist[1].header)
        hdr = hdulist[1].header
    
    
    cdelt1 = hdr["CDELT1"]
    cdelt2 = hdr["CDELT2"]
    px_area = cdelt1 * cdelt2 * (np.pi/180)**2 #in sr
    cube = SpectralCube.read(hdulist[1])
    xaxis = (cube.spectral_axis).value

    err_cube = SpectralCube(hdulist[2].data, wcs=w)
    err_cube = err_cube.with_spectral_unit(u.um)

    # Extraction from the central aperture of given radius
    region_center =  SkyCoord(cc, frame='icrs')
    region = regions.CircleSkyRegion(center=region_center, radius=ap_radius*u.arcsec)
    subcube = cube.subcube_from_regions([region]) 
    e_subcube = err_cube.subcube_from_regions([region]) 
    e_subcube = (e_subcube**2)

    ApertureArea = np.pi*((ap_radius/3600)**2) * (np.pi/180)**2

    # To calculate intensity we divide by the solid angle of the aperture
    spectrum = subcube.sum(axis=(1, 2)) * px_area / ApertureArea
    spectrum_Noise = np.sqrt(e_subcube.sum(axis=(1, 2))) * px_area / ApertureArea

    c_f = np.array(spectrum.value)*1e6 # in Jy/sr
    c_w = np.array(xaxis)# in micron
    c_e = np.array(spectrum_Noise)*1e6 # in Jy/sr
    hx = hdulist[0].header
    if saveSpec:
        table = Table()
        table['wavelength'] = Column(c_w,  unit='microns')
        table['flux_density'] = Column(c_f, unit='Jy/sr')
        table['error'] = Column(c_e, unit='Jy/sr')
        
        comment_lines = ["Author: Himanshu Tyagi", f"Extracted 1D spectrum for {target}.", 
                        f"Aperture center = ({cc})", f"Aperture radius = {ap_radius}",
                        f"CRDS_CTX= {hx['CRDS_CTX']}", f"pipeline_ver={hx['CAL_VER']}", 
                        f"Subband= Ch{hx['CHANNEL']}_{hx['BAND']}"]
        table.meta['comments'] = comment_lines

        table.write(f"{target}_Ch{hx['CHANNEL']}_{hx['BAND']}_{cc}_{ap_radius}arcsec_1Dspec.dat", format='ipac', overwrite=True)

    if show_spec:
        fig = plt.figure(dpi=120)
        ax = fig.add_subplot(111)
        ax.plot(c_w, c_f)
        if c_w[0]>4:
            ax.text(0.05, 0.8, s=f"Ch{hx['CHANNEL']}_{hx['BAND']} \nAperture Center=({cc})\
                    \nExtraction aperture = {ap_radius} arcsec"
                    , transform=ax.transAxes, 
                    c='k', fontsize=8)
        else:
            ax.text(0.05, 0.8, s=f"NIRSpec \nAperture Center=({cc})\
                    \nExtraction aperture = {ap_radius} arcsec"
                    , transform=ax.transAxes, 
                    c='k', fontsize=8)
        # ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Wavelength ($\\mu$m)')
        ax.set_ylabel('Flux (Jy/sr)')
        for axis in [ ax.yaxis]:
                axis.set_major_formatter(ScalarFormatter())
                axis.set_minor_formatter(ScalarFormatter())
        # plt.legend(fontsize=8)
        if saveOutput:
            plt.savefig(f"{out_dir+target}_Ch{hx['CHANNEL']}_{hx['BAND']}_{cc}_{ap_radius}arcsec_1Dspec.png", dpi=300)

        plt.show()

    return c_w, c_f*1e3, c_e*1e3 #returns flux in mJy/sr


# def trim(waves,spec1ds,flxerr):
#     ii=0
#     while (ii<len(waves)-1):
#         osubs_right = np.where(waves[ii+1]<np.max(waves[ii]))
#         n= int(np.max(osubs_right))
#         # print(n)
#         waves[ii+1] = waves[ii+1][n+10:]
#         spec1ds[ii+1] = spec1ds[ii+1][n+10:]
#         flxerr[ii+1] = flxerr[ii+1][n+10:]
#         ii=ii+1
        
#     return spec1ds,flxerr,waves    

def trim(waves,spec1ds,flxerr):
    ii=0
    while (ii<len(waves)-1):
        
        w_filter = (np.array(waves[ii])<np.nanmin(np.array(waves[ii+1])))
        waves[ii] = waves[ii][w_filter]
        spec1ds[ii] = spec1ds[ii][w_filter]
        flxerr[ii] = flxerr[ii][w_filter]
        ii=ii+1
        
    return spec1ds,flxerr,waves 
    

def Extract1DFull(CUBES, Aperture_center, Aperture_radius=1, target="PROTOSTAR_NAME",
                   out_dir="./MIRI_1D_spectrum/",
                   ShowSpec=True):
    """
    CUBES: List of cubes
    Aperture_center: Aperture center
    Aperture_radius: Aperture radius (Default is 1 arcsec)
    """

    # W = np.array([])
    # F = np.array([])
    # eF = np.array([])
    
    W = []
    F = []
    eF= []

    for cube in CUBES:
        ww, ff, eff = Extract1D(cube, cc=Aperture_center, ap_radius=Aperture_radius)
        W.append(ww) # np.hstack((W, ww))
        F.append(ff) # np.hstack((F, ff))
        eF.append(eff) # np.hstack((eF, eff))

    F, eF, W = trim(W, F, eF)

    W  = np.concatenate(W)
    F = np.concatenate(F)
    eF = np.concatenate(eF)
    DF_dict = {'Wavelength':W,'Flux_mJy/sr':F,'Flux_err/sr':eF}
    df = pd.DataFrame(DF_dict)


    os.system(f"mkdir {out_dir}")
    Specfile = f"{out_dir+target}_{Aperture_center}_{Aperture_radius}arcsec_1Dspec.csv".replace(" ", "")
    df.to_csv(Specfile, index=False)
    # print(df)

    if ShowSpec:
        fig = plt.figure(dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(W, F/1e3)
        ax.set_ylabel("Flux (mJy/sr)")
        ax.set_xlabel("Wavelength ($\\mu$m)")
        plt.show()

    return Specfile



def Extract1D_Annulus(filename, cc, ap_radius_in=1, ap_radius_out=1.5,
                       target="PROTOSTAR", saveSpec=False, saveOutput=False,
                        out_dir="./", show_spec=False):
    """
    filename: path to FITS cube
    cc: The aperture coordinates for spectral extraction (format: "05h35m27.635s -05d09m34.44s"; 
        This will be marked on the lineimage)
    ap_radius_in, ap_radius_out: The inner and outer radius of the circular annulus aperture in arcsec units (Default is 1 arcsec)
    saveSpec: whether to save the 1-D spectrum as text file
    saveOutput: whether to save the generated plots as .png file
    Returns flux in units of Jy/sr
    """
    with fits.open(filename, memmap=False) as hdulist:
        sci = hdulist['SCI'].data
        err = hdulist['ERR'].data
        w = wcs.WCS(hdulist[1].header)
        hdr = hdulist[1].header
    
    
    cdelt1 = hdr["CDELT1"]
    cdelt2 = hdr["CDELT2"]
    px_area = cdelt1 * cdelt2 * (np.pi/180)**2 #in sr
    cube = SpectralCube.read(hdulist[1])
    xaxis = (cube.spectral_axis).value

    err_cube = SpectralCube(hdulist[2].data, wcs=w)
    err_cube = err_cube.with_spectral_unit(u.um)

    # Extraction from the central aperture of given radius
    region_center =  SkyCoord(cc, frame='icrs')
    region = regions.CircleAnnulusSkyRegion(center=region_center, inner_radius=ap_radius_in*u.arcsec,
                                            outer_radius=ap_radius_out*u.arcsec)
    subcube = cube.subcube_from_regions([region]) 
    e_subcube = err_cube.subcube_from_regions([region]) 
    e_subcube = (e_subcube**2)

    ApertureArea_in = np.pi*((ap_radius_in/3600)**2) * (np.pi/180)**2
    ApertureArea_out = np.pi*((ap_radius_out/3600)**2) * (np.pi/180)**2

    ApertureArea = ApertureArea_out - ApertureArea_in

    # To calculate intensity we divide by the solid angle of the aperture
    spectrum = subcube.sum(axis=(1, 2)) * px_area / ApertureArea
    spectrum_Noise = np.sqrt(e_subcube.sum(axis=(1, 2))) * px_area / ApertureArea

    c_f = np.array(spectrum.value)*1e6 # in Jy/sr
    c_w = np.array(xaxis)# in micron
    c_e = np.array(spectrum_Noise)*1e6 # in Jy/sr
    hx = hdulist[0].header
    if saveSpec:
        table = Table()
        table['wavelength'] = Column(c_w,  unit='microns')
        table['flux_density'] = Column(c_f, unit='Jy/sr')
        table['error'] = Column(c_e, unit='Jy/sr')
        
        comment_lines = ["Author: Himanshu Tyagi", f"Extracted 1D spectrum for {target}.", 
                        f"Aperture center = ({cc})", f"Inner Aperture radius = {ap_radius_in}", f"Outer Aperture radius = {ap_radius_out}",
                        f"CRDS_CTX= {hx['CRDS_CTX']}", f"pipeline_ver={hx['CAL_VER']}", 
                        f"Subband= Ch{hx['CHANNEL']}_{hx['BAND']}"]
        table.meta['comments'] = comment_lines

        table.write(f"{target}_Ch{hx['CHANNEL']}_{hx['BAND']}_{cc}_Annulus_{ap_radius_in}_{ap_radius_out}_arcsec_1Dspec.dat", format='ipac', overwrite=True)

    if show_spec:
        fig = plt.figure(dpi=120)
        ax = fig.add_subplot(111)
        ax.plot(c_w, c_f)
        if c_w[0]>4:
            ax.text(0.05, 0.8, s=f"Ch{hx['CHANNEL']}_{hx['BAND']} \nAperture Center=({cc})\
                    \nExtraction Annulus aperture = {ap_radius_in} and {ap_radius_out} arcsec"
                    , transform=ax.transAxes, 
                    c='k', fontsize=8)
        else:
            ax.text(0.05, 0.8, s=f"NIRSpec \nAperture Center=({cc})\
                    \nExtraction Annulus aperture = = {ap_radius_in} and {ap_radius_out} arcsec"
                    , transform=ax.transAxes, 
                    c='k', fontsize=8)
        # ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Wavelength ($\\mu$m)')
        ax.set_ylabel('Flux (Jy/sr)')
        for axis in [ ax.yaxis]:
                axis.set_major_formatter(ScalarFormatter())
                axis.set_minor_formatter(ScalarFormatter())
        # plt.legend(fontsize=8)
        if saveOutput:
            plt.savefig(f"{out_dir+target}_Ch{hx['CHANNEL']}_{hx['BAND']}_{cc}_Annulus_{ap_radius_in}_{ap_radius_out}_arcsec_1Dspec.png", dpi=300)

        plt.show()

    return c_w, c_f*1e3, c_e*1e3 #returns flux in mJy/sr

def Extract1DFull_Annulas(CUBES, Aperture_center, ap_radius_in=1, ap_radius_out=1.5,
                           target="PROTOSTAR_NAME", out_dir="./MIRI_1D_spectrum/",
                           ShowSpec=True):
    """
    CUBES: List of cubes
    Aperture_center: Aperture center
    ap_radius_in, ap_radius_out: The inner and outer radius of the circular annulus aperture in arcsec units (Default is 1 arcsec)
    """

    # W = np.array([])
    # F = np.array([])
    # eF = np.array([])
    
    W = []
    F = []
    eF= []

    for cube in CUBES:
        ww, ff, eff = Extract1D_Annulus(cube, cc=Aperture_center, 
                                        ap_radius_in=ap_radius_in, 
                                        ap_radius_out=ap_radius_out)
        W.append(ww) # np.hstack((W, ww))
        F.append(ff) # np.hstack((F, ff))
        eF.append(eff) # np.hstack((eF, eff))

    F, eF, W = trim(W, F, eF)

    W  = np.concatenate(W)
    F = np.concatenate(F)
    eF = np.concatenate(eF)
    DF_dict = {'Wavelength':W,'Flux_mJy/sr':F,'Flux_err/sr':eF}
    df = pd.DataFrame(DF_dict)

    
    os.system(f"mkdir {out_dir}")
    Specfile = f"{out_dir+target}_{Aperture_center}_Annulus_{ap_radius_in}_{ap_radius_out}_arcsec_1Dspec.csv".replace(" ", "")
    df.to_csv(Specfile, index=False)
    # print(df)

    if ShowSpec:
        fig = plt.figure(dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(W, F/1e3)
        ax.set_ylabel("Flux (mJy/sr)")
        ax.set_xlabel("Wavelength ($\\mu$m)")
        plt.show()

    return Specfile





def Extract1DFlux(filename, cc, ap_radius=1, target="PROTOSTAR", saveSpec=False, saveOutput=False,
               out_dir="./", show_spec=False):
    """
    filename: path to FITS cube
    cc: The aperture coordinates for spectral extraction (format: "05h35m27.635s -05d09m34.44s"; 
        This will be marked on the lineimage)
    ap_radius: The radius of the aperture in arcsec units (Default is 1 arcsec)
    saveSpec: whether to save the 1-D spectrum as text file
    saveOutput: whether to save the generated plots as .png file
    Returns flux in units of Jy
    """
    with fits.open(filename, memmap=False) as hdulist:
        sci = hdulist['SCI'].data
        err = hdulist['ERR'].data
        w = wcs.WCS(hdulist[1].header)
        hdr = hdulist[1].header
    
    
    cdelt1 = hdr["CDELT1"]
    cdelt2 = hdr["CDELT2"]
    px_area = cdelt1 * cdelt2 * (np.pi/180)**2 #in sr
    cube = SpectralCube.read(hdulist[1])
    xaxis = (cube.spectral_axis).value

    err_cube = SpectralCube(hdulist[2].data, wcs=w)
    err_cube = err_cube.with_spectral_unit(u.um)

    # Extraction from the central aperture of given radius
    region_center =  SkyCoord(cc, frame='icrs')
    region = regions.CircleSkyRegion(center=region_center, radius=ap_radius*u.arcsec)
    subcube = cube.subcube_from_regions([region]) 
    e_subcube = err_cube.subcube_from_regions([region]) 
    e_subcube = (e_subcube**2)

    ApertureArea = np.pi*((ap_radius/3600)**2) * (np.pi/180)**2

    # To calculate total flux we multiply by the area of pixel
    spectrum = subcube.sum(axis=(1, 2)) * px_area #/ ApertureArea
    spectrum_Noise = np.sqrt(e_subcube.sum(axis=(1, 2))) * px_area #/ ApertureArea

    c_f = np.array(spectrum.value)*1e6 # in Jy/sr
    c_w = np.array(xaxis)# in micron
    c_e = np.array(spectrum_Noise)*1e6 # in Jy/sr
    hx = hdulist[0].header
    if saveSpec:
        table = Table()
        table['wavelength'] = Column(c_w,  unit='microns')
        table['flux'] = Column(c_f, unit='Jy')
        table['error'] = Column(c_e, unit='Jy')
        
        comment_lines = ["Author: Himanshu Tyagi", f"Extracted 1D spectrum for {target}.", 
                        f"Aperture center = ({cc})", f"Aperture radius = {ap_radius}",
                        f"CRDS_CTX= {hx['CRDS_CTX']}", f"pipeline_ver={hx['CAL_VER']}", 
                        f"Subband= Ch{hx['CHANNEL']}_{hx['BAND']}"]
        table.meta['comments'] = comment_lines

        table.write(f"{target}_Ch{hx['CHANNEL']}_{hx['BAND']}_{cc}_{ap_radius}arcsec_1Dspec.dat", format='ipac', overwrite=True)

    if show_spec:
        fig = plt.figure(dpi=120)
        ax = fig.add_subplot(111)
        ax.plot(c_w, c_f)
        if c_w[0]>4:
            ax.text(0.05, 0.8, s=f"Ch{hx['CHANNEL']}_{hx['BAND']} \nAperture Center=({cc})\
                    \nExtraction aperture = {ap_radius} arcsec"
                    , transform=ax.transAxes, 
                    c='k', fontsize=8)
        else:
            ax.text(0.05, 0.8, s=f"NIRSpec \nAperture Center=({cc})\
                    \nExtraction aperture = {ap_radius} arcsec"
                    , transform=ax.transAxes, 
                    c='k', fontsize=8)
        # ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Wavelength ($\\mu$m)')
        ax.set_ylabel('Flux (Jy)')
        for axis in [ ax.yaxis]:
                axis.set_major_formatter(ScalarFormatter())
                axis.set_minor_formatter(ScalarFormatter())
        # plt.legend(fontsize=8)
        if saveOutput:
            plt.savefig(f"{out_dir+target}_Ch{hx['CHANNEL']}_{hx['BAND']}_{cc}_{ap_radius}arcsec_1Dspec.png", dpi=300)

        plt.show()

    return c_w, c_f*1e3, c_e*1e3 #returns flux in mJy

 
    

def Extract1DFullFlux(CUBES, Aperture_center, Aperture_radius=1, target="PROTOSTAR_NAME",
                   out_dir="./MIRI_1D_spectrum/",
                   ShowSpec=True):
    """
    CUBES: List of cubes
    Aperture_center: Aperture center
    Aperture_radius: Aperture radius (Default is 1 arcsec)
    -------
    Returns Flux in mJy
    """

    # W = np.array([])
    # F = np.array([])
    # eF = np.array([])
    
    W = []
    F = []
    eF= []

    for cube in CUBES:
        ww, ff, eff = Extract1DFlux(cube, cc=Aperture_center, ap_radius=Aperture_radius)
        W.append(ww) # np.hstack((W, ww))
        F.append(ff) # np.hstack((F, ff))
        eF.append(eff) # np.hstack((eF, eff))

    F, eF, W = trim(W, F, eF)

    W  = np.concatenate(W)
    F = np.concatenate(F)
    eF = np.concatenate(eF)
    DF_dict = {'Wavelength':W,'Flux_mJy':F,'Flux_err':eF}
    df = pd.DataFrame(DF_dict)


    os.system(f"mkdir {out_dir}")
    Specfile = f"{out_dir+target}_{Aperture_center}_{Aperture_radius}arcsec_1Dspec.csv".replace(" ", "")
    df.to_csv(Specfile, index=False)
    # print(df)

    if ShowSpec:
        fig = plt.figure(dpi=100)
        ax = fig.add_subplot(111)
        ax.plot(W, F/1e3)
        ax.set_ylabel("Flux (mJy)")
        ax.set_xlabel("Wavelength ($\\mu$m)")
        plt.show()

    return Specfile


def lineflux_CSV(spec_file, linepeak, display_fitting=False):
    """
    Specific to use spectrum from CSV files in mJy/sr units
    """
    data = pd.read_csv(spec_file)
    fltr = np.argmin(np.abs(data["Wavelength"] - linepeak))
    data = data[fltr-12:fltr+12]
    xaxis, spectrum, err = np.array(data["Wavelength"]), np.array(data["Flux_mJy/sr"])/1e3, np.array(data["Flux_err/sr"])/1e3
    baseline_fitter0 = Baseline(x_data=xaxis)
    base0 = baseline_fitter0.arpls(spectrum, lam=8e3)[0]
    cont_free = spectrum - base0

    # print(spectrum, err)
    mod = GaussianModel()
    params = mod.make_params()
    params['center'].set(linepeak)
    params['amplitude'].set(1e10, min=0)

    wid = linepeak/(2*np.sqrt(2*np.log(2))*1000)
    params['sigma'].set(wid)

    # print(params)


    fit = mod.fit(cont_free, params, x=xaxis, weights=1/(err))

    fwhm = fit.params['fwhm'].value
    line = fit.params['center'].value
    Amp = fit.params['amplitude'].value
    Amp_err = fit.params['amplitude'].stderr

    dlam = xaxis[1]-xaxis[0]

    rms_filter = (xaxis<(line-4*dlam)) | (xaxis>(line+4*dlam))

    rmsx = xaxis[rms_filter]
    rmsy = cont_free[rms_filter]

    RMS = np.sqrt(np.nanmean(rmsy**2))
    # print("Amperr = ", Amp_err, line)

    lineflux_fit = Amp*1.0e-23*c.value*1e6/(line**2) # in cgs
    try:
        error_line_flux = Amp_err*1.0e-23*c.value*1e6/(line**2) #error in cgs
    except:
        error_line_flux = RMS*fwhm*1.0e-23*c.value*1e6/(line**2)


    line_int_flux = np.trapz(cont_free*1.0e-23*c.value*1e6/(xaxis**2), x=xaxis)
            

    
    # print(line_int_flux, lineflux_fit)

    # if np.abs(fit.redchi-1) <= 0.1 or lineflux_fit/error_line_flux<20:
    if display_fitting:
        print(fit.fit_report())
        fig = plt.figure(dpi=120)
        ax = fig.add_subplot(211)
        ax.plot(xaxis, spectrum,  label='Observed')
        ax.plot(xaxis, base0,     label='Baseline')
        # ax.set_xlabel('Wavelength ($\\mu$m)')
        ax.set_ylabel('Flux (Jy)')
        plt.legend(fontsize=8)

        ax = fig.add_subplot(212)
        ax.plot(xaxis, cont_free, label='Continuum subtracted')
        ax.plot(xaxis, fit.best_fit, ls='--', label='Model fitted')

        ax.plot(rmsx, rmsy, ls='none', marker='o', c='k')
        # ax.set_xlim(line-fwhm*50, line+fwhm*50)
        ax.set_xlabel('Wavelength ($\\mu$m)')
        plt.legend(fontsize=8)
        plt.show()

        print("Fit Line Flux = ", lineflux_fit, "cgs/sr", "\nFit error in Flux = ", error_line_flux, 
            "\nLocal RMS error = ", RMS*fwhm*1.0e-23*c.value*1e6/(line**2))
  
    print(lineflux_fit, error_line_flux, "reduced chisq = ", fit.redchi)
    return lineflux_fit, error_line_flux


def lineflux_CSV_Flux(spec_file, linepeak, display_fitting=False):
    """
    Specific to use spectrum from CSV files in mJy units
    """
    data = pd.read_csv(spec_file)
    fltr = np.argmin(np.abs(data["Wavelength"] - linepeak))
    data = data[fltr-8:fltr+8]
    xaxis, spectrum, err = np.array(data["Wavelength"]), np.array(data["Flux_mJy"])/1e3, np.array(data["Flux_err"])/1e3
    baseline_fitter0 = Baseline(x_data=xaxis)
    base0 = baseline_fitter0.arpls(spectrum, lam=1e4)[0]
    cont_free = spectrum - base0

    # print(spectrum, err)
    mod = GaussianModel()
    params = mod.make_params()
    params['center'].set(linepeak)
    params['amplitude'].set(1e-6, min=0)

    wid = linepeak/(2*np.sqrt(2*np.log(2))*1000)
    params['sigma'].set(wid*2)

    # print(params)


    fit = mod.fit(cont_free, params, x=xaxis, weights=1/(err))

    fwhm = fit.params['fwhm'].value
    line = fit.params['center'].value
    Amp = fit.params['amplitude'].value
    Amp_err = fit.params['amplitude'].stderr

    dlam = xaxis[1]-xaxis[0]

    rms_filter = (xaxis<(line-4*dlam)) | (xaxis>(line+4*dlam))

    rmsx = xaxis[rms_filter]
    rmsy = cont_free[rms_filter]

    RMS = np.sqrt(np.nanmean(rmsy**2))
    # print("Amperr = ", Amp_err, line)

    lineflux_fit = Amp*1.0e-23*c.value*1e6/(line**2) # in cgs
    try:
        error_line_flux = Amp_err*1.0e-23*c.value*1e6/(line**2) #error in cgs
    except:
        error_line_flux = RMS*fwhm*1.0e-23*c.value*1e6/(line**2)


    line_int_flux = np.trapz(cont_free*1.0e-23*c.value*1e6/(xaxis**2), x=xaxis)
            

    
    # print(line_int_flux, lineflux_fit)

    # if np.abs(fit.redchi-1) <= 0.1 or lineflux_fit/error_line_flux<20:
    if display_fitting:
        print(fit.fit_report())
        fig = plt.figure(dpi=120)
        ax = fig.add_subplot(211)
        ax.plot(xaxis, spectrum,  label='Observed')
        ax.plot(xaxis, base0,     label='Baseline')
        # ax.set_xlabel('Wavelength ($\\mu$m)')
        ax.set_ylabel('Flux (Jy)')
        plt.legend(fontsize=8)

        ax = fig.add_subplot(212)
        ax.plot(xaxis, cont_free, label='Continuum subtracted')
        ax.plot(xaxis, fit.best_fit, ls='--', label='Model fitted')

        ax.plot(rmsx, rmsy, ls='none', marker='o', c='k')
        # ax.set_xlim(line-fwhm*50, line+fwhm*50)
        ax.set_xlabel('Wavelength ($\\mu$m)')
        plt.legend(fontsize=8)
        plt.show()

        print("Fit Line Flux = ", lineflux_fit, "cgs", "\nFit error in Flux = ", error_line_flux, 
            "\nLocal RMS error = ", RMS*fwhm*1.0e-23*c.value*1e6/(line**2))
  
    print(lineflux_fit, error_line_flux, "reduced chisq = ", fit.redchi, "Integrated Flux", line_int_flux)
    return lineflux_fit, error_line_flux



def Multi_lineflux_CSV(Spec_file, line_centers, lam=8e3):
    """
    Fit multiple Gaussians to a spectrum using lmfit.

    Parameters:
        Spec_file: .csv file with columns 'Wavelength', 'Flux_mJy', 'Flux_err'
        line_centers (list): List of initial guesses for Gaussian centers
        lam: Lambda for baseline

    Returns:
        result (lmfit.model.ModelResult): Fit result object
        model (lmfit.Model): The composite model used for fitting
    """
    df = pd.read_csv(Spec_file)

    x = df['Wavelength'].values
    y = df['Flux_mJy/sr'].values/1e3
    yerr = df['Flux_err/sr'].values/1e3
    baseline_fitter0 = Baseline(x_data=x)
    base0 = baseline_fitter0.arpls(y, lam=lam)[0]
    y = y - base0

    model = None
    params = lmfit.Parameters()

    for i, center in enumerate(line_centers):
        prefix = f'g{i}_'
        gauss = lmfit.models.GaussianModel(prefix=prefix)
        if model is None:
            model = gauss
        else:
            model += gauss
        params.update(gauss.make_params())
        Sig = center/(2*np.sqrt(2*np.log(2))*resolution(center))
        params[f'{prefix}center'].set(value=center, min=center-Sig*3, max=center+Sig*3)
        params[f'{prefix}amplitude'].set(value=(y.max() - y.min()) * 0.5)
        params[f'{prefix}sigma'].set(value=Sig, min=Sig*0.05, max=Sig*2)

    result = model.fit(y, params, x=x, weights=1/yerr**2)

    plt.figure()
    # Plot each Gaussian component
    for i in range(len(line_centers)):
        comp = model.eval_components(x=x, params=result.params)[f"g{i}_"]
        pp = plt.step(x, comp, '--', alpha=0.7)#, label=f'Component {i+1}')
        clr = pp[0].get_color()
        plt.fill_between(x, np.zeros(len(x)), comp, alpha=0.3, color=clr)
    plt.step(x, y, label="Observed Data", c='k')
    plt.step(x, result.best_fit, label="Best Fit")
    
    plt.legend()
    plt.show()

    Fit_centers_O = []
    e_Fit_centers_O = []
    Fit_amp_O = []
    e_Fit_amp_O = []
    for i in range(len(line_centers)):
        # print(result_O.params[f"g{i}_center"].value)
        Fit_centers_O.append(result.params[f"g{i}_center"].value)
        e_Fit_centers_O.append(result.params[f"g{i}_center"].stderr)

        Converstion_Fac = 1.0e-23*c.value*1e6/(result.params[f"g{i}_center"].value**2)
        Fit_amp_O.append(result.params[f"g{i}_amplitude"].value*Converstion_Fac)
        e_Fit_amp_O.append(result.params[f"g{i}_amplitude"].stderr*Converstion_Fac)

    Fit_centers_O = np.array(Fit_centers_O)
    e_Fit_centers_O = np.array(e_Fit_centers_O)
    Fit_amp_O = np.array(Fit_amp_O)
    e_Fit_amp_O = np.array(e_Fit_amp_O)

    return result, model, Fit_centers_O, e_Fit_centers_O, Fit_amp_O, e_Fit_amp_O


def Offset_Axis(ax, region_center):
    # Remove the absolute coordinates
    rax = ax.coords["ra"]
    decx = ax.coords["dec"]
    rax.set_ticks_visible(False)
    rax.set_ticklabel_visible(False)
    decx.set_ticks_visible(False)
    decx.set_ticklabel_visible(False)
    rax.set_axislabel("")
    decx.set_axislabel("")

    # Create an overlay with relative coordinates
    aframe = region_center.skyoffset_frame()
    overlay = ax.get_coords_overlay(aframe)
    ra_offset = overlay["lon"]
    dec_offset = overlay["lat"]


    ra_offset.set_axislabel("$\\Delta$RA")

    dec_offset.set_axislabel("$\\Delta$Dec")

    ra_offset.set_major_formatter("s.s")
    dec_offset.set_major_formatter("s.s")
    ra_offset.set_ticks_position("bt")
    ra_offset.set_ticklabel_position("b")
    dec_offset.set_ticks_position("lr")
    dec_offset.set_ticklabel_position("l")
    ra_offset.set_axislabel_position("b")
    dec_offset.set_axislabel_position("l")

    return ra_offset, dec_offset


def Match_Angular_Resolution(input_file, input_wavelength, 
                             hdu_idx=0, 
                             target_Resolution=None, 
                             target_wavelength=None,
                             Save_FITS=True,
                             ):
    """
    Degrade the Resolution of the JWST IFU images assuming gaussian beams.

    input_file: FITS to degrade
    input_wavelength: wavelength of input image
    hdu_idx: index of hdu that contains data
    target_Resolution: Desired Resolution in arcsec
    target_wavelength: Wavelength of the Desired Resolution 
    Save_FITS: Saves smoothed image as FITS image
    """

    high_res_file = input_file

    hdu = fits.open(high_res_file)[hdu_idx]
    hdr = hdu.header
    px_scale = np.abs(hdr['CDELT1'])*3600

    high_res_data = hdu.data

    high_Resolution = Angular_resolution(input_wavelength)

    if target_Resolution==None:
        target_Resolution = Angular_resolution(target_wavelength)
    elif target_Resolution<high_Resolution:
        raise IOError(f"Careful with the inputs! Can't sharpen the images")
    
    high_res_sigma_pixel = high_Resolution/px_scale/(2.0 * np.sqrt(2.0 * np.log(2.0)))
    target_res_sigma_pixels = target_Resolution/px_scale/(2.0 * np.sqrt(2.0 * np.log(2.0)))

    kernel_fwhm_pixels = np.sqrt(target_Resolution**2 - high_Resolution**2)/px_scale
    kernel_sigma_pixels = kernel_fwhm_pixels / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    kernel = convolution.Gaussian2DKernel(kernel_sigma_pixels, kernel_sigma_pixels)
    smoothed_image = convolution.convolve(high_res_data, kernel, preserve_nan=True, normalize_kernel=True)

    if Save_FITS:
        hdu = fits.PrimaryHDU()
        hdu.data = smoothed_image #/px_area17
        if hdu_idx==0:
            hdu.header = hdr
        else:
            # hdu.header = wcs.WCS(hdr)
            pass
        print(hdu)
        hdu.writeto(f"{input_file[:-5]}_Res_{target_Resolution}_conv.fits", overwrite=True)

    return smoothed_image







