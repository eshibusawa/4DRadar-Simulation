# 4DRadar-Simulation
***4DRadar-Simulation*** is Python implementation for synthesizing IF signals of FMCW MIMO Radar
(Frequency-Modulated-Continuous-Wave Multiple-Input-Multiple-Output Radar).

## Before you begin:
Before working through the notebooks, we recommend reviewing the following supplemental material if you are new to the theoretical background of Direction of Arrival (DoA) estimation for Uniform Linear Arrays (ULA):
* [Supplement: Theoretical Background of Direction of Arrival (DoA) Methods for ULA](./Python/00_theoretical_background_of_doa.ipynb)
  (Provides the fundamental theoretical derivations for common DoA methods, including Delay-and-Sum Beamforming (DSBF), FFT Beamforming (FFT-BF), and the high-resolution MUSIC algorithm, offering essential context for understanding how radar systems estimate the angles of incoming signals.)
* [Supplement: Range and Velocity Measurement of FMCW Radar](./Python/00_fmcw_range_and_velocity.ipynb)
  (Derives how the FMCW radar measures the range of an object as the frequency of the beat signal and its velocity as the phase difference between chirps, together with the resolutions and the maximum values of the range and the velocity.)

These supplements are intended to provide foundational background, helping you understand the structure and objectives of each notebook more effectively.

## Beam pattern of ULA
<img src="./images/01_coordinate_system_of_ULA.svg" width="300" style="background-color: white;">

This notebook evaluates beam pattern of uniform linear array (ULA).
see more detail for [01_beam_pattern](./Python/01_beam_pattern.ipynb).

## DoA of ULA
<img src="images/02_range_doppler_map.png" height="200">
<img src="images/02_range_azimuth_map_bf.png" height="200">
<img src="images/02_range_azimuth_map_MUSIC.png" height="200">

This notebook demonstrates DoA method of uniform linear array (ULA).
The FMCW-MIMO radar considered here operates in the 77 GHz frequency band.
see more detail for [02_8ula_single_object](Python/02_8ula_single_object.ipynb).

## DoA of URA
<img src="images/03_coordinate_system_of_URA.svg" height="200" style="background-color: white;">
<img src="images/03_angle_spectrum_bf.png" height="200">
<img src="images/03_angle_spectrum_MUSIC.png" height="200">

This notebook demonstrates DoA method of uniform rectangular array (URA).
The FMCW-MIMO radar considered here is same as ULA simulation.
see more detail for [03_16ura_single_object](Python/03_16ura_single_object.ipynb).

## Spatial smoothing for coherent signals
<img src="images/04_spatial_smoothing_forward.svg" height="200" style="background-color: white;">
<img src="images/04_music_coherent_incoherent.png" height="200">
<img src="images/04_music_forward_smoothing.png" height="200">

This notebook demonstrates spatial smoothing for coherent signals in uniform linear array (ULA).
Objects at the same range with the same radial velocity give coherent signals, and the MUSIC method fails; forward and forward/backward spatial smoothing recover the estimation.
see more detail for [04_spatial_smoothing](Python/04_spatial_smoothing.ipynb).

## Radiation pattern of the patch antenna element
<img src="images/05_patch_antenna4_polar.png" height="200" style="background-color: white;">
<img src="images/05_patch_antenna_board_d_rx1_rx2_model.png" height="200" style="background-color: white;">
<img src="images/05_patch_antenna_board_eplane.png" height="200" style="background-color: white;">

This notebook computes the pattern of the patch antenna element of the TI cascade radar evaluation module (MMWCAS-RF-EVM) with the FDTD solver [openEMS](https://docs.openems.de): a 4-patch series-fed element, and the same element read from the Gerber files of the board, compared with the TI document.
see more detail for [05_patch_element_pattern](Python/05_patch_element_pattern.ipynb).
