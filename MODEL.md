# From the simulation to the observer

At each inclination all bands share one distance, viewing direction and spatial grid.
Gas cells set the line and X-ray emission. The ages, birth masses and metallicities
of stellar populations set the continuum. This separation lets us test each
measurement against the integrated spectrum of exactly the same sources.

## 1. The Milky Way example

[demo.py](postprocess/demo.py) places a synthetic Milky Way analogue at
the origin of a 33.6 × 33.6 × 4.2 kpc box. An external observer at 10 Mpc
sees the same galaxy from four inclinations. The default 5 arcsec beam
has a FWHM of 242 pc. Both the gas cells and the image pixels span 100 pc.
The 300 pc fixture samples the same model with 27 times fewer gas cells
and nine times fewer stellar populations. The two realisations share
global mass targets but have different gas fluctuations and star positions.

### Stellar light

We adopt a present stellar mass of 5.43 × 10¹⁰ M☉ and assign 9.23 × 10⁹ M☉
to the combined bulge and bar following the mass budget in
[McMillan, arXiv:1608.00971, Table 3](https://arxiv.org/abs/1608.00971).
BC03 takes the initial stellar mass. We use an instantaneous returned
fraction of 0.41 for a Chabrier IMF
([Madau & Dickinson, arXiv:1403.0007, §2](https://arxiv.org/abs/1403.0007)).
Dividing the present mass by 0.59 gives 9.20 × 10¹⁰ M☉ formed. This
approximates age-dependent stellar mass loss.

| Component | Populations at 100 pc | Age range (Gyr) | Spatial model |
|---|---:|---|---|
| Thin disc | 99,000 | 0.1–9 | Radial and vertical exponential scales of 2.50 and 0.30 kpc |
| Thick disc | 36,000 | 9–12.5 | Exponential scales of 3.02 and 0.90 kpc |
| Bulge and bar | 27,000 | 6–12 | Ellipse with semi-axes of 5 and 1.25 kpc, thickening towards the centre |
| Young stars | 27,000 | 0–0.1 | Drawn in proportion to the intrinsic Hα luminosity per cell |

We draw ages uniformly within each component. The young population forms
1.65 × 10⁸ M☉ in 100 Myr at the Milky Way rate of 1.65 M☉/yr estimated by
[Licquia & Newman, arXiv:1407.1078](https://arxiv.org/abs/1407.1078).
We divide the remaining disc mass in proportion to the central surface
density times the squared radial scale length of each disc (McMillan,
Eq. 3 and Table 3). We truncate both at 16 kpc. The bar is inclined by
30° to the Sun–centre axis, with its length and orientation guided by
[Wegg et al., arXiv:1504.01401](https://arxiv.org/abs/1504.01401).
The bar cross-section, age ranges and metal mass fractions are illustrative.
For radius R in kpc we set Z = 0.004 + 0.024 exp(−R/10) and halve Z in the
thick disc.

### Arms, gas and rotation

The positive x axis points from the centre towards the Sun. Azimuth
increases clockwise in the x–y plane. Four equally spaced logarithmic
arms have a pitch of 10°, with two crossing the ends of the bar. We add a
short Local arm passing through R = 8.26 kpc at 9° with pitch 11.4°.
The Local arm and the radial dependence of the main arm widths follow
[Reid et al., arXiv:1910.03357, Table 2 and Fig. 4](https://arxiv.org/abs/1910.03357).
The symmetric pattern approximates the large-scale morphology. Individual
clouds and the detailed paths of the main arms are unconstrained.

Let A be the sum of the arm profiles, W a half-cosine taper from 15 to
16 kpc, and F a lognormal fluctuation with a natural-log dispersion of
0.55. The two warm gas phases share F and a temperature of 8000 K. With
R and z in kpc their density profiles are

$$
n_{\rm HI} \propto e^{-4/R-R/7}\,{\rm sech}^2(z/0.17)\,(0.6+A)WF,
\qquad
n_{\rm HII} \propto e^{-R/5-|z|/0.18}\,(0.25+A)WF.
$$

We integrate the H I vertical law over each cell to resolve the 85 pc
scale height in the mean (McMillan, Eq. 4 and Table 1). We normalise the
mass inside the model aperture to 5.55 × 10⁹ M☉ in atomic hydrogen alone
([Licquia et al., arXiv:1610.05769, Table 1](https://arxiv.org/abs/1610.05769)).
For H II we set the electron density equal to the proton density and scale
both until the intrinsic Hα luminosity is 3.07 × 10⁴¹ erg/s. This ties
the gas to the adopted SFR via
[Kennicutt & Evans, arXiv:1204.3552, Table 1](https://arxiv.org/abs/1204.3552).
The SFR calibration and the Chabrier templates use slightly different IMF
conventions. This is a global normalisation. The model does not solve
local ionisation balance.

The circular speed interpolates the Milky Way fit in Reid et al.
(Tables 3–4), with 236 km/s at 8.15 kpc and 225.7 km/s at 16 kpc.
We set the speed to zero at the centre and add independent Gaussian
velocities with dispersion 7 km/s along y and z. The model omits streaming
motions around the bar. The two peaks in the edge-on H I spectrum trace
the approaching and receding sides of the disc.

### Inclining the disc

[view.py](postprocess/view.py) rotates the viewing basis about the x axis.
The disc lies in the x–y plane. The inclination $i$ is the angle between the
disc normal and the receding line of sight. For each gas cell and stellar
population we use

$$
X=x,\quad H=z\sin i-y\cos i,\quad
\hat{\boldsymbol n}=(0,\sin i,\cos i),\quad
v_{\rm los}=v_y\sin i+v_z\cos i .
$$

The observer lies on the negative side of $\hat{\boldsymbol n}$.
The edge-on view recovers the original x–z map and $v_y$. Face-on, the image
coordinates are $(x,-y)$ and the spectrum samples $v_z$. For circular rotation
the in-plane component reduces to [Sofue, arXiv:1608.08350, Eq. 30](https://arxiv.org/abs/1608.08350).
In the face-on view the width is set by vertical gas motions and thermal
and instrumental broadening. The optically thin integrated H I flux remains
constant with inclination. With no dust the integrated stellar spectrum
also remains constant because the aperture covers the entire disc.

## 2. Gas emission

[lines.py](postprocess/lines.py) treats every retained cell as a uniform cube.
For a cell of volume $V$ the optically thin 21 cm weights are

$$
M_{\rm HI}=m_{\rm H}n_{\rm HI}V,\qquad
\frac{\int S_v\,dv}{\mathrm{Jy\,km\,s^{-1}}}
=\frac{M_{\rm HI}/M_\odot}{2.356\times10^5(D/\mathrm{Mpc})^2}.
$$

We use the local limit of [Jones et al., arXiv:1802.00053, Eq. 1](https://arxiv.org/abs/1802.00053).
Only the atomic hydrogen mass enters. We retain this estimate as
`--hi-model thin` and as the reference flux for the transfer calculation.

### 21 cm transfer

[hi.py](postprocess/hi.py) treats the leaf cells as disjoint uniform cubes.
For a chord of length $l$ in cm, the optical depth at velocity $v$ is

$$
\Delta\tau(v) =
\frac{n_{\rm HI} l}{1.823\times10^{18}T_s}
\frac{\exp[-(v-v_{\rm los})^2/(2\sigma^2)]}{\sqrt{2\pi}\sigma}.
$$

We follow [Chengalur et al. (2013), Eqs. 1–4](https://arxiv.org/pdf/1305.0951#page=2).
Here $T_s$ is the spin temperature in K and $\sigma$ is the quadrature
sum of thermal and microturbulent dispersions in km/s. The default
$T_s=T_{\rm kin}$ assumes thermal coupling. The background is a uniform
[2.725 K CMB](https://arxiv.org/abs/0911.1955) by default.
For cells indexed from near to far the excess brightness temperature is

$$
\Delta T_b(v) = \sum_j (T_{s,j}-T_{\rm bg})
  (1-e^{-\Delta\tau_j(v)})\exp\left[-\sum_{i<j}\Delta\tau_i(v)\right].
$$

We convert K times projected area to Jy with the same column and
mass-to-flux factors as above. The thin result is recovered for
$\tau\ll1$ and negligible background. For the static 32 pc, 42 K,
100 cm⁻³ column in DTypeFront3D, thermal broadening alone gives
$\tau_0\simeq87.4$. The integrated flux is 2.88% of the thin estimate
without a background, or 2.69% with the CMB.

The x strips follow cell faces. Axial views also split at every projected
height face. At other inclinations we integrate the volume in narrow
height strips and divide by their area for the mean chord. Subdivision
resolves surface coverage and the short chords at exposed edges.
The ray width is at most one pixel or $1/N$ of the finest cell in the
strip, whichever is smaller. Increase $N$ (`--hi-rays`) for opaque clouds.

We integrate the emergent spectrum with eight-point Gauss–Lobatto
quadrature. Each velocity interval spans at most 1.5 times the narrowest
intrinsic dispersion. The channel response is a top hat convolved with
the instrumental Gaussian. We apply the spatial beam last. The sampled
depth maximum and the count of saturated pixels refer to intrinsic rays.

### Hα and optically thin profiles

For Hα we adopt the Case B recombination coefficient used by
[Huang, Vijayan & Krumholz, arXiv:2511.05056, Eqs. 1 and 5](https://arxiv.org/abs/2511.05056).

$$
\alpha_{\rm H\alpha}^{\rm eff}=1.17\times10^{-13}
T_4^{-0.942-0.031\ln T_4}\ \mathrm{cm^3\,s^{-1}},\qquad
F_{\rm H\alpha}=\frac{h\nu_{\rm H\alpha}\alpha_{\rm H\alpha}^{\rm eff} n_e n_{\rm HII}V}{4\pi D^2}.
$$

Here $T_4=T/(10^4\ \mathrm K)$. We adopt the
[SDSS vacuum reference](https://www.sdss4.org/dr16/spectro/spectro_basics/)
of 6564.614 Å for the unresolved line. Its frequency is $c/\lambda_0$.
The photon energy, extinction wavelength, RESTFRQ and RESTWAV use the same reference.
Regenerate earlier products to update their header and flux conventions together.
We select gas at 500–30,000 K and record the excluded cell count.
This is our temperature cut. We omit collisional excitation, fine structure
and unresolved clumping. The emissivity depends on the product of the two
number densities and can therefore depend strongly on spatial resolution.

For Hα and thin H I the Gaussian centre is $v_{\rm los}$. The variance is

$$
\sigma_v^2=k_{\rm B}T/m_{\rm H}+\sigma_{\rm turb}^2+\sigma_{\rm inst}^2.
$$

The optional turbulent term applies only to H I and defaults to zero.
See [Ma et al., arXiv:2601.22656, §§3.3–3.4](https://arxiv.org/abs/2601.22656).
We integrate the Gaussian between channel boundaries using the difference
of cumulative probabilities, following the pixel integration described by
[Cappellari, arXiv:1607.08538, Eq. 28](https://arxiv.org/abs/1607.08538).
Each line has a symmetric velocity window covering at least eight dispersions
beyond all emitting cells. Summing the channel means times the channel width
recovers the map integral.

### Soft X-rays

The warm gas in the example has a temperature of 8000 K. We add a separate,
illustrative ionised hydrogen component at $5\times 10^6$ K. Its density
is $0.008\exp(-R/5-|z|/0.85)(0.6+A)W$ cm$^{-3}$ inside 16 kpc, where $R$
and $z$ are in kpc. The arm pattern $A$ and taper $W$ are shared with the warm gas. We store the resulting band emissivity in `xray_emissivity`. The
other gas fields, stellar population and dust columns remain unchanged.

For an input with resolved hot gas, we use $T$, $n_e$ and $n_{\rm HII}$.
We restrict this approximation to $T\geq10^5$ K. Integrating the optically
thin free–free emissivity of [Katz & Waxman, arXiv:0706.3485, Eq. A1](https://arxiv.org/abs/0706.3485)
over 0.5–2 keV with unit Gaunt factor and hydrogen ions gives

$$
\epsilon_X=1.426\times10^{-27} T^{1/2}n_e n_{\rm HII}
\left[\exp(-0.5/\theta)-\exp(-2/\theta)\right],
\qquad \theta=k_{\rm B}T/(1\,{\rm keV}).
$$

Here $T$ is in kelvin and densities are in cm$^{-3}$. We project the
cell flux $\epsilon_X V/(4\pi D^2)$ in erg/s/cm² using the gas grid and
common beam. This intrinsic continuum omits metal lines, compact sources,
photoelectric absorption and detector response. We only store the
band-integrated image. No synthetic hot component is added to QUOKKA data.

## 3. Starlight

[ssp.py](postprocess/ssp.py) reads the original [Bruzual & Charlot,
astro-ph/0309134](https://arxiv.org/abs/astro-ph/0309134) SSPs. We follow the
Padova 1994 and Chabrier IMF choice of [Somerville et al., arXiv:2102.00108,
p. 5](https://arxiv.org/abs/2102.00108). We retain six absolute metal mass
fractions from 0.0001 to 0.05, 221 ages from 0 to 20,000 Myr and 6147
wavelength samples from 3400 to 25,000 Å. The [GALAXEV manual](https://www.bruzual.org/bc03/doc/bc03.pdf)
specifies the bolometric solar luminosity of 3.826 × 10³³ erg/s used in the model.
Near-infrared templates have coarser spectral resolution than the optical templates.

For each source, [stars.py](postprocess/stars.py) interpolates the luminosity
density per unit initial mass in log age and log Z. The first age interval
uses linear age to retain newly formed stars. We calculate

$$
f_\lambda(\lambda)=\frac{1}{4\pi D^2}
\sum_j M_{{\rm birth},j}\,\ell_\lambda(t_j,Z_j)\,10^{-0.4 A_{\lambda,j}}.
$$

The spectral flux density and extinction conventions follow [Hogg,
arXiv:2206.00989, Eqs. 23 and 31–32](https://arxiv.org/abs/2206.00989).
We use the photon-counting AB response of the [speclite filters](https://speclite.readthedocs.io/en/latest/filters.html)
and multiply AB maggies by 3631 Jy. These are stellar spectra at the systemic
redshift of zero. We omit stellar Doppler shifts, gas lines in the broadband
filters and dust emission. The spectrum in each file precedes filter weighting.
Applying its filter reproduces the total flux density in the corresponding image.

### DiskGalaxy particles

We use the [QUOKKA stages](https://github.com/quokka-astro/quokka/blob/ee7e2ed807e8f7ff9354918d82c668881687a2c3/src/particles/particle_types.hpp#L221-L255)
of `StochasticStellarPop_particles`. Both modes exclude removed particles
(4) and the initial mixture of old stars and dark matter. `NEWSTARS` and
`STARMODE` record this selection. The user supplies one stellar Z.

**Ensemble.** Particles from a [single event](https://github.com/quokka-astro/quokka/blob/ee7e2ed807e8f7ff9354918d82c668881687a2c3/src/particles/particle_creation.hpp#L555-L695)
share a birth time and position. We sum their initial masses once, including
supernova remnants (2). We distribute this mass among the event's low-mass
composites (3) in proportion to their initial masses and apply the full SSP
at their current positions. This approximates the mean light of a population
and loses the motion and sampling noise of individual massive stars.
BC03 uses Chabrier (2003) over 0.1–100 M☉.

**Resolved.** Stages 0 and 1 contribute a single spectrum at their current
position while the snapshot time is below `death_time`. Remnants contribute
no stellar light. We interpolate the single-star luminosity $L_\lambda$
linearly in initial mass and use the same age and Z coordinates as above.
For each composite of initial mass $M_c$ we use

$$
L_{\lambda,c} = M_c
\frac{\int_{0.08}^{m_{\rm split}} L_\lambda(m,t,Z)\,\xi(m)\,d\ln m}
     {\int_{0.08}^{m_{\rm split}} m\,\xi(m)\,d\ln m}.
$$

Here $\xi=dN/d\ln m$ follows [QUOKKA's Chabrier (2005) system IMF](https://github.com/quokka-astro/quokka/blob/ee7e2ed807e8f7ff9354918d82c668881687a2c3/src/particles/chabrier_imf.hpp#L37-L53)
over 0.08–120 M☉. The lognormal below 1 M☉ joins a continuous $m^{-1.35}$
tail. The default split at 9 M☉ puts 20.55% of the expected birth mass
in individual stars. The calculation uses the actual sampled masses.

## 4. Dust and imaging

With dust enabled, we attenuate each star and each Hα-emitting cell separately
using the Cardelli, Clayton & Mathis (1989) curve at $R_V=3.1$, also given in
[Ksoll et al., arXiv:2007.08391, Eq. 3](https://arxiv.org/abs/2007.08391).
The synthetic disc estimates $A_V=N_{\rm H}/(2.21\times10^{21}\ \mathrm{cm}^{-2})$
in magnitudes from the foreground column up to the source, using
[Güver & Özel, arXiv:0903.2057, Eq. 1](https://arxiv.org/abs/0903.2057).
[extinction.py](postprocess/extinction.py) integrates the supplied extinction
per parsec along the ray from each source toward the observer. For each crossed
cell it adds the path length times the local extinction rate, as in
[Edenhofer et al., arXiv:2308.01295, Eq. 8](https://arxiv.org/abs/2308.01295).
We stop at the cell centre for Hα and at the particle position for stars.
This piecewise constant calculation requires a complete uniform mesh.
It replaces the earlier interpolation of edge-on extinction to star
particles, so the attenuated stellar fluxes in the updated demo can change
even at 90°. Angle-specific foreground screens can also be supplied, including
for AMR data. We ignore scattering into the beam and dust attenuation of H I.

[image.py](postprocess/image.py) integrates each uniform cube's contribution
over pixels. For a cube of side $d$, the projected x profile is a top hat of
width $d$. Along the vertical axis the profile is the convolution of two
normalised top hats of widths $d\sin i$ and $d\cos i$, since the y and z
coordinates are independently uniform within a cell. The profile is triangular
at 45°, trapezoidal at other intermediate inclinations and uniform at both
endpoints. Integrating this profile conserves flux under AMR refinement.
Stars enter as point sources. A common circular Gaussian PSF smooths the maps
on a grid padded by five beam dispersions on each side.

| Option | Default | Interpretation |
|---|---:|---|
| --inclination | 90 | One or more angles in degrees, face-on at 0 and edge-on at 90 |
| --distance | 10 | Distance in Mpc |
| --pixel-pc | automatic | About 320 pixels along the long axis, at least two per nonzero FWHM |
| --beam | 0 | Spatial FWHM in arcseconds |
| --dv | 5 | Velocity channel width in km/s |
| --sigma | 0 | Instrumental line dispersion in km/s |
| --dust | off | Foreground extinction for Hα and starlight |
| --cube | off in the CLI | Resolve spectra per pixel for all selected bands or a named subset |

The products are noise-free. Maps store flux per pixel. The spatial PSF
conserves total flux within the padded field.

### Spatially resolved spectra

For Hα and thin H I, [ppv.py](postprocess/ppv.py) combines each cell's integrated
line flux $F_j$ from Section 2 with the fraction $P_{pj}$ of its projected
area weight in pixel $p$. Let $G_{jk}$ be the Gaussian probability between
the two edges of velocity channel $k$, computed as in Section 2. For
channel width $\Delta v$ we obtain

$$
C_{kp} = \left[B * \sum_j P_{pj}\, F_j\,G_{jk}/\Delta v\right]_p .
$$

Here $B$ acts on each sky plane as the normalised spatial PSF. We include
the instrumental dispersion once, in $G_{jk}$. Emission from several
velocities on the same sightline can produce a multi-peaked profile.
Summing $C_{kp}$ over pixels gives the integrated spectrum in each channel.
Summing over channels with weight $\Delta v$ gives the line map.

[cube.py](postprocess/cube.py) measures the velocity moments of the
beam-convolved cube using channel centres $v_k$, following [Ott et al.,
arXiv:1208.3737, §4.3](https://arxiv.org/abs/1208.3737). For a single pixel,

$$
M_0 = \Delta v \sum_k C_k,\qquad
M_1 = \frac{\sum_k C_k v_k}{\sum_k C_k},\qquad
M_2 = \sqrt{\frac{\sum_k C_k(v_k-M_1)^2}{\sum_k C_k}} .
$$

We store the square root of the second central moment in km/s. This
observed dispersion includes velocity structure within the beam, thermal
and instrumental broadening, and the effects of channel sampling. Pixels
with zero line flux or any negative channels have undefined velocity and
dispersion. We retain the signed integrated flux. The figures
mask pixels at or below $10^{-4}$ of the peak integrated flux for that line.
The two marked spectra come from the brightest pixel in the columns at
20 and 80 per cent of the cumulative flux along $X$.

For starlight, [stars.py](postprocess/stars.py) evaluates the sum in
Section 3 separately in each sky pixel, then the writer applies the same
PSF at every wavelength. The cube retains the unfiltered $f_\lambda$ on
the union of the template and filter samples within each band. We store
these wavelengths with the FITS WAVE-TAB convention [Greisen et al.,
astro-ph/0507293](https://arxiv.org/abs/astro-ph/0507293). Applying the
photon-counting response along the wavelength axis recovers the image in Jy.

### Figure units and optical colours

The original maps contain flux **per pixel**. The figures divide by the
angular area of a pixel computed from its physical size and distance.
In the small-angle limit this area in square arcseconds is

$$
A_{\rm pix}=\left(\frac{180\times3600}{\pi}\right)^2
\frac{|\Delta X\,\Delta h|}{D^2},
$$

where both projected lengths and the distance are in the same units.
The line images show velocity-integrated flux per square arcsecond.
The continuous stellar maps use AB surface brightness. If $f_b$ is the
pixel flux density in Jy in filter $b$, we compute

$$
\mu_b=-2.5\log_{10}\left(\frac{f_b}{3631\,A_{\rm pix}}\right),
\qquad g-r=-2.5\log_{10}(f_g/f_r).
$$

The r−i calculation uses the same AB convention, following [Hogg,
arXiv:2206.00989, Eqs. 15–16](https://arxiv.org/abs/2206.00989).
The two images must share the spatial grid, distance, viewing direction,
PSF and attenuation settings. We calculate the integrated colour from
the ratio of the two summed fluxes. Nonpositive or nonfinite pixel fluxes
give undefined colours, stored as NaN.

[photometry.py](postprocess/photometry.py) assigns i, r and g to red, green
and blue, respectively. We use one asinh stretch of the mean intensity
following [Lupton et al., astro-ph/0312483](https://arxiv.org/abs/astro-ph/0312483).
The white point is the 99.8th percentile of the pooled positive mean
intensities per square arcsecond. The softening scale is 1/20 of that
value. All channels share a multiplier, including at saturation.

In the comparison figures a single scale applies to each row. For the
colour panels only, we mask pixels where either input is at or below
$10^{-4}$ of that filter's peak across the plotted views. We round the
0.2 and 99.8 percentiles of the remaining colours outwards in steps of
0.1 mag for the colour bar. These display choices leave the FITS values
and integrated photometry unchanged. The spectrum figure retains absolute flux densities. Each filter window is
shown at its sampled wavelengths, leaving the gaps between filters empty.

## 5. QUOKKA data and validation

The AMR and particle conventions follow [Wibking & Krumholz, arXiv:2110.01792](https://arxiv.org/abs/2110.01792)
and [He et al., arXiv:2509.18261](https://arxiv.org/abs/2509.18261).
For DTypeFront3D, [Watt et al., arXiv:2612.10490](https://arxiv.org/abs/2612.10490)
provides the photochemistry context. The scalar order and species masses come
from the pinned [network implementation](https://github.com/quokka-astro/quokka/blob/ee7e2ed807e8f7ff9354918d82c668881687a2c3/src/networks/thermophotochemistry_handwritten/network.hpp).
We divide each species mass density by its particle mass. All three species
have an adiabatic index of 5/3 in this test. We use the internal energy and
the total particle number density to recover the kinetic temperature.

[Tests](tests) include a single recombining cell, a flat 1 Jy reference
spectrum, a coarse cell split into eight children and a synthetic AMReX
plotfile with overlapping refinement levels. We compare the total image
flux with the independently integrated spectrum at a relative tolerance of
10⁻⁸. [Cube tests](tests/test_cube.py) reopen the eight float32 cubes, verify
checksums and spectral coordinates, and recover both the full spectra and
the individual image pixels at a relative tolerance of 10⁻⁶ with an absolute
floor of 10⁻¹² times the peak. The AMR test also checks the velocity sign
and spatially resolved flux fractions in two orthogonal views.
These comparisons test numerical consistency. The amplitudes of the imposed
H II distribution and dust column remain assumptions of the example.
