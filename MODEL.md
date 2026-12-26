# From the simulation to the observer

At each inclination all bands share one distance, viewing direction and spatial grid.
Gas cells set the line and X-ray emission. The ages, birth masses and metallicities
of stellar populations set the continuum. This separation lets us test each
measurement against the integrated spectrum of exactly the same sources.

## 1. A controlled whole-galaxy input

[demo.py](postprocess/demo.py) generates a synthetic spiral galaxy in a
33.6 × 33.6 × 4.2 kpc box with 336 × 336 × 42 cubic gas cells. A cell
spans 100 pc. At a distance of 10 Mpc, the default 5 arcsec Gaussian PSF
has a physical FWHM of 242 pc. The camera samples it with 100 pc pixels.
The optical and gas images therefore share the same angular resolution.

The optional 300 pc model covers the same volume. Refining the grid by a
factor of three along each axis increases the gas cell count by 27. We
increase the number of stellar populations by nine to keep the average
number per projected cell fixed. The default galaxy contains 162,000 old
and 27,000 young populations. We normalise the atomic hydrogen mass to
5 billion solar masses at both resolutions. We resample the gas fluctuations
and stellar positions, so the two grids represent different realisations.

We adopt a radial gas profile with a central depression and a squared
hyperbolic secant vertical profile following [McMillan, arXiv:1608.00971,
Eq. 4](https://arxiv.org/abs/1608.00971). Four logarithmic spiral arms with
a pitch angle of 13 degrees modulate the disc, motivated by
[Reid et al., arXiv:1910.03357](https://arxiv.org/abs/1910.03357).
We impose a flat outer rotation speed of 220 km/s and add random bulk
motions with a dispersion of 7 km/s independently along y and z. The two peaks in the edge-on H I spectrum
trace the approaching and receding sides of the disc.

We prescribe the neutral and ionised densities separately. We truncate
H I at 16 kpc. In the 100 pc model a half-cosine window reduces the H II
density smoothly to zero between 15 and 16 kpc. This keeps all four arms
inside the projected field. The original 300 pc fixture retains its extended
ionised component, so the two examples do not form a convergence test.
We sample the young stars in proportion to the squared H II density. The old and
young populations have birth masses of 4.98 × 10¹⁰ and 2 × 10⁸ solar masses,
respectively. Their joint distribution is a test input. The sample does
not solve for the ionisation balance or conserve ionising photons.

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
Only the atomic hydrogen mass enters. Self-absorption can reduce the observed
flux along dense, edge-on sightlines. This approximation neglects that effect.

For Hα we adopt the Case B recombination coefficient used by
[Huang, Vijayan & Krumholz, arXiv:2511.05056, Eqs. 1 and 5](https://arxiv.org/abs/2511.05056).

$$
\alpha_{\rm H\alpha}^{\rm eff}=1.17\times10^{-13}
T_4^{-0.942-0.031\ln T_4}\ \mathrm{cm^3\,s^{-1}},\qquad
F_{\rm H\alpha}=\frac{h\nu_{\rm H\alpha}\alpha_{\rm H\alpha}^{\rm eff} n_e n_{\rm HII}V}{4\pi D^2}.
$$

Here $T_4=T/(10^4\ \mathrm K)$ and $\nu_{\rm H\alpha}=457$ THz.
We select gas at 500–30,000 K and record the excluded cell count.
This is our temperature cut. We omit collisional excitation, fine structure
and unresolved clumping. The emissivity depends on the product of the two
number densities and can therefore depend strongly on spatial resolution.

The centre of each Gaussian line is the projected cell velocity $v_{\rm los}$. The variance is

$$
\sigma_v^2=k_{\rm B}T/m_{\rm H}+\sigma_{\rm inst}^2.
$$

See [Ma et al., arXiv:2601.22656, §§3.3–3.4](https://arxiv.org/abs/2601.22656).
We integrate the Gaussian between channel boundaries using the difference
of cumulative probabilities, following the pixel integration described by
[Cappellari, arXiv:1607.08538, Eq. 28](https://arxiv.org/abs/1607.08538).
Each line has a symmetric velocity window covering at least eight dispersions
beyond all emitting cells. Summing the channel means times the channel width
recovers the map integral.

### Soft X-rays

The warm gas in the example reaches only $10^4$ K. We add a separate,
illustrative ionised hydrogen component at $5\times 10^6$ K. Its density
is $0.008\exp(-R/5-|z|/0.85)(0.6+A)$ cm$^{-3}$ inside 16 kpc, where $R$
and $z$ are in kpc and $A$ is the same four-arm modulation as in the gas
disc. We store the resulting band emissivity in `xray_emissivity`. The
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
for AMR data. We ignore scattering into the beam and attenuation of H I.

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

For each gas cell $j$, [ppv.py](postprocess/ppv.py) combines its integrated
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
with zero line flux have undefined velocity and dispersion. The figures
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
