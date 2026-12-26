"""A synthetic patch of a galactic disc at the QED VI spatial resolution."""

import numpy as np

from .lines import MSUN, MH, PC

# He et al. arXiv:2610.35115, Sect. 2.1. The paper calls 0.96 pc the 1 pc run.
CELL_PC = 0.96
SHAPE = (96, 96, 192)  # manageable midplane cutout, not the 1024² x 8192 production box


def patch(seed=42, cell_pc=CELL_PC):
    """Generate aligned gas and star arrays. All substructure is illustrative."""
    from scipy.ndimage import gaussian_filter

    if not np.isfinite(cell_pc) or cell_pc <= 0:
        raise ValueError("--cell-pc must be positive and finite")
    rng = np.random.default_rng(seed)
    axes = [(np.arange(n) - (n - 1) / 2) * cell_pc for n in SHAPE]  # cell centres in pc
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)
    # Use correlated fluctuations at two scales so the projected maps resolve clouds.
    noise = rng.standard_normal(SHAPE)
    field = np.zeros(SHAPE)
    for width, amplitude in [(3, 0.55), (12, 0.8)]:
        smooth = gaussian_filter(noise, width, mode=("wrap", "wrap", "reflect"))
        field += amplitude * smooth / smooth.std()  # logarithmic density perturbations
    profile = np.exp(field) / np.cosh(z / 35)**2  # imposed layer with 35 pc scale height
    area = SHAPE[0] * SHAPE[1] * cell_pc**2  # projected patch area, pc²
    mass = 0.74 * 50 * area  # H mass in Msun for our chosen X_H and QED VI initial gas column
    nh = (mass * MSUN / MH) * (profile / profile.sum()) / (cell_pc * PC)**3  # H nuclei per cm³

    # The velocity field and hydrogen phases are analytic test inputs.
    r2 = (x - 8)**2 + (y + 5)**2 + (z - 4)**2  # pc² about a local ionising source
    bubble = np.exp(-0.5 * r2 / 10**2)  # 10 pc characteristic width
    ion = 0.002 + 0.95 * bubble + 0.04 / (1 + nh)  # prescribed H II fraction
    nhii = nh * ion  # protons and electrons in pure hydrogen
    temp = 100 + 9000 * np.maximum(ion, 1 / (1 + nh))  # mock gas temperature in K
    vy = 0.15 * x + rng.normal(0, 6, SHAPE)  # linear shear and dispersion in km/s
    vz = 40 * np.tanh(z / 60) + rng.normal(0, 6, SHAPE)  # vertical flow in km/s
    opacity = nh * PC / 2.21e21  # mag/pc, Güver & Özel arXiv:0903.2057, Eq. 1
    gas = dict(gas_x=x / 1000, gas_y=y / 1000, gas_z=z / 1000, size=cell_pc,
               temp=temp, nhi=nh - nhii, nhii=nhii, ne=nhii, vy=vy, vz=vz, av_per_pc=opacity)
    data = {key: np.broadcast_to(a, SHAPE).astype("f4").ravel() for key, a in gas.items()}
    data.update(_stars(rng, nhii, area, cell_pc))
    return data


def _stars(rng, nhii, area, cell_pc):
    """Add synthetic SSPs for photometry, independent of the QED VI feedback model."""
    old, young = 4096, 512
    span = np.array(SHAPE) * cell_pc  # physical cutout lengths in pc
    disk = rng.uniform(-0.5, 0.5, (3, old)) * span[:, None]  # local background in pc
    p = nhii.ravel()**2  # place young populations near recombination peaks
    cells = rng.choice(p.size, size=young, p=p / p.sum())
    ijk = np.array(np.unravel_index(cells, SHAPE))
    pos = (ijk + rng.random(ijk.shape)) * cell_pc - span[:, None] / 2  # pc within selected cells
    xyz = np.hstack([disk, pos]) / 1000  # convert pc to kpc
    age = np.r_[rng.uniform(500, 12000, old), rng.uniform(1, 100, young)]  # Myr
    mass = np.r_[np.full(old, 60 * area / old), np.full(young, 5 * area / young)]
    # Assumed stellar surface densities of 60 and 5 Msun/pc² within the cutout.
    return dict(star_x=xyz[0], star_y=xyz[1], star_z=xyz[2], birth_mass=mass, age=age,
                star_Z=np.full(old + young, 0.02))  # assumed absolute metal mass fraction
