r"""Backend-neutral descriptions of the surface processes.

Each backend translates these into its own parameters, and refuses at
construction any process or option it does not have.
"""

from dataclasses import dataclass


@dataclass
class FluvialProcess:
    r"""Fluvial incision and deposition.

    .. math::

        E = K\,P^{d}\,Q^{m}\,S^{n}, \qquad Q = \int_{\mathrm{up}} P\, dA,
        \qquad D = G\,\frac{Q_s}{Q}

    with :math:`P` the rain rate, :math:`Q` the water discharge, :math:`S` the
    bed slope, and :math:`Q_s` the sediment flux. ``G = 0`` is
    detachment-limited; ``G > 0`` is the deposition of Yuan et al. (2019).

    Parameters
    ----------
    K : float
        Erodibility.
    m, n : float
        Discharge and slope exponents.
    d : float
        Exponent of the local rain rate (Murphy et al. 2016; 0 removes it).
    G : float
        Dimensionless deposition coefficient.
    receivers : int
        Downhill neighbours that share each node's water (1 is steepest descent).
    """

    K: float
    m: float = 0.5
    n: float = 1.0
    d: float = 0.0
    G: float = 0.0
    receivers: int = 1


@dataclass
class HillslopeDiffusion:
    r"""Linear hillslope creep, :math:`\partial_t h = \kappa \nabla^2 h`.

    Parameters
    ----------
    kappa : float
        Diffusivity.
    """

    kappa: float
