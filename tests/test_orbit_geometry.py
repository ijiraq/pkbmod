import numpy as np

from orbit_geometry import ellipse_2sigma_tangent_points, union_footprint_radec_deg


def test_ellipse_pa_90_major_east():
    """PA=90° east of north ⇒ major axis east; 2σ majors only in E at center."""
    maj2, min2 = 12.0, 4.0
    e, n = ellipse_2sigma_tangent_points(
        0.0,
        0.0,
        maj_arcsec_2sigma=maj2,
        min_arcsec_2sigma=min2,
        pa_deg_east_of_north=90.0,
        n_phi=400,
    )
    assert np.allclose(np.max(np.abs(e)), maj2, rtol=0, atol=1e-6)
    assert np.isclose(np.max(np.abs(n)), min2, rtol=0, atol=5e-5)


def test_union_footprint_is_non_degenerate():
    ref_ra, ref_dec = 150.0, 0.5
    ras = np.array([ref_ra + 2.0 / (3600.0 * np.cos(np.deg2rad(ref_dec)))])
    decs = np.array([ref_dec + 1.0 / 3600.0])
    r0, r1, d0, d1 = union_footprint_radec_deg(
        ref_ra,
        ref_dec,
        ras,
        decs,
        np.array([0.2]),
        np.array([0.1]),
        np.array([10.0]),
        margin_arcsec=0.5,
    )
    assert r1 > r0 and d1 > d0
    assert r0 <= float(np.min(ras)) <= r1
    assert d0 <= float(np.min(decs)) <= d1
