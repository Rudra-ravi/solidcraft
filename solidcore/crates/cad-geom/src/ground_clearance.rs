//! Exact supporting ground-plane construction for resting contact bodies and box reflection
//! helpers for symmetry inspection.

use cad_values::Vec3;

use crate::det;
use crate::symmetry::MirrorPlane;
use crate::vec_geom::Vec3Geom;

/// Ground plane fitted to resting contact bodies, oriented with `normal` pointing toward `up`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundPlane {
    /// A point lying on the ground plane (`normal · origin == d`).
    pub origin: Vec3,
    /// Unit normal pointing up away from the ground.
    pub normal: Vec3,
    /// Pitch angle between the ground plane and the orthogonalized `up`/`forward` frame, in degrees.
    pub deck_angle_deg: f64,
}

/// Reflect an axis-aligned bounding box across `plane`, returning `(min, max)` of the reflected
/// box's axis-aligned bounds.
#[must_use]
pub fn reflect_aabb(plane: &MirrorPlane, min: Vec3, max: Vec3) -> (Vec3, Vec3) {
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ];
    let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for c in corners {
        let r = plane.reflect(c);
        lo = Vec3::new(lo.x.min(r.x), lo.y.min(r.y), lo.z.min(r.z));
        hi = Vec3::new(hi.x.max(r.x), hi.y.max(r.y), hi.z.max(r.z));
    }
    (lo, hi)
}

/// Maximum coordinate-wise difference between two axis-aligned boxes.
#[must_use]
pub fn aabb_max_diff(min_a: Vec3, max_a: Vec3, min_b: Vec3, max_b: Vec3) -> f64 {
    (min_a.x - min_b.x)
        .abs()
        .max((min_a.y - min_b.y).abs())
        .max((min_a.z - min_b.z).abs())
        .max((max_a.x - max_b.x).abs())
        .max((max_a.y - max_b.y).abs())
        .max((max_a.z - max_b.z).abs())
}

/// Signed distance from a point to `plane`, positive on the `normal` side.
#[must_use]
pub fn plane_signed_distance(point: Vec3, plane: &GroundPlane) -> f64 {
    (point - plane.origin).dot(plane.normal)
}

/// Fit the lower supporting ground plane for two or more contact bodies using exact directional
/// support queries `support_level(index, unit_dir) -> min_{p in body} (p · unit_dir)`.
///
/// The returned plane has `normal · up > 0`, supports every supplied contact without cutting into
/// it, and refuses contact sets whose bodies cannot all rest on a single plane within
/// `coplanar_tol` mm.
///
/// # Errors
/// Returns an error if fewer than 2 contacts are given, `up`/`forward` are zero or parallel, the
/// contacts are horizontally degenerate, or any contact deviates from the supporting plane by more
/// than `coplanar_tol`.
pub fn fit_supporting_ground_plane<E, F>(
    contact_centroids: &[Vec3],
    up: Vec3,
    forward: Vec3,
    coplanar_tol: f64,
    mut support_level: F,
) -> Result<GroundPlane, String>
where
    E: std::fmt::Display,
    F: FnMut(usize, Vec3) -> Result<f64, E>,
{
    if contact_centroids.len() < 2 {
        return Err("need at least 2 contact bodies".into());
    }
    let up = up
        .normalized()
        .ok_or_else(|| "`up` must be non-zero".to_string())?;
    let fwd_raw = forward
        .normalized()
        .ok_or_else(|| "`forward` must be non-zero".to_string())?;
    let fwd = (fwd_raw - up * fwd_raw.dot(up))
        .normalized()
        .ok_or_else(|| "`forward` must not be parallel to `up`".to_string())?;
    let right = up
        .cross(fwd)
        .normalized()
        .ok_or_else(|| "`up` and `forward` are degenerate".to_string())?;

    let mut level = |idx: usize, dir: Vec3| -> Result<f64, String> {
        let v = support_level(idx, dir).map_err(|e| e.to_string())?;
        if !v.is_finite() {
            return Err(format!("non-finite support level for contact #{}", idx + 1));
        }
        Ok(v)
    };

    // Project centroids onto the horizontal plane perpendicular to `up` to choose an
    // order-independent anchor pair (furthest apart horizontally) and optional third contact.
    let horiz_pts: Vec<Vec3> = contact_centroids
        .iter()
        .map(|&c| c - up * c.dot(up))
        .collect();

    let mut best_pair: Option<(usize, usize, f64)> = None;
    for (i, &pi) in horiz_pts.iter().enumerate() {
        for (j, &pj) in horiz_pts.iter().enumerate().skip(i + 1) {
            let d = pi.dist(pj);
            if best_pair.is_none_or(|(_, _, best_d)| d > best_d) {
                best_pair = Some((i, j, d));
            }
        }
    }
    let (i0, i1, span) = best_pair.ok_or_else(|| "need at least 2 contact bodies".to_string())?;
    if span <= 1e-6 {
        return Err("contact bodies coincide horizontally and cannot define a ground plane".into());
    }
    let p0_h = horiz_pts
        .get(i0)
        .copied()
        .ok_or_else(|| "invalid contact index".to_string())?;
    let p1_h = horiz_pts
        .get(i1)
        .copied()
        .ok_or_else(|| "invalid contact index".to_string())?;
    let line_dir = (p1_h - p0_h)
        .normalized()
        .ok_or_else(|| "contact bodies coincide horizontally".to_string())?;
    let line_perp = up
        .cross(line_dir)
        .normalized()
        .ok_or_else(|| "contact bodies are degenerate".to_string())?;

    let mut best_third: Option<(usize, f64)> = None;
    for (k, &pk) in horiz_pts.iter().enumerate() {
        if k == i0 || k == i1 {
            continue;
        }
        let perp_dist = (pk - p0_h).dot(line_perp).abs();
        if best_third.is_none_or(|(_, best_p)| perp_dist > best_p) {
            best_third = Some((k, perp_dist));
        }
    }

    let (normal, d) = match best_third {
        Some((i2, perp_dist)) if perp_dist > 1e-6 => {
            solve_three_contacts(i0, i1, i2, contact_centroids, up, fwd, right, &mut level)?
        }
        _ => solve_two_contacts(i0, i1, up, line_dir, &mut level)?,
    };

    // Validate every supplied contact body against the solved supporting plane.
    for idx in 0..contact_centroids.len() {
        let h = level(idx, normal)?;
        let dev = h - d;
        if dev.abs() > coplanar_tol {
            return Err(format!(
                "contact bodies do not share a common ground plane (contact #{} deviates by {dev:.4} mm)",
                idx + 1
            ));
        }
    }

    let deck_angle_deg = det::atan2(normal.dot(fwd), normal.dot(up)).to_degrees();
    Ok(GroundPlane {
        origin: normal * d,
        normal,
        deck_angle_deg,
    })
}

/// Exact 1D bisection for the lower common supporting tangent plane of two contacts in the
/// vertical plane spanned by `up` and `horiz` (pointing from `i0` toward `i1`).
fn solve_two_contacts<F>(
    i0: usize,
    i1: usize,
    up: Vec3,
    horiz: Vec3,
    level: &mut F,
) -> Result<(Vec3, f64), String>
where
    F: FnMut(usize, Vec3) -> Result<f64, String>,
{
    let dir_of = |theta: f64| -> Option<Vec3> {
        (up * det::cos(theta) + horiz * det::sin(theta)).normalized()
    };
    let mut eval_diff = |theta: f64| -> Result<f64, String> {
        let n = dir_of(theta).ok_or_else(|| "degenerate ground normal".to_string())?;
        Ok(level(i1, n)? - level(i0, n)?)
    };

    let mut lo = -std::f64::consts::FRAC_PI_2 + 1e-4;
    let mut hi = std::f64::consts::FRAC_PI_2 - 1e-4;
    let mut f_lo = eval_diff(lo)?;
    let f_hi = eval_diff(hi)?;
    if (f_lo < 0.0 && f_hi < 0.0) || (f_lo > 0.0 && f_hi > 0.0) {
        return Err("contact bodies cannot share a supporting ground plane facing `up`".into());
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let f_mid = eval_diff(mid)?;
        if f_mid.abs() <= 1e-12 {
            lo = mid;
            hi = mid;
            break;
        }
        if (f_lo <= 0.0 && f_mid <= 0.0) || (f_lo >= 0.0 && f_mid >= 0.0) {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    let theta = 0.5 * (lo + hi);
    let n = dir_of(theta).ok_or_else(|| "degenerate ground normal".to_string())?;
    let h0 = level(i0, n)?;
    let h1 = level(i1, n)?;
    if (h1 - h0).abs() > 1e-4 {
        return Err("contact bodies could not converge to a supporting ground plane".into());
    }
    Ok((n, 0.5 * (h0 + h1)))
}

/// Exact 2D damped Newton solver for the lower common supporting plane of three horizontally
/// non-collinear contacts `(i0, i1, i2)`.
#[allow(clippy::too_many_arguments)]
fn solve_three_contacts<F>(
    i0: usize,
    i1: usize,
    i2: usize,
    centroids: &[Vec3],
    up: Vec3,
    fwd: Vec3,
    right: Vec3,
    level: &mut F,
) -> Result<(Vec3, f64), String>
where
    F: FnMut(usize, Vec3) -> Result<f64, String>,
{
    let c0 = centroids
        .get(i0)
        .copied()
        .ok_or_else(|| "invalid contact index".to_string())?;
    let c1 = centroids
        .get(i1)
        .copied()
        .ok_or_else(|| "invalid contact index".to_string())?;
    let c2 = centroids
        .get(i2)
        .copied()
        .ok_or_else(|| "invalid contact index".to_string())?;

    // Initial guess from bottom-centroid points along `up`.
    let p0 = c0 + up * (level(i0, up)? - c0.dot(up));
    let p1 = c1 + up * (level(i1, up)? - c1.dot(up));
    let p2 = c2 + up * (level(i2, up)? - c2.dot(up));
    let mut n0 = (p1 - p0)
        .cross(p2 - p0)
        .normalized()
        .ok_or_else(|| "contact points are collinear".to_string())?;
    if n0.dot(up) < 0.0 {
        n0 = -n0;
    }
    let denom = n0.dot(up);
    if denom <= 1e-6 {
        return Err("contact bodies imply a vertical ground plane".into());
    }
    let mut a = n0.dot(fwd) / denom;
    let mut b = n0.dot(right) / denom;

    let normal_of = |a: f64, b: f64| -> Option<Vec3> { (up + fwd * a + right * b).normalized() };
    let mut residual = |a: f64, b: f64| -> Result<(f64, f64), String> {
        let n = normal_of(a, b).ok_or_else(|| "degenerate ground normal".to_string())?;
        let h0 = level(i0, n)?;
        let h1 = level(i1, n)?;
        let h2 = level(i2, n)?;
        Ok((h1 - h0, h2 - h0))
    };

    let (mut g1, mut g2) = residual(a, b)?;
    let eps = 1e-6;
    for _ in 0..40 {
        let err = g1.abs().max(g2.abs());
        if err <= 1e-10 {
            break;
        }
        let (g1_da, g2_da) = residual(a + eps, b)?;
        let (g1_db, g2_db) = residual(a, b + eps)?;
        let j11 = (g1_da - g1) / eps;
        let j21 = (g2_da - g2) / eps;
        let j12 = (g1_db - g1) / eps;
        let j22 = (g2_db - g2) / eps;
        let det_j = j11 * j22 - j12 * j21;
        if !det_j.is_finite() || det_j.abs() <= 1e-15 {
            break;
        }
        let da = -(j22 * g1 - j12 * g2) / det_j;
        let db = -(-j21 * g1 + j11 * g2) / det_j;
        let mut scale = 1.0;
        let mut improved = false;
        while scale >= 1.0 / 1024.0 {
            let (na, nb) = (a + da * scale, b + db * scale);
            if let Ok((ng1, ng2)) = residual(na, nb)
                && ng1.abs().max(ng2.abs()) < err
            {
                a = na;
                b = nb;
                g1 = ng1;
                g2 = ng2;
                improved = true;
                break;
            }
            scale *= 0.5;
        }
        if !improved {
            break;
        }
    }

    if g1.abs().max(g2.abs()) > 1e-4 {
        return Err("contact bodies could not converge to a supporting ground plane".into());
    }
    let n = normal_of(a, b).ok_or_else(|| "degenerate ground normal".to_string())?;
    let h0 = level(i0, n)?;
    let h1 = level(i1, n)?;
    let h2 = level(i2, n)?;
    Ok((n, (h0 + h1 + h2) / 3.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_support(min: Vec3, max: Vec3, dir: Vec3) -> f64 {
        let x = if dir.x >= 0.0 { min.x } else { max.x };
        let y = if dir.y >= 0.0 { min.y } else { max.y };
        let z = if dir.z >= 0.0 { min.z } else { max.z };
        Vec3::new(x, y, z).dot(dir)
    }

    #[test]
    fn two_pitched_contact_boxes_have_zero_clearance_on_fitted_plane() {
        let boxes = [
            (Vec3::new(-5.0, -5.0, 0.0), Vec3::new(5.0, 5.0, 10.0)),
            (Vec3::new(-105.0, -5.0, 10.0), Vec3::new(-95.0, 5.0, 20.0)),
        ];
        let centroids: Vec<Vec3> = boxes.iter().map(|&(lo, hi)| (lo + hi) * 0.5).collect();
        let plane = fit_supporting_ground_plane(
            &centroids,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
            1e-2,
            |i, dir| {
                let (lo, hi) = boxes.get(i).copied().ok_or("oob")?;
                Ok::<f64, &str>(box_support(lo, hi, dir))
            },
        )
        .unwrap();
        for &(lo, hi) in &boxes {
            let clearance = box_support(lo, hi, plane.normal) - plane.origin.dot(plane.normal);
            assert!(
                clearance.abs() < 1e-8,
                "contact should rest on plane with 0 clearance, got {clearance}"
            );
        }
        assert!((plane.deck_angle_deg - det::atan2(10.0, 100.0).to_degrees()).abs() < 1e-6);
    }

    #[test]
    fn non_orthogonal_forward_projects_perpendicular_to_up_and_parallel_is_refused() {
        let boxes = [
            (Vec3::new(-5.0, -5.0, 0.0), Vec3::new(5.0, 5.0, 10.0)),
            (Vec3::new(95.0, -5.0, 0.0), Vec3::new(105.0, 5.0, 10.0)),
        ];
        let centroids: Vec<Vec3> = boxes.iter().map(|&(lo, hi)| (lo + hi) * 0.5).collect();
        let plane = fit_supporting_ground_plane(
            &centroids,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 1.0),
            1e-2,
            |i, dir| {
                let (lo, hi) = boxes.get(i).copied().ok_or("oob")?;
                Ok::<f64, &str>(box_support(lo, hi, dir))
            },
        )
        .unwrap();
        assert!(
            plane.deck_angle_deg.abs() < 1e-9,
            "flat ground with tilted forward should be 0°, got {}",
            plane.deck_angle_deg
        );

        let err = fit_supporting_ground_plane(
            &centroids,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
            1e-2,
            |i, dir| {
                let (lo, hi) = boxes.get(i).copied().ok_or("oob")?;
                Ok::<f64, &str>(box_support(lo, hi, dir))
            },
        )
        .unwrap_err();
        assert!(err.contains("parallel"), "{err}");
    }

    #[test]
    fn four_non_coplanar_contacts_are_refused_regardless_of_order() {
        let pts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
            Vec3::new(0.0, 100.0, 0.0),
            Vec3::new(100.0, 100.0, -10.0),
        ];
        let res = fit_supporting_ground_plane(
            &pts,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
            1e-2,
            |i, dir| Ok::<f64, &str>(pts.get(i).copied().ok_or("oob")?.dot(dir)),
        );
        assert!(
            res.is_err(),
            "non-coplanar 4th contact must be refused: {res:?}"
        );
    }
}
