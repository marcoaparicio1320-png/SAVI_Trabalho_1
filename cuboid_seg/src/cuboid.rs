//! The Cuboid class and the distance from points to its six FINITE faces.
//!
//! Conventions (used everywhere in the package)
//! ---
//! A cuboid is (t, R, h):
//! ```text
//!     t : (3,)   centre, in world coordinates
//!     R : (3, 3) proper rotation (R^T R = I, det R = +1). Its COLUMNS are the
//!                box's local x, y, z axes written in world coordinates.
//!     h : (3,)   half side lengths along the local axes, h > 0
//! ```
//! World <--> local coordinates:
//!```text
//!     q = R^T (p - t)        (row-vector form used in the code: Q = (P - t) @ R)
//!     p = R q + t            (row-vector form:                  P = Q @ R.T + t)
//!```
//! Faces are numbered f = 2*j + (0 if s = +1 else 1), i.e. +x, -x, +y, -y, +z, -z.
//! Face (j, s) is the rectangle  { q : q_j = s h_j,  |q_l| <= h_l for l != j }
//! and its outward normal in world coordinates is  s * R[:, j].

use nalgebra::{Matrix3, Point3, Rotation3, SVD, Vector3};
use std::fmt;

pub struct FaceInfo {
    pub axis: usize,
    pub sign: f64,
    pub name: &'static str,
}

pub const N_FACES: usize = 6;

pub const FACES: [FaceInfo; 6] = [
    FaceInfo {
        axis: 0,
        sign: 1.0,
        name: "+x",
    },
    FaceInfo {
        axis: 0,
        sign: -1.0,
        name: "-x",
    },
    FaceInfo {
        axis: 1,
        sign: 1.0,
        name: "+y",
    },
    FaceInfo {
        axis: 1,
        sign: -1.0,
        name: "-y",
    },
    FaceInfo {
        axis: 2,
        sign: 1.0,
        name: "+z",
    },
    FaceInfo {
        axis: 2,
        sign: -1.0,
        name: "-z",
    },
];

/// The 12 edges as pairs of corner indices (corner order: see Cuboid::corners).
pub const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7], // parallel to local x
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7], // parallel to local y
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7], // parallel to local z
];

/// Face number f of face (axis j, sign s).
pub fn face_index(axis: usize, sign: f64) -> usize {
    assert!(axis < 3, "invalid face axis {axis}");
    2 * axis + if sign > 0.0 { 0 } else { 1 }
}

/// Why a (t, R, h) triple is not a valid cuboid.
#[derive(Debug, Clone, PartialEq)]
pub enum CuboidError {
    NotARotation {
        orthogonality_error: f64,
        determinant: f64,
    },
    NonPositiveExtent(Vector3<f64>),
    NotFinite,
}

impl fmt::Display for CuboidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CuboidError::NotARotation {
                orthogonality_error,
                determinant,
            } => write!(
                f,
                "rotation is not a proper rotation matrix (|R^T R - I| = {orthogonality_error:.2e}, det = {determinant:.4}). \
                 Use project_to_rotation() explicitly if you want to repair it."
            ),
            CuboidError::NonPositiveExtent(h) => {
                write!(
                    f,
                    "half_extents must be > 0, got [{}, {}, {}]",
                    h[0], h[1], h[2]
                )
            }
            CuboidError::NotFinite => write!(f, "cuboid parameters must be finite"),
        }
    }
}

impl std::error::Error for CuboidError {}

#[derive(Debug, Clone)]
pub struct Cuboid {
    pub center: Point3<f64>,
    pub rotation: Rotation3<f64>,
    pub half_extensions: Vector3<f64>,
    pub label: Option<usize>,
    /// Number of points observed on each face (set by the assignment; 0 = not observed).
    pub face_support: [usize; 6],
}

impl Cuboid {
    pub const MIN_HALF_EXTENT: f64 = 1e-9;

    /// Validated constructor (like the Python `Cuboid.__post_init__`): `rotation`
    /// must be a proper rotation up to 1e-6; tiny numerical drift is removed by
    /// projecting it onto SO(3). Half-extents must be > 1e-9.
    pub fn new(
        center: Point3<f64>,
        rotation: Matrix3<f64>,
        half_extensions: Vector3<f64>,
    ) -> Result<Self, CuboidError> {
        if !center.coords.iter().all(|v| v.is_finite())
            || !rotation.iter().all(|v| v.is_finite())
            || !half_extensions.iter().all(|v| v.is_finite())
        {
            return Err(CuboidError::NotFinite);
        }
        if !is_rotation(&rotation, 1e-6) {
            return Err(CuboidError::NotARotation {
                orthogonality_error: (rotation.transpose() * rotation - Matrix3::identity())
                    .abs()
                    .max(),
                determinant: rotation.determinant(),
            });
        }
        if half_extensions.iter().any(|&h| h <= Self::MIN_HALF_EXTENT) {
            return Err(CuboidError::NonPositiveExtent(half_extensions));
        }
        Ok(Self {
            center,
            rotation: project_to_rotation(&rotation),
            half_extensions,
            label: None,
            face_support: [0; 6],
        })
    }

    /// Build from a rotation vector (axis * angle, radians).
    pub fn from_rotvec(
        center: Point3<f64>,
        rotvec: Vector3<f64>,
        half_extensions: Vector3<f64>,
    ) -> Result<Self, CuboidError> {
        Self::new(center, rotation_from_rotvec(&rotvec), half_extensions)
    }

    /// Rotation vector (axis * angle) of the box frame.
    pub fn rotvec(&self) -> Vector3<f64> {
        self.rotation.scaled_axis()
    }

    /// Box axis `j` (column j of R) in world coordinates.
    pub fn axis(&self, j: usize) -> Vector3<f64> {
        self.rotation.matrix().column(j).into_owned()
    }

    /// World point -> local coordinates  q = R^T (p - t).
    #[inline]
    pub fn point_to_local(&self, point: &Point3<f64>) -> Vector3<f64> {
        self.rotation
            .inverse_transform_vector(&(point - self.center))
    }

    /// Local coordinates -> world point  p = R q + t.
    #[inline]
    pub fn point_to_world(&self, local: &Vector3<f64>) -> Point3<f64> {
        self.center + self.rotation * local
    }

    pub fn to_local(&self, points: &[Point3<f64>]) -> impl Iterator<Item = Point3<f64>> {
        points.iter().map(|point| {
            Point3::from(
                self.rotation
                    .inverse_transform_vector(&(point - self.center)),
            )
        })
    }
    pub fn to_world(&self, points: &[Point3<f64>]) -> impl Iterator<Item = Point3<f64>> {
        points
            .iter()
            .map(|point| self.center + self.rotation.transform_point(point).coords)
    }

    /// Squared distances of ONE local point to the 6 finite faces (see below).
    #[inline]
    pub fn local_face_squared_distances(&self, point: &Vector3<f64>) -> [f64; 6] {
        let second_term = (point.abs() - self.half_extensions.abs())
            .sup(&Vector3::zeros())
            .map(|v| v * v);
        let second_term_sum = second_term.sum();
        std::array::from_fn(|i| {
            let face = &FACES[i];
            (point[face.axis] - face.sign * self.half_extensions[face.axis]).powi(2)
                + second_term_sum
                - second_term[face.axis]
        })
    }

    ///Squared distance from world points (N,3) to each of the 6 FINITE faces, (N,6).
    ///In local coordinates the closest point of face (j, s) is found by fixing
    ///q_j = s h_j and clamping the two other coordinates into [-h_l, h_l]
    ///(the two in-face directions are independent). Hence, exactly:
    ///```latex
    ///    d^2 = (q_j - s h_j)^2  +  sum_{l != j} max(0, |q_l| - h_l)^2
    ///```
    ///The first term is the distance to the supporting plane; the second one
    ///is how far the point lies beyond the rectangle's edges (0 if within).
    ///Columns are in face order +x, -x, +y, -y, +z, -z.
    pub fn face_squared_distances(&self, points: &[Point3<f64>]) -> impl Iterator<Item = [f64; 6]> {
        self.to_local(points)
            .map(|point| self.local_face_squared_distances(&point.coords))
    }

    /// Signed distance of ONE world point to the solid box.
    #[inline]
    pub fn signed_distance_point(&self, point: &Point3<f64>) -> f64 {
        let d: Vector3<f64> = self.point_to_local(point).abs() - self.half_extensions;
        d.sup(&Vector3::zeros()).norm() + d.max().min(0f64)
    }

    ///Signed distance to the SOLID box (negative inside), (N,):
    ///with d = |q| - h:   sd = ||max(d, 0)|| + min(max_l d_l, 0).
    ///Note |sd| = sqrt(min_f d_f^2) for points on either side of the surface.
    pub fn cuboid_signed_distance(&self, points: &[Point3<f64>]) -> impl Iterator<Item = f64> {
        self.to_local(points).map(|point| {
            let d: Vector3<f64> = point.coords.abs() - self.half_extensions;
            d.sup(&Vector3::zeros()).norm() + d.max().min(0f64)
        })
    }
    /// Outward face normals in world coordinates, (6,3):  n_f = s R[:, j].
    pub fn face_normals(&self) -> [Vector3<f64>; 6] {
        std::array::from_fn(|i| {
            let face = &FACES[i];
            face.sign * self.rotation.matrix().column(face.axis)
        })
    }
    /// Face centres in world coordinates, (6,3).
    pub fn face_centers(&self) -> [Point3<f64>; 6] {
        let local_centers: [Point3<f64>; 6] = std::array::from_fn(|i| {
            let face = &FACES[i];
            let mut center = Vector3::zeros();
            center[face.axis] = face.sign * self.half_extensions[face.axis];
            Point3::from(center)
        });

        let mut iter = self.to_world(&local_centers);
        std::array::from_fn(|_| iter.next().unwrap())
    }
    //8 corners in world coordinates, (8,3). Corner k has local coordinates
    //(sx hx, sy hy, sz hz), with sign bits (k & 1, k & 2, k & 4): 0 = '-', 1 = '+'.
    pub fn corners(&self) -> [Point3<f64>; 8] {
        std::array::from_fn(|i| {
            // signed arithmetic: ((bit) * 2 - 1) in usize underflows for bit = 0
            let sign = Vector3::new(
                (((i >> 0) & 1) as f64) * 2.0 - 1.0,
                (((i >> 1) & 1) as f64) * 2.0 - 1.0,
                (((i >> 2) & 1) as f64) * 2.0 - 1.0,
            );
            self.point_to_world(&sign.component_mul(&self.half_extensions))
        })
    }

    /// 12 edges as pairs of corner indices, (12,2).
    pub fn edges(&self) -> [[usize; 2]; 12] {
        EDGES
    }

    pub fn dimensions(&self) -> Vector3<f64> {
        self.half_extensions * 2.0
    }
    pub fn volume(&self) -> f64 {
        self.half_extensions.product() * 8.0
    }

    ///Area of each face, (6,). Face (j, s) spans the two other axes.
    pub fn face_areas(&self) -> [f64; 6] {
        let d = self.dimensions();
        let areas = [d[1] * d[2], d[0] * d[2], d[0] * d[1]];
        std::array::from_fn(|i| areas[FACES[i].axis])
    }
}

impl fmt::Display for Cuboid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = self.center;
        let d = self.dimensions();
        let r = self.rotvec();
        write!(
            f,
            "Cuboid(label={:?}, center=[{:.3} {:.3} {:.3}], dims=[{:.3} {:.3} {:.3}], rotvec=[{:.3} {:.3} {:.3}])",
            self.label, c[0], c[1], c[2], d[0], d[1], d[2], r[0], r[1], r[2]
        )
    }
}

pub fn is_rotation(m: &Matrix3<f64>, atol: f64) -> bool {
    let orthogonal = (m.transpose() * m - Matrix3::identity()).abs().max() <= atol;
    orthogonal && (m.determinant() - 1.0).abs() < atol
}

/// Closest proper rotation to M in the Frobenius norm (orthogonal Procrustes):
/// with M = U S V^T,  R = U diag(1, 1, det(U V^T)) V^T.
pub fn project_to_rotation(m: &Matrix3<f64>) -> Rotation3<f64> {
    let svd = SVD::new(*m, true, true);

    let u = svd.u.unwrap();
    let vt = svd.v_t.unwrap();

    let mut d = Matrix3::identity();
    d[(2, 2)] = (u * vt).determinant().signum();

    Rotation3::from_matrix_unchecked(u * d * vt)
}

/// Rotation matrix of a rotation vector, computed like SciPy's
/// `Rotation.from_rotvec(w).as_matrix()` (through a unit quaternion, with a
/// Taylor expansion of sin(theta/2)/theta for small angles).
pub fn rotation_from_rotvec(w: &Vector3<f64>) -> Matrix3<f64> {
    let angle = w.norm();
    let scale = if angle <= 1e-3 {
        let a2 = angle * angle;
        0.5 - a2 / 48.0 + a2 * a2 / 3840.0
    } else {
        (angle / 2.0).sin() / angle
    };
    let (x, y, z) = (w[0] * scale, w[1] * scale, w[2] * scale);
    let qw = (angle / 2.0).cos();
    let (x2, y2, z2, w2) = (x * x, y * y, z * z, qw * qw);
    let (xy, zw, xz, yw, yz, xw) = (x * y, z * qw, x * z, y * qw, y * z, x * qw);
    Matrix3::new(
        x2 - y2 - z2 + w2,
        2.0 * (xy - zw),
        2.0 * (xz + yw),
        2.0 * (xy + zw),
        -x2 + y2 - z2 + w2,
        2.0 * (yz - xw),
        2.0 * (xz - yw),
        2.0 * (yz + xw),
        -x2 - y2 + z2 + w2,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_box() -> Cuboid {
        Cuboid::from_rotvec(
            Point3::new(0.3, -0.2, 0.5),
            Vector3::new(0.4, -0.7, 1.1),
            Vector3::new(0.4, 0.25, 0.15),
        )
        .unwrap()
    }

    /// Deterministic pseudo-random points around the box (no RNG dependency).
    fn cloud(n: usize, scale: f64) -> Vec<Point3<f64>> {
        let mut s: u64 = 0x9E3779B97F4A7C15;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s as f64 / u64::MAX as f64) * 2.0 - 1.0
        };
        (0..n)
            .map(|_| {
                Point3::new(
                    0.3 + scale * next(),
                    -0.2 + scale * next(),
                    0.5 + scale * next(),
                )
            })
            .collect()
    }

    #[test]
    fn rejects_invalid_boxes() {
        let reflection = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
        assert!(Cuboid::new(Point3::origin(), reflection, Vector3::new(1.0, 1.0, 1.0)).is_err());
        assert!(
            Cuboid::new(
                Point3::origin(),
                Matrix3::identity(),
                Vector3::new(1.0, 0.0, 1.0)
            )
            .is_err()
        );
    }

    #[test]
    fn corners_do_not_underflow() {
        let b = test_box();
        let c = b.corners();
        for p in c {
            assert!(b.signed_distance_point(&p).abs() < 1e-12);
        }
    }

    #[test]
    fn finite_face_distance_matches_box_sdf() {
        let b = test_box();
        let pts = cloud(5000, 0.9);
        let sd: Vec<f64> = b.cuboid_signed_distance(&pts).collect();
        for (d2, sd) in b.face_squared_distances(&pts).zip(sd) {
            let dmin = d2.iter().copied().fold(f64::INFINITY, f64::min).sqrt();
            assert!((dmin - sd.abs()).abs() < 1e-12);
        }
    }

    #[test]
    fn rotvec_matches_nalgebra() {
        let w = Vector3::new(0.4, -0.7, 1.1);
        let a = rotation_from_rotvec(&w);
        let b = *Rotation3::new(w).matrix();
        assert!((a - b).abs().max() < 1e-14);
        let small = Vector3::new(1e-9, -2e-9, 3e-9);
        let a = rotation_from_rotvec(&small);
        let b = *Rotation3::new(small).matrix();
        assert!((a - b).abs().max() < 1e-15);
    }
}
