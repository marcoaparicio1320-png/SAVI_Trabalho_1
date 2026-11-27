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

pub struct FaceInfo {
    pub axis: usize,
    pub sign: f64,
    pub name: &'static str,
}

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

#[derive(Debug)]
pub struct Cuboid {
    pub center: Point3<f64>,
    pub rotation: Rotation3<f64>,
    pub half_extensions: Vector3<f64>,
    pub label: Option<usize>,
    pub face_support: [usize; 6],
}

impl Cuboid {
    pub fn to_local(&self, points: &[Point3<f64>]) -> impl Iterator<Item = Point3<f64>> {
        points.iter().map(|point| {
            Point3::from(
                self.rotation
                    .inverse_transform_vector(&(point - self.center)),
            )
        })
    }
    fn to_world(&self, points: &[Point3<f64>]) -> impl Iterator<Item = Point3<f64>> {
        points
            .iter()
            .map(|point| self.center + self.rotation.transform_point(point).coords)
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
        self.to_local(points).map(|point| {
            let second_term = (point.coords.abs() - self.half_extensions.abs())
                .sup(&Vector3::zeros())
                .map(|v| v * v);
            let second_term_sum = second_term.sum();
            std::array::from_fn(|i| {
                let face = &FACES[i];
                (point[face.axis] - face.sign * self.half_extensions[face.axis]).powi(2)
                    + second_term_sum
                    - second_term[face.axis]
            })
        })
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
            let sign = Vector3::new(
                (((i >> 0) & 1) * 2 - 1) as f64,
                (((i >> 1) & 1) * 2 - 1) as f64,
                (((i >> 2) & 1) * 2 - 1) as f64,
            );
            let local_point = Point3::from(sign.component_mul(&self.half_extensions));
            self.to_world(std::slice::from_ref(&local_point))
                .next()
                .unwrap()
        })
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

fn project_to_rotation(m: &Matrix3<f64>) -> Rotation3<f64> {
    let svd = SVD::new(*m, true, true);

    let u = svd.u.unwrap();
    let vt = svd.v_t.unwrap();

    let mut d = Matrix3::identity();
    d[(2, 2)] = (u * vt).determinant().signum();

    Rotation3::from_matrix_unchecked(u * d * vt)
}
