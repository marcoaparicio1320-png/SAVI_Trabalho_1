//! Python bindings (PyO3 + rust-numpy), compiled only with the `python` feature.
//!
//! Built by maturin as the extension module `cuboid_seg._core`; the Python package
//! `cuboid_seg` (python/cuboid_seg/__init__.py) wraps it with the same API as the
//! pure-Python sub-library `cuboid_seg.pure_python`.
//!
//! Threads
//! ---
//! Every call runs inside a rayon thread pool of the requested size (`threads=`
//! argument; None = the default set by `set_num_threads`, 0 = all cores) and
//! releases the GIL while it computes. Pools are created once per size and reused.
//! The results do not depend on the number of threads.
//!
//! Parameters are passed as a JSON string (missing fields = defaults); the Python
//! wrapper serialises its `SegmentationParams` dataclass.

use crate::cuboid::{Cuboid, EDGES, project_to_rotation, rotation_from_rotvec};
use crate::pipeline::{
    SegmentationParams, SegmentationResult,
    assignment::{Assignment, assign_points, face_costs, point_costs},
    lloyd::{LloydResult, Snapshot, generalized_lloyd},
    optimization::optimize_cuboid,
    segment_cuboids_with,
};
use nalgebra::{Matrix3, Point3, Vector3};
use numpy::ndarray::{Array1, Array2};
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2, PyArrayLikeDyn,
};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// ----------------------------------------------------------------------------------------
// Threads
// ----------------------------------------------------------------------------------------

/// Default number of threads for calls without `threads=` (0 = all cores).
static DEFAULT_THREADS: AtomicUsize = AtomicUsize::new(0);
static POOLS: Mutex<Vec<(usize, Arc<ThreadPool>)>> = Mutex::new(Vec::new());

fn available_cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Number of threads a call with `threads` would use.
fn resolve_threads(threads: Option<usize>) -> usize {
    match threads.unwrap_or_else(|| DEFAULT_THREADS.load(Ordering::Relaxed)) {
        0 => available_cores(),
        n => n,
    }
}

fn pool(threads: Option<usize>) -> PyResult<(Arc<ThreadPool>, usize)> {
    let n = resolve_threads(threads);
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, p)) = pools.iter().find(|(k, _)| *k == n) {
        return Ok((p.clone(), n));
    }
    let p = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("cuboid_seg-{i}"))
            .build()
            .map_err(|e| {
                PyValueError::new_err(format!("cannot create a pool of {n} threads: {e}"))
            })?,
    );
    pools.push((n, p.clone()));
    Ok((p, n))
}

/// Run `f` on a pool of `threads` threads, without holding the GIL.
fn run<T: Send>(
    py: Python<'_>,
    threads: Option<usize>,
    f: impl FnOnce() -> T + Send,
) -> PyResult<(T, usize)> {
    let (p, n) = pool(threads)?;
    Ok((py.detach(|| p.install(f)), n))
}

/// Default number of worker threads for calls without `threads=` (0 = all cores).
#[pyfunction]
fn set_num_threads(n: usize) {
    DEFAULT_THREADS.store(n, Ordering::Relaxed);
}

/// Number of worker threads a call without `threads=` uses.
#[pyfunction]
fn get_num_threads() -> usize {
    resolve_threads(None)
}

/// Number of cores available to this process.
#[pyfunction]
fn max_threads() -> usize {
    available_cores()
}

// ----------------------------------------------------------------------------------------
// Conversions
// ----------------------------------------------------------------------------------------

fn points_from(
    array: &PyArrayLike2<'_, f64, AllowTypeChange>,
    what: &str,
) -> PyResult<Vec<Point3<f64>>> {
    let a = array.as_array();
    if a.ncols() != 3 {
        return Err(PyValueError::new_err(format!(
            "{what} must be an (N, 3) array, got shape ({}, {})",
            a.nrows(),
            a.ncols()
        )));
    }
    Ok(a.rows()
        .into_iter()
        .map(|r| Point3::new(r[0], r[1], r[2]))
        .collect())
}

/// (3,) or (N,3) input -> rows (like np.atleast_2d).
fn rows_from_dyn(array: &PyArrayLikeDyn<'_, f64, AllowTypeChange>) -> PyResult<Vec<Vector3<f64>>> {
    let a = array.as_array();
    let shape = a.shape().to_vec();
    let flat: Vec<f64> = a.iter().copied().collect();
    match shape.as_slice() {
        [3] => Ok(vec![Vector3::new(flat[0], flat[1], flat[2])]),
        [_, 3] => Ok(flat
            .chunks_exact(3)
            .map(|c| Vector3::new(c[0], c[1], c[2]))
            .collect()),
        _ => Err(PyValueError::new_err(format!(
            "expected a (3,) or (N, 3) array, got shape {shape:?}"
        ))),
    }
}

fn vec3_from(array: &PyArrayLike1<'_, f64, AllowTypeChange>, what: &str) -> PyResult<Vector3<f64>> {
    let a = array.as_array();
    if a.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{what} must have 3 values, got {}",
            a.len()
        )));
    }
    Ok(Vector3::new(a[0], a[1], a[2]))
}

fn mat3_from(array: &PyArrayLike2<'_, f64, AllowTypeChange>, what: &str) -> PyResult<Matrix3<f64>> {
    let a = array.as_array();
    if a.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "{what} must be a (3, 3) matrix, got {:?}",
            a.shape()
        )));
    }
    Ok(Matrix3::from_fn(|i, j| a[[i, j]]))
}

fn rows_to_py<'py>(
    py: Python<'py>,
    rows: impl ExactSizeIterator<Item = [f64; 3]>,
) -> Bound<'py, PyArray2<f64>> {
    let n = rows.len();
    let flat: Vec<f64> = rows.flatten().collect();
    Array2::from_shape_vec((n, 3), flat)
        .unwrap()
        .into_pyarray(py)
}

fn vec3_to_py<'py>(py: Python<'py>, v: &Vector3<f64>) -> Bound<'py, PyArray1<f64>> {
    Array1::from(vec![v[0], v[1], v[2]]).into_pyarray(py)
}

fn mat3_to_py<'py>(py: Python<'py>, m: &Matrix3<f64>) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_fn((3, 3), |(i, j)| m[(i, j)]).into_pyarray(py)
}

fn labels_to_py<'py>(py: Python<'py>, labels: &[Option<usize>]) -> Bound<'py, PyArray1<i64>> {
    Array1::from_iter(labels.iter().map(|l| l.map_or(-1, |v| v as i64))).into_pyarray(py)
}

fn params_from(json: Option<&str>) -> PyResult<SegmentationParams> {
    match json {
        None => Ok(SegmentationParams::default()),
        Some(text) => {
            let p: SegmentationParams = serde_json::from_str(text)
                .map_err(|e| PyValueError::new_err(format!("invalid parameters: {e}")))?;
            p.validate()
                .map_err(|e| PyValueError::new_err(format!("invalid parameters: {e}")))?;
            Ok(p)
        }
    }
}

fn cuboid_error(e: crate::cuboid::CuboidError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

// ----------------------------------------------------------------------------------------
// Cuboid
// ----------------------------------------------------------------------------------------

/// A box (t, R, h): centre, proper rotation (columns = local axes in world
/// coordinates) and half side lengths. Same attributes and methods as the
/// pure-Python `cuboid_seg.pure_python.Cuboid`.
///
/// Attributes return copies: `box.center[0] = 1` does not change the box;
/// assign the whole attribute instead (`box.center = ...`).
#[pyclass(name = "Cuboid", module = "cuboid_seg")]
#[derive(Clone)]
pub struct PyCuboid {
    pub inner: Cuboid,
}

impl PyCuboid {
    fn wrap(inner: Cuboid) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyCuboid {
    #[new]
    #[pyo3(signature = (center, rotation, half_extents, label=None, face_support=None))]
    fn py_new(
        center: PyArrayLike1<'_, f64, AllowTypeChange>,
        rotation: PyArrayLike2<'_, f64, AllowTypeChange>,
        half_extents: PyArrayLike1<'_, f64, AllowTypeChange>,
        label: Option<i64>,
        face_support: Option<PyArrayLike1<'_, i64, AllowTypeChange>>,
    ) -> PyResult<Self> {
        let mut c = Cuboid::new(
            Point3::from(vec3_from(&center, "center")?),
            mat3_from(&rotation, "rotation")?,
            vec3_from(&half_extents, "half_extents")?,
        )
        .map_err(cuboid_error)?;
        c.label = label.filter(|l| *l >= 0).map(|l| l as usize);
        if let Some(fs) = face_support {
            let a = fs.as_array();
            if a.len() != 6 {
                return Err(PyValueError::new_err("face_support must have 6 values"));
            }
            c.face_support = std::array::from_fn(|i| a[i].max(0) as usize);
        }
        Ok(Self::wrap(c))
    }

    /// Box from a rotation vector (axis * angle, radians).
    #[staticmethod]
    #[pyo3(signature = (center, rotvec, half_extents, label=None))]
    fn from_rotvec(
        center: PyArrayLike1<'_, f64, AllowTypeChange>,
        rotvec: PyArrayLike1<'_, f64, AllowTypeChange>,
        half_extents: PyArrayLike1<'_, f64, AllowTypeChange>,
        label: Option<i64>,
    ) -> PyResult<Self> {
        let mut c = Cuboid::new(
            Point3::from(vec3_from(&center, "center")?),
            rotation_from_rotvec(&vec3_from(&rotvec, "rotvec")?),
            vec3_from(&half_extents, "half_extents")?,
        )
        .map_err(cuboid_error)?;
        c.label = label.filter(|l| *l >= 0).map(|l| l as usize);
        Ok(Self::wrap(c))
    }

    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_py(py, &self.inner.center.coords)
    }
    #[setter]
    fn set_center(&mut self, value: PyArrayLike1<'_, f64, AllowTypeChange>) -> PyResult<()> {
        self.inner.center = Point3::from(vec3_from(&value, "center")?);
        Ok(())
    }
    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_py(py, self.inner.rotation.matrix())
    }
    #[setter]
    fn set_rotation(&mut self, value: PyArrayLike2<'_, f64, AllowTypeChange>) -> PyResult<()> {
        let c = Cuboid::new(
            self.inner.center,
            mat3_from(&value, "rotation")?,
            self.inner.half_extensions,
        )
        .map_err(cuboid_error)?;
        self.inner.rotation = c.rotation;
        Ok(())
    }
    #[getter]
    fn half_extents<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_py(py, &self.inner.half_extensions)
    }
    #[setter]
    fn set_half_extents(&mut self, value: PyArrayLike1<'_, f64, AllowTypeChange>) -> PyResult<()> {
        let h = vec3_from(&value, "half_extents")?;
        Cuboid::new(self.inner.center, *self.inner.rotation.matrix(), h).map_err(cuboid_error)?;
        self.inner.half_extensions = h;
        Ok(())
    }
    #[getter]
    fn label(&self) -> Option<usize> {
        self.inner.label
    }
    #[setter]
    fn set_label(&mut self, value: Option<i64>) {
        self.inner.label = value.filter(|l| *l >= 0).map(|l| l as usize);
    }
    #[getter]
    fn face_support<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        Array1::from_iter(self.inner.face_support.iter().map(|&v| v as i64)).into_pyarray(py)
    }
    #[setter]
    fn set_face_support(&mut self, value: PyArrayLike1<'_, i64, AllowTypeChange>) -> PyResult<()> {
        let a = value.as_array();
        if a.len() != 6 {
            return Err(PyValueError::new_err("face_support must have 6 values"));
        }
        self.inner.face_support = std::array::from_fn(|i| a[i].max(0) as usize);
        Ok(())
    }
    /// Side lengths 2h.
    #[getter]
    fn dimensions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_py(py, &self.inner.dimensions())
    }
    /// Rotation vector (axis * angle) of the box frame.
    #[getter]
    fn rotvec<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_py(py, &self.inner.rotvec())
    }

    fn copy(&self) -> Self {
        self.clone()
    }
    fn __copy__(&self) -> Self {
        self.clone()
    }
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let me = slf.borrow();
        let args = (
            me.center(py),
            me.rotation(py),
            me.half_extents(py),
            me.inner.label,
            me.face_support(py),
        );
        PyTuple::new(
            py,
            [
                slf.get_type().into_any(),
                args.into_pyobject(py)?.into_any(),
            ],
        )
    }
    fn volume(&self) -> f64 {
        self.inner.volume()
    }
    /// Area of each face, (6,).
    fn face_areas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.inner.face_areas().to_vec()).into_pyarray(py)
    }
    /// World (N,3) -> local (N,3):  Q = (P - t) @ R.
    fn to_local<'py>(
        &self,
        py: Python<'py>,
        points: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = rows_from_dyn(&points)?;
        Ok(rows_to_py(
            py,
            rows.iter()
                .map(|p| self.inner.point_to_local(&Point3::from(*p)).into()),
        ))
    }
    /// Local (N,3) -> world (N,3):  P = Q @ R^T + t.
    fn to_world<'py>(
        &self,
        py: Python<'py>,
        local_points: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = rows_from_dyn(&local_points)?;
        Ok(rows_to_py(
            py,
            rows.iter()
                .map(|q| self.inner.point_to_world(q).coords.into()),
        ))
    }
    /// The 8 corners in world coordinates, (8,3).
    fn corners<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows_to_py(py, self.inner.corners().iter().map(|p| p.coords.into()))
    }
    /// The 12 edges as pairs of corner indices, (12,2).
    fn edges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        Array2::from_shape_fn((12, 2), |(i, j)| EDGES[i][j] as i64).into_pyarray(py)
    }
    /// Outward face normals in world coordinates, (6,3).
    fn face_normals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows_to_py(py, self.inner.face_normals().iter().map(|n| (*n).into()))
    }
    /// Face centres in world coordinates, (6,3).
    fn face_centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        rows_to_py(
            py,
            self.inner.face_centers().iter().map(|p| p.coords.into()),
        )
    }
    /// Squared distance from world points (N,3) to each of the 6 FINITE faces, (N,6).
    fn face_sq_distances<'py>(
        &self,
        py: Python<'py>,
        points: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = rows_from_dyn(&points)?;
        let n = rows.len();
        let flat: Vec<f64> = rows
            .iter()
            .flat_map(|p| {
                self.inner
                    .local_face_squared_distances(&self.inner.point_to_local(&Point3::from(*p)))
            })
            .collect();
        Ok(Array2::from_shape_vec((n, 6), flat)
            .unwrap()
            .into_pyarray(py))
    }
    /// Signed distance to the SOLID box (negative inside), (N,).
    fn signed_distance<'py>(
        &self,
        py: Python<'py>,
        points: PyArrayLikeDyn<'_, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let rows = rows_from_dyn(&points)?;
        Ok(Array1::from_iter(
            rows.iter()
                .map(|p| self.inner.signed_distance_point(&Point3::from(*p))),
        )
        .into_pyarray(py))
    }
    fn __repr__(&self) -> String {
        format!("{}", self.inner)
    }
}

fn cuboids_from(list: &Bound<'_, PyAny>) -> PyResult<Vec<Cuboid>> {
    let mut out = Vec::new();
    for item in list.try_iter()? {
        let item = item?;
        match item.cast::<PyCuboid>() {
            Ok(c) => out.push(c.borrow().inner.clone()),
            Err(_) => {
                // any object with center / rotation / half_extents (e.g. a pure-Python Cuboid)
                let center: PyArrayLike1<f64, AllowTypeChange> =
                    item.getattr("center")?.extract()?;
                let rotation: PyArrayLike2<f64, AllowTypeChange> =
                    item.getattr("rotation")?.extract()?;
                let h: PyArrayLike1<f64, AllowTypeChange> =
                    item.getattr("half_extents")?.extract()?;
                let mut c = Cuboid::new(
                    Point3::from(vec3_from(&center, "center")?),
                    mat3_from(&rotation, "rotation")?,
                    vec3_from(&h, "half_extents")?,
                )
                .map_err(cuboid_error)?;
                if let Ok(Some(l)) = item
                    .getattr("label")
                    .and_then(|l| l.extract::<Option<i64>>())
                {
                    c.label = (l >= 0).then_some(l as usize);
                }
                out.push(c);
            }
        }
    }
    Ok(out)
}

fn cuboid_from(obj: &Bound<'_, PyAny>) -> PyResult<Cuboid> {
    let list = PyList::new(obj.py(), [obj])?;
    Ok(cuboids_from(list.as_any())?.remove(0))
}

fn cuboids_to_py<'py>(py: Python<'py>, cuboids: &[Cuboid]) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyCuboid>> = cuboids
        .iter()
        .map(|c| Bound::new(py, PyCuboid::wrap(c.clone())))
        .collect::<PyResult<_>>()?;
    PyList::new(py, items)
}

// ----------------------------------------------------------------------------------------
// Pipeline functions
// ----------------------------------------------------------------------------------------

fn optional_normals(
    normals: Option<PyArrayLike2<'_, f64, AllowTypeChange>>,
    n: usize,
) -> PyResult<Option<Vec<Vector3<f64>>>> {
    match normals {
        None => Ok(None),
        Some(a) => {
            let v: Vec<Vector3<f64>> = points_from(&a, "normals")?
                .into_iter()
                .map(|p| p.coords)
                .collect();
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "normals has {} rows, points has {n}",
                    v.len()
                )));
            }
            Ok(Some(v))
        }
    }
}

fn assignment_to_py<'py>(py: Python<'py>, a: &Assignment) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("labels", labels_to_py(py, &a.labels))?;
    d.set_item("faces", labels_to_py(py, &a.faces))?;
    d.set_item("costs", Array1::from(a.costs.clone()).into_pyarray(py))?;
    let k = a.face_support.len();
    d.set_item(
        "face_support",
        Array2::from_shape_fn((k, 6), |(i, j)| a.face_support[i][j] as i64).into_pyarray(py),
    )?;
    Ok(d)
}

/// (N,6) cost E of every point for every face of one cuboid.
#[pyfunction]
#[pyo3(signature = (cuboid, points, normals=None, sigma=0.002, normal_weight=4.0))]
fn face_costs_py<'py>(
    py: Python<'py>,
    cuboid: &Bound<'py, PyAny>,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    normals: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    sigma: f64,
    normal_weight: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let c = cuboid_from(cuboid)?;
    let pts = points_from(&points, "points")?;
    let nrm = optional_normals(normals, pts.len())?;
    let e = face_costs(&c, &pts, nrm.as_deref(), sigma, normal_weight);
    let n = e.len();
    Ok(
        Array2::from_shape_vec((n, 6), e.into_iter().flatten().collect())
            .unwrap()
            .into_pyarray(py),
    )
}

/// (N,) cost of each point if this cuboid were the only box (truncated at outlier_cost).
#[pyfunction]
#[pyo3(signature = (cuboid, points, normals=None, sigma=0.002, normal_weight=4.0, outlier_cost=12.25, threads=None))]
#[allow(clippy::too_many_arguments)]
fn point_costs_py<'py>(
    py: Python<'py>,
    cuboid: &Bound<'py, PyAny>,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    normals: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    sigma: f64,
    normal_weight: f64,
    outlier_cost: f64,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c = cuboid_from(cuboid)?;
    let pts = points_from(&points, "points")?;
    let nrm = optional_normals(normals, pts.len())?;
    let (v, _) = run(py, threads, || {
        point_costs(&c, &pts, nrm.as_deref(), sigma, normal_weight, outlier_cost)
    })?;
    Ok(Array1::from(v).into_pyarray(py))
}

/// Cheapest (cuboid, face) of every point, or outlier. Also stores the face
/// support on the given Cuboid objects (like the Python version).
/// Returns a dict: labels, faces, costs, face_support.
#[pyfunction]
#[pyo3(signature = (points, cuboids, normals=None, *, sigma, normal_weight=4.0, outlier_cost=12.25, min_face_points=10, threads=None))]
#[allow(clippy::too_many_arguments)]
fn assign_points_py<'py>(
    py: Python<'py>,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    cuboids: &Bound<'py, PyAny>,
    normals: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    sigma: f64,
    normal_weight: f64,
    outlier_cost: f64,
    min_face_points: usize,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let boxes = cuboids_from(cuboids)?;
    let pts = points_from(&points, "points")?;
    let nrm = optional_normals(normals, pts.len())?;
    let (asg, _) = run(py, threads, || {
        assign_points(
            &pts,
            &boxes,
            nrm.as_deref(),
            sigma,
            normal_weight,
            outlier_cost,
            min_face_points,
        )
    })?;
    for (item, support) in cuboids.try_iter()?.zip(&asg.face_support) {
        let item = item?;
        let fs = Array1::from_iter(support.iter().map(|&v| v as i64)).into_pyarray(py);
        item.setattr("face_support", fs)?;
    }
    assignment_to_py(py, &asg)
}

/// Re-fit one cuboid to its points (9 degrees of freedom). Returns a new Cuboid.
#[pyfunction]
#[pyo3(signature = (cuboid, points, faces, *, sigma, spacing, normals=None, other_points=None, params_json=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn optimize_cuboid_py<'py>(
    py: Python<'py>,
    cuboid: &Bound<'py, PyAny>,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    faces: PyArrayLike1<'py, i64, AllowTypeChange>,
    sigma: f64,
    spacing: f64,
    normals: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    other_points: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    params_json: Option<&str>,
    threads: Option<usize>,
) -> PyResult<PyCuboid> {
    let c = cuboid_from(cuboid)?;
    let pts = points_from(&points, "points")?;
    let f: Vec<usize> = faces
        .as_array()
        .iter()
        .map(|&v| {
            if (0..6).contains(&v) {
                Ok(v as usize)
            } else {
                Err(PyIndexError::new_err(format!(
                    "face index {v} is not in 0..5"
                )))
            }
        })
        .collect::<PyResult<_>>()?;
    if f.len() != pts.len() {
        return Err(PyValueError::new_err(
            "points and faces must have the same length",
        ));
    }
    let nrm = optional_normals(normals, pts.len())?;
    let other = other_points
        .map(|o| points_from(&o, "other_points"))
        .transpose()?;
    let p = params_from(params_json)?;
    let (fitted, _) = run(py, threads, || {
        optimize_cuboid(
            &c,
            &pts,
            &f,
            sigma,
            spacing,
            nrm.as_deref(),
            other.as_deref(),
            &p,
        )
    })?;
    Ok(PyCuboid::wrap(fitted))
}

fn snapshots_to_py<'py>(py: Python<'py>, history: &[Snapshot]) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyDict>> = history
        .iter()
        .map(|s| {
            let d = PyDict::new(py);
            d.set_item("stage", &s.stage)?;
            d.set_item("iteration", s.iteration)?;
            d.set_item("cuboids", cuboids_to_py(py, &s.cuboids)?)?;
            d.set_item("labels", labels_to_py(py, &s.labels))?;
            d.set_item("faces", labels_to_py(py, &s.faces))?;
            d.set_item("objective", s.objective)?;
            d.set_item("sigma_used", s.sigma_used)?;
            Ok(d)
        })
        .collect::<PyResult<_>>()?;
    PyList::new(py, items)
}

fn lloyd_to_py<'py>(
    py: Python<'py>,
    r: &LloydResult,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("cuboids", cuboids_to_py(py, &r.cuboids)?)?;
    d.set_item("assignment", assignment_to_py(py, &r.assignment)?)?;
    d.set_item("objective", r.objective)?;
    d.set_item("n_iter", r.n_iter)?;
    d.set_item("converged", r.converged)?;
    d.set_item("history", snapshots_to_py(py, &r.history)?)?;
    d.set_item("threads", threads)?;
    Ok(d)
}

/// Generalised Lloyd iteration from the given cuboids.
#[pyfunction]
#[pyo3(signature = (points, cuboids, normals=None, *, sigma, spacing, params_json=None, stage="lloyd", history=true, threads=None))]
#[allow(clippy::too_many_arguments)]
fn generalized_lloyd_py<'py>(
    py: Python<'py>,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    cuboids: &Bound<'py, PyAny>,
    normals: Option<PyArrayLike2<'py, f64, AllowTypeChange>>,
    sigma: f64,
    spacing: f64,
    params_json: Option<&str>,
    stage: &str,
    history: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let boxes = cuboids_from(cuboids)?;
    let pts = points_from(&points, "points")?;
    let nrm = optional_normals(normals, pts.len())?;
    let p = params_from(params_json)?;
    let (r, n) = run(py, threads, || {
        generalized_lloyd(
            &pts,
            &boxes,
            nrm.as_deref(),
            sigma,
            spacing,
            &p,
            stage,
            history,
        )
    })?;
    lloyd_to_py(py, &r, n)
}

fn result_to_py<'py>(
    py: Python<'py>,
    r: &SegmentationResult,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("cuboids", cuboids_to_py(py, &r.cuboids)?)?;
    d.set_item("labels", labels_to_py(py, &r.labels))?;
    d.set_item("faces", labels_to_py(py, &r.faces))?;
    d.set_item("objective", r.objective)?;
    d.set_item("sigma", r.sigma)?;
    d.set_item("spacing", r.spacing)?;
    d.set_item(
        "normals",
        rows_to_py(py, r.normals.iter().map(|n| (*n).into())),
    )?;
    let patches: Vec<Bound<'py, PyDict>> = r
        .patches
        .iter()
        .map(|p| {
            let pd = PyDict::new(py);
            pd.set_item(
                "indices",
                Array1::from_iter(p.indices.iter().map(|&i| i as i64)).into_pyarray(py),
            )?;
            pd.set_item("normal", vec3_to_py(py, &p.normal))?;
            pd.set_item("centroid", vec3_to_py(py, &p.centroid.coords))?;
            pd.set_item("rms", p.rms)?;
            Ok(pd)
        })
        .collect::<PyResult<_>>()?;
    d.set_item("patches", PyList::new(py, patches)?)?;
    d.set_item("patch_labels", labels_to_py(py, &r.patch_labels))?;
    d.set_item("initial_cuboids", cuboids_to_py(py, &r.initial_cuboids)?)?;
    d.set_item("history", snapshots_to_py(py, &r.history)?)?;
    d.set_item("log", PyList::new(py, &r.log)?)?;
    let timings = PyDict::new(py);
    for (k, v) in &r.timings {
        timings.set_item(k, v)?;
    }
    d.set_item("timings", timings)?;
    d.set_item("threads", threads)?;
    Ok(d)
}

/// Segment one point cluster into cuboids. Returns a dict (the Python wrapper
/// turns it into a SegmentationResult).
#[pyfunction]
#[pyo3(signature = (points, params_json=None, history=true, threads=None))]
fn segment_cuboids_py<'py>(
    py: Python<'py>,
    points: PyArrayLike2<'py, f64, AllowTypeChange>,
    params_json: Option<&str>,
    history: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let pts = points_from(&points, "points")?;
    let p = params_from(params_json)?;
    if pts.len() < p.knn_k.max(3) {
        return Err(PyValueError::new_err(format!(
            "need at least {} points, got {}",
            p.knn_k.max(3),
            pts.len()
        )));
    }
    let (r, n) = run(py, threads, || segment_cuboids_with(&pts, &p, history))?;
    result_to_py(py, &r, n)
}

/// Default parameters, as JSON (to check they match the Python dataclass).
#[pyfunction]
fn default_params_json() -> String {
    serde_json::to_string(&SegmentationParams::default()).unwrap()
}

/// Closest proper rotation to a 3x3 matrix (orthogonal Procrustes).
#[pyfunction(name = "project_to_rotation")]
fn project_to_rotation_py<'py>(
    py: Python<'py>,
    m: PyArrayLike2<'py, f64, AllowTypeChange>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(mat3_to_py(
        py,
        project_to_rotation(&mat3_from(&m, "matrix")?).matrix(),
    ))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyCuboid>()?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(max_threads, m)?)?;
    m.add("face_costs", wrap_pyfunction!(face_costs_py, m)?)?;
    m.add("point_costs", wrap_pyfunction!(point_costs_py, m)?)?;
    m.add("assign_points", wrap_pyfunction!(assign_points_py, m)?)?;
    m.add("optimize_cuboid", wrap_pyfunction!(optimize_cuboid_py, m)?)?;
    m.add(
        "generalized_lloyd",
        wrap_pyfunction!(generalized_lloyd_py, m)?,
    )?;
    m.add("segment_cuboids", wrap_pyfunction!(segment_cuboids_py, m)?)?;
    m.add_function(wrap_pyfunction!(default_params_json, m)?)?;
    m.add_function(wrap_pyfunction!(project_to_rotation_py, m)?)?;
    Ok(())
}
