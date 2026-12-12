//! The six-number PDF transformation matrix `[a b c d e f]`.

#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Matrix(pub [f64; 6]);

impl Matrix {
    pub const IDENTITY: Matrix = Matrix([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    pub fn translate(tx: f64, ty: f64) -> Matrix {
        Matrix([1.0, 0.0, 0.0, 1.0, tx, ty])
    }

    /// `self` applied first, then `o` (the PDF row-vector convention: the
    /// new CTM after `cm` is `m.then(ctm)`).
    pub fn then(self, o: Matrix) -> Matrix {
        let [a, b, c, d, e, f] = self.0;
        let [oa, ob, oc, od, oe, of] = o.0;
        Matrix([a * oa + b * oc, a * ob + b * od, c * oa + d * oc, c * ob + d * od, e * oa + f * oc + oe, e * ob + f * od + of])
    }

    pub fn apply(self, x: f64, y: f64) -> (f64, f64) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + c * y + e, b * x + d * y + f)
    }

    /// Length of the transformed x unit vector.
    pub fn x_scale(self) -> f64 {
        self.0[0].hypot(self.0[1])
    }

    /// Length of the transformed y unit vector.
    pub fn y_scale(self) -> f64 {
        self.0[2].hypot(self.0[3])
    }

    pub fn is_finite(self) -> bool {
        self.0.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_then_translate() {
        let m = Matrix([2.0, 0.0, 0.0, 3.0, 0.0, 0.0]).then(Matrix::translate(10.0, 20.0));
        assert_eq!(m.apply(1.0, 1.0), (12.0, 23.0));
        assert!((m.x_scale() - 2.0).abs() < 1e-9);
        assert!((m.y_scale() - 3.0).abs() < 1e-9);
    }
}
